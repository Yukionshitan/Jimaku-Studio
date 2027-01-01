# -*- coding: utf-8 -*-
"""L3 targeted second-pass review for cached hits and high-confidence L2 risk rows."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    FatalAPIError,
    OVERLOAD_STATUSES,
)
from app.core.subtitle_processor.term_rules import BatchDntMaskResult
from app.core.subtitle_processor.translation_alignment import (
    L3_PENDING_REVIEW_NOTE,
    RiskFlag,
    SOURCE_LOCKED_REVIEW_PREFIX,
    TranslationRow,
    high_confidence_l3_candidates,
    make_translation_row,
)
from .base import logger


def mark_l3_pending(rows: Dict[str, TranslationRow], keys: Iterable[str]) -> None:
    """Record that a high-risk correction could not be re-checked and remains unadopted."""
    for key in keys:
        row = rows.get(key)
        if row is None:
            continue
        notes = [n for n in (row.review_note or "").splitlines() if n.strip()]
        if L3_PENDING_REVIEW_NOTE not in notes:
            notes.append(L3_PENDING_REVIEW_NOTE)
        rows[key] = row._replace(review_note="\n".join(notes))


def review_cached_rows(
    translator: Any,
    assess_content_risks_fn: Callable[..., Dict[int, List[RiskFlag]]],
    prompt: str,
    subtitle_chunk: Dict[str, Any],
    all_keys: List[str],
    cached_rows: Dict[str, TranslationRow],
    *,
    before: Iterable[Any] = (),
    after: Iterable[Any] = (),
    mask_result: Optional[BatchDntMaskResult] = None,
    validated: Optional[Dict[str, TranslationRow]] = None,
) -> Set[str]:
    """Re-run L2 on exact cache hits and route rows that now qualify through L3.

    Healthy hits stay as cached. Returns the keys whose cached correction was
    replaced by a source-locked retranslation.
    """
    before = list(before or ())
    after = list(after or ())
    sources = [translator._source_text(row) for row in (*before, *subtitle_chunk.values(), *after)]
    offset = len(before)
    key_at_pos = {pos: key for pos, key in enumerate(all_keys, offset) if key in cached_rows}
    if not key_at_pos:
        return set()
    verified = translator._verified_glossary_for_l2()

    def assess() -> Dict[int, List[RiskFlag]]:
        return assess_content_risks_fn(
            sources,
            {pos: cached_rows[key] for pos, key in key_at_pos.items()},
            translator.target_language,
            source_language=translator.source_language,
            verified_glossary=verified,
            glossary_entries=translator.glossary_entries,
            do_not_translate_rules=translator.do_not_translate_rules,
            cast_pairs=translator._active_cast_pairs,
        )

    risks = assess()
    locked: Set[str] = set()
    l3_positions = high_confidence_l3_candidates(risks) if (risks and translator.enable_l3_review) else []
    if l3_positions:
        # Preserve already-clean cached rows in the chunk before L3 sends any request.
        if validated is not None:
            validated.update({
                key_at_pos[pos]: cached_rows[key_at_pos[pos]]
                for pos in key_at_pos
                if pos not in risks and cached_rows[key_at_pos[pos]].translation
            })
        key_to_req_id = {
            key: (str(row["id"]) if isinstance(row, dict) and row.get("id") else str(key))
            for key, row in subtitle_chunk.items()
        }
        req_id_to_key = {rid: key for key, rid in key_to_req_id.items()}
        locked = translator._run_l3_targeted_review(
            prompt,
            l3_positions,
            key_at_pos,
            sources,
            cached_rows,
            subtitle_chunk,
            key_to_req_id,
            req_id_to_key,
            risks,
            before=before,
            after=after,
            mask_result=mask_result,
        )
        risks = assess()
    for pos, flags in risks.items():
        key = key_at_pos[pos]
        row = cached_rows[key]
        notes = [n for n in (row.review_note or "").splitlines() if n.strip()]
        for flag in flags:
            if flag.requires_review and flag.message not in notes:
                notes.append(flag.message)
        if notes:
            cached_rows[key] = row._replace(review_note="\n".join(dict.fromkeys(notes)))
    return locked


def run_l3_targeted_review(
    translator: Any,
    prompt: str,
    positions: List[int],
    key_at_pos: Dict[int, str],
    sources: List[str],
    rows: Dict[str, TranslationRow],
    active_chunk: Dict[str, Any],
    key_to_req_id: Dict[str, str],
    req_id_to_key: Dict[str, str],
    l2_risks: Dict[int, List[RiskFlag]],
    *,
    before: Iterable[Any] = (),
    after: Iterable[Any] = (),
    mask_result: Optional[BatchDntMaskResult] = None,
) -> Set[str]:
    """L3 targeted second-pass review ONLY for high-confidence L2 risk rows.

    For rows flagged with high-severity `phonetic_divergence`, locks onto the original ASR
    sentence (`corrected_text: null`) with read-only neighboring context and refuses any L3
    reply that re-introduces an unverified correction.
    """
    before_texts = [translator._source_text(item) for item in (before or ()) if translator._source_text(item)]
    after_texts = [translator._source_text(item) for item in (after or ()) if translator._source_text(item)]
    source_locked_positions = {
        pos
        for pos in positions
        if any(f.code == "phonetic_divergence" and f.severity == "high" for f in l2_risks.get(pos, ()))
    }
    review_targets = []
    review_req_ids = []
    risk_notes = {}
    for pos in positions:
        key = key_at_pos[pos]
        if key not in rows:
            continue
        rid = key_to_req_id[key]
        review_req_ids.append(rid)
        entry = translator._build_target_entry(rid, active_chunk[key])
        if mask_result is not None and mask_result.has_protections and key in mask_result.masked_texts:
            entry["src"] = mask_result.masked_texts[key]
        entry["current_translation"] = rows[key].translation
        ctx_before = [s for s in sources[max(0, pos - 2):pos] if s]
        if len(ctx_before) < 2 and before_texts:
            ctx_before = [*before_texts[-(2 - len(ctx_before)):], *ctx_before]
        ctx_after = [s for s in sources[pos + 1:min(len(sources), pos + 3)] if s]
        if len(ctx_after) < 2 and after_texts:
            ctx_after = [*ctx_after, *after_texts[:(2 - len(ctx_after))]]
        if ctx_before:
            entry["context_before"] = ctx_before
        if ctx_after:
            entry["context_after"] = ctx_after
        if pos in source_locked_positions:
            entry["lock_source"] = True
            if rows[key].translation_basis == "proposed_correction":
                entry["rejected_corrected_text"] = rows[key].corrected_text
        elif rows[key].translation_basis == "proposed_correction":
            entry["current_corrected_text"] = rows[key].corrected_text
        review_targets.append(entry)
        risk_notes[rid] = "；".join(f.message for f in l2_risks.get(pos, ()))
    if not review_req_ids:
        return set()
    instruction = (
        "仅复核以下高风险条目；context_before/context_after 仅供只读上下文参考，不要输出它们。"
        "若条目含 lock_source=true，严禁改写原文，必须将 corrected_text 设为 null 并严格按原 ASR 句 src 忠实重译。"
        "锁定原文不限制译名，语境相符时译文仍可采用本批联网核实的错听别名对应译名。"
        "其余条目若原译文已合理请保持，若确有术语遗漏、漏翻或片段纠错请修正为完整整句，"
        '仍按 {"items": [{"id", "corrected_text", "translation"}]} 输出。'
    )
    review_payload = json.dumps(
        {
            "定向复核要求": instruction,
            "risks": risk_notes,
            "targets": review_targets,
        },
        ensure_ascii=False, separators=(",", ":") if getattr(translator, "_is_local_cli", False) else None,
    )
    try:
        draft, _finish = translator._invoke_api(
            prompt,
            review_payload,
            review_req_ids,
            metric_field="l3_review_requests",
        )
        parsed = translator._batch_reply(draft, allowed_ids=set(review_req_ids))
    except FatalAPIError:
        raise
    except BatchTransportError as exc:
        # Propagate retryable 429/503 overload only on the initial skip_failed pass
        # so _collect_batches can defer and replay unresolved L3 rows. All terminal
        # transport outages (500/502/504, connection/timeout, non-retryable cap, or
        # failed replay) keep existing translations and mark source-locked rows pending.
        if (
            translator.skip_failed
            and getattr(exc, "retryable", True)
            and exc.status_code in OVERLOAD_STATUSES
            and not getattr(translator._request_runner, "_replay", False)
        ):
            raise
        translator._check_running()
        logger.warning("L3 定向复核传输受阻（保留原 L2 风险提示并标为待核）：%s", exc)
        translator._mark_l3_pending(rows, [key_at_pos[pos] for pos in source_locked_positions])
        return set()
    except Exception as exc:
        translator._check_running()
        logger.warning("L3 定向复核失败（保留原 L2 风险提示）：%s", exc)
        translator._mark_l3_pending(rows, [key_at_pos[pos] for pos in source_locked_positions])
        return set()
    source_locked_handled: Set[str] = set()
    for pos in positions:
        key = key_at_pos[pos]
        rid = key_to_req_id[key]
        candidate = translator._read_row(
            parsed.get(rid),
            sources[pos],
            row_key=key,
            mask_result=mask_result,
        )
        if pos in source_locked_positions:
            if (
                candidate is not None
                and candidate.translation_basis == "source"
                and (candidate.translation or "").strip()
            ):
                old_corr = rows[key].corrected_text if rows[key].translation_basis == "proposed_correction" else ""
                advisory = (
                    f"{SOURCE_LOCKED_REVIEW_PREFIX}「{old_corr}」，已按原 ASR 重译，请点击「试听」确认原声"
                    if old_corr
                    else f"{SOURCE_LOCKED_REVIEW_PREFIX}，已按原 ASR 重译，请点击「试听」确认原声"
                )
                rows[key] = make_translation_row(
                    sources[pos],
                    None,
                    candidate.translation,
                    review_note=advisory,
                )
                source_locked_handled.add(key)
            else:
                # Keep original candidate + real basis + high-risk L2 flag, and say so.
                translator._mark_l3_pending(rows, [key])
            continue
        if candidate is not None:
            rows[key] = candidate
    return source_locked_handled

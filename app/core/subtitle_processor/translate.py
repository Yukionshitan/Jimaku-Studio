import hashlib
from .term_rules import BatchDntMaskResult
from typing import Callable, Dict, Iterable, Optional, List, Any, Sequence, Set
import os
import threading
import json
import requests
import re
from app.core.bk_asr.asr_data import ASRDataSeg
from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    FatalAPIError,
    LLMRequestRunner,
    OVERLOAD_STATUSES,
    RateLimitRegistry,
    is_unsupported_response_format,
    normalize_llm_credentials,
)
from app.core.subtitle_processor.segment_cache import persist_healthy_segment_cache
from app.core.subtitle_processor.segment_identity import build_request_id_map
from app.core.subtitle_processor.translation_chunker import ChunkingConfig, chunk_subtitle_rows
from app.core.subtitle_processor.translation_client import TranslationClient as OpenAI
from app.core.subtitle_processor.cast_validator import CastPair, resolve_cast_pairs
from app.core.subtitle_processor.term_rules import (
    compute_batch_rules_version,
    format_batch_glossary_prompt,
    has_unprotected_kana,
    mask_texts_for_dnt,
    match_glossary_for_texts,
    verify_and_unmask_text,
)
from app.core.subtitle_processor.translation_alignment import (
    L3_PENDING_REVIEW_NOTE,
    RiskFlag,
    RowIssue,
    SOURCE_LOCKED_REVIEW_PREFIX,
    TranslationRow,
    alignment_issues,
    assess_content_risks,
    high_confidence_l3_candidates,
    make_translation_row,
    plausible_columns,
    same_wording,
)
from app.core.storage.cache_manager import CacheManager
from app.config import CACHE_PATH
from .translation.base import BaseTranslator, TranslatorType, logger
from .translation.providers import DeepLXTranslator, GoogleTranslator
from .translation.batch import BatchProcessor

CONTEXT_ACKNOWLEDGEMENT = "已了解语境。"

ITEMS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "corrected_text": {
                        "anyOf": [{"type": "string"}, {"type": "null"}]
                    },
                    "translation": {"type": "string"},
                },
                "required": ["id", "corrected_text", "translation"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


class _UnsupportedResponseFormat(Exception):
    def __init__(self, level: int):
        super().__init__(level)
        self.level = level


class OpenAITranslator(BaseTranslator):
    """OpenAI 兼容翻译器（支持 OpenAI / DeepSeek / Gemini / 本地模型）"""

    context_lines = 2
    max_rate_limit_retries = 4
    max_transient_retries = 3
    max_timeout_retries = 2
    max_bisect_depth = 4

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        is_reflect: bool = False,
        temperature: float = 0.3,
        timeout: float = 30,
        retry_times: int = 1,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        frozen_segment_ids: Optional[Iterable[str]] = None,
        source_language: str = "",
        glossary_version: str = "",
        verified_glossary: Optional[List[Any]] = None,
        glossary_entries: Optional[Sequence[Any]] = None,
        do_not_translate_rules: Optional[Sequence[Any]] = None,
        enable_l3_review: bool = False,
        source_is_final: bool = False,
        cast_pairs: Optional[Iterable[CastPair]] = None,
        project_hint: str = "",
    ):
        super().__init__(
            thread_num=thread_num,
            batch_num=batch_num,
            target_language=target_language,
            retry_times=retry_times,
            timeout=timeout,
            update_callback=update_callback,
            skip_keys=skip_keys,
            skip_failed=skip_failed,
            use_cache=use_cache,
            frozen_segment_ids=frozen_segment_ids,
            source_language=source_language,
            glossary_version=glossary_version,
            do_not_translate_rules=do_not_translate_rules,
            glossary_entries=glossary_entries,
            cache_factory=lambda: CacheManager(CACHE_PATH),
        )

        self._base_url = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "")
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.chunking_config = chunking_config
        self.verified_glossary = list(verified_glossary or ())
        self.enable_l3_review = bool(enable_l3_review)
        self.source_is_final = source_is_final
        self.cast_pairs: List[CastPair] = list(cast_pairs or ())
        self.project_hint: str = str(project_hint or "")
        self._active_cast_pairs: List[CastPair] = list(self.cast_pairs)
        try:
            self._init_client()
        except Exception:
            self.stop()
            raise
        self._rate_limiter = RateLimitRegistry.get_bucket(
            self._base_url, self._api_key, max_concurrency=thread_num,
        )
        self._request_runner = LLMRequestRunner(
            self._rate_limiter, self._stop_event, logger, stage="translate", cancel_message="翻译已取消",
        )
        self._format_level = 0
        self._format_ready = False
        self._format_lock = threading.Lock()
        self.model = model
        self.custom_prompt = custom_prompt
        self.is_reflect = is_reflect
        self.temperature = temperature

    def _prepare_cast_pairs(self, segments: List[ASRDataSeg]) -> None:
        sample_sources = [seg.text for seg in segments if seg.review_status != "ignored"]
        self._active_cast_pairs = resolve_cast_pairs(
            explicit_pairs=self.cast_pairs,
            prompt_text=self.custom_prompt,
            project_hint=self.project_hint,
            sample_sources=sample_sources,
        )

    def _effective_glossary_version(self, *, batch_rules_version: str = "") -> str:
        base = (self.glossary_version or "").strip()
        parts: List[str] = []
        if base:
            parts.append(base)
        active_pairs = getattr(self, "_active_cast_pairs", None) or ()
        if active_pairs:
            serialized_pairs = sorted(
                [
                    (
                        getattr(p, "role_ja", ""),
                        getattr(p, "va_ja", ""),
                        getattr(p, "role_zh", ""),
                        getattr(p, "va_zh", ""),
                        getattr(p, "role_reading", ""),
                        getattr(p, "va_reading", ""),
                        tuple(getattr(p, "role_aliases", ()) or ()),
                        tuple(getattr(p, "va_aliases", ()) or ()),
                    )
                    for p in active_pairs
                ]
            )
            cast_fp = hashlib.sha256(
                json.dumps(serialized_pairs, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            parts.append(f"cast:v4:{cast_fp}")
        if batch_rules_version:
            parts.append(f"br:{batch_rules_version[:24]}")
        return "|".join(parts)

    def _verified_glossary_for_l2(self) -> List[Any]:
        """Return verified-only glossary rules for L2 compliance checks (Option A: never alert on model_suggested)."""
        if self.verified_glossary:
            return list(self.verified_glossary)
        out: List[Any] = []
        for item in self.glossary_entries:
            status = (
                item.get("status", "user_verified")
                if isinstance(item, dict)
                else getattr(item, "status", "user_verified")
            )
            enabled = (
                item.get("enabled", True)
                if isinstance(item, dict)
                else getattr(item, "enabled", True)
            )
            if enabled and status == "user_verified":
                out.append(item)
        return out

    def _split_chunks(self, subtitle_dict):
        """Semantic + timing boundary chunker with parameterized ChunkingConfig."""
        cfg = self.chunking_config or ChunkingConfig(
            min_items=min(6, max(1, int(self.batch_num))),
            max_items=max(1, int(self.batch_num)),
            context_before_lines=self.context_lines,
            context_after_lines=self.context_lines,
        )
        return chunk_subtitle_rows(subtitle_dict, cfg)

    def _init_client(self):
        """初始化OpenAI客户端"""
        self._base_url, self._api_key = normalize_llm_credentials(self._base_url, self._api_key)
        self.client = OpenAI(base_url=self._base_url, api_key=self._api_key, max_retries=0)

    def set_retry_callback(self, callback: Callable[[str], None]) -> None:
        self._request_runner.on_retry = callback

    def _check_running(self):
        self._request_runner.check_running()
        super()._check_running()

    def _source_rows(self, segments):
        row_to_req, _req_to_row, _req_to_seg = build_request_id_map(segments)
        result = {}
        previous_end = None
        for i, seg in enumerate(segments, 1):
            if seg.review_status == "ignored":
                continue
            row_key = str(i)
            gap = 0.0 if previous_end is None else round((seg.start_time - previous_end) / 1000, 1)
            result[row_key] = {
                "id": row_to_req[row_key],
                "segment_id": seg.segment_id,
                "start": seg.start_time / 1000,
                "dur": round((seg.end_time - seg.start_time) / 1000, 1),
                "gap": gap,
                "src": seg.text,
            }
            previous_end = seg.end_time
        return result

    @staticmethod
    def _sanitize_neighbor(row: Any) -> Any:
        """Strip target-like IDs from read-only before/after neighbor entries."""
        if isinstance(row, dict):
            return {k: v for k, v in row.items() if k not in ("id", "segment_id")}
        return row

    @staticmethod
    def _build_target_entry(req_id: str, row: Any) -> Dict[str, Any]:
        if isinstance(row, dict):
            entry = {k: v for k, v in row.items() if k != "segment_id"}
            entry["id"] = req_id
            return entry
        return {"id": req_id, "src": str(row or "")}

    @staticmethod
    def _choose_bisect_index(subtitle_chunk: Dict[str, Any]) -> int:
        """Split a truncated batch near its midpoint, preferring the largest silence gap."""
        values = list(subtitle_chunk.values())
        n = len(values)
        if n <= 2:
            return 1
        mid = n // 2
        lo = max(1, mid - max(1, n // 4))
        hi = min(n - 1, mid + max(1, n // 4))
        best_idx = mid
        best_score = float("-inf")
        for idx in range(lo, hi + 1):
            row = values[idx]
            gap = float(row.get("gap", 0.0)) if isinstance(row, dict) else 0.0
            score = gap - abs(idx - mid) * 0.25
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    @staticmethod
    def _looks_truncated_json(text: str) -> bool:
        body = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
        if body.startswith("```"):
            body = re.sub(r"^```(?:json)?\s*", "", body, flags=re.I)
            body = re.sub(r"\s*```$", "", body)
        body = body.strip()
        if not body.startswith("{"):
            return False
        return not body.endswith("}")

    def _read_row(
        self,
        value,
        source,
        *,
        row_key: Optional[str] = None,
        mask_result: Optional[BatchDntMaskResult] = None,
        already_restored: bool = False,
    ):
        row, _issue = self._read_row_checked(
            value,
            source,
            row_key=row_key,
            mask_result=mask_result,
            already_restored=already_restored,
        )
        return row

    def _read_row_checked(
        self,
        value,
        source,
        *,
        row_key: Optional[str] = None,
        mask_result: Optional[BatchDntMaskResult] = None,
        already_restored: bool = False,
    ):
        if not isinstance(value, dict):
            return None, None
        allowed_keys = {"id", "corrected_text", "translation"}
        if "translation" not in value or not set(value).issubset(allowed_keys):
            return None, None
        translated = value.get("translation")
        raw_corrected = value.get("corrected_text", None)

        if not isinstance(translated, str):
            return None, None

        if raw_corrected is None:
            proposed_corrected = None
            effective_source = source.strip()
        elif isinstance(raw_corrected, str):
            stripped_corr = raw_corrected.strip()
            if not stripped_corr or stripped_corr == source.strip():
                proposed_corrected = None
                effective_source = source.strip()
            else:
                if self.source_is_final:
                    return None, None
                proposed_corrected = stripped_corr
                effective_source = stripped_corr
        else:
            return None, None

        # Strict DNT verification & unmasking BEFORE validation, alignment, L2, and basis_text construction
        if mask_result is not None and mask_result.has_protections and row_key is not None:
            rk = str(row_key)
            expected_bindings = mask_result.bindings_by_row.get(rk, ())
            if already_restored:
                expected_counts: Dict[str, int] = {}
                for b in expected_bindings:
                    expected_counts[b.raw_text] = expected_counts.get(b.raw_text, 0) + 1
                for raw_span, need_cnt in expected_counts.items():
                    if translated.count(raw_span) < need_cnt:
                        return None, RowIssue(
                            "translation",
                            f"缓存译文缺少禁翻内容「{raw_span}」，需重新翻译并原样保留",
                            True,
                        )
            else:
                unmasked_tr = verify_and_unmask_text(
                    translated, row_key=rk, mask_result=mask_result, allow_soft_match=True
                )
                if not unmasked_tr.ok:
                    tok_hint = "、".join(b.token for b in expected_bindings)
                    hint_suffix = f"（本行必须原样保留：{tok_hint}）" if tok_hint else "（本行不应包含任何禁翻占位符）"
                    return None, RowIssue(
                        "translation",
                        f"禁翻占位符校验失败：{unmasked_tr.reason}{hint_suffix}",
                        True,
                    )
                translated = unmasked_tr.text

                if proposed_corrected is not None:
                    unmasked_corr = verify_and_unmask_text(
                        proposed_corrected, row_key=rk, mask_result=mask_result, allow_soft_match=True
                    )
                    if not unmasked_corr.ok:
                        # Never let broken/forged placeholder pollute corrected_text or basis_text
                        proposed_corrected = None
                        effective_source = source.strip()
                    else:
                        restored_corr = unmasked_corr.text.strip()
                        if not restored_corr or restored_corr == source.strip():
                            proposed_corrected = None
                            effective_source = source.strip()
                        else:
                            proposed_corrected = restored_corr
                            effective_source = restored_corr

        if proposed_corrected is not None and not self._valid_translation(proposed_corrected, source):
            return None, None
        if not self._valid_translation(translated, source):
            return None, None
        if not plausible_columns(
            source, effective_source, translated, self.target_language, self.custom_prompt
        ):
            return None, None
        return make_translation_row(source, proposed_corrected, translated), None

    def _check_rows(
        self,
        raw,
        keys,
        sources,
        offset,
        *,
        key_at_pos=None,
        mask_result: Optional[BatchDntMaskResult] = None,
        already_restored: bool = False,
    ):
        if key_at_pos is None:
            key_at_pos = dict(enumerate(keys, offset))
        rows, issues = {}, {}
        for pos, key in key_at_pos.items():
            row, err_issue = self._read_row_checked(
                raw.get(key),
                sources[pos],
                row_key=key,
                mask_result=mask_result,
                already_restored=already_restored,
            )
            if row is None:
                issues[key] = err_issue or RowIssue(
                    None, "缺行、重复 ID 或字段无效，请按 items 数组返回合法的 corrected_text 和 translation"
                )
            else:
                rows[pos] = row
        for pos, reason in alignment_issues(sources, rows, self.target_language).items():
            issues[key_at_pos[pos]] = reason
        return {key_at_pos[pos]: row for pos, row in rows.items()}, issues

    def _invoke_api(
        self,
        prompt: str,
        content: str,
        target_ids: Optional[List[str]] = None,
        *,
        reference=None,
        history=(),
        metric_field: str = "batch_requests",
    ):
        """Apply the same transport policy to batch, patch, review and single requests."""
        call_kwargs: Dict[str, Any] = {}
        if history:
            call_kwargs["history"] = history
        if target_ids is not None:
            call_kwargs["target_ids"] = target_ids
        if reference is not None:
            call_kwargs["reference"] = reference

        def request():
            return self._request_runner.invoke(
                lambda: self._call_api(prompt, content, **call_kwargs),
                metrics=self.metrics,
                metric_field=metric_field,
                max_rate_limit_retries=self.max_rate_limit_retries,
                max_transient_retries=self.max_transient_retries,
                max_timeout_retries=self.max_timeout_retries,
            )

        response = request() if target_ids is None else self._request_structured(request)
        choices = getattr(response, "choices", None) or []
        if not choices:
            return "", None
        msg = getattr(choices[0], "message", None)
        return getattr(msg, "content", None) or "", getattr(choices[0], "finish_reason", None)

    def _request_structured(self, request):
        # Only the first successful negotiation holds the lock over a request.
        while True:
            self._check_running()
            if not self._format_ready:
                with self._format_lock:
                    while not self._format_ready:
                        try:
                            response = request()
                        except _UnsupportedResponseFormat as error:
                            self._downgrade_format(error.level)
                        else:
                            self._format_ready = True
                            return response
            try:
                return request()
            except _UnsupportedResponseFormat as error:
                with self._format_lock:
                    self._downgrade_format(error.level)

    def _downgrade_format(self, rejected_level: int):
        if rejected_level == self._format_level:
            self._format_level += 1
            self._format_ready = False
            self.metrics.inc("format_downgrades")
            logger.info("LLM 响应格式降级 level=%d -> %d", rejected_level, self._format_level)

    def _patch_draft(
        self,
        prompt,
        content,
        draft,
        raw,
        targets,
        issues,
        key_to_req_id: Dict[str, str],
        req_id_to_key: Dict[str, str],
        *,
        mask_result: Optional[BatchDntMaskResult] = None,
    ):
        requested_ids = [key_to_req_id[k] for k in issues]
        requested_targets = []
        for k in issues:
            entry = self._build_target_entry(key_to_req_id[k], targets[k])
            if mask_result is not None and mask_result.has_protections and k in mask_result.masked_texts:
                entry["src"] = mask_result.masked_texts[k]
            requested_targets.append(entry)
        request = json.dumps(
            {
                "修复要求": "只重写 repair 中列出的 id，严格按 {\"items\": [{\"id\", \"corrected_text\", \"translation\"}]} 返回，未改原文时 corrected_text 填 null。",
                "repair": {key_to_req_id[k]: issue.message for k, issue in issues.items()},
                "targets": requested_targets,
            },
            ensure_ascii=False,
        )
        assistant_items = [
            {
                "id": key_to_req_id[k],
                "corrected_text": v.get("corrected_text") if isinstance(v, dict) else None,
                "translation": v.get("translation", "") if isinstance(v, dict) else "",
            }
            for k, v in raw.items()
            if k in key_to_req_id and isinstance(v, dict)
        ]
        assistant_snapshot = (
            json.dumps({"items": assistant_items}, ensure_ascii=False)
            if assistant_items
            else draft[:2000]
        )
        history = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": assistant_snapshot},
        ]
        self._check_running()
        try:
            patch_draft, _finish = self._invoke_api(
                prompt,
                request,
                requested_ids,
                history=history,
                metric_field="patch_requests",
            )
            patch_raw = self._batch_reply(patch_draft, allowed_ids=set(requested_ids))
            patch = {
                req_id_to_key[rid]: val
                for rid, val in patch_raw.items()
                if rid in req_id_to_key
            }
        except (FatalAPIError, BatchTransportError):
            raise
        except Exception as error:
            self._check_running()
            logger.warning("字幕局部补翻失败：%s", error)
            patch = {}
        self._check_running()
        for key, reason in issues.items():
            previous = raw.pop(key, None)
            replacement = patch.get(key)
            if not isinstance(replacement, dict):
                continue
            field = reason.column
            if (
                field
                and isinstance(previous, dict)
                and isinstance(previous.get(field), str)
                and isinstance(replacement.get(field), str)
                and same_wording(previous[field], replacement[field])
            ):
                continue
            if (
                reason.isolate
                and isinstance(previous, dict)
                and previous.get("translation") == replacement.get("translation")
            ):
                continue
            raw[key] = replacement

    def _translate_active(self, chunk, active, options):
        frozen = {k: self._frozen_rows[k] for k in chunk if k in self._frozen_rows}
        context_window = options.get("window")
        if not frozen and not context_window:
            return self._translate_chunk(active, **options)
        request_options = {k: value for k, value in options.items() if k != "window"}
        window = {
            k: row for k, row in (context_window or chunk).items()
            if k in active or k in frozen or k not in chunk
        }
        read_only = {k: frozen.get(k) for k in window if k not in active}
        results = self._translate_chunk(window, **request_options, _known_rows=read_only)
        return {k: value for k, value in results.items() if k in active or k in frozen}

    def _compose_chunk_prompt(
        self,
        *,
        matched_glossary: Sequence[Any],
        mask_result: Optional[BatchDntMaskResult],
    ) -> str:
        parts: List[str] = []
        base = (self.custom_prompt or "").strip()
        if base:
            parts.append(base)
        glossary_block = format_batch_glossary_prompt(matched_glossary)
        if glossary_block:
            parts.append(glossary_block)
        if mask_result is not None and mask_result.has_protections:
            parts.append(mask_result.prompt_instruction())
        return "\n\n".join(parts)

    def _translate_chunk(
        self, subtitle_chunk, before=(), after=(), *, _bisect_depth: int = 0, _known_rows=None, _validated=None,
    ):
        pipeline = BatchProcessor(
            self, alignment_issues, assess_content_risks, persist_healthy_segment_cache,
        )
        return pipeline.run(
            subtitle_chunk, before, after, _bisect_depth=_bisect_depth,
            _known_rows=_known_rows, _validated=_validated,
        )

    @staticmethod
    def _mark_l3_pending(rows: Dict[str, TranslationRow], keys: Iterable[str]) -> None:
        """Record that a high-risk correction could not be re-checked and remains unadopted."""
        for key in keys:
            row = rows.get(key)
            if row is None:
                continue
            notes = [n for n in (row.review_note or "").splitlines() if n.strip()]
            if L3_PENDING_REVIEW_NOTE not in notes:
                notes.append(L3_PENDING_REVIEW_NOTE)
            rows[key] = row._replace(review_note="\n".join(notes))

    def _review_cached_rows(
        self,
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
        sources = [self._source_text(row) for row in (*before, *subtitle_chunk.values(), *after)]
        offset = len(before)
        key_at_pos = {pos: key for pos, key in enumerate(all_keys, offset) if key in cached_rows}
        if not key_at_pos:
            return set()
        verified = self._verified_glossary_for_l2()

        def assess() -> Dict[int, List[RiskFlag]]:
            return assess_content_risks(
                sources,
                {pos: cached_rows[key] for pos, key in key_at_pos.items()},
                self.target_language,
                source_language=self.source_language,
                verified_glossary=verified,
                glossary_entries=self.glossary_entries,
                do_not_translate_rules=self.do_not_translate_rules,
                cast_pairs=self._active_cast_pairs,
            )

        risks = assess()
        locked: Set[str] = set()
        l3_positions = high_confidence_l3_candidates(risks) if (risks and self.enable_l3_review) else []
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
            locked = self._run_l3_targeted_review(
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

    def _run_l3_targeted_review(
        self,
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
        before_texts = [self._source_text(item) for item in (before or ()) if self._source_text(item)]
        after_texts = [self._source_text(item) for item in (after or ()) if self._source_text(item)]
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
            entry = self._build_target_entry(rid, active_chunk[key])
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
            ensure_ascii=False,
        )
        try:
            draft, _finish = self._invoke_api(
                prompt,
                review_payload,
                review_req_ids,
                metric_field="l3_review_requests",
            )
            parsed = self._batch_reply(draft, allowed_ids=set(review_req_ids))
        except FatalAPIError:
            raise
        except BatchTransportError as exc:
            # Propagate retryable 429/503 overload only on the initial skip_failed pass
            # so _collect_batches can defer and replay unresolved L3 rows. All terminal
            # transport outages (500/502/504, connection/timeout, non-retryable cap, or
            # failed replay) keep existing translations and mark source-locked rows pending.
            if (
                self.skip_failed
                and getattr(exc, "retryable", True)
                and exc.status_code in OVERLOAD_STATUSES
                and not getattr(self._request_runner, "_replay", False)
            ):
                raise
            self._check_running()
            logger.warning("L3 定向复核传输受阻（保留原 L2 风险提示并标为待核）：%s", exc)
            self._mark_l3_pending(rows, [key_at_pos[pos] for pos in source_locked_positions])
            return set()
        except Exception as exc:
            self._check_running()
            logger.warning("L3 定向复核失败（保留原 L2 风险提示）：%s", exc)
            self._mark_l3_pending(rows, [key_at_pos[pos] for pos in source_locked_positions])
            return set()
        source_locked_handled: Set[str] = set()
        for pos in positions:
            key = key_at_pos[pos]
            rid = key_to_req_id[key]
            candidate = self._read_row(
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
                    self._mark_l3_pending(rows, [key])
                continue
            if candidate is not None:
                rows[key] = candidate
        return source_locked_handled

    def _bisect_chunk(self, subtitle_chunk, before, after, depth: int, known_rows=None, validated=None):
        items = list(subtitle_chunk.items())
        known_rows = known_rows or {}
        missing = {k: v for k, v in items if k not in known_rows}
        first_right = list(missing)[self._choose_bisect_index(missing)]
        mid = list(subtitle_chunk).index(first_right)
        left_chunk = dict(items[:mid])
        right_chunk = dict(items[mid:])
        self.metrics.inc("bisect_splits")
        logger.warning(
            "检测到输出截断/格式异常，执行有界二分拆批（depth=%d/%d，%d -> %d + %d）",
            depth + 1,
            self.max_bisect_depth,
            len(items),
            len(left_chunk),
            len(right_chunk),
        )
        left_after = [*right_chunk.values(), *after]
        right_before = [*before, *left_chunk.values()]
        left_res = self._translate_chunk(
            left_chunk, before=before, after=left_after, _bisect_depth=depth + 1, _known_rows=known_rows,
            _validated=validated,
        )
        if validated is not None:
            validated.update({k: row for k, row in left_res.items() if k not in known_rows and row and row.translation})
        right_res = self._translate_chunk(
            right_chunk, before=right_before, after=after, _bisect_depth=depth + 1, _known_rows=known_rows,
            _validated=validated,
        )
        merged = {}
        merged.update(left_res)
        merged.update(right_res)
        return merged

    @staticmethod
    def _batch_reply(content, *, allowed_ids: Optional[Set[str]] = None):
        """Parse batch JSON reply into {id: row_dict | None}.

        Supports the primary static ``{"items": [{"id", "corrected_text", "translation"}]}``
        protocol and gracefully normalizes legacy/weak-model keyed dicts ``{id: {...}}``.
        Duplicate IDs are explicitly marked as ``None`` so L1 validation rejects & repairs them
        instead of silently overwriting.
        """
        body = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, flags=re.DOTALL | re.I)
        if fenced:
            body = fenced.group(1).strip()
        if not body.startswith("{"):
            raise ValueError("批量返回没有按 JSON 对象格式输出")

        def unique_fields(pairs):
            fields = {}
            for key, value in pairs:
                fields[key] = None if key in fields else value
            return fields

        parsed = json.loads(body, object_pairs_hook=unique_fields)
        if not isinstance(parsed, dict):
            raise ValueError("批量返回顶层不是 JSON 对象")

        if "items" in parsed:
            items = parsed["items"]
            if not isinstance(items, list):
                raise ValueError("批量返回 items 字段不是数组")
            mapped: Dict[str, Any] = {}
            for entry in items:
                if not isinstance(entry, dict):
                    continue
                item_id = entry.get("id")
                if not isinstance(item_id, str) or not item_id.strip():
                    continue
                item_id = item_id.strip()
                if allowed_ids is not None and item_id not in allowed_ids:
                    continue
                if item_id in mapped:
                    # Duplicate ID in items array -> mark invalid for L1 repair, never overwrite.
                    mapped[item_id] = None
                else:
                    mapped[item_id] = entry
            return mapped

        if allowed_ids is not None:
            return {k: v for k, v in parsed.items() if k in allowed_ids}
        return parsed

    @staticmethod
    def _valid_translation(value, source):
        if not isinstance(value, str):
            return False
        value = value.strip()
        if not value or value == "ERROR":
            return False
        if value == source.strip():
            return True
        if value in {"corrected_text", "translation", "src", "items"} or re.fullmatch(
            r"Translated Subtitle \d+", value, re.I
        ):
            return False
        returned_lines = value.replace(r"\n", "\n").splitlines()
        source_lines = source.strip().replace(r"\n", "\n").splitlines()
        if len(returned_lines) > len(source_lines):
            return False
        envelope = r'^(?:```(?:json)?\s*)?\{\s*"(?:\d+|items|id|before|after|targets?|src|corrected_text|translation|revised_translation)"\s*:'
        return not re.match(envelope, value, re.I)

    def _cache_params(self, prompt):
        return {
            "translation_revision": 7,
            "target_language": self.target_language,
            "is_reflect": self.is_reflect,
            "temperature": self.temperature,
            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
        }

    def _translate_single(self, text, before, after):
        single_mask = mask_texts_for_dnt(
            {"0": text},
            self.do_not_translate_rules,
            extra_texts_for_salt=[*(before or ()), *(after or ())],
        )
        single_glossary = match_glossary_for_texts(
            [text],
            self.glossary_entries,
            dnt_rules=self.do_not_translate_rules,
            include_suggested=True,
        )
        single_custom = self._compose_chunk_prompt(
            matched_glossary=single_glossary,
            mask_result=single_mask,
        )
        prompt = (
            f"你是字幕译者。只翻译最后一条用户消息，保留人称和语气，"
            f"只输出这一句的{self.target_language}译文。"
        )
        if single_custom:
            prompt += "\n术语和文稿要求：\n" + single_custom
        single_rules_ver = compute_batch_rules_version(
            matched_glossary=single_glossary,
            mask_result=single_mask,
            row_order=["0"],
        )
        content = json.dumps({"before": before, "target": text, "after": after}, ensure_ascii=False)
        params = self._cache_params(prompt)
        if single_rules_ver:
            params["batch_rules_version"] = single_rules_ver
            params["dnt_exact_spans"] = list(single_mask.exact_spans_by_row.get("0", ()))
        from .term_rules import trusted_web_term
        verified_for_kana = self._verified_glossary_for_l2() + [
            term for term in self.glossary_entries if trusted_web_term(term)
        ]

        def _has_kana_leak(candidate: str) -> bool:
            return has_unprotected_kana(
                text,
                candidate,
                self.target_language,
                dnt_rules=self.do_not_translate_rules,
                verified_glossary=verified_for_kana,
            )

        cached = (
            self.cache_manager.get_llm_result(content, self.model, **params)
            if self.use_cache
            else None
        )
        if (
            cached
            and self._usable_single(cached, text)
            and not _has_kana_leak(cached)
        ):
            if not single_mask.has_protections or all(
                cached.count(b.raw_text) >= sum(1 for x in single_mask.bindings_by_row["0"] if x.raw_text == b.raw_text)
                for b in single_mask.bindings_by_row.get("0", ())
            ):
                return cached
        references = [{"before": before, "after": after}]
        if before or after:
            references.append({"before": [], "after": []})
        elif single_mask.has_protections:
            # Always give DNT-protected single-row translation one targeted retry on placeholder slip
            references.append({"before": [], "after": []})
        send_text = single_mask.masked_texts["0"] if single_mask.has_protections else text
        last_dnt_reason = ""
        kana_fallback = ""
        kana_retried = False
        for reference in references:
            self._check_running()
            value, _ = self._invoke_api(prompt, send_text, reference=reference, metric_field="single_requests")
            self._check_running()
            value = re.sub(r"<think>.*?</think>", "", value or "", flags=re.DOTALL).strip()
            if single_mask.has_protections:
                unmasked = verify_and_unmask_text(
                    value, row_key="0", mask_result=single_mask, allow_soft_match=True
                )
                if not unmasked.ok:
                    last_dnt_reason = unmasked.reason
                    logger.warning("单行补翻禁翻占位符校验失败（将重试或中止）：%s", unmasked.reason)
                    continue
                value = unmasked.text
            if self._usable_single(value, text):
                if _has_kana_leak(value):
                    if not kana_fallback:
                        kana_fallback = value
                    if not kana_retried:
                        kana_retried = True
                        retry_prompt = (
                            prompt
                            + "\n注意：中文译文中严禁残留任何未免译的日文假名或片假名长音符"
                            "（如拟声词、语气词、称呼后缀），请全部译为自然中文。"
                        )
                        retry_val, _ = self._invoke_api(
                            retry_prompt, send_text, reference=reference, metric_field="single_requests"
                        )
                        self._check_running()
                        retry_val = re.sub(r"<think>.*?</think>", "", retry_val or "", flags=re.DOTALL).strip()
                        if single_mask.has_protections:
                            retry_unmasked = verify_and_unmask_text(
                                retry_val, row_key="0", mask_result=single_mask, allow_soft_match=True
                            )
                            retry_val = retry_unmasked.text if retry_unmasked.ok else ""
                        if retry_val and self._usable_single(retry_val, text) and not _has_kana_leak(retry_val):
                            if self.use_cache:
                                self.cache_manager.set_llm_result(content, retry_val, self.model, **params)
                            return retry_val
                    continue
                if self.use_cache:
                    self.cache_manager.set_llm_result(content, value, self.model, **params)
                return value
        if kana_fallback:
            logger.warning("单行补翻中文译文仍残留未免译日文假名，保留候选但不写入健康缓存")
            return kana_fallback
        if last_dnt_reason:
            raise ValueError(f"禁翻占位符校验未通过：{last_dnt_reason}")
        raise ValueError("补翻未返回与当前字幕对应的有效译文")

    def _usable_single(self, value, source):
        # All paths, including kana retries and cached results, share this check.
        return (
            self._valid_translation(value, source)
            and not same_wording(value, CONTEXT_ACKNOWLEDGEMENT)
            and plausible_columns(source, source, value, self.target_language, self.custom_prompt)
        )

    def _call_api(self, prompt: str, user_content: str, *, reference=None, history=(), target_ids=None) -> Any:
        self._check_running()
        messages = [{"role": "system", "content": prompt}, *history]
        if reference and (reference["before"] or reference["after"]):
            messages.extend(
                [
                    {"role": "user", "content": "只供理解语境的邻句：\n" + json.dumps(reference, ensure_ascii=False)},
                    {"role": "assistant", "content": CONTEXT_ACKNOWLEDGEMENT},
                ]
            )
        if reference is not None:
            user_content = f"将下面的原文翻译成{self.target_language}：\n{user_content}"
        messages.append({"role": "user", "content": user_content})
        options = dict(
            model=self.model, messages=messages, temperature=self.temperature, timeout=self.timeout
        )
        if target_ids is None:
            return self.client.chat.completions.create(**options)
        formats = [
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "subtitle_translation_items",
                        "strict": True,
                        "schema": ITEMS_JSON_SCHEMA,
                    },
                }
            },
            {"response_format": {"type": "json_object"}},
            {},
        ]
        level = self._format_level
        try:
            return self.client.chat.completions.create(**options, **formats[level])
        except Exception as error:
            if level < len(formats) - 1 and is_unsupported_response_format(error):
                raise _UnsupportedResponseFormat(level) from error
            raise


class TranslatorFactory:
    """翻译器工厂类"""

    @staticmethod
    def create_translator(
        translator_type: TranslatorType,
        thread_num: int = 5,
        batch_num: int = 10,
        target_language: str = "Chinese",
        model: str = "gpt-4o-mini",
        custom_prompt: str = "",
        temperature: float = 0.3,
        is_reflect: bool = False,
        update_callback: Optional[Callable] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        deeplx_endpoint: Optional[str] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        frozen_segment_ids: Optional[Iterable[str]] = None,
        source_language: str = "",
        glossary_version: str = "",
        verified_glossary: Optional[List[Any]] = None,
        glossary_entries: Optional[Sequence[Any]] = None,
        do_not_translate_rules: Optional[Sequence[Any]] = None,
        enable_l3_review: bool = False,
        cast_pairs: Optional[Iterable[CastPair]] = None,
        project_hint: str = "",
    ) -> BaseTranslator:
        """创建翻译器实例"""
        try:
            if translator_type == TranslatorType.OPENAI:
                return OpenAITranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    model=model,
                    custom_prompt=custom_prompt,
                    is_reflect=is_reflect,
                    temperature=temperature,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                    base_url=base_url,
                    api_key=api_key,
                    chunking_config=chunking_config,
                    frozen_segment_ids=frozen_segment_ids,
                    source_language=source_language,
                    glossary_version=glossary_version,
                    verified_glossary=verified_glossary,
                    glossary_entries=glossary_entries,
                    do_not_translate_rules=do_not_translate_rules,
                    enable_l3_review=enable_l3_review,
                    cast_pairs=cast_pairs,
                    project_hint=project_hint,
                )
            elif translator_type == TranslatorType.GOOGLE:
                batch_num = 5
                return GoogleTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                    do_not_translate_rules=do_not_translate_rules,
                )
            elif translator_type == TranslatorType.DEEPLX:
                batch_num = 5
                return DeepLXTranslator(
                    thread_num=thread_num,
                    batch_num=batch_num,
                    target_language=target_language,
                    update_callback=update_callback,
                    skip_keys=skip_keys,
                    skip_failed=skip_failed,
                    use_cache=use_cache,
                    endpoint=deeplx_endpoint,
                    do_not_translate_rules=do_not_translate_rules,
                )
            else:
                raise ValueError(f"不支持的翻译器类型：{translator_type}")
        except Exception as e:
            logger.error(f"创建翻译器失败：{str(e)}")
            raise

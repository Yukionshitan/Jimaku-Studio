"""Request planning, reply recovery, validation and cache policy for a single LLM chunk."""
from dataclasses import dataclass, field, replace
from string import Template
from typing import TYPE_CHECKING, Callable, Dict, Optional, List, Any, Sequence, Set
import json

from app.core.subtitle_processor.errors import RowFailure, SubtitleValidationError, truncate_preview
from app.core.subtitle_processor.rate_limit import BatchTransportError, FatalAPIError
from app.core.subtitle_processor.segment_cache import BatchContextSnapshot, TranslationRequest, build_translation_request
from app.core.subtitle_processor.translation_chunker import subsplit_chunk
from app.core.subtitle_processor.cast_validator import validate_self_intro
from app.core.subtitle_processor.term_rules import (
    BatchDntMaskResult,
    compute_batch_rules_version,
    mask_texts_for_dnt,
    match_glossary_for_texts,
)
from app.core.subtitle_processor.translation_alignment import (
    high_confidence_l3_candidates,
    make_translation_row,
)
from app.core.subtitle_processor.prompt import TRANSLATE_PROMPT, REFLECT_TRANSLATE_PROMPT
from app.core.storage.cache_manager import CacheManager
from .base import logger

if TYPE_CHECKING:
    from ..translate import OpenAITranslator


@dataclass(frozen=True)
class ChunkPlan:
    subtitle_chunk: dict
    before: Sequence
    after: Sequence
    mask_res: BatchDntMaskResult
    prompt: str
    params: dict
    cached_partial_rows: dict
    seg_request: Optional[TranslationRequest]
    # Retries use the parent's exact prompt, source window and cache identity.
    # Only the owner writes results, including any exclusions found by children.
    child: bool = False
    excluded: set = field(default_factory=set)


@dataclass(frozen=True)
class ActiveRequest:
    active_chunk: dict
    key_to_req_id: dict
    req_id_to_key: dict
    content: str
    sources: List[str]
    key_at_pos: Dict[int, str]


@dataclass(frozen=True)
class BatchReply:
    raw: dict
    draft: str
    cached: Optional[str]
    parse_failed: bool


@dataclass(frozen=True)
class BatchProcessor:
    """One synchronous batch. Retries re-enter the translator with their own plan."""

    translator: "OpenAITranslator"
    alignment_issues: Callable
    assess_content_risks: Callable
    persist_healthy_segment_cache: Callable

    def run(
        self, subtitle_chunk, before=(), after=(), *, _bisect_depth: int = 0, _known_rows=None, _validated=None,
        _parent_plan=None,
    ):
        self.translator._check_running()
        plan = self._prepare_chunk(
            subtitle_chunk, before, after, _known_rows, _validated,
            _parent_plan=_parent_plan,
        )
        active_keys = [key for key in subtitle_chunk if key not in plan.cached_partial_rows]
        if not active_keys:
            return plan.cached_partial_rows

        subsplit_cap = (
            self.translator._current_cli_subsplit_cap()
            if _bisect_depth == 0 and getattr(self.translator, "_is_local_cli", False)
            else None
        )
        if subsplit_cap is not None and len(active_keys) > subsplit_cap:
            return self._run_cli_subsplits(plan, subsplit_cap, _validated)

        request = self._build_active_request(plan, active_keys)
        reply = self._request_batch_reply(plan, request, _bisect_depth)
        if reply is None:
            return self._bisect_and_cache(plan, _bisect_depth, _validated)

        rows, issues, anchors, isolate, refresh_cache = self._validate_draft(plan, request, reply)
        skipped = self._recover_failed_rows(request, rows, issues, anchors, isolate)
        remaining = self._recheck_alignment(request, rows, skipped) if issues else {}
        verified = self._verify_cast(plan, request, rows, skipped)
        risks, locked = self._review_content(
            plan, request, rows, skipped, remaining, verified, _validated,
        )
        self.translator._check_running()
        return self._cache_batch_result(
            plan, request, rows, refresh_cache, skipped, remaining, risks, locked,
        )

    def _prepare_chunk(
        self, subtitle_chunk, before, after, _known_rows, _validated, *, _parent_plan=None,
    ) -> ChunkPlan:
        all_keys = list(subtitle_chunk)
        known_rows = _known_rows or {}
        cached_partial_rows = {k: known_rows[k] for k in all_keys if k in known_rows}
        if _validated:
            cached_partial_rows.update({k: _validated[k] for k in all_keys if k in _validated and k not in known_rows})
        if _parent_plan is not None:
            return replace(_parent_plan, subtitle_chunk=subtitle_chunk, before=before, after=after,
                           cached_partial_rows=cached_partial_rows, child=True)
        raw_texts_by_key = {k: self.translator._source_text(subtitle_chunk[k]) for k in all_keys}
        neighbor_texts = [self.translator._source_text(r) for r in (*before, *after)]

        # 1. DNT placeholder masking (highest priority; row-owned unique tokens)
        mask_res = mask_texts_for_dnt(
            raw_texts_by_key,
            self.translator.do_not_translate_rules,
            extra_texts_for_salt=neighbor_texts,
        )
        # 2. Per-batch glossary matching (only terms actually matching non-DNT text in this chunk)
        matched_glossary = match_glossary_for_texts(
            list(raw_texts_by_key.values()),
            self.translator.glossary_entries,
            dnt_rules=self.translator.do_not_translate_rules,
            include_suggested=True,
        )
        chunk_custom_prompt = self.translator._compose_chunk_prompt(
            matched_glossary=matched_glossary,
            mask_result=mask_res,
        )
        template = REFLECT_TRANSLATE_PROMPT if self.translator.is_reflect else TRANSLATE_PROMPT
        prompt = Template(template).safe_substitute(
            target_language=self.translator.target_language, custom_prompt=chunk_custom_prompt
        )
        if self.translator.source_is_final:
            prompt += "\n待补翻的原文已确认，请只生成译文，每一项的 corrected_text 必须为 null。"
        batch_rules_ver = compute_batch_rules_version(
            matched_glossary=matched_glossary,
            mask_result=mask_res,
            row_order=all_keys,
        )
        params = self.translator._cache_params(prompt)
        if batch_rules_ver:
            params["batch_rules_version"] = batch_rules_ver

        # Phase 2B two-layer per-segment cache: freeze BatchContextSnapshot BEFORE lookup
        use_segment_cache = (
            isinstance(self.translator.cache_manager, CacheManager)
            or getattr(self.translator.cache_manager, "_use_segment_cache", False) is True
        )
        seg_request = None
        if use_segment_cache:
            eff_base = self.translator._base_url
            exact_dnt_slots = [mask_res.exact_spans_by_row.get(k, ()) for k in all_keys]
            snapshot = BatchContextSnapshot.build(
                batch_rows=list(subtitle_chunk.values()),
                before=before,
                after=after,
                source_language=self.translator.source_language,
                target_language=self.translator.target_language,
                base_url=eff_base,
                model_name=self.translator.model,
                temperature=self.translator.temperature,
                is_reflect=self.translator.is_reflect,
                prompt_hash=params["prompt_hash"],
                glossary_version=self.translator._effective_glossary_version(batch_rules_version=batch_rules_ver),
                mode="batch",
                exact_dnt_spans_by_slot=exact_dnt_slots,
            )
            seg_request = build_translation_request(
                subtitle_chunk=subtitle_chunk,
                snapshot=snapshot,
                cache_manager=self.translator.cache_manager,
                use_cache=self.translator.use_cache,
                readonly_keys=cached_partial_rows,
            )
            if seg_request.cached_rows:
                # Exact prompt hits can still change their review status when a new
                # near-homophone is verified or R5 learns a new pattern. Re-evaluate
                # locally, and send rows that now need it through the same L3 review
                # a fresh reply would get, so a cache hit cannot keep a rejected rewrite.
                self.translator._review_cached_rows(
                    prompt,
                    subtitle_chunk,
                    all_keys,
                    seg_request.cached_rows,
                    before=before,
                    after=after,
                    mask_result=mask_res,
                    validated=_validated,
                )
            cached_partial_rows.update(seg_request.cached_rows)
            if _validated is not None:
                _validated.update(seg_request.cached_rows)
            self.translator.metrics.inc("cache_hits", len(seg_request.cached_rows))
            self.translator.metrics.inc("cache_misses", len(seg_request.missing_keys))
        return ChunkPlan(subtitle_chunk, before, after, mask_res, prompt, params, cached_partial_rows, seg_request)

    def _build_active_request(self, plan: ChunkPlan, active_keys) -> ActiveRequest:
        all_keys = list(plan.subtitle_chunk)
        # Build request payload for ONLY active_keys; cached rows in the same window remain read-only context.
        active_chunk = {k: plan.subtitle_chunk[k] for k in active_keys}
        key_to_req_id = {
            k: (str(v["id"]) if isinstance(v, dict) and v.get("id") else str(k))
            for k, v in active_chunk.items()
        }
        req_id_to_key = {rid: k for k, rid in key_to_req_id.items()}
        targets_payload = []
        for k in active_keys:
            entry = self.translator._build_target_entry(key_to_req_id[k], active_chunk[k])
            if plan.mask_res.has_protections and k in plan.mask_res.masked_texts:
                entry["src"] = plan.mask_res.masked_texts[k]
            targets_payload.append(entry)
        # Fold any preceding/following cached rows inside the same window into read-only neighbors
        if plan.cached_partial_rows:
            first_pos = all_keys.index(active_keys[0])
            last_pos = all_keys.index(active_keys[-1])
            effective_before = [*plan.before, *[plan.subtitle_chunk[k] for k in all_keys[:first_pos]]]
            effective_after = [*[plan.subtitle_chunk[k] for k in all_keys[last_pos + 1 :]], *plan.after]
        else:
            effective_before = list(plan.before)
            effective_after = list(plan.after)
        before_payload = [self.translator._sanitize_neighbor(r) for r in effective_before]
        after_payload = [self.translator._sanitize_neighbor(r) for r in effective_after]
        payload = {"before": before_payload, "targets": targets_payload, "after": after_payload}
        if plan.cached_partial_rows and any(k in plan.cached_partial_rows for k in all_keys[first_pos:last_pos + 1]):
            payload["window"] = [
                {"id": key_to_req_id[k]} if k in active_chunk else self.translator._sanitize_neighbor(plan.subtitle_chunk[k])
                for k in all_keys[first_pos:last_pos + 1]
            ]
        separators = (",", ":") if self.translator._is_local_cli else None
        content = json.dumps(payload, ensure_ascii=False, separators=separators)
        sources = [self.translator._source_text(row) for row in (*plan.before, *plan.subtitle_chunk.values(), *plan.after)]
        offset = len(plan.before)
        key_at_pos = {i: k for i, k in enumerate(all_keys, offset) if k in active_chunk}
        return ActiveRequest(active_chunk, key_to_req_id, req_id_to_key, content, sources, key_at_pos)

    def _request_batch_reply(self, plan: ChunkPlan, request: ActiveRequest, _bisect_depth) -> Optional[BatchReply]:
        """Return None only when the entire request should be bisected."""
        keys = list(request.active_chunk)
        target_req_ids = [request.key_to_req_id[k] for k in keys]
        cached = None
        if plan.seg_request is None and not plan.child:
            cached = (
                self.translator.cache_manager.get_llm_result(request.content, self.translator.model, **plan.params)
                if self.translator.use_cache
                else None
            )
            if cached:
                self.translator.metrics.inc("cache_hits", len(keys))
            else:
                self.translator.metrics.inc("cache_misses", len(keys))

        draft = cached or ""
        finish_reason = None
        if not draft:
            can_cli_timeout_bisect = (
                getattr(self.translator, "_is_local_cli", False)
                and len(keys) > 12
                and _bisect_depth < min(2, self.translator.max_bisect_depth)
            )
            try:
                invoke_kwargs = {"metric_field": "batch_requests"}
                if can_cli_timeout_bisect:
                    invoke_kwargs["max_timeout_retries"] = 0
                draft, finish_reason = self.translator._invoke_api(
                    plan.prompt, request.content, target_req_ids, **invoke_kwargs
                )
            except BatchTransportError as exc:
                if (
                    can_cli_timeout_bisect
                    and exc.status_code is None
                    and "超时" in str(exc)
                ):
                    self.translator._shrink_cli_subsplit(len(keys))
                    return None
                raise

        self.translator._check_running()

        # Bounded bisection on output truncation (finish_reason == "length" or truncated JSON)
        is_truncated = finish_reason == "length" or (
            not cached and bool(draft) and self.translator._looks_truncated_json(draft)
        )
        if is_truncated and len(keys) >= 2 and _bisect_depth < self.translator.max_bisect_depth:
            if getattr(self.translator, "_is_local_cli", False):
                self.translator._shrink_cli_subsplit(len(keys))
            return None

        raw_by_req_id: Dict[str, Any] = {}
        parse_failed = False
        try:
            raw_by_req_id = self.translator._batch_reply(draft, allowed_ids=set(target_req_ids))
        except ValueError as parse_err:
            parse_failed = True
            logger.warning("批量返回 JSON 解析失败：%s", parse_err)

        # JSON format recovery: downgrade Level 0 -> Level 1 once, or bisect once if still broken
        if parse_failed and not cached:
            downgraded = False
            with self.translator._format_lock:
                if self.translator._format_level == 0:
                    self.translator._format_level = 1
                    downgraded = True
            if downgraded:
                self.translator.metrics.inc("format_downgrades")
                logger.warning("批量结构化输出解析失败，降级为 json_object 重试本批")
                draft, finish_reason = self.translator._invoke_api(
                    plan.prompt, request.content, target_req_ids, metric_field="batch_requests"
                )
                if (
                    (finish_reason == "length" or self.translator._looks_truncated_json(draft))
                    and len(keys) >= 2
                    and _bisect_depth < self.translator.max_bisect_depth
                ):
                    return None
                try:
                    raw_by_req_id = self.translator._batch_reply(draft, allowed_ids=set(target_req_ids))
                    parse_failed = False
                except ValueError:
                    parse_failed = True

            if parse_failed and len(keys) >= 2 and _bisect_depth < min(1, self.translator.max_bisect_depth):
                return None

        raw = {
            request.req_id_to_key[rid]: val
            for rid, val in raw_by_req_id.items()
            if rid in request.req_id_to_key
        }
        return BatchReply(raw, draft, cached, parse_failed)

    def _run_cli_subsplits(self, plan: ChunkPlan, max_sub_items: int, validated):
        """Split a large CLI parent chunk locally while persisting healthy rows to the parent snapshot."""
        sub_chunks = subsplit_chunk(
            plan.subtitle_chunk,
            max_sub_items,
            before=plan.before,
            after=plan.after,
        )
        merged = dict(plan.cached_partial_rows)
        for sub in sub_chunks:
            self.translator._check_running()
            sub_known = {k: merged[k] for k in sub.items if k in merged}
            sub_res = self.translator._translate_chunk(
                sub.items,
                before=sub.before,
                after=sub.after,
                _bisect_depth=1,
                _known_rows=sub_known,
                _validated=validated,
                _parent_plan=plan,
            )
            merged.update(sub_res)
            if validated is not None:
                validated.update({
                    k: row
                    for k, row in sub_res.items()
                    if k not in sub_known and row and row.translation and not (row.review_note or "").strip()
                })
        if not plan.child and plan.seg_request is not None and self.translator.use_cache:
            self.persist_healthy_segment_cache(
                request=plan.seg_request,
                subtitle_chunk=plan.subtitle_chunk,
                rows=merged,
                cache_manager=self.translator.cache_manager,
                excluded_keys=plan.excluded,
            )
        return merged

    def _bisect_and_cache(self, plan: ChunkPlan, depth, validated):
        bisected = self.translator._bisect_chunk(
            plan.subtitle_chunk, plan.before, plan.after, depth, plan.cached_partial_rows, validated, parent_plan=plan,
        )
        merged = {**plan.cached_partial_rows, **bisected}
        if not plan.child and plan.seg_request is not None and self.translator.use_cache:
            self.persist_healthy_segment_cache(
                request=plan.seg_request,
                subtitle_chunk=plan.subtitle_chunk,
                rows=merged,
                cache_manager=self.translator.cache_manager,
                excluded_keys=plan.excluded,
            )
        return merged

    def _validate_draft(self, plan: ChunkPlan, request: ActiveRequest, reply: BatchReply):
        keys = list(request.active_chunk)
        offset = len(plan.before)
        cached_already_restored = False
        if reply.cached and plan.mask_res.has_protections:
            try:
                cached_env = json.loads(reply.cached)
                cached_already_restored = bool(isinstance(cached_env, dict) and cached_env.get("dnt_restored"))
            except ValueError:
                cached_already_restored = False
        rows, issues = self.translator._check_rows(
            reply.raw,
            keys,
            request.sources,
            offset,
            key_at_pos=request.key_at_pos,
            mask_result=plan.mask_res,
            already_restored=cached_already_restored,
        )
        refresh_cache = not reply.cached or bool(issues) or set(reply.raw) != set(keys)
        trusted_anchors = {
            k: rows[k].corrected_text for k, issue in issues.items() if issue.column == "translation" and k in rows
        }
        isolate = {k for k, issue in issues.items() if issue.isolate}
        if issues and reply.draft and not reply.parse_failed:
            self.translator._patch_draft(
                plan.prompt,
                request.content,
                reply.draft,
                reply.raw,
                request.active_chunk,
                issues,
                request.key_to_req_id,
                request.req_id_to_key,
                mask_result=plan.mask_res,
            )
            rows, issues = self.translator._check_rows(
                reply.raw,
                keys,
                request.sources,
                offset,
                key_at_pos=request.key_at_pos,
                mask_result=plan.mask_res,
                already_restored=False,
            )
        return rows, issues, trusted_anchors, isolate, refresh_cache

    def _recover_failed_rows(self, request: ActiveRequest, rows, issues, trusted_anchors, isolate):
        auto_skipped_keys: Set[str] = set()
        consecutive_single_failures = 0
        single_fallback_breaker_limit = 4
        breaker_tripped_err: Optional[Exception] = None
        for pos, key in request.key_at_pos.items():
            if key not in issues:
                continue
            self.translator._check_running()
            if self.translator.skip_failed and consecutive_single_failures >= single_fallback_breaker_limit:
                auto_skipped_keys.add(key)
                reason_detail = truncate_preview(
                    str(breaker_tripped_err or "连续单行补翻失败触发熔断"), 80
                )
                row_err = RowFailure(
                    row_key=key,
                    stage="translate",
                    reason=f"单行补翻熔断跳过（连续失败 {consecutive_single_failures} 行）：{reason_detail}",
                    original_text=request.sources[pos],
                    suggestion="当前模型连续返回无效结果，请检查模型/提示词后重试或手工补翻。",
                )
                rows[key] = make_translation_row(
                    request.sources[pos],
                    None,
                    "",
                    review_note=f"翻译失败已跳过（批次熔断）：{reason_detail}",
                )
                self.translator._record_skipped([row_err])
                continue
            source = trusted_anchors.get(key, request.sources[pos])
            if key in rows and issues[key].column == "translation":
                source = rows[key].corrected_text
            preceding = request.sources[max(0, pos - self.translator.context_lines) : pos]
            following = request.sources[pos + 1 : pos + 1 + self.translator.context_lines]
            try:
                translated = (
                    self.translator._translate_single(source, [], [])
                    if key in isolate or issues[key].isolate
                    else self.translator._translate_single(source, preceding, following)
                )
                proposed_corr = source if source != request.sources[pos].strip() else None
                rows[key] = make_translation_row(request.sources[pos], proposed_corr, translated)
                consecutive_single_failures = 0
            except (FatalAPIError, BatchTransportError):
                raise
            except Exception as err:
                self.translator._check_running()
                row_err = RowFailure(
                    row_key=key,
                    stage="translate",
                    reason=f"单行补翻失败：{truncate_preview(str(err), 140)}",
                    original_text=request.sources[pos],
                    suggestion="可编辑该行原文后重试，或点击“跳过失败行并继续”先完成其余字幕。",
                )
                if self.translator.skip_failed:
                    consecutive_single_failures += 1
                    breaker_tripped_err = err
                    auto_skipped_keys.add(key)
                    rows[key] = make_translation_row(
                        request.sources[pos],
                        None,
                        "",
                        review_note=f"翻译失败已跳过：{truncate_preview(str(err), 80)}",
                    )
                    self.translator._record_skipped([row_err])
                    logger.warning("已跳过翻译失败行 %s：%s", key, err)
                else:
                    raise SubtitleValidationError(
                        f"第 {key} 行（{truncate_preview(request.sources[pos], 28)}）翻译失败：{err}",
                        stage="translate",
                        failed_rows=[row_err],
                        suggestion=row_err.suggestion,
                    ) from err
        return auto_skipped_keys

    def _recheck_alignment(self, request: ActiveRequest, rows, auto_skipped_keys):
        checkable = {
            i: rows[k] for i, k in request.key_at_pos.items() if k not in auto_skipped_keys
        }
        remaining = self.alignment_issues(request.sources, checkable, self.translator.target_language)
        if remaining:
            for pos, issue in remaining.items():
                key = request.key_at_pos[pos]
                source = request.sources[pos] if issue.column == "corrected_text" else rows[key].corrected_text
                try:
                    translated = self.translator._translate_single(source, [], [])
                    proposed_corr = source if source != request.sources[pos].strip() else None
                    rows[key] = make_translation_row(request.sources[pos], proposed_corr, translated)
                except (FatalAPIError, BatchTransportError):
                    raise
                except Exception as err:
                    self.translator._check_running()
                    row_err = RowFailure(
                        row_key=key,
                        stage="translate",
                        reason=f"单行复译失败：{truncate_preview(str(err), 140)}",
                        original_text=request.sources[pos],
                        suggestion="可编辑该行原文后重试，或点击“跳过失败行并继续”先完成其余字幕。",
                    )
                    if self.translator.skip_failed:
                        auto_skipped_keys.add(key)
                        rows[key] = make_translation_row(
                            request.sources[pos],
                            None,
                            "",
                            review_note=f"翻译失败已跳过：{truncate_preview(str(err), 80)}",
                        )
                        self.translator._record_skipped([row_err])
                    else:
                        raise SubtitleValidationError(
                            f"第 {key} 行（{truncate_preview(request.sources[pos], 28)}）翻译失败：{err}",
                            stage="translate",
                            failed_rows=[row_err],
                            suggestion=row_err.suggestion,
                        ) from err
            checkable = {
                i: rows[k] for i, k in request.key_at_pos.items() if k not in auto_skipped_keys
            }
            remaining = self.alignment_issues(request.sources, checkable, self.translator.target_language)
        for pos, reason in remaining.items():
            key = request.key_at_pos[pos]
            rows[key] = rows[key]._replace(review_note=reason.message)
            logger.warning("字幕 %s 需人工复核：%s", key, reason.message)
        return remaining

    def _verify_cast(self, plan: ChunkPlan, request: ActiveRequest, rows, auto_skipped_keys):
        # Phase 2.5: Self-introduction (「〇〇役の〇〇です」) phonetic fuzzy matching & Role–VA validation
        auto_verified_cast_positions: Set[int] = set()
        active_cast_pairs = self.translator._active_cast_pairs
        for pos, key in request.key_at_pos.items():
            if key not in rows or key in auto_skipped_keys:
                continue
            src = request.sources[pos]
            if self.translator.source_is_final or "役" not in src or plan.mask_res.bindings_by_row.get(key):
                continue
            row = rows[key]
            proposed = row.corrected_text if row.translation_basis == "proposed_correction" else ""
            cast_res = validate_self_intro(
                src,
                proposed_corrected=proposed,
                current_translation=row.translation,
                target_language=self.translator.target_language,
                cast_pairs=active_cast_pairs,
            )
            if cast_res.status == "auto_corrected" and cast_res.corrected_ja:
                new_tr = cast_res.updated_translation or row.translation
                rows[key] = make_translation_row(
                    src,
                    cast_res.corrected_ja,
                    new_tr,
                    review_note=row.review_note,
                )
                auto_verified_cast_positions.add(pos)
                logger.info(
                    "自我介绍高置信度自动校正 [%s]: %s -> %s (conf=%.2f)",
                    key,
                    src,
                    cast_res.corrected_ja,
                    cast_res.confidence,
                )
            elif cast_res.status == "exact":
                new_tr = cast_res.updated_translation or row.translation
                canonical_corr = cast_res.corrected_ja or None
                if new_tr != row.translation or proposed or canonical_corr:
                    rows[key] = make_translation_row(
                        src,
                        canonical_corr,
                        new_tr,
                        review_note=row.review_note,
                    )
                auto_verified_cast_positions.add(pos)
        return auto_verified_cast_positions

    def _review_content(self, plan: ChunkPlan, request: ActiveRequest, rows, auto_skipped_keys,
                        remaining, auto_verified_cast_positions, _validated):
        active_cast_pairs = self.translator._active_cast_pairs
        # Phase 3: L2 non-destructive content / glossary / DNT / text-phonetic / cast risk assessment
        l2_checkable = {
            i: rows[k]
            for i, k in request.key_at_pos.items()
            if k in rows and k not in auto_skipped_keys
        }
        l2_verified = self.translator._verified_glossary_for_l2()

        def assess(checkable, verified_positions):
            return self.assess_content_risks(
                request.sources,
                checkable,
                self.translator.target_language,
                source_language=self.translator.source_language,
                verified_glossary=l2_verified,
                glossary_entries=self.translator.glossary_entries,
                do_not_translate_rules=self.translator.do_not_translate_rules,
                cast_pairs=active_cast_pairs,
                auto_verified_cast_positions=verified_positions,
            )

        l2_risks = assess(l2_checkable, auto_verified_cast_positions)
        source_locked_keys: Set[str] = set()
        if l2_risks and self.translator.enable_l3_review:
            l3_positions = high_confidence_l3_candidates(l2_risks)
            if l3_positions:
                # An outage during targeted review must not discard the rows
                # that already passed both alignment and content checks.
                if _validated is not None:
                    _validated.update({
                        request.key_at_pos[pos]: row for pos, row in l2_checkable.items()
                        if pos not in l2_risks and pos not in remaining and row.translation and not row.review_note
                    })
                source_locked_keys = self.translator._run_l3_targeted_review(
                    plan.prompt,
                    l3_positions,
                    request.key_at_pos,
                    request.sources,
                    rows,
                    request.active_chunk,
                    request.key_to_req_id,
                    request.req_id_to_key,
                    l2_risks,
                    before=plan.before,
                    after=plan.after,
                    mask_result=plan.mask_res,
                )
                # Cast approval belongs to the checked wording, not the row
                # number. A new L3 rewrite must pass the normal R5 checks.
                auto_verified_cast_positions = {
                    pos for pos in auto_verified_cast_positions
                    if rows[request.key_at_pos[pos]].corrected_text == l2_checkable[pos].corrected_text
                }
                l2_checkable = {
                    i: rows[k]
                    for i, k in request.key_at_pos.items()
                    if k in rows and k not in auto_skipped_keys
                }
                l2_risks = assess(l2_checkable, auto_verified_cast_positions)
        for pos, risk_list in l2_risks.items():
            key = request.key_at_pos[pos]
            if key not in rows:
                continue
            existing_notes = [n for n in (rows[key].review_note or "").splitlines() if n.strip()]
            for flag in risk_list:
                if flag.requires_review and flag.message not in existing_notes:
                    existing_notes.append(flag.message)
            rows[key] = rows[key]._replace(review_note="\n".join(existing_notes))
        return l2_risks, source_locked_keys

    def _cache_batch_result(self, plan: ChunkPlan, request: ActiveRequest, rows, refresh_cache,
                            auto_skipped_keys, remaining, l2_risks, source_locked_keys):
        merged_rows = {**plan.cached_partial_rows, **rows}
        if not self.translator.use_cache:
            return merged_rows
        unhealthy_keys = (set(auto_skipped_keys) | source_locked_keys
                          | {request.key_at_pos[pos] for pos in set(remaining) | set(l2_risks)})
        if plan.child:
            plan.excluded.update(unhealthy_keys)
            return merged_rows
        if plan.seg_request is not None:
            self.persist_healthy_segment_cache(
                request=plan.seg_request,
                subtitle_chunk=plan.subtitle_chunk,
                rows=merged_rows,
                cache_manager=self.translator.cache_manager,
                excluded_keys=unhealthy_keys,
            )
        else:
            saved_items = [
                {
                    "id": request.key_to_req_id[k],
                    "corrected_text": (
                        rows[k].corrected_text
                        if rows[k].translation_basis == "proposed_correction"
                        else None
                    ),
                    "translation": rows[k].translation,
                }
                for k in request.active_chunk
                if k in rows
            ]
            if refresh_cache and not remaining and not auto_skipped_keys and not l2_risks:
                cache_payload: Dict[str, Any] = {"items": saved_items}
                if plan.mask_res.has_protections:
                    cache_payload["dnt_restored"] = True
                self.translator.cache_manager.set_llm_result(
                    request.content,
                    json.dumps(cache_payload, ensure_ascii=False),
                    self.translator.model,
                    **plan.params,
                )
        return merged_rows

"""Shared translation lifecycle, batch scheduling and segment assembly."""
import atexit
from typing import Callable, Dict, Iterable, Optional, List, Any, Sequence, Set, Union
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from abc import ABC, abstractmethod
from enum import Enum
import json
import time
from app.core.bk_asr.asr_data import (
    ASRData,
    ASRDataSeg,
    compute_basis_status,
    compute_basis_text_hash,
    trim_subtitle_ending,
)
from app.core.subtitle_processor.errors import (
    RowFailure,
    SubtitleProcessError,
    SubtitleValidationError,
    format_row_keys,
    truncate_preview,
)
from app.core.subtitle_processor.rate_limit import (
    BatchTransportError,
    FatalAPIError,
    OVERLOAD_STATUSES,
    TranslationMetrics,
    close_llm_client,
)
from app.core.subtitle_processor.segment_identity import ensure_segment_ids
from app.core.subtitle_processor.translation_chunker import TranslationChunk
from app.core.subtitle_processor.translation_alignment import TranslationRow, apply_sequence_risk_notes
from app.core.storage.cache_manager import CacheManager
from app.config import CACHE_PATH
from app.core.utils.logger import setup_logger

logger = setup_logger("subtitle_translator")


class TranslatorType(Enum):
    """翻译器类型"""

    OPENAI = "openai"
    GOOGLE = "google"
    DEEPLX = "deeplx"


class BaseTranslator(ABC):
    """翻译器基类"""

    context_lines = 0

    def __init__(
        self,
        thread_num: int = 10,
        batch_num: int = 20,
        target_language: str = "Chinese",
        retry_times: int = 1,
        timeout: int = 60,
        update_callback: Optional[Callable] = None,
        custom_prompt: Optional[str] = None,
        skip_keys: Optional[Iterable[str]] = None,
        skip_failed: bool = False,
        use_cache: bool = True,
        frozen_segment_ids: Optional[Iterable[str]] = None,
        source_language: str = "",
        glossary_version: str = "",
        do_not_translate_rules: Optional[Sequence[Any]] = None,
        glossary_entries: Optional[Sequence[Any]] = None,
        cache_factory: Optional[Callable[[], CacheManager]] = None,
    ):
        self.thread_num = thread_num
        self.batch_num = batch_num
        self.target_language = target_language
        self.source_language = source_language
        self.glossary_version = glossary_version
        self.do_not_translate_rules: List[Any] = list(do_not_translate_rules or ())
        self.glossary_entries: List[Any] = list(glossary_entries or ())
        self.retry_times = retry_times
        self.timeout = timeout
        self.is_running = True
        self._stop_event = threading.Event()
        self.update_callback = update_callback
        self.row_result_callback = None
        self.custom_prompt = custom_prompt
        self.skip_keys: Set[str] = {str(k) for k in (skip_keys or ())}
        self.frozen_segment_ids: Set[str] = {str(s) for s in (frozen_segment_ids or ()) if s}
        self._frozen_rows: Dict[str, TranslationRow] = {}
        self.skip_failed = bool(skip_failed)
        self.use_cache = bool(use_cache)
        self.skipped_rows: List[RowFailure] = []
        self._skip_lock = threading.Lock()
        self.metrics = TranslationMetrics()
        self._init_thread_pool()
        self.cache_manager = cache_factory() if cache_factory is not None else CacheManager(CACHE_PATH)

    def _record_skipped(self, items: Iterable[RowFailure]) -> None:
        items_list = list(items)
        if not items_list:
            return
        with self._skip_lock:
            self.skipped_rows.extend(items_list)

    @staticmethod
    def _source_text(value: Any) -> str:
        if isinstance(value, dict):
            return str(value.get("src", ""))
        return str(value or "")

    def _init_thread_pool(self):
        """初始化线程池"""
        self.executor = ThreadPoolExecutor(max_workers=self.thread_num)
        atexit.register(self.stop)

    def translate_subtitle(self, subtitle_data: Union[str, ASRData], *, selected_keys=None) -> ASRData:
        """翻译字幕文件"""
        started = time.perf_counter()
        try:
            self.skipped_rows = []
            self.metrics = TranslationMetrics()
            # 读取字幕文件
            if isinstance(subtitle_data, str):
                asr_data = ASRData.from_subtitle_file(subtitle_data)
            else:
                asr_data = subtitle_data

            ensure_segment_ids(asr_data.segments)

            # 识别人工冻结行：重跑翻译时严禁覆盖已冻结定稿
            self._frozen_rows = {}
            for i, seg in enumerate(asr_data.segments, 1):
                is_frozen = (
                    (seg.segment_id in self.frozen_segment_ids)
                    or seg.review_status == "frozen"
                )
                if (
                    is_frozen
                    and seg.translation_language == self.target_language
                    and (seg.translated_text or "").strip()
                ):
                    basis_text = seg.basis_text or (seg.corrected_text or seg.text)
                    self._frozen_rows[str(i)] = TranslationRow(
                        corrected_text=seg.corrected_text or seg.text,
                        translation=seg.translated_text,
                        review_note=seg.translation_note,
                        translation_basis=seg.translation_basis or (
                            "proposed_correction" if seg.corrected_text else "source"
                        ),
                        basis_text=basis_text,
                        basis_text_hash=seg.basis_text_hash or compute_basis_text_hash(basis_text),
                        edit_origin=seg.edit_origin or "user_edited",
                        review_status="frozen",
                    )

            # 将ASRData转换为字典格式
            subtitle_dict = self._source_rows(asr_data.segments)

            # 解析本项目的角色—声优关联表（显式配置优先，预设按标题或轨内多条自我介绍自动激活）
            if hasattr(self, "_prepare_cast_pairs"):
                self._prepare_cast_pairs(asr_data.segments)

            # 分批处理字幕
            if selected_keys is not None:
                selected_keys = set(selected_keys)
            chunks = (
                self._split_chunks(subtitle_dict)
                if selected_keys is None else self._split_selected_chunks(subtitle_dict, selected_keys)
            )

            # 多线程翻译
            translated_dict = self._parallel_translate(chunks)

            # 创建新的ASRDataSeg列表
            new_segments = self._create_segments(asr_data.segments, translated_dict, selected_keys=selected_keys)

            for i, seg in enumerate(new_segments, 1):
                val = translated_dict.get(str(i))
                produced = (
                    bool(val.translation.strip())
                    if isinstance(val, TranslationRow)
                    else bool(str(val or "").strip())
                )
                if seg.translated_text and produced:
                    seg.translation_language = self.target_language

            # 全轨连续重复 / 符号循环风险复核标记（不跨批漏检，不覆盖已冻结行）
            apply_sequence_risk_notes(new_segments, selected_keys=selected_keys)
            return ASRData(new_segments)
        except FatalAPIError as e:
            self.stop()
            logger.error("翻译失败：%s", e)
            raise
        except (SubtitleProcessError, BatchTransportError) as e:
            logger.error(f"翻译失败：{str(e)}")
            raise
        except Exception as e:
            logger.error(f"翻译失败：{str(e)}")
            raise RuntimeError(f"翻译失败：{str(e)}")
        finally:
            self.skipped_rows = list({row.row_key: row for row in self.skipped_rows}.values())
            self.log_metrics(started)

    def log_metrics(self, started: float) -> None:
        self.metrics.set_value("elapsed_seconds", round(time.perf_counter() - started, 3))
        if hasattr(self, "_format_level"):
            self.metrics.set_value("negotiated_format_level", self._format_level)
        logger.info("翻译请求指标 %s", json.dumps({**self.metrics.to_dict(), "skipped_rows": len(self.skipped_rows)}))

    def _check_running(self):
        runner = getattr(self, "_request_runner", None)
        if runner is not None and runner.fatal_error is not None:
            raise runner.fatal_error
        if not self.is_running:
            raise RuntimeError("翻译已取消")

    def _source_rows(self, segments):
        return {str(i): seg.text for i, seg in enumerate(segments, 1) if seg.review_status != "ignored"}

    def _split_chunks(self, subtitle_dict):
        """将字幕分割成块"""
        items = list(subtitle_dict.items())
        return [
            dict(items[i : i + self.batch_num])
            for i in range(0, len(items), self.batch_num)
        ]

    def _split_selected_chunks(self, rows, selected_keys, *, splitter=None):
        selected_rows = {k: row for k, row in rows.items() if k in selected_keys}
        chunks = (splitter or self._split_chunks)(selected_rows)
        if self.context_lines:
            all_keys = list(rows)
            positions = {key: pos for pos, key in enumerate(all_keys)}
            for chunk in chunks:
                targets = [positions[key] for key in chunk.keys]
                first, last = targets[0], targets[-1]
                chunk.before = [rows[k] for k in all_keys[max(0, first - self.context_lines):first]]
                chunk.after = [rows[k] for k in all_keys[last + 1:last + self.context_lines + 1]]
                neighbors = {
                    pos
                    for target in targets
                    for pos in range(max(first, target - self.context_lines), min(last, target + self.context_lines) + 1)
                }
                chunk.window = {all_keys[pos]: rows[all_keys[pos]] for pos in sorted(neighbors)}
        return chunks

    def _chunk_requests(self, chunks):
        uses_plan = bool(chunks) and isinstance(chunks[0], TranslationChunk)
        lines = (
            [text for chunk in chunks for text in chunk.values()]
            if (not uses_plan and self.context_lines)
            else []
        )
        offset = 0
        for item in chunks:
            if isinstance(item, TranslationChunk):
                chunk = item.items
                options = {}
                if self.context_lines:
                    options["before"] = item.before
                    options["after"] = item.after
                if item.window:
                    options["window"] = item.window
            else:
                chunk = item
                end = offset + len(chunk)
                options = {}
                if self.context_lines:
                    options["before"] = lines[max(0, offset - self.context_lines):offset]
                    options["after"] = lines[end:end + self.context_lines]
                offset = end
            yield chunk, options

    def _parallel_translate(self, chunks):
        """Retry only deferred blocks once the endpoint cooldown permits another pass."""
        requests = list(self._chunk_requests(chunks))
        translated_dict = {}
        failed_rows: List[RowFailure] = []
        runner = getattr(self, "_request_runner", None)
        if runner is not None:
            runner.start_pass()
            if self.skip_failed:
                # One dictionary per request, retained only for that request's
                # retries. Read-only context rows must never become write targets.
                for _, options in requests:
                    options["_validated"] = {}
        deferred = self._collect_batches(
            requests, translated_dict, failed_rows, defer_overload=self.skip_failed and runner is not None,
        )
        if deferred:
            self._resume_deferred(deferred, translated_dict, failed_rows, runner)
        if failed_rows:
            failed_rows.sort(key=lambda item: (int(item.row_key) if item.row_key.isdigit() else 0, item.row_key))
            keys_text = format_row_keys([item.row_key for item in failed_rows])
            first_reason = truncate_preview(failed_rows[0].reason, 120)
            raise SubtitleProcessError(
                f"{keys_text} 翻译失败（{first_reason}）；未生成完成文件",
                stage="translate",
                failed_rows=failed_rows,
                suggestion=failed_rows[0].suggestion or "可点击“定位失败行”检查异常字幕，或点击“跳过失败行并继续”先完成其余字幕。",
                skippable=True,
            )
        return translated_dict

    def _resume_deferred(self, pending, translated_dict, failed_rows, runner):
        """Probe with a real pending batch, then resume at the shared limiter's pace."""
        remaining = runner.max_retry_after
        budget = self.max_rate_limit_retries if runner.overload_status == 429 else self.max_transient_retries
        probes = 1 + min(2, max(0, budget))
        for attempt in range(probes):
            self._check_running()
            remaining = runner.wait_for_replay(remaining)
            if remaining is None:
                break
            logger.info("LLM 冷却后探测 attempt=%d pending=%d", attempt + 1, len(pending))
            self.metrics.inc("recovery_probes")
            self.metrics.inc("replayed_batches")
            runner.start_pass(replay=True)
            probe, options = pending[0]
            already_done = set(options.get("_validated", ()))
            retry = self._collect_batches(pending[:1], translated_dict, failed_rows, defer_overload=True)
            if retry:
                continue
            pending = pending[1:]
            if not pending:
                return
            if runner.overload_status is not None:
                # A non-retryable Retry-After rejects this probe and all unsent requests.
                break
            if not any(
                getattr(translated_dict.get(key), "translation", translated_dict.get(key))
                for key in probe if key not in self._frozen_rows and key not in self.skip_keys and key not in already_done
            ):
                # An empty or failed probe gives us no evidence of recovery.
                # Its per-row failures are already recorded, so try the next block alone.
                continue
            runner.start_pass()
            self.metrics.inc("replayed_batches", len(pending))
            pending = self._collect_batches(pending, translated_dict, failed_rows, defer_overload=True)
            if not pending:
                return

        status = runner.overload_status
        reason = "LLM 服务持续受限，暂停发出剩余请求" + (f"（HTTP {status}）" if status else "")
        for chunk, options in pending:
            self._check_running()
            self._skip_failed_chunk(chunk, translated_dict, reason, options.get("_validated"))

    def _dispatch_batches(self, requests, deferred, defer_overload):
        """Refill the worker window at the shared endpoint's current concurrency."""
        runner = getattr(self, "_request_runner", None)
        pending = {}
        cursor = 0
        pool = self.executor
        try:
            while cursor < len(requests) or pending:
                self._check_running()
                # Cache hits still need local checks and may be deliverable during an outage.
                # Without a cache, preserve unsent requests verbatim for the recovery probe.
                if defer_overload and not self.use_cache and runner and runner.can_defer_overload:
                    deferred.update(range(cursor, len(requests)))
                    cursor = len(requests)
                limit = min(self.thread_num, runner.bucket.dispatch_limit()) if runner else self.thread_num
                while cursor < len(requests) and len(pending) < limit:
                    chunk, options = requests[cursor]
                    future = pool.submit(self._safe_translate_chunk, chunk, **options)
                    pending[future] = cursor
                    cursor += 1
                if not pending:
                    break
                done, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
                for future in done:
                    yield pending.pop(future), future
        finally:
            for future in pending:
                future.cancel()

    def _collect_batches(self, requests, translated_dict, failed_rows, *, defer_overload):
        deferred = set()
        for index, future in self._dispatch_batches(requests, deferred, defer_overload):
            self._check_running()
            chunk, options = requests[index]
            try:
                result = future.result()
                translated_dict.update(result)
            except FatalAPIError:
                raise
            except Exception as e:
                self._check_running()
                if (
                    defer_overload
                    and isinstance(e, BatchTransportError)
                    and getattr(e, "retryable", True)
                    and e.status_code in OVERLOAD_STATUSES
                ):
                    deferred.add(index)
                    continue
                logger.error(f"翻译块失败：{str(e)}")
                if self.skip_failed:
                    self._skip_failed_chunk(chunk, translated_dict, str(e), options.get("_validated"))
                elif isinstance(e, SubtitleValidationError) and e.failed_rows:
                    failed_rows.extend(e.failed_rows)
                else:
                    for key, value in chunk.items():
                        if key in self.skip_keys:
                            continue
                        failed_rows.append(
                            RowFailure(
                                row_key=key,
                                stage="translate",
                                reason=truncate_preview(str(e), 160),
                                original_text=self._source_text(value),
                                suggestion="请检查翻译接口后重试，也可点击“跳过失败行并继续”保留空译文并在完成后补翻。",
                            )
                        )
            else:
                # Deliver validated rows (including corrections) once, outside request retry handling.
                if self.row_result_callback and self.is_running:
                    self.row_result_callback(result)
        return [requests[i] for i in sorted(deferred)]

    def _skip_failed_chunk(self, chunk, translated_dict, reason, validated=None):
        skipped = []
        note = f"翻译失败已跳过：{truncate_preview(reason, 80)}"
        display = {}
        for key, value in chunk.items():
            src = self._source_text(value)
            if key in self._frozen_rows:
                translated_dict[key] = self._frozen_rows[key]
                display[key] = self._frozen_rows[key].translation
                continue
            if validated and key in validated:
                translated_dict[key] = validated[key]
                display[key] = validated[key].translation
                continue
            skipped_note = "已跳过翻译，请手动补翻" if key in self.skip_keys else note
            translated_dict[key] = TranslationRow(src, "", review_note=skipped_note)
            display[key] = ""
            if key not in self.skip_keys:
                skipped.append(
                    RowFailure(
                        row_key=key,
                        stage="translate",
                        reason=note,
                        original_text=src,
                    )
                )
        self._record_skipped(skipped)
        if self.update_callback and self.is_running:
            self.update_callback(display)
        if self.row_result_callback and self.is_running:
            self.row_result_callback({key: translated_dict[key] for key in chunk})

    def _translate_active(self, chunk, active, options):
        return self._translate_chunk(active, **options)

    def _safe_translate_chunk(self, chunk, **options):
        """安全的翻译块，包含重试、跳过与人工冻结保护逻辑"""
        frozen_in_chunk = [k for k in chunk if k in self._frozen_rows]
        skipped_in_chunk = [k for k in chunk if k in self.skip_keys and k not in self._frozen_rows]
        active_chunk = {
            k: v for k, v in chunk.items() if k not in self.skip_keys and k not in self._frozen_rows
        }
        if frozen_in_chunk:
            self.metrics.inc("frozen_skips", len(frozen_in_chunk))
        if skipped_in_chunk:
            self._record_skipped(
                RowFailure(
                    row_key=k,
                    stage="translate",
                    reason="已跳过翻译（请手动补翻）",
                    original_text=self._source_text(chunk[k]),
                )
                for k in skipped_in_chunk
            )
        if not active_chunk:
            combined_result = {}
            display = {}
            for k in chunk:
                if k in self._frozen_rows:
                    combined_result[k] = self._frozen_rows[k]
                    display[k] = self._frozen_rows[k].translation
                else:
                    combined_result[k] = TranslationRow(
                        self._source_text(chunk[k]), "", review_note="已跳过翻译，请手动补翻"
                    )
                    display[k] = ""
            if self.update_callback and self.is_running:
                self.update_callback(display)
            return combined_result

        for i in range(self.retry_times):
            self._check_running()
            try:
                result = self._translate_active(chunk, active_chunk, options)
                display = {k: v.translation if isinstance(v, TranslationRow) else v for k, v in result.items()}
                missing = []
                for key in active_chunk:
                    raw_val = result.get(key)
                    if (
                        self.skip_failed
                        and isinstance(raw_val, TranslationRow)
                        and not raw_val.translation.strip()
                        and raw_val.review_note
                    ):
                        continue
                    text_val = display.get(key)
                    if (
                        not isinstance(text_val, str)
                        or not text_val.strip()
                        or text_val.strip() == "ERROR"
                    ):
                        missing.append(key)
                if missing:
                    row_failures = [
                        result[key] if isinstance(result.get(key), RowFailure) else RowFailure(
                            row_key=key,
                            stage="translate",
                            reason="翻译返回缺少有效译文",
                            original_text=self._source_text(active_chunk[key]),
                            returned_value=truncate_preview(repr(display.get(key, "未返回")), 80),
                            suggestion="可重试或点击“跳过失败行并继续”，完成后在表中手动补翻。",
                        )
                        for key in missing
                    ]
                    if self.skip_failed:
                        for failure in row_failures:
                            key = failure.row_key
                            src = self._source_text(active_chunk[key])
                            result[key] = TranslationRow(src, "", review_note=f"翻译失败已跳过：{failure.reason}")
                            display[key] = ""
                        self._record_skipped(row_failures)
                    else:
                        raise SubtitleValidationError(
                            f"{format_row_keys(missing)} 翻译返回缺少有效译文",
                            stage="translate",
                            failed_rows=row_failures,
                            suggestion="可重试或点击“跳过失败行并继续”，完成后在表中手动补翻。",
                        )
                for key in frozen_in_chunk:
                    result[key] = self._frozen_rows[key]
                    display[key] = self._frozen_rows[key].translation
                for key in skipped_in_chunk:
                    src = self._source_text(chunk[key])
                    result[key] = TranslationRow(src, "", review_note="已跳过翻译，请手动补翻")
                    display[key] = ""
                if not self.is_running:
                    raise RuntimeError("翻译已取消")
                if self.update_callback:
                    self.update_callback(display)
                return result
            except (FatalAPIError, BatchTransportError):
                raise
            except Exception as e:
                if i == self.retry_times - 1:
                    raise
                logger.warning(f"翻译重试 {i+1}/{self.retry_times}: {str(e)}")

    @staticmethod
    def _same_proposal_wording(saved: str, proposed: str) -> bool:
        return bool(saved and proposed) and (
            saved == proposed or trim_subtitle_ending(saved) == trim_subtitle_ending(proposed)
        )

    @staticmethod
    def _create_segments(
        original_segments: List[ASRDataSeg], translated_dict, *, selected_keys=None,
    ) -> List[ASRDataSeg]:
        """创建新的字幕段（保留原始 ASR 文本不变，完整记录译文依据与指纹）"""
        for i, seg in enumerate(original_segments, 1):
            key = str(i)
            if seg.review_status == "ignored" or (selected_keys is not None and key not in selected_keys):
                continue
            try:
                value = translated_dict[key]
                if isinstance(value, TranslationRow):
                    if not (value.translation or "").strip() and value.review_note:
                        # A skipped row carries diagnostics, not a new translation.
                        # Keep the old text, source basis and proposal decision together.
                        notes = (seg.translation_note or "").splitlines() + value.review_note.splitlines()
                        seg.translation_note = "\n".join(dict.fromkeys(notes))
                        continue
                    if value.review_status == "frozen" and seg.review_status == "frozen":
                        # The translator passed through the protected row unchanged.
                        continue
                    seg.translated_text = value.translation
                    proposed = (
                        value.corrected_text
                        if value.corrected_text and value.corrected_text != seg.text
                        else ""
                    )
                    # A decision only covers the proposal it was made on (ignoring trailing
                    # punctuation stripped by remove_punctuation). A new or different proposal
                    # starts pending; re-proposing the rejected wording keeps that rejection.
                    same_decided_proposal = (
                        seg.correction_decision in ("accepted", "rejected")
                        and BaseTranslator._same_proposal_wording(seg.correction_decision_text, proposed)
                    )
                    same_current_proposal = BaseTranslator._same_proposal_wording(seg.corrected_text, proposed)
                    if proposed and not same_decided_proposal and not same_current_proposal:
                        seg.correction_decision = "pending"
                        seg.correction_decision_text = ""
                    seg.corrected_text = proposed
                    seg.translation_note = value.review_note
                    effective_basis_text = value.basis_text or (proposed or seg.text)
                    seg.translation_basis = value.translation_basis or (
                        "proposed_correction" if proposed else "source"
                    )
                    seg.basis_text = effective_basis_text
                    seg.basis_text_hash = value.basis_text_hash or compute_basis_text_hash(effective_basis_text)
                    seg.basis_status = compute_basis_status(
                        seg.text,
                        translated_text=seg.translated_text,
                        translation_basis=seg.translation_basis,
                        basis_text_hash=seg.basis_text_hash,
                        corrected_text=seg.corrected_text,
                    )
                    if seg.edit_origin not in ("user_requested", "user_edited"):
                        seg.edit_origin = value.edit_origin or "llm"
                    seg.review_status = value.review_status or "pending"
                else:
                    seg.translated_text = value
                    seg.translation_note = ""
                    seg.translation_basis = "source"
                    seg.basis_text = seg.text
                    seg.basis_text_hash = compute_basis_text_hash(seg.text)
                    seg.basis_status = compute_basis_status(
                        seg.text,
                        translated_text=seg.translated_text,
                        translation_basis=seg.translation_basis,
                        basis_text_hash=seg.basis_text_hash,
                    )
                    if seg.edit_origin not in ("user_requested", "user_edited"):
                        seg.edit_origin = "llm"
                    seg.review_status = "pending"
            except Exception as e:
                logger.error(f"创建新的字幕段失败：{str(e)}")
                seg.translated_text = seg.text
        return original_segments

    @abstractmethod
    def _translate_chunk(self, subtitle_chunk: Dict[str, str]) -> Dict[str, str]:
        """翻译字幕块"""
        pass

    def stop(self):
        """停止翻译器"""
        if not self.is_running:
            return

        logger.info("正在停止翻译器...")
        self.is_running = False
        self._stop_event.set()
        atexit.unregister(self.stop)
        if hasattr(self, "executor") and self.executor is not None:
            try:
                self.executor.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                logger.error(f"关闭线程池时出错：{str(e)}")
            finally:
                self.executor = None
        close_llm_client(getattr(self, "client", None), logger)
        if hasattr(self, "cache_manager") and getattr(self.cache_manager, "db_manager", None) is not None:
            self.cache_manager.db_manager.close()

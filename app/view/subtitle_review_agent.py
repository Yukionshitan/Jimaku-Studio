# -*- coding: utf-8 -*-
"""Agent adjudication, semantic scan, and post-translation audio-check orchestration for SubtitleReviewInterface."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from typing import List, Optional, Sequence, TYPE_CHECKING, Tuple

from PyQt5.QtCore import QObject, QSignalBlocker
from PyQt5.QtWidgets import QApplication, QFileDialog
from qfluentwidgets import InfoBarPosition

from app.common.config import cfg
from app.core.bk_asr.row_retranscriber import QWEN_FAST_MODE
from app.core.storage.review_cleanup import managed_agent_roots
from app.core.subtitle_processor.agent_review.models import requires_review_audio
from app.core.subtitle_processor.agent_reviewer import (
    AGENT_BACKEND_LABELS,
    AGENT_CLI_CHUNK_SIZE,
    AGENT_PACK_SCHEMA_VERSION,
    AgentDecision,
    AgentDecisionBundle,
    AgentReviewPackInfo,
    agent_alerts_match,
    agent_dismissal_key,
    agent_gap_matches,
    agent_live_row_key,
    agent_project_id,
    agent_row_keys,
    default_agent_pack_dir,
    is_row_protected_from_agent,
    load_agent_decisions,
    select_agent_review_items,
    validate_agent_manifest_items,
)
from app.core.subtitle_processor.review_assistant import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    ReviewQueueItem,
)
from app.core.subtitle_processor.review_detection import timing_evidence, validated_audio_checks
from app.core.subtitle_processor.review_policy import review_sort_key
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.semantic_review import semantic_coverage, semantic_readings
from app.core.subtitle_processor.translation_context import review_context_hash
from app.core.task_factory import TaskFactory
from app.thread.review_threads import (
    AgentCliReviewThread,
    AgentPackExportThread,
    MultiPassRetranscribeThread,
    SemanticScanThread,
)


def _semantic_agent_ids(items, incomplete):
    return tuple(dict.fromkeys(
        it.item_id for it in items
        if not it.is_dismissed and it.priority != PRIORITY_LOW
        and (it.source == "semantic" or it.priority == PRIORITY_HIGH)
    ))

if TYPE_CHECKING:
    from app.view.subtitle_review_relisten import RelistenController
    from app.view.subtitle_review_interface import SubtitleReviewInterface


class AgentReviewController(QObject):
    """Semantic scan, auto-listen detection, and Agent CLI/pack adjudication methods."""

    def __init__(
        self, view: SubtitleReviewInterface, *,
        relisten: RelistenController,
    ):
        super().__init__(view)
        self.view = view
        self.relisten = relisten
        self.workspace = view.workspace
        self.model = view.model
        self.review_service = view.review_service
        self.project_service = view.project_service
        self.edit_service = view.edit_service
        self.pending_auto_review = None

    def include_agent_advisories(self, complete=None) -> None:
        advisories = self.workspace.agent_advisories
        if not advisories:
            return
        # A partial semantic pack can contain source alerts even on the translation tab.
        # Check against the complete queue before discarding a shared advisory.
        present = {item.item_id: item for item in (complete if complete is not None else self.view._all_items)}
        current_keys = {iid: item.dismissal_key or iid for iid, item in present.items() if not item.is_dismissed}
        context_hash = review_context_hash(self.workspace.active_project_context)
        by_sid = agent_row_keys(self.model._data)
        for iid, advice in list(advisories.items()):
            entry = advice["manifest_item"]
            item = present.get(iid)
            exported_key = entry.get("alert_keys", {}).get(iid)
            if (self.workspace.shadow_report is None and any(
                    key.startswith("verifier:") and key not in present for key in entry.get("alert_ids", ()))):
                continue  # Project rows can load before the audio evidence.
            if ((item is not None and item.is_dismissed) or not agent_alerts_match(entry, current_keys)
                    or (requires_review_audio(entry) and entry.get("review_context_hash") != context_hash)):
                advisories.pop(iid)
                continue
            if entry["source"] == "gap":
                if item is None or not agent_gap_matches(entry, item.raw_ref.to_record()):
                    advisories.pop(iid)
                continue
            key = None
            if entry.get("row_start_ms") is not None:
                key = agent_live_row_key(self.model._data, by_sid, entry)
                needs_audio = entry.get("review_with_audio") or iid.startswith("semantic:")
                if key is None or (not needs_audio and is_row_protected_from_agent(self.model._data[key])):
                    advisories.pop(iid)
                    continue
            if iid not in present:
                dismiss_key = agent_dismissal_key(exported_key or iid, str(advice.get("batch_id") or ""))
                self.view._all_items.append(ReviewQueueItem(
                    item_id=iid, source="agent" if key else "verifier", category=entry["category"], priority=PRIORITY_MEDIUM,
                    title=self.view.tr(f"第 {key} 行 · Agent 建议待核对") if key else entry["title"], plain_reason=advice["reason"],
                    start_ms=entry["start_ms"], end_ms=entry["end_ms"], row_index=int(key) - 1 if key else -1,
                    segment_id=entry["segment_id"], official_text=entry["current_original"],
                    translated_text=entry["current_translation"],
                    is_dismissed=dismiss_key in self.workspace.dismissed_review_ids,
                    dismissal_key=exported_key or iid,
                ))
        self.view._all_items.sort(key=review_sort_key)

    def preview_timed_advice(self, iid):
        from app.core.subtitle_processor.review_delivery import timed_suggestion
        advice = self.workspace.agent_advisories.get(iid)
        if not advice or self.view.is_processing:
            return

        def validate():
            self.check_agent_scope(advice["project_id"], advice["target_language"])
            entry = deepcopy(advice["manifest_item"])
            validate_agent_manifest_items([entry], pack_dir=Path(advice["pack_dir"]))
            keys = {it.item_id: it.dismissal_key for it in self.review_service.build_queue() if not it.is_dismissed}
            if (not advice.get("audio_listened") or not entry.get("audio_clip") or not entry.get("review_with_audio")
                    or not agent_alerts_match(entry, keys)
                    or entry.get("review_context_hash") != review_context_hash(self.workspace.active_project_context)):
                raise ValueError("原声或核查依据已变化，请重新导出复核包")
            data = self.model._data
            key = agent_live_row_key(data, agent_row_keys(data), entry)
            if advice["suggestion"]["kind"] != "insert" and (
                    not key or is_row_protected_from_agent(data[key]) or data[key].get("review_status") == "ignored"):
                raise ValueError("原字幕已变化或受保护")
            return key, timed_suggestion(entry, advice["suggestion"], data.values())

        try:
            key, cues = validate()
            preview = "\n".join(f"{s/1000:.3f}–{e/1000:.3f} 秒　{text}" for s, e, text in cues)
            target = f"替换第 {key} 行" if key else "在空档插入字幕"
            confirmed = self.view.confirm_review_action(
                self.view.tr("预览时间轴建议"), f"{target}，新字幕需补翻。可撤销。\n\n{preview}"
            )
            if not confirmed or self.view.is_processing or self.workspace.agent_advisories.get(iid) != advice:
                return
            if validate() != (key, cues):
                raise ValueError("字幕已变化，请重新预览")
            with self.edit_service.record_edit(structural=True, advisory_id=iid):
                if key:
                    self.edit_service.replace_row_with_split_cues(int(key) - 1, cues, allow_retime=True)
                else:
                    self.edit_service.insert_reviewed_cues(cues)
            self.view._refresh_queue()
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self.view._report_local_error(self.view.tr("时间轴建议未应用"), str(exc))

    def resume_local_review(self) -> None:
        count = self.review_service.resume_local_review()
        if not count:
            return
        self.view._refresh_queue()
        self.view.notifications.info(
            self.view.tr("已恢复本地核查"),
            self.view.tr(f"{count} 行已停止等待裁决，可按需重听或手动核查。已导出的文件和已应用的裁决保留。"),
            duration=4000,
            parent=self.view,
        )

    def has_agent_undo(self) -> bool:
        return self.review_service.has_valid_agent_undo()

    def invalidate_agent_undo(self, *_) -> None:
        if self.workspace.agent_undo_snapshot is not None:
            self.workspace.agent_undo_snapshot = None
            self.sync_agent_undo_controls()

    def semantic_incomplete(self):
        report = self.workspace.semantic_report
        if report is None:
            return False
        covered, total = semantic_coverage(
            report, self.model._data.values(), self.review_service.target_language(), self.workspace.active_project_context,
        )
        return covered < total

    def semantic_readings(self, rows):
        signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        if not signature:
            return {}
        self.relisten.ensure_audio_loaded(signature)
        cache = self.relisten.persisted_for_audio(signature)

        def resolve(idx):
            resolved = self.relisten.resolve_multipass_for_row(idx, signature)
            return resolved[1] if resolved else None

        return semantic_readings(rows, cache, resolve=resolve)

    def cancel_pending_auto_review(self) -> bool:
        if self.pending_auto_review is None:
            return False
        self.pending_auto_review = None
        self.workspace.set_processing(self.view, False)
        self.view.task_progress.cancel(self.view.tr("已取消自动体检和快听"))
        return True

    def resume_after_shadow(self) -> bool:
        """Reject stale timing evidence before starting a queued semantic scan."""
        task = self.pending_auto_review
        if task is None:
            return True
        self.pending_auto_review = None
        self.workspace.set_processing(self.view, False)
        if self.workspace.task is not task or self.workspace.project_generation != self.view._operation_generation:
            self.view.task_progress.cancel(self.view.tr("工程已切换，已取消自动体检和快听"))
            return False
        self.view.start_semantic_scan(auto_listen=True, config=task.subtitle_config)
        return True

    def start_post_translation_review(self, task) -> None:
        """Wait for timing evidence rebound to the translated rows before planning quick listens."""
        if self.view.is_processing or self.workspace.task is not task:
            return
        if self.view._shadow_jobs.worker is None:
            self.view.start_semantic_scan(auto_listen=True, config=task.subtitle_config)
            return
        self.pending_auto_review = task
        self.view._operation_generation = self.workspace.project_generation
        self.workspace.set_processing(self.view, True)
        self.view.task_progress.begin(self.view.tr("正在核查原声证据，随后自动体检并快听…"))

    def recheck_adopted(self):
        from app.core.subtitle_processor.semantic_review import changed_review_ids
        ws = self.workspace
        enabled = getattr(ws.task, "auto_review_after_translation", None)
        if enabled is None:
            enabled = cfg.auto_review_after_translation.value
        if self.view.is_processing or self.view._is_tab_sleeping() or not enabled or not ws.semantic_report:
            return
        config = ws.batch_review_config or getattr(ws.task, "subtitle_config", None) or TaskFactory.create_subtitle_config()
        ids = changed_review_ids(ws.semantic_report, self.model._data.values(), self.review_service.target_language(),
                                 ws.active_project_context, config, ws.subtitle_path or ws.agent_session_id)
        if ids:
            self.start_semantic_scan(config=config, recheck_only=ids)

    def start_semantic_scan(self, *, auto_listen=False, config=None, recheck_only=None) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        if not any(r.get("review_status") != "ignored" for r in self.model._data.values()):
            self.view.task_progress.reset(self.view.tr("没有可审校的字幕行"))
            self.view.notifications.info(self.view.tr("AI 语义体检"), self.view.tr("请先加载有可审校行的字幕。"), parent=self.view)
            return
        note = f"正在补检校正及关联的 {len(recheck_only)} 行…" if recheck_only else "正在检查低频术语、假名残留和重听候选…"
        self.view.task_progress.begin(self.view.tr(note))
        try:
            for row in self.model._data.values():
                self.workspace.ensure_row_segment_id(row)
            rows = deepcopy(list(self.model._data.values()))
            stretched, boundary = timing_evidence(rows, getattr(self.workspace.shadow_report, "evidence", ()))
            worker = SemanticScanThread(
                previous=self.workspace.semantic_report, stretched_words=stretched,
                boundary_words=boundary, auto_listen=auto_listen, recheck_only=recheck_only,
                cache_scope=self.workspace.subtitle_path or self.workspace.agent_session_id,
                rows=rows, language=self.review_service.target_language(),
                context=deepcopy(self.workspace.active_project_context),
                readings=self.semantic_readings(rows),
                config=config or TaskFactory.create_subtitle_config(),
            )
            worker.progress.connect(self.view._on_agent_progress)
            worker.finished.connect(self.view._on_semantic_finished)
            worker.error.connect(self.view._on_semantic_error)
            worker.cancelled.connect(self.view._finish_local_worker)
            self.view._start_local_worker(worker)
        except Exception as error:
            self.view._report_local_error(self.view.tr("体检启动失败"), str(error))

    def on_semantic_error(self, message: str) -> None:
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("体检失败"), message)

    def on_semantic_finished(self, report) -> None:
        worker = self.view._local_worker
        if not self.view._finish_local_worker():
            return
        if (worker.rows != list(self.model._data.values()) or report.language != self.review_service.target_language()
                or worker.context != self.workspace.active_project_context):
            self.view.task_progress.fail(self.view.tr("字幕、目标语言或项目语境已改变，请重新体检。"))
            return
        self.workspace.semantic_report = report
        self.workspace.review_metadata_dirty = True
        if not getattr(worker, "recheck_only", None):
            with QSignalBlocker(self.view.high_priority_only_checkbox):
                self.view.high_priority_only_checkbox.setChecked(False)
        self.view._refresh_queue()
        live = self.review_service.build_queue(scope="all") if self.view._queue_refresh_pending else self.view._all_items
        pending = sum(it.source == "semantic" and not it.is_dismissed for it in live)
        auto_listen = getattr(worker, "auto_listen", False)
        desired_filter = (self.view._queue_filter if getattr(worker, "recheck_only", None) else
                          "semantic" if pending and not auto_listen else "all")
        if self.view._queue_filter != desired_filter:
            if self.view._queue_refresh_pending:
                self.view._queue_filter = desired_filter
                for name, button in self.view._filter_buttons.items():
                    button.setChecked(name == desired_filter)
            else:
                self.view._set_queue_filter(desired_filter)
        brief = self.view.tr(f"AI 覆盖 {report.scanned}/{report.total} 行 · {pending} 行疑点 · {report.usage_text()}")
        self.view.semantic_scan_btn.setToolTip(self.view._scan_tooltip + "\n" + self.view.tr("最近一次：") + brief)
        if report.warning:
            brief += self.view.tr("。可再次体检补扫，或直接在清单中核查")
            self.view.task_progress.fail(brief)
            self.view.notifications.warning(self.view.tr("AI 体检未完成"), brief + "。" + report.warning, duration=8000, parent=self.view)
        elif not auto_listen:
            self.view.task_progress.finish(brief)
        if auto_listen:
            self.view._start_detection_listen(brief, partial=report.scanned < report.total)

    def attach_gap_readings(self, items):
        from app.core.subtitle_processor.review_detection import attach_gap_readings
        if not any(item.source == "verifier" and item.row_index < 0 for item in items):
            return
        signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        if signature and self.workspace.subtitle_path:
            self.relisten.ensure_audio_loaded(signature)
        if signature:
            attach_gap_readings(items, lambda start, end: self.relisten.gap_reading(start, end, signature))

    def finish_detection(self, note, partial):
        if partial:
            self.view.task_progress.fail(note + self.view.tr(" · AI 尚未覆盖全片，可再次体检补扫"))
        else:
            self.view.task_progress.finish(note)

    def start_detection_listen(self, brief, *, partial):
        from app.core.subtitle_processor.review_detection import plan_audio_checks
        try:
            items = self.review_service.build_queue(scope="all")
            ws = self.workspace
            planned = plan_audio_checks(items, self.model._data, ws.pending_audio_review, ws.agent_advisories)
            if not planned:
                self.finish_detection(brief + " · 无需自动重听", partial)
                return
            media = self.view._resolve_audition_media()
            if not media:
                self.view.task_progress.fail(brief + " · 找不到原声，关联音视频后可重试")
                return
            ws.audition_media_path = media
            signature = self.project_service.relisten_audio_signature(media)
            if not signature:
                self.view.task_progress.fail(brief + " · 无法验证音频来源，已跳过重听")
                return
            self.relisten.ensure_audio_loaded(signature)
            payload = []
            for target in planned:
                idx, _, start, end, _ = target
                if idx < 0:
                    cached = self.relisten.gap_reading(start, end, signature)
                    if cached and cached.decode_succeeded:
                        continue
                elif self.relisten.cache_status_for_row(idx, signature)[0]:
                    continue
                payload.append(target)
            if not payload:
                self.finish_detection(brief + f" · 已复用全部 {len(planned)} 段千问结果", partial)
                return
            self.view.stop_audition()
            from app.core.bk_asr.audio_clips import review_transcribe_config
            audio = self.view.resolve_project_audio(ws.subtitle_path, media)
            worker = MultiPassRetranscribeThread(
                audio.path if audio else media, payload,
                review_transcribe_config(audio, TaskFactory.create_transcribe_task(media).transcribe_config),
                subtitle_rows=deepcopy(self.model._data), custom_prompt=ws.custom_prompt_text or cfg.custom_prompt_text.value,
                include_merged=False, include_wide=False, auto_chinese_gloss=False, qwen_only=True,
                target_language=self.review_service.target_language(),
            )
            worker.incomplete_scan = partial
            worker.detection_source = (media, signature, deepcopy(ws.active_project_context))
            worker.detection_brief = brief + f" · 千问复用 {len(planned) - len(payload)} 段"
            worker.progress.connect(self.view._on_multipass_progress)
            worker.finished.connect(self.view._on_detection_listened)
            worker.error.connect(self.view._on_detection_listen_error)
            worker.cancelled.connect(self.view._finish_local_worker)
            self.view.task_progress.begin(self.view.tr(f"千问正在重听 {len(payload)} 段，仅收集候选…"))
            self.view._start_local_worker(worker)
        except Exception as error:
            self.view._report_local_error(self.view.tr("体检结果已保留，千问重听未启动"), str(error))

    def on_detection_listen_error(self, message):
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("体检结果已保留，千问重听失败"), message)

    def on_detection_listened(self, results):
        worker = self.view._local_worker
        if not self.view._finish_local_worker():
            return
        try:
            self.accept_detection_results(worker, results)
        except Exception as error:
            self.view._report_local_error(self.view.tr("体检已保留，重听结果加载失败"), str(error))

    def accept_detection_results(self, worker, results):
        media, signature, context = worker.detection_source
        if (worker.subtitle_rows != self.model._data or media != self.workspace.audition_media_path
                or context != self.workspace.active_project_context or worker.target_language != self.review_service.target_language()
                or signature != self.project_service.relisten_audio_signature(media)):
            self.view.task_progress.fail(self.view.tr("字幕、项目语境或音频已变化，已丢弃过期重听结果"))
            return
        spans = self.project_service.relisten_verification_spans(media)
        valid, missing = validated_audio_checks(worker.rows_payload, results, spans)
        saved = self.project_service.save_relisten_results(
            valid, mode=QWEN_FAST_MODE, media_path=media, audio_signature=signature,
        )
        if signature != self.project_service.relisten_audio_signature(media):
            self.view.task_progress.fail(self.view.tr("原声已变化，已丢弃过期重听结果"))
            return
        if saved < len(valid) and not self.project_service.relisten_cache_path(media_path=media):
            self.project_service.remember_unsaved_fast(valid, signature)
        self.relisten.cache_detection_results(valid, signature)
        self.view._refresh_queue()
        note = worker.detection_brief + f" · 新听 {len(valid)} 段 · 未完成 {missing} 段"
        if saved < len(valid):
            note += " · 部分结果仅本次可用"
        if missing:
            self.view.task_progress.fail(note)
        else:
            self.finish_detection(note, worker.incomplete_scan)

    def sync_agent_undo_controls(self) -> None:
        self.view.agent_undo_action.setEnabled(self.has_agent_undo())

    def agent_eligible_queue_items(self, items: Sequence[ReviewQueueItem]) -> List[ReviewQueueItem]:
        eligible = []
        for item in items:
            if item.is_dismissed:
                continue
            row = self.review_service.editable_item_row(item)
            if item.source == "semantic":
                if row is not None and row.get("review_status") != "ignored":
                    eligible.append(item)
            elif item.source == "gap" or (row is not None and not is_row_protected_from_agent(row, explicitly_selected=True)):
                eligible.append(item)
        return eligible

    def build_agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]] = None) -> dict:
        return self.agent_export_kwargs(
            selected_item_ids if selected_item_ids is not None else self.view._agent_queue_selection()
        )

    def agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]], *, semantic_only=False) -> dict:
        # Legacy and newly inserted rows may not have received an ID through project loading yet.
        missing_ids = [row for row in self.model._data.values() if not row.get("segment_id")]
        for row in missing_ids:
            row["segment_id"] = new_segment_id()
        if semantic_only:
            # The view annotates gap readings and adds advisories. Keep those changes
            # separate from the audio flags and selection of this one export.
            all_items = self.review_service.build_queue(scope="all")
            self.view._refresh_queue(force=True, complete=[replace(item) for item in all_items])
            self.attach_gap_readings(all_items)
        else:
            if missing_ids:
                self.view._refresh_queue(force=True)
            else:
                self.view.flush_pending_refresh()
            all_items = list(self.view._all_items)
        incomplete = semantic_only and self.view._semantic_incomplete()
        if semantic_only and selected_item_ids is None:
            selected_item_ids = _semantic_agent_ids(all_items, incomplete)
        if selected_item_ids is not None:
            wanted = set(selected_item_ids)
            all_items = [it for it in all_items if it.item_id in wanted and not it.is_dismissed]
            if semantic_only:
                context_hash = review_context_hash(self.workspace.active_project_context)
                for it in all_items:
                    it.review_with_audio = True
                    it.review_context_hash = context_hash
            else:
                all_items = self.agent_eligible_queue_items(all_items)
            selected = self.review_service.editable_rows_from_items(all_items)
            candidate_rows = sorted({it.row_index for it in all_items if it.row_index >= 0})
        else:
            selected = sorted({index.row() for index in self.view.subtitle_table.selectedIndexes()
                               if 0 <= index.row() < self.model.rowCount()})
            candidate_rows = selected if len(selected) >= 2 else range(self.model.rowCount())
        mp_by_row = {}
        audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        self.relisten.ensure_audio_loaded(audio_signature)
        for row_idx in candidate_rows:
            resolved = self.relisten.resolve_multipass_for_row(row_idx, audio_signature)
            if resolved is None:
                continue
            _cached_key, mp = resolved
            seg = self.model._data.get(str(row_idx + 1))
            if seg:
                orig = (seg.get("original_subtitle") or "").strip()
                mp_by_row[(self.workspace.project_generation, row_idx, orig)] = mp
        return {
            "model_data": deepcopy(self.model._data),
            "all_items": all_items,
            "subtitle_path": self.workspace.subtitle_path,
            "media_path": self.view._resolve_audition_media(),
            "selected_rows": selected if len(selected) >= 2 else (),
            "selected_item_ids": selected_item_ids,
            "multipass_cache": mp_by_row,
            "project_generation": self.workspace.project_generation,
            "session_id": self.workspace.agent_session_id,
            "custom_prompt": self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            "target_language": self.review_service.target_language(),
            "slice_audio": bool(cfg.agent_review_slice_audio.value),
            "boost_audio": bool(cfg.agent_review_boost_audio.value),
        }

    def open_agent_review_config(self) -> None:
        from app.components.agent_review_dialog import AgentReviewConfigDialog

        dlg = AgentReviewConfigDialog(self.view)
        try:
            dlg.exec_()
        finally:
            dlg.deleteLater()

    def prepare_agent_export(self, *, queue_only=False, semantic_only=False):
        if semantic_only:
            with self.view._batch_queue_refresh():
                self.view._commit_subtitle_editor(flush=False)
                kwargs = self.agent_export_kwargs(None, semantic_only=True)
        else:
            self.view._commit_subtitle_editor()
            selection = self.view._agent_queue_selection(queue_only=queue_only)
            kwargs = self.agent_export_kwargs(selection)
        if semantic_only:
            if not self.view.resolve_project_audio(kwargs["subtitle_path"], kwargs["media_path"]):
                self.view.notifications.warning(self.view.tr("缺少复核原声"), self.view.tr("请先在「更多工具」中关联原音视频。"), parent=self.view)
                return None
            kwargs["slice_audio"] = True
        return kwargs

    def start_agent_cli_review(self, *, queue_only: bool = False, semantic_only: bool = False) -> None:
        """Export unhandled high/medium review items and invoke configured local CLI Agent."""
        if self.view.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        export_kwargs = self.prepare_agent_export(queue_only=queue_only, semantic_only=semantic_only)
        if export_kwargs is None:
            return
        selected_item_ids = export_kwargs["selected_item_ids"]
        high_only = (cfg.agent_review_high_priority_only.value and selected_item_ids is None
                     and not export_kwargs["selected_rows"])
        if high_only:
            export_kwargs["all_items"] = [item for item in export_kwargs["all_items"] if item.priority == PRIORITY_HIGH]
        preview_items, _ = select_agent_review_items(
            export_kwargs["model_data"],
            export_kwargs["all_items"],
            selected_rows=export_kwargs["selected_rows"],
            selected_item_ids=selected_item_ids,
            multipass_cache=export_kwargs["multipass_cache"],
            project_generation=export_kwargs["project_generation"],
        )
        if not preview_items:
            self.view.notifications.info(
                self.view.tr("Agent 裁判"),
                self.view.tr("当前范围没有待裁判项目。可多选字幕行，或在 Agent 配置中调整优先级范围。"),
                duration=3500,
                parent=self.view,
            )
            return

        backend = str(cfg.agent_review_backend.value or "codex")
        custom_cmd = str(cfg.agent_review_custom_cmd.value or "")
        label = AGENT_BACKEND_LABELS.get(backend, backend)
        self.view.stop_audition()
        chunk_size = AGENT_CLI_CHUNK_SIZE
        total_chunks = (len(preview_items) + chunk_size - 1) // chunk_size
        start_msg = (
            self.view.tr(f"准备通过 {label} 分 {total_chunks} 批裁判 {len(preview_items)} 条核查项（每批 {chunk_size} 条）…")
            if total_chunks > 1
            else self.view.tr(f"准备通过 {label} 裁判 {len(preview_items)} 条核查项…")
        )
        self.view.task_progress.begin(start_msg)
        try:
            worker = AgentCliReviewThread(
                backend=backend,
                custom_template=custom_cmd,
                export_kwargs=export_kwargs,
            )
            worker.progress.connect(self.view._on_agent_progress)
            worker.finished.connect(self.view._on_agent_cli_finished)
            worker.error.connect(self.view._on_agent_error)
            worker.cancelled.connect(self.view._finish_local_worker)
            self.workspace.last_agent_pack_dir = None
            self.view._start_local_worker(worker)
        except Exception as error:
            self.view._report_local_error(self.view.tr("Agent 裁判启动失败"), str(error))

    def export_agent_review_pack(self, *, semantic_only: bool = False) -> None:
        """Export self-contained pack (`PROMPT.md`, `manifest.json`, `clips/*.wav`) for chat Agent."""
        if self.view.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        export_kwargs = self.prepare_agent_export(semantic_only=semantic_only)
        if export_kwargs is None:
            return
        selected_item_ids = export_kwargs["selected_item_ids"]
        preview_items, _ = select_agent_review_items(
            export_kwargs["model_data"],
            export_kwargs["all_items"],
            selected_rows=export_kwargs["selected_rows"],
            selected_item_ids=selected_item_ids,
            multipass_cache=export_kwargs["multipass_cache"],
            project_generation=export_kwargs["project_generation"],
        )
        if not preview_items:
            self.view.notifications.info(
                self.view.tr("导出核查包"),
                self.view.tr("当前没有未处理的高/中优先核查项；也可在上方字幕表多选 ≥2 行后再导出"),
                duration=3500,
                parent=self.view,
            )
            return

        self.view.stop_audition()
        self.view.task_progress.begin(self.view.tr(f"正在导出 {len(preview_items)} 条核查素材与音频切片…"))
        try:
            worker = AgentPackExportThread(export_kwargs)
            worker.progress.connect(self.view._on_agent_progress)
            worker.finished.connect(self.view._on_agent_pack_exported)
            worker.error.connect(self.view._on_agent_error)
            worker.cancelled.connect(self.view._finish_local_worker)
            self.view._start_local_worker(worker)
        except Exception as error:
            self.view._report_local_error(self.view.tr("导出核查包失败"), str(error))

    def on_agent_progress(self, percent: int, message: str) -> None:
        if self.view._accept_worker_update():
            self.view.task_progress.update_progress(percent, message)

    def on_agent_pack_exported(self, pack_info: AgentReviewPackInfo) -> None:
        if not self.view._finish_local_worker():
            return
        self.workspace.last_agent_pack_dir = str(pack_info.pack_dir)
        self.workspace.pending_audio_review.update({
            it.segment_id: dict(it.to_manifest_dict(), batch_id=pack_info.batch_id)
            for it in pack_info.items if it.review_with_audio and it.segment_id
        })
        self.workspace.review_metadata_dirty = True
        self.view._refresh_queue()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(pack_info.clipboard_prompt)
        self.view.task_progress.finish(
            self.view.tr(f"已导出核查包：{pack_info.item_count} 项 / {pack_info.audio_clip_count} 段音频（指令已复制）")
        )
        missing = any(it.review_with_audio and not it.audio_clip for it in pack_info.items)
        notify = self.view.notifications.warning if missing else self.view.notifications.success
        notify(
            self.view.tr("部分语义疑点缺少原声，只能人工复核") if missing else self.view.tr("核查包已导出并复制指令"),
            self.view.tr(
                f"已打包 {pack_info.item_count} 项（含 {pack_info.audio_clip_count} 段音频切片）至 {pack_info.pack_dir.name}。"
                "将指令粘贴到 Agent 对话中。完成后在「更多工具 → Agent 复核（可选）」导入裁决，也可改为本地核查。"
            ),
            duration=6000,
            position=InfoBarPosition.BOTTOM,
            parent=self.view,
        )

    def on_agent_cli_finished(self, payload: tuple) -> None:
        if not self.view._finish_local_worker():
            return
        pack_info, bundle = payload
        self.workspace.last_agent_pack_dir = str(pack_info.pack_dir)
        try:
            self.check_agent_scope(pack_info.project_id, pack_info.target_language)
            if not pack_info.batch_id or bundle.batch_id != pack_info.batch_id:
                raise ValueError("裁决批次与本轮核查包不一致。")
            entries = [it.to_manifest_dict() for it in pack_info.items]
            validate_agent_manifest_items(entries, pack_dir=Path(pack_info.pack_dir))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.view._report_local_error(self.view.tr("Agent 裁决未应用"), str(exc))
            return
        self.apply_agent_decision_bundle(
            entries, bundle, pack_dir=Path(pack_info.pack_dir),
            project_id=pack_info.project_id, target_language=pack_info.target_language,
        )
        if isinstance(bundle.raw_source, str) and "已保留前" in bundle.raw_source:
            self.view.notifications.warning(
                self.view.tr("Agent 分批裁判部分完成"),
                bundle.raw_source,
                duration=12000,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )

    def on_agent_error(self, message: str) -> None:
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("Agent 裁判未能完成"), message, duration=15000)

    def current_agent_project_id(self) -> str:
        return agent_project_id(
            self.workspace.subtitle_path, self.view._resolve_audition_media(), self.workspace.agent_session_id,
        )

    def check_agent_scope(self, project_id: str, target_language: str) -> None:
        if self.current_agent_project_id() != project_id:
            raise ValueError("核查包所属字幕项目或关联媒体与当前项目不同。")
        if target_language != self.review_service.target_language():
            raise ValueError("核查包的目标语言与当前选择不同，请切回原语言或重新导出。")

    def import_agent_decisions(self, decisions_path: Optional[str] = None, *, choose_file: bool = False) -> bool:
        if self.view.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return False
        self.view._commit_subtitle_editor()
        if decisions_path:
            chosen = Path(decisions_path)
        else:
            root = default_agent_pack_dir(self.workspace.subtitle_path)
            folder = Path(self.workspace.last_agent_pack_dir) if self.workspace.last_agent_pack_dir else root
            if folder == root:
                project_id = self.current_agent_project_id()
                cli_roots = [base / project_id for base in managed_agent_roots()]
                folder = max(
                    (p.parent for pack_root in (root, *cli_roots) for p in pack_root.glob("batch-*/manifest.json")),
                    default=root,
                    key=lambda path: path.name,
                )
            chosen = folder / "decisions.json"
            if choose_file or not chosen.is_file():
                filename, _ = QFileDialog.getOpenFileName(
                    self.view, self.view.tr("选择 Agent 裁决文件 (decisions.json)"), str(folder), "JSON (*.json)"
                )
                if not filename:
                    return False
                chosen = Path(filename)
                choose_file = True

        try:
            manifest = json.loads((chosen.parent / "manifest.json").read_text(encoding="utf-8-sig"))
            if not isinstance(manifest, dict) or manifest.get("schema_version") != AGENT_PACK_SCHEMA_VERSION:
                raise ValueError("旧版或无效核查包。请重新导出并生成带批次号的裁决。")
            if "cli_run" not in manifest and decisions_path is None and not choose_file:
                raise ValueError("这份旧核查包缺少运行方式记录。请通过「更多工具 → Agent 复核（可选）→ 选择其他裁决文件」选择文件。")
            if type(manifest.get("cli_run", False)) is not bool:
                raise ValueError("核查包中的 CLI 运行标记无效。")
            self.check_agent_scope(manifest.get("project_id"), manifest.get("target_language"))
            items = manifest.get("items")
            validate_agent_manifest_items(items, pack_dir=chosen.parent)
            bundle = load_agent_decisions(chosen, require_cli_result=manifest.get("cli_run") is True)
            if bundle.batch_id != manifest.get("batch_id"):
                raise ValueError("decisions.json 与同目录 manifest.json 的批次号不一致。")
            self.apply_agent_decision_bundle(
                items, bundle, pack_dir=chosen.parent, project_id=manifest["project_id"],
                target_language=manifest["target_language"],
            )
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.view._report_local_error(self.view.tr("Agent 裁决未应用"), str(exc))
            return False
        self.workspace.last_agent_pack_dir = str(chosen.parent)
        self.view._refresh_queue()
        return True

    def apply_agent_decision_bundle(
        self,
        manifest_items: Sequence[dict],
        bundle: AgentDecisionBundle,
        *,
        pack_dir: Path,
        project_id: str,
        target_language: str,
        auto_apply_confidences: Sequence[str] = ("high",),
        allow_destructive_on_user_edited: bool = False,
        allow_protected_semantic: bool = False,
        protected_batch_ids: Optional[dict] = None,
    ) -> int:
        if not bundle.decisions:
            self.view.task_progress.finish(self.view.tr("Agent 未返回可执行裁决"))
            self.view.notifications.info(self.view.tr("Agent 裁判"), self.view.tr("裁决列表为空，未修改字幕"), duration=3000, parent=self.view)
            return 0

        self.view.flush_pending_refresh()
        current_items = self.view._all_items
        if any(requires_review_audio(it) for it in manifest_items):
            current_items = self.review_service.build_queue(scope="all")
        with self.view._batch_queue_refresh():
            outcome = self.review_service.apply_agent_bundle(
                manifest_items,
                bundle,
                pack_dir=pack_dir,
                project_id=project_id,
                target_language=target_language,
                current_alert_keys={
                    item.item_id: item.dismissal_key or item.item_id
                    for item in current_items
                    if item.source != "agent" and not item.is_dismissed
                },
                auto_apply_confidences=auto_apply_confidences,
                allow_destructive_on_user_edited=allow_destructive_on_user_edited,
                allow_protected_semantic=allow_protected_semantic,
                **({"protected_batch_ids": protected_batch_ids} if protected_batch_ids is not None else {}),
            )
            summary = outcome.summary
            if not outcome.applied_changes:
                if outcome.advisories_changed:
                    self.invalidate_agent_undo()
                self.view._refresh_queue()

        self.sync_agent_undo_controls()
        brief = summary.format_brief()
        if summary.changed_count and any(requires_review_audio(it) for it in manifest_items):
            brief += self.view.tr("。变更行保留当前版本，请核对差异。")
        if summary.rows_needing_retranslate:
            brief += f"；另有 {len(summary.rows_needing_retranslate)} 行需补翻，可点上方「补翻未译行」"
        self.view.task_progress.finish(brief)
        skipped_only = bool(summary.changed_count and not summary.total_applied and not summary.advisories)
        notify = self.view.notifications.warning if summary.changed_count or summary.skipped_invalid else self.view.notifications.success
        title = "Agent 裁决已应用（支持一键撤销）" if summary.total_applied > 0 else "Agent 建议已加载"
        if summary.already_handled == len(bundle.decisions):
            title = "这批提示已处理，无需重复导入"
        notify(
            self.view.tr("核查依据已变化，未应用裁决" if skipped_only else title),
            brief,
            duration=5000,
            position=InfoBarPosition.BOTTOM,
            parent=self.view,
        )

        return summary.total_applied

    def build_unlock_confirmation_summary(self, ids: Sequence[str]) -> Tuple[str, str]:
        rows = {row.get("segment_id"): (key, row) for key, row in self.model._data.items()}
        manual_cnt = 0
        lines: List[str] = []
        for iid in ids:
            adv = self.workspace.agent_advisories[iid]
            key, row = rows.get(adv.get("manifest_item", {}).get("segment_id"), ("?", {}))
            is_manual = row.get("edit_origin") in ("user_edited", "user_requested")
            if is_manual:
                manual_cnt += 1
            kind = "人工修改" if is_manual else "自动冻结"
            action_label = str(adv.get("action_label") or adv.get("action") or "")
            old_text = str(row.get("original_subtitle") or "").strip()
            new_text = str(adv.get("new_original") or adv.get("new_translation") or "").strip()
            diff_preview = ""
            if new_text and new_text != old_text:
                old_short = (old_text[:28] + "…") if len(old_text) > 29 else old_text
                new_short = (new_text[:28] + "…") if len(new_text) > 29 else new_text
                diff_preview = f"：{old_short} → {new_short}"
            lines.append(f"第 {key} 行（{kind}）  {action_label}{diff_preview}")
        frozen_cnt = len(ids) - manual_cnt
        if manual_cnt > 0 and frozen_cnt > 0:
            headline = f"将解锁并应用 {len(ids)} 条高把握原声建议：其中 {manual_cnt} 条为你手动修改过，{frozen_cnt} 条为自动冻结行。确认继续？"
        elif manual_cnt > 0:
            headline = f"将解锁并应用 {len(ids)} 条高把握原声建议（全部为你手动修改过的行）。确认继续？"
        else:
            headline = f"将解锁并应用 {len(ids)} 条自动冻结行的高把握原声建议（不包含人工手改行）。确认继续？"
        return headline, "\n".join(lines)

    def confirm_unlockable_agent_advisories(self) -> None:
        ids = self.unlockable_agent_advisory_ids()
        if not ids:
            return
        headline, detail_text = self.build_unlock_confirmation_summary(ids)
        confirmed = self.view.confirm_review_action(
            self.view.tr("解锁采纳受保护建议"), self.view.tr(headline), detail=detail_text,
            explanation=self.view.tr("可展开详细信息逐行核对改前/改后内容；确认后支持整批一键撤销。"),
        )
        if confirmed and ids == self.unlockable_agent_advisory_ids():
            self.adopt_unlockable_agent_advisories()

    def unlockable_agent_advisory_ids(self) -> List[str]:
        return [
            iid
            for iid, adv in self.workspace.agent_advisories.items()
            if isinstance(adv, dict)
            and not adv.get("adoptable")
            and adv.get("can_unlock_adopt")
            and adv.get("audio_listened") is True
            and adv.get("confidence") == "high"
        ]

    def adopt_unlockable_agent_advisories(self) -> int:
        """Atomically unlock and apply all high-confidence audio-verified protected semantic advisories."""
        if self.view.is_processing:
            return 0
        ids = self.unlockable_agent_advisory_ids()
        if not ids:
            return 0
        self.view._commit_subtitle_editor()
        entries, decisions, batch_ids = [], [], {}
        try:
            for iid in ids:
                adv = self.workspace.agent_advisories[iid]
                self.check_agent_scope(adv["project_id"], adv["target_language"])
                entry = dict(adv["manifest_item"])
                pack_dir = Path(adv["pack_dir"])
                validate_agent_manifest_items([entry], pack_dir=pack_dir)
                if entry.get("item_id") != iid or not requires_review_audio(entry):
                    raise ValueError("受保护建议与原声复核记录不匹配")
                batch_ids[iid] = str(adv["batch_id"])
                entries.append(entry)
                decisions.append(AgentDecision(
                    item_id=iid, action=adv["action"], confidence="high",
                    new_original=str(adv.get("new_original") or ""),
                    new_translation=str(adv.get("new_translation") or ""),
                    reason=str(adv.get("reason") or ""),
                ))
            return self.apply_agent_decision_bundle(
                entries,
                AgentDecisionBundle(
                    decisions=decisions,
                    agent_name=str(adv.get("agent_name") or "agent"),
                    audio_listened=True,
                ),
                pack_dir=pack_dir, project_id=adv["project_id"], target_language=adv["target_language"],
                allow_destructive_on_user_edited=True, allow_protected_semantic=True,
                protected_batch_ids=batch_ids,
            )
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.view.notifications.warning(self.view.tr("未解锁受保护行"), str(exc), duration=4500, parent=self.view)
            return 0

    def adopt_selected_agent_advisory(self, *, allow_protected: bool = False) -> None:
        item = self.view._selected_item
        if item is None or self.view.is_processing:
            return
        adv = self.workspace.agent_advisories.get(item.item_id)
        if not adv:
            return
        if not adv["adoptable"] and not (allow_protected and adv.get("can_unlock_adopt")):
            return
        self.view._commit_subtitle_editor()
        try:
            self.check_agent_scope(adv["project_id"], adv["target_language"])
            manifest_entry = dict(adv["manifest_item"])
            pack_dir = Path(adv["pack_dir"])
            validate_agent_manifest_items([manifest_entry], pack_dir=pack_dir)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self.view._report_local_error(self.view.tr("无法采纳建议"), str(exc))
            return
        decision = AgentDecision(
            item_id=item.item_id,
            action=str(adv.get("action") or "keep"),
            confidence=str(adv.get("confidence") or "medium"),
            new_original=str(adv.get("new_original") or ""),
            new_translation=str(adv.get("new_translation") or ""),
            reason=str(adv.get("reason") or ""),
        )
        bundle = AgentDecisionBundle(
            decisions=[decision],
            agent_name=str(adv.get("agent_name") or "agent"),
            batch_id=adv["batch_id"],
            audio_listened=bool(adv.get("audio_listened", False)),
        )
        self.apply_agent_decision_bundle(
            [manifest_entry],
            bundle,
            pack_dir=pack_dir,
            project_id=adv["project_id"],
            target_language=adv["target_language"],
            auto_apply_confidences=("high", "medium", "low"),
            allow_destructive_on_user_edited=True,
            allow_protected_semantic=allow_protected,
        )

    def undo_last_agent_review(self) -> bool:
        """Restore full subtitle table, gap rows, and queue state from pre-Agent snapshot."""
        if self.view.is_processing:
            return False
        self.view._commit_subtitle_editor()
        if not self.review_service.undo_last_agent_bundle():
            self.sync_agent_undo_controls()
            return False
        self.view._refresh_queue()
        self.sync_agent_undo_controls()
        self.view.task_progress.finish(self.view.tr("已撤销上次 Agent 批改"))
        self.view.notifications.success(
            self.view.tr("已撤销 Agent 批改"),
            self.view.tr("已完整恢复到应用 Agent 裁决前的字幕状态"),
            duration=3000,
            position=InfoBarPosition.BOTTOM,
            parent=self.view,
        )
        return True

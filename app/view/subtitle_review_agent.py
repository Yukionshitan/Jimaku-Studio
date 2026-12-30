# -*- coding: utf-8 -*-
"""Agent adjudication, semantic scan, and post-translation audio-check orchestration for SubtitleReviewInterface."""

from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple

from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSlot
from PyQt5.QtWidgets import QApplication
from qfluentwidgets import InfoBarPosition

from app.common.config import cfg
from app.core.bk_asr.row_retranscriber import QWEN_FAST_MODE, relisten_span_key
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
    CATEGORY_MISSING,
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


def _host():
    """Resolve UI/factory symbols from the page module so existing monkeypatches keep working."""
    return sys.modules["app.view.subtitle_review_interface"]


def _semantic_agent_ids(items, incomplete):
    return tuple(dict.fromkeys(
        it.item_id for it in items
        if not it.is_dismissed and it.priority != PRIORITY_LOW
        and (it.source == "semantic" or it.priority == PRIORITY_HIGH)
    ))


class SubtitleReviewAgentMixin:
    """Semantic scan, auto-listen detection, and Agent CLI/pack adjudication methods."""

    def _include_agent_advisories(self, complete=None) -> None:
        advisories = self.workspace.agent_advisories
        if not advisories:
            return
        # A partial semantic pack can contain source alerts even on the translation tab.
        # Check against the complete queue before discarding a shared advisory.
        present = {item.item_id: item for item in (complete if complete is not None else self._all_items)}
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
                self._all_items.append(ReviewQueueItem(
                    item_id=iid, source="agent" if key else "verifier", category=entry["category"], priority=PRIORITY_MEDIUM,
                    title=self.tr(f"第 {key} 行 · Agent 建议待核对") if key else entry["title"], plain_reason=advice["reason"],
                    start_ms=entry["start_ms"], end_ms=entry["end_ms"], row_index=int(key) - 1 if key else -1,
                    segment_id=entry["segment_id"], official_text=entry["current_original"],
                    translated_text=entry["current_translation"],
                    is_dismissed=dismiss_key in self.workspace.dismissed_review_ids,
                    dismissal_key=exported_key or iid,
                ))
        self._all_items.sort(key=review_sort_key)

    def _preview_timed_advice(self, iid):
        from app.core.subtitle_processor.review_delivery import timed_suggestion
        advice = self.workspace.agent_advisories.get(iid)
        if not advice or self.is_processing:
            return
        host = _host()

        def validate():
            self._check_agent_scope(advice["project_id"], advice["target_language"])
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
            prompt = host.QMessageBox(self)
            prompt.setWindowTitle(self.tr("预览时间轴建议"))
            prompt.setTextFormat(Qt.PlainText)
            target = f"替换第 {key} 行" if key else "在空档插入字幕"
            prompt.setText(f"{target}，新字幕需补翻。可撤销。\n\n{preview}")
            prompt.setStandardButtons(host.QMessageBox.Yes | host.QMessageBox.No)
            prompt.setDefaultButton(host.QMessageBox.No)
            if prompt.exec_() != host.QMessageBox.Yes or self.is_processing or self.workspace.agent_advisories.get(iid) != advice:
                return
            if validate() != (key, cues):
                raise ValueError("字幕已变化，请重新预览")
            with self.edit_service.record_edit(structural=True, advisory_id=iid):
                if key:
                    self.edit_service.replace_row_with_split_cues(int(key) - 1, cues, allow_retime=True)
                else:
                    self.edit_service.insert_reviewed_cues(cues)
            self._refresh_queue()
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self._report_local_error(self.tr("时间轴建议未应用"), str(exc))

    def _resume_local_review(self) -> None:
        count = self.review_service.resume_local_review()
        if not count:
            return
        self._refresh_queue()
        _host().InfoBar.info(
            self.tr("已恢复本地核查"),
            self.tr(f"{count} 行已停止等待裁决，可按需重听或手动核查。已导出的文件和已应用的裁决保留。"),
            duration=4000,
            parent=self,
        )

    def _has_agent_undo(self) -> bool:
        return self.review_service.has_valid_agent_undo()

    def _invalidate_agent_undo(self, *_) -> None:
        if self.workspace.agent_undo_snapshot is not None:
            self.workspace.agent_undo_snapshot = None
            self._sync_agent_undo_controls()

    def _semantic_incomplete(self):
        report = self.workspace.semantic_report
        if report is None:
            return False
        covered, total = semantic_coverage(
            report, self.model._data.values(), self._agent_target_language(), self.workspace.active_project_context,
        )
        return covered < total

    def _semantic_readings(self, rows):
        signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        if not signature:
            return {}
        cache = self._persisted_relisten_cache if signature == self._persisted_relisten_audio else {}

        def resolve(idx):
            resolved = self._resolve_multipass_for_row(idx, signature)
            return resolved[1] if resolved else None

        return semantic_readings(rows, cache, resolve=resolve)

    def start_post_translation_review(self, task) -> None:
        """Wait for timing evidence rebound to the translated rows before planning quick listens."""
        if self.is_processing or self.workspace.task is not task:
            return
        if self._shadow_jobs.worker is None:
            self.start_semantic_scan(auto_listen=True, config=task.subtitle_config)
            return
        self._pending_auto_review = task
        self._operation_generation = self.workspace.project_generation
        self.workspace.set_processing(self, True)
        self.task_progress.begin(self.tr("正在核查原声证据，随后自动体检并快听…"))

    def start_semantic_scan(self, *, auto_listen=False, config=None) -> None:
        if self.is_processing:
            return
        host = _host()
        self._commit_subtitle_editor()
        if not any(r.get("review_status") != "ignored" for r in self.model._data.values()):
            self.task_progress.reset(self.tr("没有可审校的字幕行"))
            host.InfoBar.info(self.tr("AI 语义体检"), self.tr("请先加载有可审校行的字幕。"), parent=self)
            return
        self.task_progress.begin(self.tr("正在检查低频术语、假名残留和重听候选…"))
        try:
            for row in self.model._data.values():
                self.workspace.ensure_row_segment_id(row)
            rows = deepcopy(list(self.model._data.values()))
            stretched, boundary = timing_evidence(rows, getattr(self.workspace.shadow_report, "evidence", ()))
            worker = host.SemanticScanThread(
                previous=self.workspace.semantic_report, stretched_words=stretched,
                boundary_words=boundary, auto_listen=auto_listen,
                cache_scope=self.workspace.subtitle_path or self.workspace.agent_session_id,
                rows=rows, language=self._agent_target_language(),
                context=deepcopy(self.workspace.active_project_context),
                readings=self._semantic_readings(rows),
                config=config or host.TaskFactory.create_subtitle_config(),
            )
            worker.progress.connect(self._on_agent_progress)
            worker.finished.connect(self._on_semantic_finished)
            worker.error.connect(self._on_semantic_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("体检启动失败"), str(error))

    @pyqtSlot(str)
    def _on_semantic_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("体检失败"), message)

    @pyqtSlot(object)
    def _on_semantic_finished(self, report) -> None:
        worker = self._local_worker
        if not self._finish_local_worker():
            return
        if (worker.rows != list(self.model._data.values()) or report.language != self._agent_target_language()
                or worker.context != self.workspace.active_project_context):
            self.task_progress.fail(self.tr("字幕、目标语言或项目语境已改变，请重新体检。"))
            return
        self.workspace.semantic_report = report
        self.workspace.review_metadata_dirty = True
        with QSignalBlocker(self.high_priority_only_checkbox):
            self.high_priority_only_checkbox.setChecked(False)
        self._refresh_queue()
        live = self.review_service.build_queue(scope="all") if self._queue_refresh_pending else self._all_items
        pending = sum(it.source == "semantic" and not it.is_dismissed for it in live)
        auto_listen = getattr(worker, "auto_listen", False)
        desired_filter = "semantic" if pending and not auto_listen else "all"
        if self._queue_filter != desired_filter:
            if self._queue_refresh_pending:
                self._queue_filter = desired_filter
                for name, button in self._filter_buttons.items():
                    button.setChecked(name == desired_filter)
            else:
                self._set_queue_filter(desired_filter)
        brief = self.tr(f"AI 覆盖 {report.scanned}/{report.total} 行 · {pending} 行疑点 · {report.usage_text()}")
        self.semantic_scan_btn.setToolTip(self._scan_tooltip + "\n" + self.tr("最近一次：") + brief)
        if report.warning:
            brief += self.tr("。可再次体检补扫，或直接在清单中核查")
            self.task_progress.fail(brief)
            _host().InfoBar.warning(self.tr("AI 体检未完成"), brief + "。" + report.warning, duration=8000, parent=self)
        elif not auto_listen:
            self.task_progress.finish(brief)
        if auto_listen:
            self._start_detection_listen(brief, partial=report.scanned < report.total)

    def _gap_reading(self, start, end, signature):
        key = f"{QWEN_FAST_MODE}|{relisten_span_key(start, end, '')}"
        if signature == self._persisted_relisten_audio and key in self._persisted_relisten_cache:
            return self._persisted_relisten_cache[key]
        cached = self._auto_gap_cache.get(key)
        return cached[1] if cached and cached[0] == signature else None

    def _attach_gap_readings(self, items):
        if not (self._auto_gap_cache or self._persisted_relisten_cache):
            return
        gaps = [it for it in items if it.category == CATEGORY_MISSING and it.row_index < 0 and it.source == "verifier"]
        if not gaps:
            return
        signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        upgraded = False
        for it in gaps:
            result = self._gap_reading(it.start_ms, it.end_ms, signature)
            if not result or not result.decode_succeeded:
                continue
            text = next((c.text for c in getattr(result, "candidates", ()) if c.text and not c.risky), "")
            if text and not it.candidate_b_text:
                it.candidate_b_label, it.candidate_b_text = "千问空档候选（待试听）", text
                if it.priority != PRIORITY_HIGH:
                    it.priority = PRIORITY_HIGH
                    upgraded = True
            if text:
                it.plain_reason += f" 千问听到「{text}」，请确认是否属于邻句。"
            else:
                it.plain_reason += " 千问未提取到可靠对白，请按需试听。"
        if upgraded:
            items.sort(key=review_sort_key)

    def _finish_detection(self, note, partial):
        if partial:
            self.task_progress.fail(note + self.tr(" · AI 尚未覆盖全片，可再次体检补扫"))
        else:
            self.task_progress.finish(note)

    def _start_detection_listen(self, brief, *, partial):
        from app.core.subtitle_processor.review_detection import plan_audio_checks
        host = _host()
        try:
            items = self.review_service.build_queue(scope="all")
            ws = self.workspace
            planned = plan_audio_checks(items, self.model._data, ws.pending_audio_review, ws.agent_advisories)
            if not planned:
                self._finish_detection(brief + " · 无需自动重听", partial)
                return
            media = self._resolve_audition_media()
            if not media:
                self.task_progress.fail(brief + " · 找不到原声，关联音视频后可重试")
                return
            ws.audition_media_path = media
            signature = self.project_service.relisten_audio_signature(media)
            if not signature:
                self.task_progress.fail(brief + " · 无法验证音频来源，已跳过重听")
                return
            if signature != self._persisted_relisten_audio:
                self._reload_persisted_relisten_cache(refresh_inspector=False)
            payload = []
            for target in planned:
                idx, _, start, end, _ = target
                if idx < 0:
                    cached = self._gap_reading(start, end, signature)
                    if cached and cached.decode_succeeded:
                        continue
                elif self._cache_status_for_row(idx, signature)[0]:
                    continue
                payload.append(target)
            if not payload:
                self._finish_detection(brief + f" · 已复用全部 {len(planned)} 段千问结果", partial)
                return
            self.stop_audition()
            audio = host.resolve_project_audio(ws.subtitle_path, media)
            worker = host.MultiPassRetranscribeThread(
                audio.path if audio else media, payload, host.TaskFactory.create_transcribe_task(media).transcribe_config,
                subtitle_rows=deepcopy(self.model._data), custom_prompt=ws.custom_prompt_text or cfg.custom_prompt_text.value,
                include_merged=False, include_wide=False, auto_chinese_gloss=False, qwen_only=True,
                target_language=self._agent_target_language(),
            )
            worker.incomplete_scan = partial
            worker.detection_source = (media, signature, deepcopy(ws.active_project_context))
            worker.detection_brief = brief + f" · 千问复用 {len(planned) - len(payload)} 段"
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_detection_listened)
            worker.error.connect(self._on_detection_listen_error)
            worker.cancelled.connect(self._finish_local_worker)
            self.task_progress.begin(self.tr(f"千问正在重听 {len(payload)} 段，仅收集候选…"))
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("体检结果已保留，千问重听未启动"), str(error))

    @pyqtSlot(str)
    def _on_detection_listen_error(self, message):
        if self._finish_local_worker():
            self._report_local_error(self.tr("体检结果已保留，千问重听失败"), message)

    @pyqtSlot(list)
    def _on_detection_listened(self, results):
        worker = self._local_worker
        if not self._finish_local_worker():
            return
        try:
            self._accept_detection_results(worker, results)
        except Exception as error:
            self._report_local_error(self.tr("体检已保留，重听结果加载失败"), str(error))

    def _accept_detection_results(self, worker, results):
        media, signature, context = worker.detection_source
        if (worker.subtitle_rows != self.model._data or media != self.workspace.audition_media_path
                or context != self.workspace.active_project_context or worker.target_language != self._agent_target_language()
                or signature != self.project_service.relisten_audio_signature(media)):
            self.task_progress.fail(self.tr("字幕、项目语境或音频已变化，已丢弃过期重听结果"))
            return
        spans = self.project_service.relisten_verification_spans(media)
        valid, missing = validated_audio_checks(worker.rows_payload, results, spans)
        saved = self.project_service.save_relisten_results(
            valid, mode=QWEN_FAST_MODE, media_path=media, audio_signature=signature,
        )
        if signature != self.project_service.relisten_audio_signature(media):
            self.task_progress.fail(self.tr("原声已变化，已丢弃过期重听结果"))
            return
        for mp in valid:
            if mp.row_index < 0:
                key = f"{QWEN_FAST_MODE}|{relisten_span_key(mp.start_ms, mp.end_ms, '')}"
                self._auto_gap_cache[key] = (signature, mp)
            else:
                self._multipass_cache[mp.row_index] = (self._multipass_key(mp.row_index, signature), mp)
        self._refresh_queue()
        note = worker.detection_brief + f" · 新听 {len(valid)} 段 · 未完成 {missing} 段"
        if saved < len(valid):
            note += " · 部分结果仅本次可用"
        if missing:
            self.task_progress.fail(note)
        else:
            self._finish_detection(note, worker.incomplete_scan)

    def _agent_target_language(self) -> str:
        return self.workspace.effective_target_language() or "简体中文"

    def _sync_agent_undo_controls(self) -> None:
        self.agent_undo_action.setEnabled(self._has_agent_undo())

    def _agent_eligible_queue_items(self, items: Sequence[ReviewQueueItem]) -> List[ReviewQueueItem]:
        eligible = []
        for item in items:
            if item.is_dismissed:
                continue
            row = self._editable_item_row(item)
            if item.source == "semantic":
                if row is not None and row.get("review_status") != "ignored":
                    eligible.append(item)
            elif item.source == "gap" or (row is not None and not is_row_protected_from_agent(row, explicitly_selected=True)):
                eligible.append(item)
        return eligible

    def _agent_queue_selection(self, *, queue_only: bool = False, semantic_only: bool = False) -> Optional[Tuple[str, ...]]:
        if semantic_only:
            incomplete = self._semantic_incomplete()
            items = self.review_service.build_queue(scope="all")
            return _semantic_agent_ids(items, incomplete)
        items = self._selected_queue_items()
        if queue_only or len(items) >= 2:
            return tuple(item.item_id for item in self._agent_eligible_queue_items(items))
        return None

    def _build_agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]] = None) -> dict:
        return self._agent_export_kwargs(
            selected_item_ids if selected_item_ids is not None else self._agent_queue_selection()
        )

    def _agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]], *, semantic_only=False) -> dict:
        # Legacy and newly inserted rows may not have received an ID through project loading yet.
        missing_ids = [row for row in self.model._data.values() if not row.get("segment_id")]
        for row in missing_ids:
            row["segment_id"] = new_segment_id()
        if semantic_only:
            # The view annotates gap readings and adds advisories. Keep those changes
            # separate from the audio flags and selection of this one export.
            all_items = self.review_service.build_queue(scope="all")
            self._refresh_queue(force=True, complete=[replace(item) for item in all_items])
            self._attach_gap_readings(all_items)
        else:
            if missing_ids:
                self._refresh_queue(force=True)
            else:
                self.flush_pending_refresh()
            all_items = list(self._all_items)
        incomplete = semantic_only and self._semantic_incomplete()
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
                all_items = self._agent_eligible_queue_items(all_items)
            selected = self._editable_rows_from_items(all_items)
            candidate_rows = sorted({it.row_index for it in all_items if it.row_index >= 0})
        else:
            selected = sorted({index.row() for index in self.subtitle_table.selectedIndexes()
                               if 0 <= index.row() < self.model.rowCount()})
            candidate_rows = selected if len(selected) >= 2 else range(self.model.rowCount())
        mp_by_row = {}
        audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        for row_idx in candidate_rows:
            resolved = self._resolve_multipass_for_row(row_idx, audio_signature)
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
            "media_path": self._resolve_audition_media(),
            "selected_rows": selected if len(selected) >= 2 else (),
            "selected_item_ids": selected_item_ids,
            "multipass_cache": mp_by_row,
            "project_generation": self.workspace.project_generation,
            "session_id": self.workspace.agent_session_id,
            "custom_prompt": self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            "target_language": self._agent_target_language(),
            "slice_audio": bool(cfg.agent_review_slice_audio.value),
            "boost_audio": bool(cfg.agent_review_boost_audio.value),
        }

    def open_agent_review_config(self) -> None:
        from app.components.agent_review_dialog import AgentReviewConfigDialog

        dlg = AgentReviewConfigDialog(self)
        try:
            dlg.exec_()
        finally:
            dlg.deleteLater()

    def _prepare_agent_export(self, *, queue_only=False, semantic_only=False):
        host = _host()
        if semantic_only:
            with self._batch_queue_refresh():
                self._commit_subtitle_editor(flush=False)
                kwargs = self._agent_export_kwargs(None, semantic_only=True)
        else:
            self._commit_subtitle_editor()
            selection = self._agent_queue_selection(queue_only=queue_only)
            kwargs = self._agent_export_kwargs(selection)
        if semantic_only:
            if not host.resolve_project_audio(kwargs["subtitle_path"], kwargs["media_path"]):
                host.InfoBar.warning(self.tr("缺少复核原声"), self.tr("请先在「更多工具」中关联原音视频。"), parent=self)
                return None
            kwargs["slice_audio"] = True
        return kwargs

    def start_agent_cli_review(self, *, queue_only: bool = False, semantic_only: bool = False) -> None:
        """Export unhandled high/medium review items and invoke configured local CLI Agent."""
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        host = _host()
        export_kwargs = self._prepare_agent_export(queue_only=queue_only, semantic_only=semantic_only)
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
            host.InfoBar.info(
                self.tr("Agent 裁判"),
                self.tr("当前范围没有待裁判项目。可多选字幕行，或在 Agent 配置中调整优先级范围。"),
                duration=3500,
                parent=self,
            )
            return

        backend = str(cfg.agent_review_backend.value or "codex")
        custom_cmd = str(cfg.agent_review_custom_cmd.value or "")
        label = AGENT_BACKEND_LABELS.get(backend, backend)
        self.stop_audition()
        chunk_size = AGENT_CLI_CHUNK_SIZE
        total_chunks = (len(preview_items) + chunk_size - 1) // chunk_size
        start_msg = (
            self.tr(f"准备通过 {label} 分 {total_chunks} 批裁判 {len(preview_items)} 条核查项（每批 {chunk_size} 条）…")
            if total_chunks > 1
            else self.tr(f"准备通过 {label} 裁判 {len(preview_items)} 条核查项…")
        )
        self.task_progress.begin(start_msg)
        try:
            worker = host.AgentCliReviewThread(
                backend=backend,
                custom_template=custom_cmd,
                export_kwargs=export_kwargs,
            )
            worker.progress.connect(self._on_agent_progress)
            worker.finished.connect(self._on_agent_cli_finished)
            worker.error.connect(self._on_agent_error)
            worker.cancelled.connect(self._finish_local_worker)
            self.workspace.last_agent_pack_dir = None
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("Agent 裁判启动失败"), str(error))

    def export_agent_review_pack(self, *, semantic_only: bool = False) -> None:
        """Export self-contained pack (`PROMPT.md`, `manifest.json`, `clips/*.wav`) for chat Agent."""
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return
        host = _host()
        export_kwargs = self._prepare_agent_export(semantic_only=semantic_only)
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
            host.InfoBar.info(
                self.tr("导出核查包"),
                self.tr("当前没有未处理的高/中优先核查项；也可在上方字幕表多选 ≥2 行后再导出"),
                duration=3500,
                parent=self,
            )
            return

        self.stop_audition()
        self.task_progress.begin(self.tr(f"正在导出 {len(preview_items)} 条核查素材与音频切片…"))
        try:
            worker = host.AgentPackExportThread(export_kwargs)
            worker.progress.connect(self._on_agent_progress)
            worker.finished.connect(self._on_agent_pack_exported)
            worker.error.connect(self._on_agent_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("导出核查包失败"), str(error))

    @pyqtSlot(int, str)
    def _on_agent_progress(self, percent: int, message: str) -> None:
        if self._accept_worker_update():
            self.task_progress.update_progress(percent, message)

    @pyqtSlot(object)
    def _on_agent_pack_exported(self, pack_info: AgentReviewPackInfo) -> None:
        if not self._finish_local_worker():
            return
        host = _host()
        self.workspace.last_agent_pack_dir = str(pack_info.pack_dir)
        self.workspace.pending_audio_review.update({
            it.segment_id: dict(it.to_manifest_dict(), batch_id=pack_info.batch_id)
            for it in pack_info.items if it.review_with_audio and it.segment_id
        })
        self.workspace.review_metadata_dirty = True
        self._refresh_queue()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(pack_info.clipboard_prompt)
        self.task_progress.finish(
            self.tr(f"已导出核查包：{pack_info.item_count} 项 / {pack_info.audio_clip_count} 段音频（指令已复制）")
        )
        missing = any(it.review_with_audio and not it.audio_clip for it in pack_info.items)
        notify = host.InfoBar.warning if missing else host.InfoBar.success
        notify(
            self.tr("部分语义疑点缺少原声，只能人工复核") if missing else self.tr("核查包已导出并复制指令"),
            self.tr(
                f"已打包 {pack_info.item_count} 项（含 {pack_info.audio_clip_count} 段音频切片）至 {pack_info.pack_dir.name}。"
                "将指令粘贴到 Agent 对话中。完成后在「更多工具 → Agent 复核（可选）」导入裁决，也可改为本地核查。"
            ),
            duration=6000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    @pyqtSlot(object)
    def _on_agent_cli_finished(self, payload: tuple) -> None:
        if not self._finish_local_worker():
            return
        pack_info, bundle = payload
        self.workspace.last_agent_pack_dir = str(pack_info.pack_dir)
        try:
            self._check_agent_scope(pack_info.project_id, pack_info.target_language)
            if not pack_info.batch_id or bundle.batch_id != pack_info.batch_id:
                raise ValueError("裁决批次与本轮核查包不一致。")
            entries = [it.to_manifest_dict() for it in pack_info.items]
            validate_agent_manifest_items(entries, pack_dir=Path(pack_info.pack_dir))
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("Agent 裁决未应用"), str(exc))
            return
        self._apply_agent_decision_bundle(
            entries, bundle, pack_dir=Path(pack_info.pack_dir),
            project_id=pack_info.project_id, target_language=pack_info.target_language,
        )
        if isinstance(bundle.raw_source, str) and "已保留前" in bundle.raw_source:
            _host().InfoBar.warning(
                self.tr("Agent 分批裁判部分完成"),
                bundle.raw_source,
                duration=12000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    @pyqtSlot(str)
    def _on_agent_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("Agent 裁判未能完成"), message, duration=15000)

    def _current_agent_project_id(self) -> str:
        return agent_project_id(
            self.workspace.subtitle_path, self._resolve_audition_media(), self.workspace.agent_session_id,
        )

    def _check_agent_scope(self, project_id: str, target_language: str) -> None:
        if self._current_agent_project_id() != project_id:
            raise ValueError("核查包所属字幕项目或关联媒体与当前项目不同。")
        if target_language != self._agent_target_language():
            raise ValueError("核查包的目标语言与当前选择不同，请切回原语言或重新导出。")

    def import_agent_decisions(self, decisions_path: Optional[str] = None, *, choose_file: bool = False) -> bool:
        if self.is_processing or not (self.model._data or self.workspace.subtitle_path):
            return False
        host = _host()
        self._commit_subtitle_editor()
        if decisions_path:
            chosen = Path(decisions_path)
        else:
            root = default_agent_pack_dir(self.workspace.subtitle_path)
            folder = Path(self.workspace.last_agent_pack_dir) if self.workspace.last_agent_pack_dir else root
            if folder == root:
                project_id = self._current_agent_project_id()
                cli_roots = [base / project_id for base in managed_agent_roots()]
                folder = max(
                    (p.parent for pack_root in (root, *cli_roots) for p in pack_root.glob("batch-*/manifest.json")),
                    default=root,
                    key=lambda path: path.name,
                )
            chosen = folder / "decisions.json"
            if choose_file or not chosen.is_file():
                filename, _ = host.QFileDialog.getOpenFileName(
                    self, self.tr("选择 Agent 裁决文件 (decisions.json)"), str(folder), "JSON (*.json)"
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
            self._check_agent_scope(manifest.get("project_id"), manifest.get("target_language"))
            items = manifest.get("items")
            validate_agent_manifest_items(items, pack_dir=chosen.parent)
            bundle = load_agent_decisions(chosen, require_cli_result=manifest.get("cli_run") is True)
            if bundle.batch_id != manifest.get("batch_id"):
                raise ValueError("decisions.json 与同目录 manifest.json 的批次号不一致。")
            self._apply_agent_decision_bundle(
                items, bundle, pack_dir=chosen.parent, project_id=manifest["project_id"],
                target_language=manifest["target_language"],
            )
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("Agent 裁决未应用"), str(exc))
            return False
        self.workspace.last_agent_pack_dir = str(chosen.parent)
        self._refresh_queue()
        return True

    def _apply_agent_decision_bundle(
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
        host = _host()
        if not bundle.decisions:
            self.task_progress.finish(self.tr("Agent 未返回可执行裁决"))
            host.InfoBar.info(self.tr("Agent 裁判"), self.tr("裁决列表为空，未修改字幕"), duration=3000, parent=self)
            return 0

        self.flush_pending_refresh()
        current_items = self._all_items
        if any(requires_review_audio(it) for it in manifest_items):
            current_items = self.review_service.build_queue(scope="all")
        with self._batch_queue_refresh():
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
                    self._invalidate_agent_undo()
                self._refresh_queue()

        self._sync_agent_undo_controls()
        brief = summary.format_brief()
        if summary.changed_count and any(requires_review_audio(it) for it in manifest_items):
            brief += self.tr("。变更行保留当前版本，请核对差异。")
        if summary.rows_needing_retranslate:
            brief += f"；另有 {len(summary.rows_needing_retranslate)} 行需补翻，可点上方「补翻未译行」"
        self.task_progress.finish(brief)
        skipped_only = bool(summary.changed_count and not summary.total_applied and not summary.advisories)
        notify = host.InfoBar.warning if summary.changed_count or summary.skipped_invalid else host.InfoBar.success
        title = "Agent 裁决已应用（支持一键撤销）" if summary.total_applied > 0 else "Agent 建议已加载"
        if summary.already_handled == len(bundle.decisions):
            title = "这批提示已处理，无需重复导入"
        notify(
            self.tr("核查依据已变化，未应用裁决" if skipped_only else title),
            brief,
            duration=5000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

        return summary.total_applied

    def _build_unlock_confirmation_summary(self, ids: Sequence[str]) -> Tuple[str, str]:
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

    def _confirm_unlockable_agent_advisories(self) -> None:
        ids = self._unlockable_agent_advisory_ids()
        if not ids:
            return
        host = _host()
        headline, detail_text = self._build_unlock_confirmation_summary(ids)
        prompt = host.QMessageBox(self)
        prompt.setWindowTitle(self.tr("解锁采纳受保护建议"))
        prompt.setText(self.tr(headline))
        prompt.setInformativeText(self.tr("可展开详细信息逐行核对改前/改后内容；确认后支持整批一键撤销。"))
        prompt.setDetailedText(detail_text)
        prompt.setStandardButtons(host.QMessageBox.Yes | host.QMessageBox.No)
        prompt.setDefaultButton(host.QMessageBox.No)
        if prompt.exec_() == host.QMessageBox.Yes and ids == self._unlockable_agent_advisory_ids():
            self.adopt_unlockable_agent_advisories()

    def _unlockable_agent_advisory_ids(self) -> List[str]:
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
        if self.is_processing:
            return 0
        ids = self._unlockable_agent_advisory_ids()
        if not ids:
            return 0
        self._commit_subtitle_editor()
        entries, decisions, batch_ids = [], [], {}
        try:
            for iid in ids:
                adv = self.workspace.agent_advisories[iid]
                self._check_agent_scope(adv["project_id"], adv["target_language"])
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
            return self._apply_agent_decision_bundle(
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
            _host().InfoBar.warning(self.tr("未解锁受保护行"), str(exc), duration=4500, parent=self)
            return 0

    def _adopt_selected_agent_advisory(self, *, allow_protected: bool = False) -> None:
        item = self._selected_item
        if item is None or self.is_processing:
            return
        adv = self.workspace.agent_advisories.get(item.item_id)
        if not adv:
            return
        if not adv["adoptable"] and not (allow_protected and adv.get("can_unlock_adopt")):
            return
        self._commit_subtitle_editor()
        try:
            self._check_agent_scope(adv["project_id"], adv["target_language"])
            manifest_entry = dict(adv["manifest_item"])
            pack_dir = Path(adv["pack_dir"])
            validate_agent_manifest_items([manifest_entry], pack_dir=pack_dir)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            self._report_local_error(self.tr("无法采纳建议"), str(exc))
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
        self._apply_agent_decision_bundle(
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
        if self.is_processing:
            return False
        self._commit_subtitle_editor()
        if not self.review_service.undo_last_agent_bundle():
            self._sync_agent_undo_controls()
            return False
        self._refresh_queue()
        self._sync_agent_undo_controls()
        self.task_progress.finish(self.tr("已撤销上次 Agent 批改"))
        _host().InfoBar.success(
            self.tr("已撤销 Agent 批改"),
            self.tr("已完整恢复到应用 Agent 裁决前的字幕状态"),
            duration=3000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )
        return True

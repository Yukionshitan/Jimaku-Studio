# -*- coding: utf-8 -*-
"""Row/queue edit actions, retranslation, subtitle table menu, and delivery actions for SubtitleReviewInterface."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from typing import List, Optional, TYPE_CHECKING

from PyQt5.QtCore import QObject
from PyQt5.QtWidgets import QAbstractItemView, QApplication, QFileDialog, QWidget
from qfluentwidgets import Action, FluentIcon as FIF, InfoBarPosition, RoundMenu, TransparentPushButton

from app.application.project_service import ProjectSwitchCancelled
from app.components.subtitle_edit_controls import (
    confirm_batch_subtitle_delete,
    confirm_subtitle_output,
    prompt_shift_subtitle_rows,
    retranslation_targets,
)
from app.core.entities import SupportedSubtitleFormats
from app.core.subtitle_processor.agent_reviewer import agent_dismissal_key
from app.core.subtitle_processor.review_assistant import ReviewQueueItem
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
from app.thread.retranslate_rows_thread import RetranslateRowsThread

if TYPE_CHECKING:
    from app.view.subtitle_review_interface import SubtitleReviewInterface


class SubtitleRowActions(QObject):
    """Single/batch row operations, retranslation, table context menu, and load/save/confirm flows."""

    def __init__(self, view: SubtitleReviewInterface):
        super().__init__(view)
        self.view = view
        self.workspace = view.workspace
        self.model = view.model
        self.review_service = view.review_service
        self.project_service = view.project_service
        self.edit_service = view.edit_service
        self.retranslate_applied_count = 0
        self.retranslate_rejected_count = 0

    # ------------------------------------------------------------------ Row operations

    def current_row(self) -> int:
        idx = self.view.subtitle_table.currentIndex()
        return idx.row() if idx.isValid() else -1

    def locate_subtitle_at(self, start_ms: int, segment_id: str = "", *, row_hint: int = -1) -> int:
        keys = list(self.model._data.keys())
        if not keys:
            return -1
        target_row = row_hint if 0 <= row_hint < len(keys) else -1
        if target_row < 0 and segment_id:
            for idx, key in enumerate(keys):
                if self.model._data[key].get("segment_id") == segment_id:
                    target_row = idx
                    break
        if target_row < 0:
            best_dist = None
            for idx, key in enumerate(keys):
                row_data = self.model._data[key]
                rs = int(row_data.get("start_time", 0))
                re_ = int(row_data.get("end_time", rs))
                if rs <= start_ms <= re_:
                    target_row = idx
                    break
                dist = min(abs(rs - start_ms), abs(re_ - start_ms))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    target_row = idx
        if target_row < 0:
            return -1
        index = self.model.index(target_row, 3 if self.model._data[keys[target_row]].get("translated_subtitle") else 2)
        self.view.subtitle_table.setCurrentIndex(index)
        self.view.subtitle_table.selectRow(target_row)
        self.view.subtitle_table.scrollTo(index, QAbstractItemView.PositionAtCenter)
        return target_row

    def adopt_selected_item_correction(self) -> None:
        self.apply_selected_row_action(self.adopt_corrected_rows)

    def reject_selected_item_correction(self) -> None:
        self.apply_selected_row_action(self.reject_corrected_rows)

    def clear_selected_item_note(self) -> None:
        self.apply_selected_row_action(self.clear_review_notes_rows)

    def retranscribe_selected_item_row(self) -> None:
        self.apply_selected_row_action(self.view.retranscribe_selected_rows)

    def retranscribe_neighbor_rows(self) -> None:
        item = self.view._selected_item
        if item is None or self.view.is_processing or self.editable_item_row(item) is None:
            return
        r = item.row_index
        rows = [idx for idx in (r - 1, r, r + 1) if 0 <= idx < self.model.rowCount()]
        if rows:
            self.view.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=False)

    def ignore_selected_item_row(self) -> None:
        item = self.view._selected_item
        if item is None or self.view.is_processing or self.editable_item_row(item) is None:
            return
        keys = [item.dismissal_key or item.item_id] if item.source == "verifier" else []
        self.mark_rows_ignored([item.row_index], dismissals=keys)

    def flag_selected_item_row(self) -> None:
        self.apply_selected_row_action(self.flag_rows_uncertain)

    def retranslate_selected_item_row(self) -> None:
        self.apply_selected_row_action(self.view.retranslate_selected_rows)

    def delete_selected_item_row(self) -> None:
        self.apply_selected_row_action(self.delete_selected_rows)

    def mark_rows_ignored(self, rows, *, dismissals=()) -> int:
        """Mark rows as non-translated / onomatopoeia so they stay hidden in exported subtitles."""
        if self.view.is_processing:
            return 0
        self.view._commit_subtitle_editor()
        with self.view._batch_queue_refresh():
            changed = self.edit_service.mark_ignored(rows, dismissals=dismissals)
        if changed:
            self.view.notifications.success(
                self.view.tr("已标为免译/拟声"),
                self.view.tr(f"导出时跳过 {changed} 行，保留原译文 · Ctrl+Z 可撤销"),
                duration=2500, parent=self.view,
            )
        return changed

    def vocal_loop_rows(self) -> List[int]:
        # Shared with the untranslated-row confirmation dialog.
        return self.review_service.vocal_loop_rows()

    def ignore_vocal_loops(self) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        rows = self.vocal_loop_rows()
        if rows:
            self.mark_rows_ignored(rows)
        else:
            self.view.notifications.info(self.view.tr("没有待处理的重复拟声"), "", duration=2500, parent=self.view)

    def flag_rows_uncertain(self, rows) -> int:
        """Pin rows into the high-priority review queue for later handling or batch re-listening."""
        if self.view.is_processing:
            return 0
        self.view._commit_subtitle_editor()
        flag_note = self.view.tr("人工试听存疑：原声与当前字幕不符，待进一步核对")
        changed: List[int] = []
        for row in sorted(set(rows)):
            seg = self.model._data.get(str(row + 1))
            if not seg:
                continue
            seg["review_status"] = "pending"
            seg["edit_origin"] = "user_edited"
            existing = [line for line in (seg.get("translation_note") or "").splitlines() if line.strip()]
            if flag_note not in existing:
                existing.append(flag_note)
            seg["translation_note"] = "\n".join(existing)
            sid = seg.get("segment_id") or str(row + 1)
            row_key = str(row + 1)
            reopen = {
                f"tr-note:{sid}", f"tr-note:{row_key}",
                f"tr-corr:{sid}", f"tr-corr:{row_key}",
                f"tr-fail:{sid}", f"tr-fail:{row_key}",
                f"heur-halluc:{sid}", f"heur-dense:{sid}", f"heur-sparse:{sid}",
                *(it.item_id for it in self.view._all_items if it.row_index == row),
            }
            dismissals = self.workspace.dismissed_review_ids
            dismissals.difference_update(key for key in dismissals.copy() if key.partition("@")[0] in reopen)
            for iid in reopen:
                self.workspace.agent_advisories.pop(iid, None)
            changed.append(row)
        if changed:
            self.model.dataChanged.emit(
                self.model.index(min(changed), 0),
                self.model.index(max(changed), 3),
            )
            self.view.notifications.info(
                self.view.tr("已标为待核对"),
                self.view.tr(f"已将 {len(changed)} 行固定到「高优先必看」，稍后可点击「批量重听」统一处理"),
                duration=2500,
                parent=self.view,
            )
        return len(changed)

    # ------------------------------------------------------------------ Queue Multi-Select Batch Actions

    def adopt_selected_queue_corrections(self) -> int:
        if self.view.is_processing:
            return 0
        selected = self.view._selected_queue_items()
        rows = [
            r for r in self.view.inspector.editable_rows_from_items(selected)
            if (self.model._data.get(str(r + 1), {}).get("corrected_text") or "").strip()
        ]
        if not rows:
            return 0
        return self.adopt_corrected_rows(rows, skip_high_risk=len(selected) > 1)

    def reject_selected_queue_corrections(self) -> int:
        if self.view.is_processing:
            return 0
        rows = [
            r for r in self.view.inspector.editable_rows_from_items(self.view._selected_queue_items())
            if (self.model._data.get(str(r + 1), {}).get("corrected_text") or "").strip()
        ]
        if not rows:
            return 0
        self.reject_corrected_rows(rows)
        return len(rows)

    def clear_selected_queue_notes(self) -> int:
        if self.view.is_processing:
            return 0
        rows = [
            r for r in self.view.inspector.editable_rows_from_items(self.view._selected_queue_items())
            if (self.model._data.get(str(r + 1), {}).get("translation_note") or "").strip()
        ]
        if not rows:
            return 0
        self.clear_review_notes_rows(rows)
        return len(rows)

    def retranslate_selected_queue_items(self) -> None:
        if self.view.is_processing:
            return
        rows = self.view.inspector.editable_rows_from_items(self.view._selected_queue_items())
        if rows:
            self.view.retranslate_selected_rows(rows)

    def retranscribe_selected_queue_items(self, *, max_rows: Optional[int] = None) -> None:
        if self.view.is_processing:
            return
        rows = self.view.inspector.editable_rows_from_items(self.view._selected_queue_items())
        if max_rows is not None:
            rows = rows[:max_rows]
        if rows:
            self.view.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=False)

    def ignore_selected_queue_items(self) -> int:
        if self.view.is_processing:
            return 0
        items = self.view._selected_queue_items()
        rows = self.view.inspector.editable_rows_from_items(items)
        if not rows:
            return 0
        verifier_keys = [
            item.dismissal_key or item.item_id
            for item in items
            if item.source == "verifier" and item.row_index in rows
        ]
        return self.mark_rows_ignored(rows, dismissals=verifier_keys)

    def dismiss_selected_queue_items(self) -> int:
        if self.view.is_processing:
            return 0
        items = [item for item in self.view._selected_queue_items() if item.source != "manual"]
        if not items:
            return 0
        with self.view._batch_queue_refresh():
            keys: List[str] = []
            gaps = []
            for item in items:
                adv = self.review_service.dismiss_advisory(item.item_id)
                batch_id = str(adv.get("batch_id") or "") if adv else ""
                dismiss_key = agent_dismissal_key(item.dismissal_key or item.item_id, batch_id)
                keys.append(dismiss_key)
                rep_key = self.view.inspector.same_cause_repetition_dismissals.get(item.item_id)
                if rep_key and rep_key != dismiss_key and rep_key not in keys:
                    keys.append(rep_key)
                if item.source == "gap" and item.gap_id:
                    gaps.append((item.gap_id, item.raw_ref))
            added = self.review_service.dismiss_review_items(keys, gaps=gaps)
        if added:
            self.view.notifications.info(
                self.view.tr("已批量忽略"),
                self.view.tr(f"已忽略 {len(items)} 条核查记录"),
                duration=2000,
                parent=self.view,
            )
        return len(items)

    def delete_selected_queue_items(self) -> int:
        if self.view.is_processing:
            return 0
        rows = self.view.inspector.editable_rows_from_items(self.view._selected_queue_items())
        if not rows:
            return 0
        return self.delete_selected_rows(rows)

    def editable_item_row(self, item: ReviewQueueItem) -> Optional[dict]:
        if item.row_index < 0:
            return None
        row = self.model._data.get(str(item.row_index + 1))
        if row is None:
            return None
        if item.segment_id:
            return row if row.get("segment_id") == item.segment_id else None
        if (
            row.get("start_time") == item.start_ms
            and row.get("end_time") == item.end_ms
            and (row.get("original_subtitle") or "").strip() == item.official_text
        ):
            return row
        return None

    def apply_selected_row_action(self, action) -> None:
        item = self.view._selected_item
        if item is not None and not self.view.is_processing and self.editable_item_row(item) is not None:
            action([item.row_index])

    def dismiss_selected_item(self) -> None:
        item = self.view._selected_item
        if item is None:
            return
        adv = self.review_service.dismiss_advisory(item.item_id)
        batch_id = str(adv.get("batch_id") or "") if adv else ""
        dismiss_key = agent_dismissal_key(item.dismissal_key or item.item_id, batch_id)
        rep_key = self.view.inspector.same_cause_repetition_dismissals.get(item.item_id)
        keys = (dismiss_key, rep_key) if (rep_key and rep_key != dismiss_key) else (dismiss_key,)
        self.review_service.dismiss_review_items(keys)

    def adopt_corrected_rows(self, rows, *, skip_high_risk: bool = False) -> int:
        if self.view.is_processing:
            return 0
        self.view._commit_subtitle_editor()
        rows_list = list(rows)
        skip_high_risk = skip_high_risk or len(rows_list) > 1
        skipped = self.review_service.count_bulk_adopt_skipped(rows_list) if skip_high_risk else 0
        with self.view._batch_queue_refresh():
            updated = self.review_service.adopt_corrected_rows(rows_list, skip_high_risk=skip_high_risk)
        if updated and skipped:
            self.view.notifications.warning(
                self.view.tr("已采用安全校正原文"),
                self.view.tr(f"已更新 {updated} 行，跳过 {skipped} 行需要单独确认的校正"),
                duration=3500,
                parent=self.view,
            )
        elif updated:
            self.view.notifications.success(self.view.tr("已采用校正原文"), self.view.tr(f"已更新 {updated} 行字幕原文"), duration=1500, parent=self.view)
        elif skipped:
            self.view.notifications.warning(
                self.view.tr("部分校正需要确认"),
                self.view.tr(f"已跳过 {skipped} 行需要单独确认的校正，请逐行核查"),
                duration=3500,
                parent=self.view,
            )

        return updated

    def adopt_all_corrected_rows(self) -> None:
        self.adopt_corrected_rows(range(self.model.rowCount()), skip_high_risk=True)

    def reject_corrected_rows(self, rows) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        rejected, mismatched = self.review_service.reject_corrected_rows(rows)
        if not rejected:
            return
        if mismatched:
            self.view.notifications.warning(
                self.view.tr("已拒绝校正原文 · 请核对译文"),
                self.view.tr(f"已保留 {rejected} 行原 ASR 文本，其中 {mismatched} 行译文基于旧校正稿生成，已标疑提示核对或重译"),
                duration=4500,
                parent=self.view,
            )
        else:
            self.view.notifications.success(self.view.tr("已拒绝校正原文"), self.view.tr(f"已保留 {rejected} 行原始 ASR 文本"), duration=1500, parent=self.view)

    def clear_review_notes_rows(self, rows) -> None:
        if self.view.is_processing:
            return
        updated = self.review_service.clear_review_notes(rows)
        if updated:
            self.view.notifications.success(self.view.tr("已标记复核"), self.view.tr(f"已清除 {updated} 行复核提示"), duration=1500, parent=self.view)

    def retranslate_untranslated_rows(self) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        rows = sorted(self.model.review_groups()["untranslated"])
        if rows:
            resume_keys = self.model.translation_resume_keys(rows)
            if resume_keys:
                self.view.retranslate_selected_rows(rows, resume_keys=resume_keys)
            else:
                self.view.retranslate_selected_rows(rows)

    def retranslate_selected_rows(self, rows, *, resume_keys=()) -> None:
        if self.view.is_processing or not self.model._data:
            return
        self.view._commit_subtitle_editor()
        rows = retranslation_targets(self.view, rows)
        if not rows:
            return
        self.retranslate_applied_count = 0
        self.retranslate_rejected_count = 0
        self.view.task_progress.begin(self.view.tr(f"准备补翻 {len(rows)} 条字幕"))
        try:
            worker = RetranslateRowsThread.for_workspace(
                self.workspace, rows, self.view._resolve_audition_media(), resume_keys=resume_keys,
            )
            worker.progress.connect(self.view._on_retranslate_progress)
            worker.row_updated.connect(self.view._on_retranslate_row_updated)
            worker.finished.connect(self.view._on_retranslate_finished)
            worker.error.connect(self.view._on_retranslate_error)
            worker.cancelled.connect(self.view._finish_local_worker)
            self.view._start_local_worker(worker)
        except Exception as error:
            self.view._report_local_error(self.view.tr("补翻失败"), str(error))

    def on_retranslate_progress(self, percent: int, message: str) -> None:
        if self.view._accept_worker_update():
            self.view.task_progress.update_progress(percent, message)

    def on_retranslate_row_updated(self, key: str, translated: str) -> None:
        if self.view._accept_worker_update():
            if self.edit_service.apply_retranslate_result(self.view._local_worker, key, translated):
                self.retranslate_applied_count += 1
            else:
                self.retranslate_rejected_count += 1

    def on_retranslate_finished(self, count: int) -> None:
        if not self.view._finish_local_worker():
            return
        applied = self.retranslate_applied_count
        rejected = self.retranslate_rejected_count
        if rejected > 0 and applied == 0:
            self.view.task_progress.finish(self.view.tr("未更新字幕（已冻结或内容已变）"))
            self.view.notifications.warning(
                self.view.tr("未更新译文"),
                self.view.tr(f"有 {rejected} 条字幕已冻结或内容已变化，已安全跳过写回"),
                duration=3500,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )
            return
        effective_count = applied if (applied > 0 or rejected > 0) else count
        if rejected > 0:
            self.view.task_progress.finish(self.view.tr(f"已补翻 {effective_count} 条，跳过 {rejected} 条"))
            self.view.notifications.warning(
                self.view.tr("补翻完成（部分跳过）"),
                self.view.tr(f"已更新 {effective_count} 条字幕译文，另有 {rejected} 条因冻结或内容已变化已跳过"),
                duration=3500,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )
            return
        self.view.task_progress.finish(self.view.tr(f"已补翻 {effective_count} 条字幕"))
        self.view.notifications.success(
            self.view.tr("补翻完成"),
            self.view.tr(f"已更新 {effective_count} 条字幕译文，请记得保存或确认合成"),
            duration=2500,
            position=InfoBarPosition.BOTTOM,
            parent=self.view,
        )

    def on_retranslate_error(self, error: str) -> None:
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("补翻失败"), error)

    def retranscribe_selected_rows(
        self,
        rows=None,
        *,
        multipass_mode: bool = True,
        auto_chinese_gloss: bool = False,
        deep_whisper: bool = False,
    ) -> None:
        if self.view.is_processing or not self.model._data:
            return
        self.view._commit_subtitle_editor()
        if rows is None:
            indexes = self.view.subtitle_table.selectedIndexes()
            if indexes:
                rows = sorted(set(index.row() for index in indexes))
            else:
                cur = self.current_row()
                rows = [cur] if cur >= 0 else []
        outcome = self.view.dialog_coordinator.open_row_retranscribe_dialog(
            rows or (),
            multipass_mode=multipass_mode,
            auto_chinese_gloss=auto_chinese_gloss,
            deep_whisper=deep_whisper,
        )
        retranslate_targets = outcome.rows_to_retranslate or outcome.applied_rows
        if outcome.should_retranslate and retranslate_targets:
            self.view.retranslate_selected_rows(retranslate_targets)

    def apply_retranscribed_rows(self, replacements: List[dict], *, write_guards=None) -> List[int]:
        return self.edit_service.apply_retranscribed_rows(replacements, write_guards=write_guards)

    def insert_row_below(self, row: int) -> None:
        if self.view.is_processing or not 0 <= row < self.model.rowCount():
            return
        self.view._commit_subtitle_editor()
        inserted = self.edit_service.insert_row_below(row)
        if inserted is not None:
            new_index = self.model.index(inserted, 2)
            self.view.subtitle_table.setCurrentIndex(new_index)
            self.view.subtitle_table.edit(new_index)

    def delete_selected_rows(self, rows) -> int:
        if self.view.is_processing or not confirm_batch_subtitle_delete(self.view, rows):
            return 0
        self.view._commit_subtitle_editor()
        deleted = self.edit_service.delete_rows(rows)
        if deleted:
            self.view.notifications.success(
                self.view.tr("删除成功"),
                self.view.tr("已删除 {0} 行字幕 · Ctrl+Z 可撤销").format(deleted),
                duration=1200,
                parent=self.view,
            )
        return deleted

    def merge_selected_rows(self, rows) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        if self.edit_service.merge_rows(rows) is not None:
            self.view.notifications.success(
                self.view.tr("合并成功"),
                self.view.tr("已成功合并选中的字幕行"),
                duration=1000,
                parent=self.view,
            )

    # ------------------------------------------------------------------ File / Save / Synthesis

    def on_file_select(self) -> None:
        if self.view.is_processing:
            return
        subtitle_formats = " ".join(f"*.{fmt.value}" for fmt in SupportedSubtitleFormats)
        filter_str = f"{self.view.tr('字幕文件')} ({subtitle_formats})"
        file_path, _ = QFileDialog.getOpenFileName(self.view, self.view.tr("选择字幕文件"), "", filter_str)
        if file_path:
            self.load_subtitle_file(file_path)

    def host_busy_reason(self, media_path=None):
        parent = self.view.parentWidget()
        while parent is not None:
            busy_fn = getattr(parent, "busy_reason", None)
            if callable(busy_fn):
                return busy_fn(media_path=media_path)
            parent = parent.parentWidget()
        return None

    def load_subtitle_file(
        self,
        file_path: str,
        layout=None,
        *,
        task=None,
        video_path: Optional[str] = None,
        target_language: Optional[str] = None,
        work_output_path: Optional[str] = None,
        publish_output_path: Optional[str] = None,
    ) -> bool:
        if self.view.is_processing:
            return False
        host_busy = self.host_busy_reason(media_path=video_path)
        if host_busy:
            self.view.notifications.warning(self.view.tr("任务处理中"), host_busy, duration=3000, parent=self.view)
            return False
        self.view._commit_subtitle_editor()
        self.view.stop_audition()
        try:
            self.project_service.load_subtitle_project(
                file_path,
                layout=layout,
                task=task,
                video_path=video_path,
                target_language=target_language,
                work_output_path=work_output_path,
                publish_output_path=publish_output_path,
            )
        except ProjectSwitchCancelled:
            return False
        except Exception as error:
            self.view.notifications.error(self.view.tr("导入失败"), str(error), duration=5000, parent=self.view)
            return False
        # project_loaded already refreshed an active editor. A hidden page will
        # load diagnostics when Home switches to it and calls on_activated().
        if not self.view._is_tab_sleeping():
            self.view._shadow_jobs.request()
        return True

    def save_current_subtitle(
        self, *, notify: bool = True, freeze_all: bool = False, publish: bool = False
    ) -> Optional[str]:
        self.view._commit_subtitle_editor()
        if self.view.is_processing or not (
            self.model._data
            or self.workspace.subtitle_path
            or (self.workspace.pending_synthesis and not self.workspace.dirty)
        ):
            return None
        target = self.project_service.resolve_save_target(publish=publish)
        if not target:
            return None
        try:
            result = self.project_service.save_project_subtitle(
                target,
                freeze_all=freeze_all,
                is_main_output=True,
                default_language=self.view.agent.agent_target_language(),
            )
        except Exception as exc:
            self.view._report_local_error(self.view.tr("保存失败"), str(exc))
            return None
        self.view.agent.sync_agent_undo_controls()
        self.view._refresh_save_state_label()
        if notify:
            self.view.notifications.success(
                self.view.tr("保存成功"), self.view.tr("字幕已保存至: ") + result.target_path, duration=2500, parent=self.view,
            )
        return result.target_path

    def refresh_after_export(self):
        self.view.agent.sync_agent_undo_controls()
        self.view._refresh_save_state_label()

    def on_open_folder_clicked(self) -> None:
        output = self.project_service.resolve_save_target()
        source = self.workspace.subtitle_path or getattr(self.workspace.task, "subtitle_path", None)
        path = output if output and Path(output).exists() else source
        if not path:
            self.view.notifications.warning(self.view.tr("警告"), self.view.tr("请先加载字幕文件"), duration=3000, parent=self.view)
            return
        self.view._open_subtitle_folder(path)

    def open_subtitle_folder(self, path: str) -> None:
        target_dir = str(Path(path).resolve().parent)
        if sys.platform == "win32":
            os.startfile(target_dir)
        elif sys.platform == "darwin":
            subprocess.run(["open", target_dir])
        else:
            subprocess.run(["xdg-open", target_dir])

    def confirm_untranslated_rows(self) -> bool:
        return confirm_subtitle_output(self.view, main_output=True, finalizing=True)

    def confirm_and_proceed_to_synthesis(self, *, burn_in=False) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        if not self.view._confirm_untranslated_rows():
            return
        batch_file = self.workspace.batch_review_file_path
        if batch_file:
            output_path = self.view.save_current_subtitle(notify=False, freeze_all=True, publish=False)
            if not output_path:
                return
            self.view.task_progress.finish(self.view.tr("已保存审校草稿"))
            self.view.batch_review_confirmed.emit(batch_file)
            return
        video_path = self.view._delivery_media()
        if burn_in and (not video_path or not Path(video_path).is_file() or self.view.is_audio_only_media(video_path)):
            self.view.notifications.warning(self.view.tr("无法压制"), self.view.tr("请先关联视频文件"), duration=3000, parent=self.view)
            return
        output_path = self.view.save_current_subtitle(notify=False, freeze_all=True, publish=True)
        if not output_path:
            return
        subtitle_only = self.view._is_subtitle_only_delivery(video_path)
        self.workspace.pending_synthesis = None
        if burn_in:
            self.view.task_progress.finish(self.view.tr("字幕已确认，正在压制视频"))
            self.view.burn_in_requested.emit(video_path, output_path)
            return
        if subtitle_only:
            self.view.review_completed.emit(self.workspace.subtitle_path or "")
            self.view.task_progress.finish(self.view.tr("字幕已确认并保存"))
            bar = self.view.notifications.success(
                self.view.tr("字幕已就绪"),
                output_path,
                duration=5000,
                position=InfoBarPosition.TOP,
                parent=self.view,
            )
            if isinstance(bar, QWidget):
                open_btn = TransparentPushButton(FIF.FOLDER, self.view.tr("打开目录"), bar)
                open_btn.clicked.connect(lambda: self.view._open_subtitle_folder(output_path))
                bar.addWidget(open_btn)
            return
        self.view.task_progress.finish(self.view.tr("已确认字幕"))
        if video_path:
            self.view.finished.emit(video_path, output_path)
        else:
            self.view.review_completed.emit(self.workspace.subtitle_path or "")
            self.view.notifications.success(self.view.tr("已保存字幕"), output_path, duration=3000, parent=self.view)

    def show_context_menu(self, pos) -> None:
        if self.view.is_processing:
            return
        indexes = self.view.subtitle_table.selectedIndexes()
        if not indexes:
            return
        rows = sorted(set(index.row() for index in indexes))
        if not rows:
            return
        menu = RoundMenu(parent=self.view)
        shift_action = Action(FIF.HISTORY, self.view.tr("平移选中行时间轴"))
        shift_action.triggered.connect(lambda: prompt_shift_subtitle_rows(self.view, rows))
        menu.addAction(shift_action)
        has_corrected = any(self.model._data.get(str(r + 1), {}).get("corrected_text") for r in rows)
        has_note = any(self.model._data.get(str(r + 1), {}).get("translation_note") for r in rows)

        aud_act = Action(FIF.VOLUME, self.view.tr("试听当前行"))
        aud_act.setShortcut("Alt+P")
        aud_act.triggered.connect(lambda: self.view.audition_row(rows[0]))
        menu.addAction(aud_act)

        mp_act = Action(FIF.MICROPHONE, self.view.tr("千问快听选中行"))
        mp_act.triggered.connect(lambda: self.view.retranscribe_selected_rows(rows, multipass_mode=True, auto_chinese_gloss=False))
        menu.addAction(mp_act)

        link_act = Action(FIF.FOLDER, self.view.tr("关联原音视频"))
        link_act.setEnabled(bool(self.workspace.subtitle_path))
        link_act.triggered.connect(self.view._link_audition_media)
        menu.addAction(link_act)

        menu.addSeparator()

        rt_act = Action(FIF.SYNC, self.view.tr("重新翻译选中行"))
        rt_act.setShortcut("Ctrl+R")
        rt_act.triggered.connect(lambda: self.view.retranslate_selected_rows(rows))
        menu.addAction(rt_act)
        self.view._add_reopen_action(menu, rows)

        add_glossary_act = Action(FIF.DICTIONARY_ADD, self.view.tr("添加到术语表…"))
        add_glossary_act.setEnabled(bool(self.workspace.subtitle_path))
        add_glossary_act.triggered.connect(lambda: self.quick_add_term_from_row(rows[0], mode="glossary"))
        menu.addAction(add_glossary_act)
        web_action = Action(FIF.LINK, self.view.tr("带本片背景联网核查该词…"))
        web_action.setEnabled(bool(self.workspace.subtitle_path))
        editor = QApplication.focusWidget()
        selected = ""
        if editor and self.view.subtitle_table.isAncestorOf(editor):
            if hasattr(editor, "selectedText"):
                selected = editor.selectedText()
            elif hasattr(editor, "textCursor"):
                selected = editor.textCursor().selectedText()
        web_action.triggered.connect(lambda: self.research_term_from_row(rows[0], selected))
        menu.addAction(web_action)

        add_dnt_act = Action(FIF.TAG, self.view.tr("添加到禁翻表…"))
        add_dnt_act.setEnabled(bool(self.workspace.subtitle_path))
        add_dnt_act.triggered.connect(lambda: self.quick_add_term_from_row(rows[0], mode="dnt"))
        menu.addAction(add_dnt_act)

        adopt_act = Action(FIF.ACCEPT, self.view.tr("采用校正原文"))
        adopt_act.setEnabled(has_corrected)
        adopt_act.triggered.connect(lambda: self.adopt_corrected_rows(rows))
        menu.addAction(adopt_act)

        reject_act = Action(FIF.CANCEL, self.view.tr("拒绝校正原文"))
        reject_act.setEnabled(has_corrected)
        reject_act.triggered.connect(lambda: self.reject_corrected_rows(rows))
        menu.addAction(reject_act)

        clear_act = Action(FIF.CHECKBOX, self.view.tr("标记为已复核"))
        clear_act.setEnabled(has_note)
        clear_act.triggered.connect(lambda: self.clear_review_notes_rows(rows))
        menu.addAction(clear_act)

        ign_act = Action(FIF.MUTE, self.view.tr("标为免译/拟声"))
        ign_act.triggered.connect(lambda: self.mark_rows_ignored(rows))
        menu.addAction(ign_act)

        flag_act = Action(FIF.FLAG, self.view.tr("标为待核对"))
        flag_act.triggered.connect(lambda: self.flag_rows_uncertain(rows))
        menu.addAction(flag_act)

        menu.addSeparator()

        merge_act = Action(FIF.LINK, self.view.tr("合并"))
        merge_act.setShortcut("Ctrl+M")
        merge_act.setEnabled(len(rows) > 1)
        merge_act.triggered.connect(lambda: self.merge_selected_rows(rows))
        menu.addAction(merge_act)

        ins_act = Action(FIF.ADD, self.view.tr("在下方插入空行"))
        ins_act.triggered.connect(lambda: self.insert_row_below(rows[-1]))
        menu.addAction(ins_act)

        del_act = Action(FIF.DELETE, self.view.tr("删除选中行"))
        del_act.triggered.connect(lambda: self.delete_selected_rows(rows))
        menu.addAction(del_act)

        menu.exec(self.view.subtitle_table.viewport().mapToGlobal(pos))

    def research_term_from_row(self, row_index, selected=""):
        row = self.model._data.get(str(row_index + 1), {})
        text = str(row.get("original_subtitle") or "").strip()
        win = self.view.window()
        workbench = getattr(getattr(win, "glossaryInterface", None), "workbench", None)
        if text and workbench is not None:
            self.open_glossary_workbench()
            workbench.investigate_web(selected if selected and selected in text else text)

    def open_glossary_workbench(self) -> None:
        win = self.view.window()
        if win is not None and hasattr(win, "open_glossary_page"):
            win.open_glossary_page()
            return
        from app.components.prompt_dialog import PromptDialog

        dlg = PromptDialog(
            self.view,
            subtitle_path=self.workspace.subtitle_path,
            video_path=self.project_service.resolve_media_path(persist_to_workspace=False),
            target_language=self.workspace.effective_target_language(),
        )
        if dlg.exec_() and dlg._project_ctx is not None:
            self.workspace.active_project_context = dlg._project_ctx
            self.workspace.base_prompt_text = dlg.get_prompt()
            self.workspace.auto_glossary_prompt = ""
            self.workspace.project_context_updated.emit(dlg._project_ctx)

    def quick_add_term_from_row(self, row_index: int, *, mode: str = "glossary") -> None:
        from app.components.glossary_workbench import QuickAddTermDialog
        from app.core.subtitle_processor.translation_context import normalize_glossary_language

        sub_path = self.workspace.subtitle_path
        if not sub_path:
            return
        row_data = self.model._data.get(str(row_index + 1), {})
        initial_src = str(row_data.get("corrected_text") or row_data.get("original_subtitle") or "").strip()
        initial_tgt = str(row_data.get("translated_subtitle") or "").strip() if mode == "glossary" else ""
        dlg = QuickAddTermDialog(
            mode=mode,
            initial_source=initial_src,
            initial_target=initial_tgt,
            parent=self.view.window(),
        )
        if not dlg.exec_():
            return
        media_path = self.project_service.resolve_media_path(persist_to_workspace=False)
        try:
            ctx, ctx_path = ProjectTranslationContext.load(sub_path, media_path)
            loaded_rev = ctx.context_revision
            lang_key = normalize_glossary_language(self.workspace.effective_target_language()) or "简体中文"
            if mode == "glossary":
                entry = dlg.build_glossary_entry()
                cur = [
                    e for e in ctx.glossary_for_language(lang_key)
                    if not (e.source == entry.source and e.normalized_match_mode() == entry.normalized_match_mode())
                ]
                cur.append(entry)
                ctx.set_glossary_for_language(lang_key, cur)
            else:
                dnt = dlg.build_dnt_entry()
                replaced = False
                for i, existing in enumerate(ctx.do_not_translate):
                    if (
                        existing.pattern == dnt.pattern
                        and existing.normalized_match_mode() == dnt.normalized_match_mode()
                        and bool(existing.case_sensitive) == bool(dnt.case_sensitive)
                    ):
                        ctx.do_not_translate[i] = dnt
                        replaced = True
                        break
                if not replaced:
                    ctx.do_not_translate.append(dnt)
            ctx.save(
                ctx_path,
                expected_revision=loaded_rev,
                merge_background_for_language=lang_key,
                write_kind="manual",
            )
            self.workspace.active_project_context = deepcopy(ctx)
            self.workspace.base_prompt_text = ctx.compile_prompt_text(lang_key)
            self.workspace.auto_glossary_prompt = ""
            self.workspace.project_context_updated.emit(ctx)
            self.view.notifications.success(
                self.view.tr("已添加到术语表") if mode == "glossary" else self.view.tr("已添加到禁翻表"),
                self.view.tr("可在左侧「术语表」页面统一管理，或直接右键重译该行验证效果。"),
                duration=3500,
                parent=self.view,
            )
        except Exception as exc:
            self.view.notifications.error(self.view.tr("保存失败"), str(exc), duration=6000, parent=self.view)

    def focus_subtitle_row(self, row_index: int, *, term_label: str = "") -> None:
        if not (0 <= row_index < self.model.rowCount()):
            return
        if self.view.subtitle_table.isHidden():
            self.view._set_subtitle_table_visible(True)
        index = self.model.index(row_index, 3)
        self.view.subtitle_table.setCurrentIndex(index)
        self.view.subtitle_table.selectRow(row_index)
        self.view.subtitle_table.scrollTo(index, QAbstractItemView.PositionAtCenter)
        if term_label:
            detail = term_label if "：" in term_label else self.view.tr(f"未遵守术语：{term_label}")
            self.view.notifications.info(
                self.view.tr(f"已定位到第 {row_index + 1} 行"),
                detail,
                duration=3500,
                parent=self.view,
            )

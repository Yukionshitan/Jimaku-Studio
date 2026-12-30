# -*- coding: utf-8 -*-
"""Review queue presentation, workflow guide, inspector details, and queue context menu for SubtitleReviewInterface."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from PyQt5.QtCore import QItemSelectionModel, QModelIndex, QSignalBlocker
from PyQt5.QtGui import QBrush
from PyQt5.QtWidgets import QTableWidgetItem
from qfluentwidgets import Action, FluentIcon as FIF, RoundMenu

from app.components.page_style import DesignTokens
from app.components.review_delivery_filters import DELIVERY_FILTERS, delivery_groups
from app.components.review_queue_table import _fmt_ms_short, render_queue_rows
from app.core.bk_asr.relisten_groups import group_relisten_rows
from app.core.subtitle_processor.review_assistant import (
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    PRIORITY_HIGH,
    PRIORITY_LABELS,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    ReviewQueueItem,
    comparison_context,
    effective_char_count,
)
from app.core.subtitle_processor.review_detection import audio_observation
from app.core.subtitle_processor.review_policy import (
    deduplicate_row_alerts,
    filter_review_items,
    merge_repetition_alerts,
    review_method,
)


_PRIORITY_TONES = {
    PRIORITY_HIGH: "danger",
    PRIORITY_MEDIUM: "warning",
    PRIORITY_LOW: "neutral",
}


class SubtitleReviewInspectorMixin:
    """Queue filtering/population, workflow guide, inspector rendering, and queue menu."""

    def _prepare_delivery_menu(self):
        self._commit_subtitle_editor()
        summary, groups = delivery_groups(self)
        menu = self.delivery_menu
        menu.clear()
        menu.view.clear()
        coverage = Action(text=self.tr(f"体检 {summary.covered}/{summary.total} 行 · 原文未核实 {len(summary.unverified)} 行"))
        coverage.setEnabled(False)
        menu.addAction(coverage)
        for mode, label in DELIVERY_FILTERS.items():
            if groups[mode]:
                action = Action(text=self.tr(f"{label} ({len(groups[mode])})"))
                action.triggered.connect(lambda checked=False, key=mode: self._set_queue_filter(key))
                menu.addAction(action)
        if not any(groups.values()):
            done = Action(text=self.tr("当前没有待核查项"))
            done.setEnabled(False)
            menu.addAction(done)
        if self.workspace.review_audit:
            counts = self.workspace.review_audit
            misses = sum(v == "missed" for v in counts.values())
            stats = Action(text=self.tr(f"累计抽查 {len(counts)} 次 · 人工发现问题 {misses} 次"))
            stats.setEnabled(False)
            menu.addAction(stats)
        if groups["delivery_translation"]:
            menu.addSeparator()
            translate = Action(FIF.LANGUAGE, self.tr("补翻缺译及过期行"))
            translate.setEnabled(not self.is_processing)
            translate.triggered.connect(self._translate_delivery_rows)
            menu.addAction(translate)

    def _translate_delivery_rows(self):
        self._commit_subtitle_editor()
        _, groups = delivery_groups(self, "delivery_translation")
        self.retranslate_selected_rows([it.row_index for it in groups["delivery_translation"]])

    def _refresh_workflow_guide(
        self, *, semantic_count: int = 0, unlockable_count: int = 0, untranslated_count: int = 0,
        incomplete: bool = False, pending_high: int = 0,
    ) -> None:
        if not hasattr(self, "workflow_guide_bar"):
            return
        if self.model.rowCount() == 0:
            self.guide_step1_label.setText(self.tr("① 源文清理：请先加载字幕"))
            self.guide_ignore_vocals_btn.hide()
            self.guide_jump_overlong_btn.hide()
            self.guide_step2_label.setText(self.tr("② 核查疑点：可逐条试听或批量重听"))
            self.delivery_filter.setText(self.tr("③ 交付概况"))
            self.delivery_filter.setEnabled(False)
            return

        vocal_rows = self._vocal_loop_rows()
        overlong_rows = self._overlong_rows()
        overlong_cnt = len(overlong_rows)
        step1_parts = []
        if vocal_rows:
            step1_parts.append(f"{len(vocal_rows)} 拟声")
        if overlong_cnt:
            step1_parts.append(f"{overlong_cnt} 超长段")
        self.guide_step1_label.setText(
            self.tr(f"① 源文清理：{' · '.join(step1_parts)}") if step1_parts else self.tr("① 源文清理：已就绪 ✓")
        )
        self.guide_ignore_vocals_btn.setVisible(bool(vocal_rows))
        if vocal_rows:
            self.guide_ignore_vocals_btn.setText(self.tr(f"免译拟声 ({len(vocal_rows)})"))
        self.guide_jump_overlong_btn.setVisible(bool(overlong_cnt))
        if overlong_cnt:
            self.guide_jump_overlong_btn.setText(self.tr(f"定位超长段 ({overlong_cnt})"))

        has_scan = self.workspace.semantic_report is not None
        if unlockable_count > 0:
            self.guide_step2_label.setText(
                self.tr(f"② 核查疑点：{unlockable_count} 条受保护行高把握建议，可逐条确认或解锁采纳")
            )
        elif self.workspace.agent_advisories:
            pending = self.workspace.agent_advisories.values()
            human = sum(adv.get("action") == "needs_human" for adv in pending)
            self.guide_step2_label.setText(
                self.tr(f"② 核查疑点 · 人工核查 {human} 项 · 待确认建议 {len(pending) - human} 项")
            )
        elif semantic_count:
            self.guide_step2_label.setText(
                self.tr(f"② 语义疑点 {semantic_count} 项 · 可逐条核查，原声存疑时用「批量重听」")
            )
        elif incomplete:
            self.guide_step2_label.setText(self.tr("② 语义体检未覆盖全片，可继续体检或手动核查"))
        elif pending_high:
            self.guide_step2_label.setText(self.tr(f"② 高优先 {pending_high} 项 · 可逐条核查或批量重听"))
        elif has_scan:
            self.guide_step2_label.setText(self.tr("② 语义疑点已处理 ✓"))
        else:
            self.guide_step2_label.setText(self.tr("② 可直接核查清单，也可用「AI 语义体检」查找疑点"))

        self.delivery_filter.setEnabled(True)
        status = DELIVERY_FILTERS.get(self._queue_filter)
        if not status:
            status = "交付概况"
            if untranslated_count:
                status = f"交付 · 未译 {untranslated_count} 行"
            elif pending_high:
                status = f"交付 · 高优先 {pending_high} 项"
        self.delivery_filter.setText(self.tr(f"③ {status}"))

    def _translation_alerts(self):
        # Filter before merging so a higher-priority ASR card cannot hide a proposal.
        return deduplicate_row_alerts(
            [it for it in self._all_items if it.category == CATEGORY_TRANSLATION], self.model._data
        )

    def _filtered_items(self, display_items: Sequence[ReviewQueueItem]) -> List[ReviewQueueItem]:
        return filter_review_items(
            display_items, self._queue_filter,
            high_only=self.high_priority_only_checkbox.isChecked(),
            hide_low=self.hide_low_risk_checkbox.isChecked(),
            hide_dismissed=self.hide_dismissed_checkbox.isChecked(),
            fold_secondary=self.fold_secondary_asr_action.isChecked(),
            fold_acoustic_gaps=self.fold_acoustic_gaps_action.isChecked(),
        )

    def _populate_queue_table(self, *, preserve_selection=False, counts=None) -> None:
        selected = {it.item_id for it in self._selected_queue_items()} if preserve_selection else set()
        scroll = self.queue_table.verticalScrollBar().value()
        has_scan = self.workspace.semantic_report is not None
        if not has_scan and self._queue_filter == "semantic":
            self._queue_filter = "all"
            self.filter_all_btn.setChecked(True)
            self.filter_semantic_btn.setChecked(False)
        dedup_items, dedup_dismissals = deduplicate_row_alerts(self._all_items, self.model._data)
        translation_items, translation_dismissals = self._translation_alerts()
        raw_items, rep_map = merge_repetition_alerts(self._all_items, self.model._data)
        self._same_cause_repetition_dismissals = dict(rep_map)
        if self._queue_filter in ("all", "high"):
            display_items = dedup_items
            self._merged_repetition_dismissals = dedup_dismissals
        elif self._queue_filter == "translation":
            display_items = translation_items
            self._merged_repetition_dismissals = translation_dismissals
        else:
            display_items = raw_items
            self._merged_repetition_dismissals = {k: (v,) for k, v in rep_map.items()}
        active_items = [it for it in dedup_items if not it.is_dismissed]
        raw_active = [it for it in raw_items if not it.is_dismissed]
        semantic_count = sum(it.source == "semantic" for it in raw_active)
        incomplete = self._semantic_incomplete()
        can_export = semantic_count > 0 or incomplete or any(it.priority == PRIORITY_HIGH for it in raw_active)
        self.semantic_export_action.setEnabled(can_export)
        self.resume_local_action.setEnabled(bool(self.workspace.pending_audio_review))
        self.semantic_cli_action.setEnabled(can_export)
        unlockable_count = len(self._unlockable_agent_advisory_ids())
        self.unlock_protected_advisories_btn.setVisible(unlockable_count > 0)
        if unlockable_count > 0:
            self.unlock_protected_advisories_btn.setText(self.tr(f"解锁采纳受保护建议 ({unlockable_count})"))
        high_cnt = sum(it.priority == PRIORITY_HIGH for it in active_items)
        self._refresh_workflow_guide(
            semantic_count=semantic_count,
            unlockable_count=unlockable_count,
            incomplete=incomplete,
            pending_high=high_cnt,
            untranslated_count=(counts if counts is not None else self.model.review_counts()).get("untranslated", 0),
        )
        self.filter_semantic_btn.setText(self.tr(f"语义疑点 ({semantic_count})"))
        self.filter_semantic_btn.setVisible(has_scan)
        tr_cnt = sum(not it.is_dismissed for it in translation_items)
        miss_cnt = sum(1 for it in raw_active if it.category == CATEGORY_MISSING)
        asr_cnt = sum(1 for it in raw_active if it.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT))
        low_folded = sum(1 for it in active_items if it.is_low_risk)

        self.filter_all_btn.setText(self.tr(f"全部 ({len(active_items)})"))
        self.filter_high_btn.setText(self.tr(f"高优先必看 ({high_cnt})"))
        self.filter_translation_btn.setText(self.tr(f"译文与校正 ({tr_cnt})"))
        self.filter_missing_btn.setText(self.tr(f"漏句候选 ({miss_cnt})"))
        acoustic_count = sum(1 for it in raw_active if it.acoustic_gap)
        self.filter_missing_btn.setToolTip(self.tr(
            f"其中 {acoustic_count} 项仅有声学信号，尚未复听。取消隐藏低风险可查看短空档和轻声。"
        ))
        self.filter_asr_btn.setText(self.tr(f"ASR 异常 ({asr_cnt})"))

        prev_item = self._selected_item
        prev_id = prev_item.item_id if prev_item else ""
        prev_visual_row = self.queue_table.currentRow()
        prev_manual_row = (
            prev_item.row_index
            if prev_item is not None and prev_item.item_id.startswith("manual-row:")
            else -1
        )
        delivery = self._queue_filter in DELIVERY_FILTERS
        if delivery:
            _, groups = delivery_groups(self, self._queue_filter)
            items = groups[self._queue_filter]
        else:
            items = self._filtered_items(display_items)
        for control in (self.high_priority_only_checkbox, self.hide_low_risk_checkbox, self.hide_dismissed_checkbox):
            control.setEnabled(not delivery)
        self._visible_items = items
        vis_high_cnt = sum(1 for it in items if it.priority == PRIORITY_HIGH)
        high_only = self.high_priority_only_checkbox.isChecked()
        filter_labels = {
            "all": "全部",
            "high": "高优先必看",
            "translation": "译文与校正",
            "semantic": "语义疑点",
            "missing": "漏句候选",
            "asr": "ASR 异常",
        }

        if self.model.rowCount() == 0:
            self.queue_summary_label.setText(self.tr("待核查清单 · 请先加载字幕"))
        elif delivery:
            label = DELIVERY_FILTERS[self._queue_filter]
            self.queue_summary_label.setText(self.tr(f"{label} · {len(items)} 项，点「全部」返回"))
        elif self._queue_filter != "all" or high_only:
            fname = filter_labels.get(self._queue_filter, "当前筛选")
            if high_only and self._queue_filter != "high":
                self.queue_summary_label.setText(
                    self.tr(f"{fname} · 仅高优先：共 {len(items)} 项（支持全选或点顶部「批量重听」）")
                )
            elif self._queue_filter == "high":
                self.queue_summary_label.setText(
                    self.tr(f"高优先必看：共 {len(items)} 项（点击条目自动定位主表并展示中文语境）")
                )
            else:
                self.queue_summary_label.setText(
                    self.tr(f"{fname}：显示 {len(items)} 项（其中高优先 {vis_high_cnt} 项 · 支持多选或「仅看高优先」）")
                )
        elif high_cnt > 0:
            fold_hint = f" · 已折叠 {low_folded} 项低风险" if (low_folded and self.hide_low_risk_checkbox.isChecked()) else ""
            if acoustic_count and self.fold_acoustic_gaps_action.isChecked():
                fold_hint += " · 未复听空档见「漏句候选」"
            self.queue_summary_label.setText(
                self.tr(f"高优先待核查 {high_cnt} 项{fold_hint}")
            )
        elif active_items:
            self.queue_summary_label.setText(
                self.tr(f"无高优先异常 · 另有 {len(active_items)} 项常规/低风险提示")
            )
        else:
            self.queue_summary_label.setText(
                self.tr("当前未发现待处理异常，可点击上方「漏句复查」扫描空档或直接确认合成")
            )

        self.select_high_queue_btn.setVisible(0 < vis_high_cnt < len(items))
        self.select_high_queue_btn.setText(self.tr(f"选高优先 ({vis_high_cnt})"))
        self.select_all_queue_btn.setVisible(len(items) >= 2 and self._queue_filter != "delivery_history")
        self.select_all_queue_btn.setText(self.tr("全选"))
        target, self._queue_render_keys = render_queue_rows(
            self.queue_table, items, self._queue_render_keys, prev_id=prev_id,
            prev_visual_row=prev_visual_row, prev_manual_row=prev_manual_row,
            focus_column=self._queue_focus_column, apply_colors=self._apply_priority_colors,
        )

        if len(selected) > 1:
            remaining = [i for i, item in enumerate(items) if item.item_id in selected]
            if remaining:
                selection = self.queue_table.selectionModel()
                with QSignalBlocker(self.queue_table):
                    selection.clearSelection()
                    for i in remaining:
                        selection.select(self.queue_table.model().index(i, 0),
                                         QItemSelectionModel.Select | QItemSelectionModel.Rows)
                    selection.setCurrentIndex(self.queue_table.model().index(
                        target if target in remaining else remaining[0], self._queue_focus_column),
                        QItemSelectionModel.NoUpdate)
                    self.queue_table.verticalScrollBar().setValue(scroll)
                self._on_queue_selection_changed()
                return
        if prev_manual_row >= 0:
            promoted_row = next(
                (r for r, it in enumerate(items) if it.row_index == prev_manual_row),
                -1,
            )
            if promoted_row >= 0:
                self.queue_table.blockSignals(True)
                try:
                    self.queue_table.setCurrentCell(promoted_row, self._queue_focus_column)
                finally:
                    self.queue_table.blockSignals(False)
                self._on_queue_row_selected(promoted_row)
            else:
                refreshed_manual = self._build_manual_row_item(prev_manual_row)
                if refreshed_manual is not None:
                    self._selected_item = refreshed_manual
                    self._update_inspector(refreshed_manual)
                elif items:
                    self._on_queue_row_selected(target)
                else:
                    self._selected_item = None
                    self._update_inspector(None)
        elif items:
            self._on_queue_row_selected(target)
        else:
            self._selected_item = None
            self._update_inspector(None)

    @staticmethod
    def _apply_priority_colors(cell: QTableWidgetItem, priority: str) -> None:
        palette = DesignTokens.semantic(_PRIORITY_TONES.get(priority, "neutral"))
        cell.setForeground(QBrush(palette["text"]))
        cell.setBackground(QBrush(palette["bg"]))

    def _selected_queue_rows(self) -> List[int]:
        return sorted(
            {
                idx.row()
                for idx in self.queue_table.selectedIndexes()
                if 0 <= idx.row() < len(self._visible_items)
            }
        )

    def _selected_queue_items(self) -> List[ReviewQueueItem]:
        if self._queue_filter == "delivery_history":
            return []
        return [self._visible_items[r] for r in self._selected_queue_rows()]

    def _editable_rows_from_items(self, items: Sequence[ReviewQueueItem]) -> List[int]:
        rows: List[int] = []
        seen: set[int] = set()
        for item in items:
            if self._editable_item_row(item) is not None and item.row_index not in seen:
                seen.add(item.row_index)
                rows.append(item.row_index)
        return sorted(rows)

    def _select_high_priority_queue_items(self) -> None:
        high_rows = [
            r for r, item in enumerate(self._visible_items)
            if item.priority == PRIORITY_HIGH
        ]
        if not high_rows:
            return
        sel_model = self.queue_table.selectionModel()
        if sel_model is None:
            return
        self.queue_table.blockSignals(True)
        try:
            sel_model.clearSelection()
            for r in high_rows:
                idx = self.queue_table.model().index(r, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            sel_model.setCurrentIndex(
                self.queue_table.model().index(high_rows[0], 0),
                QItemSelectionModel.NoUpdate,
            )
        finally:
            self.queue_table.blockSignals(False)
        self._on_queue_selection_changed()

    def _toggle_select_all_queue(self) -> None:
        if not self._visible_items:
            return
        if len(self._selected_queue_rows()) == len(self._visible_items):
            self._clear_queue_multi_selection()
        else:
            self.queue_table.selectAll()

    def _clear_queue_multi_selection(self) -> None:
        if not self._visible_items:
            return
        cur = self.queue_table.currentRow()
        target = cur if 0 <= cur < len(self._visible_items) else 0
        self.queue_table.clearSelection()
        self.queue_table.setCurrentCell(target, self._queue_focus_column)
        self._on_queue_row_selected(target)

    def _on_queue_current_cell_changed(self, row: int, *_args) -> None:
        selected_rows = self._selected_queue_rows()
        if len(selected_rows) >= 2:
            self._update_batch_inspector([self._visible_items[r] for r in selected_rows])
            return
        if 0 <= row < len(self._visible_items):
            self._on_queue_row_selected(row)

    def _on_queue_selection_changed(self) -> None:
        if self._queue_filter == "delivery_history":
            self._on_queue_row_selected(self.queue_table.currentRow())
            return
        selected_rows = self._selected_queue_rows()
        if self._visible_items:
            all_selected = len(selected_rows) == len(self._visible_items) and len(self._visible_items) >= 2
            self.select_all_queue_btn.setText(self.tr("取消全选") if all_selected else self.tr("全选"))
        if len(selected_rows) >= 2:
            items = [self._visible_items[r] for r in selected_rows]
            cur = self.queue_table.currentRow()
            self._selected_item = self._visible_items[cur] if cur in selected_rows else items[0]
            self._update_batch_inspector(items)
        elif len(selected_rows) == 1:
            self._on_queue_row_selected(selected_rows[0])
        else:
            cur = self.queue_table.currentRow()
            if 0 <= cur < len(self._visible_items):
                self._on_queue_row_selected(cur)
            elif self._selected_item is None or self._selected_item.source != "manual":
                self._selected_item = None
                self._update_inspector(None)

    def _update_batch_inspector(self, items: Sequence[ReviewQueueItem]) -> None:
        self.single_inspector_widget.hide()
        self.batch_selection_panel.show()

        editable_rows: List[int] = []
        corr_rows: List[int] = []
        note_rows: List[int] = []
        seen_rows: set[int] = set()
        seen_corr: set[int] = set()
        seen_note: set[int] = set()
        gap_cnt = 0
        dismissable_cnt = 0

        for item in items:
            if item.source != "manual":
                dismissable_cnt += 1
            if item.source == "gap":
                gap_cnt += 1
            row_seg = self._editable_item_row(item)
            if row_seg is not None:
                r = item.row_index
                if r not in seen_rows:
                    seen_rows.add(r)
                    editable_rows.append(r)
                if (row_seg.get("corrected_text") or "").strip() and r not in seen_corr:
                    seen_corr.add(r)
                    corr_rows.append(r)
                if (row_seg.get("translation_note") or "").strip() and r not in seen_note:
                    seen_note.add(r)
                    note_rows.append(r)

        self.batch_title_label.setText(self.tr(f"已选中 {len(items)} 项核查记录"))
        parts = []
        if corr_rows:
            parts.append(f"{len(corr_rows)} 条有校正原文")
        if note_rows:
            parts.append(f"{len(note_rows)} 条需复核译文")
        if editable_rows:
            parts.append(f"共涉及 {len(editable_rows)} 行字幕")
        if gap_cnt:
            parts.append(f"{gap_cnt} 条漏句候选")
        self.batch_summary_label.setText(" · ".join(parts) or self.tr("可直接对选中项执行下方批量操作"))

        self.batch_adopt_btn.setText(self.tr(f"批量采用校正 ({len(corr_rows)})"))
        self.batch_adopt_btn.setVisible(bool(corr_rows))
        self.batch_reject_btn.setText(self.tr(f"批量拒绝校正 ({len(corr_rows)})"))
        self.batch_reject_btn.setVisible(bool(corr_rows))
        self.batch_clear_note_btn.setText(self.tr(f"批量标记已复核 ({len(note_rows)})"))
        self.batch_clear_note_btn.setVisible(bool(note_rows))
        self.batch_retranslate_btn.setText(self.tr(f"批量重译 ({len(editable_rows)})"))
        self.batch_retranslate_btn.setVisible(bool(editable_rows))
        self.batch_relisten_queue_btn.setText(self.tr(f"批量重听 ({len(editable_rows)})"))
        self.batch_relisten_queue_btn.setVisible(bool(editable_rows))
        self.batch_ignore_btn.setText(self.tr(f"批量标为免译 ({len(editable_rows)})"))
        self.batch_ignore_btn.setVisible(bool(editable_rows))
        self.batch_dismiss_btn.setText(self.tr(f"批量忽略 ({dismissable_cnt})"))
        self.batch_dismiss_btn.setVisible(dismissable_cnt > 0)
        self.batch_delete_btn.setText(self.tr(f"批量删除行 ({len(editable_rows)})"))
        self.batch_delete_btn.setVisible(bool(editable_rows))

        preview_lines = []
        for item in items[:6]:
            snippet = item.preview_text(compact=True)
            if len(snippet) > 48:
                snippet = snippet[:45] + "…"
            preview_lines.append(f"• [{_fmt_ms_short(item.start_ms)}] {item.title}" + (f"：{snippet}" if snippet else ""))
        if len(items) > 6:
            preview_lines.append(self.tr(f"……其余 {len(items) - 6} 项"))
        self.batch_preview_label.setText("\n".join(preview_lines))

    def _on_queue_row_selected(self, row: int) -> None:
        if not (0 <= row < len(self._visible_items)):
            self._selected_item = None
            self._update_inspector(None)
            return
        item = self._visible_items[row]
        if item.source == "receipt":
            self._selected_item = None
            self._update_inspector(None)
            self.detail_title_label.setText(item.title)
            self.detail_reason_label.setText(item.plain_reason)
            self.compare_result_label.setText(self.tr("历史记录仅供查看。点「全部」返回当前核查清单。"))
            if item.segment_id:
                self._syncing_selection = True
                try:
                    self.locate_subtitle_at(item.start_ms, item.segment_id)
                finally:
                    self._syncing_selection = False
            else:
                with QSignalBlocker(self.subtitle_table.selectionModel()):
                    self.subtitle_table.clearSelection()
                    self.subtitle_table.setCurrentIndex(QModelIndex())
            return
        previous = self._selected_item
        self._selected_item = item
        self._syncing_selection = True
        try:
            if item.is_verification_region:
                self.subtitle_table.clearSelection()
                self.subtitle_table.setCurrentIndex(QModelIndex())
            else:
                self.locate_subtitle_at(item.start_ms, item.segment_id, row_hint=item.row_index)
        finally:
            self._syncing_selection = False
        self._update_inspector(
            item, keep_gap_text=bool(previous and previous.item_id == item.item_id and previous.raw_ref is item.raw_ref),
        )

    def _build_manual_row_item(self, row: int) -> Optional[ReviewQueueItem]:
        key = str(row + 1)
        seg = self.model._data.get(key)
        if not seg:
            return None
        start_ms = int(seg.get("start_time", 0))
        end_ms = int(seg.get("end_time", start_ms))
        dur_s = max(0, end_ms - start_ms) / 1000.0
        orig = (seg.get("original_subtitle") or "").strip()
        trans = (seg.get("translated_subtitle") or "").strip()
        n_chars = effective_char_count(orig)
        sid = str(seg.get("segment_id") or "")
        status = str(seg.get("review_status") or "")
        status_hint = "（已标为免译/拟声）" if status == "ignored" else ""
        return ReviewQueueItem(
            item_id=f"manual-row:{sid or key}",
            source="manual",
            category=CATEGORY_RECOGNITION,
            priority=PRIORITY_LOW,
            title=f"第 {row + 1} 行 · 手动选中复查 ({dur_s:.1f}s / {n_chars}字){status_hint}",
            plain_reason=(
                f"时长 {dur_s:.1f} 秒，原文 {n_chars} 字。"
                "试听觉得不是字幕上的意思？直接点下方「千问快听」，或一键删行 / 标为免译 / 标为待核对。"
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            row_index=row,
            segment_id=sid,
            official_text=orig,
            translated_text=trans,
        )

    def _on_subtitle_row_changed(self, current, _previous=None) -> None:
        if self._syncing_selection or current is None or not current.isValid():
            return
        row = current.row()
        if not (0 <= row < self.model.rowCount()):
            return
        vis_idx = next((idx for idx, it in enumerate(self._visible_items) if it.row_index == row), -1)
        if vis_idx >= 0:
            self.queue_table.blockSignals(True)
            try:
                self.queue_table.clearSelection()
                self.queue_table.setCurrentCell(vis_idx, self._queue_focus_column)
            finally:
                self.queue_table.blockSignals(False)
            item = self._visible_items[vis_idx]
            previous = self._selected_item
            self._selected_item = item
            self._update_inspector(
                item,
                keep_gap_text=bool(previous and previous.item_id == item.item_id and previous.raw_ref is item.raw_ref),
            )
            return
        hidden_item = next(
            (it for it in self._all_items if it.row_index == row and not it.is_dismissed),
            None,
        )
        if hidden_item is not None:
            self._selected_item = hidden_item
            self._update_inspector(hidden_item)
            return
        manual_item = self._build_manual_row_item(row)
        if manual_item is not None:
            self._selected_item = manual_item
            self._update_inspector(manual_item)

    def _surrounding_context(self, item: ReviewQueueItem, window: int = 2):
        context = comparison_context(self.model._data, item, window)
        return context["before"], context["after"]

    @staticmethod
    def _format_context_line(prefix: str, pair: Optional[Tuple[str, str]]) -> str:
        if not pair:
            return f"{prefix}：—"
        orig, trans = pair[0].strip(), pair[1].strip()
        if trans and orig:
            return f"{prefix}：{trans}  ｜  {orig}"
        return f"{prefix}：{trans or orig or '—'}"

    def _update_inspector(self, item: Optional[ReviewQueueItem], *, keep_gap_text: bool = False) -> None:
        self.batch_selection_panel.hide()
        self.single_inspector_widget.show()
        if item is None:
            self.detail_title_label.setText(self.tr("当前筛选下没有待核查项"))
            self.detail_reason_label.setText(
                self.tr("你可以直接点击上方字幕表任意一行试听/千问快听，或点「漏句复查」扫描空档，完成后确认导出。")
            )
            self.context_prev_label.setText(self.tr("前一句：—"))
            self.context_curr_label.setText(self.tr("当前项：—"))
            self.context_next_label.setText(self.tr("后一句：—"))
            self.gap_editor_row.hide()
            self.multipass_panel.hide()
            self.compare_box.show()
            self.compare_result_label.setText(
                self.tr("选中任意字幕行或核查项后，可点「千问快听」或「中文对比」辅助判断；核查清单支持 Ctrl / Shift 多选批量处理。")
            )
            for btn in (
                self.detail_audition_btn,
                self.detail_multipass_btn,
                self.detail_split_cue_btn,
                self.compare_chinese_btn,
                self.gap_add_translate_btn,
                self.gap_add_only_btn,
                self.detail_adopt_btn,
                self.detail_reject_btn,
                self.detail_clear_note_btn,
                self.detail_retranslate_btn,
                self.detail_dismiss_btn,
                self.detail_more_btn,
            ):
                btn.hide()
            return

        badge_prefix = "手动复查" if item.source == "manual" else PRIORITY_LABELS.get(item.priority, item.priority)
        other_alerts = self._other_active_row_alerts(item) if self._queue_filter in ("all", "high") else 0
        other_badge = f"  ·  同行另有 {other_alerts} 项独立提示" if other_alerts > 0 else ""
        self.detail_title_label.setText(
            f"[{badge_prefix}] {item.title}  ({_fmt_ms_short(item.start_ms)} – {_fmt_ms_short(item.end_ms)}){other_badge}"
        )
        advisory = self.workspace.agent_advisories.get(item.item_id)
        details = [f"建议{review_method(item)} · {item.plain_reason}"]
        row_seg = self._editable_item_row(item)
        if row_seg and row_seg.get("original_asr_text") and row_seg["original_asr_text"] != item.official_text:
            details.append(f"初识原文：{row_seg['original_asr_text']}")
        if row_seg and (self._multipass_cache or self._persisted_relisten_cache):
            resolved = self._resolve_multipass_for_row(item.row_index)
            if resolved and self._cache_status_for_row(item.row_index, resolved[0][-1])[0]:
                note = audio_observation(row_seg.get("original_subtitle"), resolved[1])
                if note:
                    details.append(note)
        if advisory:
            if advisory.get("suggestion", {}).get("kind") in ("split", "retime", "insert"):
                details.append(self.tr("可在更多操作中预览时间轴建议"))
            author = advisory.get("agent_name") or "Agent"
            action = advisory.get("action_label") or advisory.get("action", "")
            confidence = advisory.get("confidence_label") or "待核对"
            audio = " · 已听原声" if advisory.get("audio_listened") else ""
            details.append(f"{author} 建议{action}（{confidence}{audio}）")
            if advisory.get("new_original"):
                details.append(f"建议原文：{advisory['new_original']}")
            if advisory.get("new_translation"):
                details.append(f"建议译文：{advisory['new_translation']}")
            if advisory.get("reason") and advisory["reason"] != item.plain_reason:
                details.append(f"依据：{advisory['reason']}")
        self.detail_reason_label.setText("\n".join(details))

        context = comparison_context(self.model._data, item)
        before, after = context["before"], context["after"]
        self.context_prev_label.setText(self._format_context_line("前一句", before[-1] if before else None))
        self.context_next_label.setText(self._format_context_line("后一句", after[0] if after else None))

        curr_parts = []
        if item.translated_text:
            curr_parts.append(f"中文：{item.translated_text}")
        if item.official_text:
            curr_parts.append(f"原文：{item.official_text}")
        if item.candidate_a_text and item.candidate_a_text != item.official_text:
            curr_parts.append(f"{item.candidate_a_label or '候选 A'}：{item.candidate_a_text}")
        if item.candidate_b_text and item.candidate_b_text != item.official_text:
            curr_parts.append(f"{item.candidate_b_label or '候选 B'}：{item.candidate_b_text}")
        # ASR-only filters and dismissed translation cards can hide the proposal
        # while the row's adopt button is still available.
        proposal = (row_seg.get("corrected_text") or "").strip() if row_seg else ""
        if proposal and not item.candidate_b_is_correction:
            curr_parts.append(f"AI 校正建议原文：{proposal}")
        self.context_curr_label.setText("当前项：" + ("  ｜  ".join(curr_parts) if curr_parts else "（该时段暂无字幕原文）"))

        is_gap = item.source == "gap"
        has_row = row_seg is not None
        has_corr = bool(proposal)
        has_note = bool(row_seg and (row_seg.get("translation_note") or "").strip())
        is_ignored = bool(row_seg and row_seg.get("review_status") == "ignored")

        self.gap_editor_row.setVisible(is_gap)
        if is_gap:
            if not keep_gap_text:
                self.gap_text_edit.setText(item.official_text or item.candidate_a_text or item.candidate_b_text)
            self.gap_adopt_whisper_btn.setEnabled(bool(item.candidate_a_text))
            self.gap_adopt_whisper_btn.setToolTip(item.candidate_a_text or self.tr("Whisper 无候选"))
            self.gap_adopt_qwen_btn.setEnabled(bool(item.candidate_b_text))
            self.gap_adopt_qwen_btn.setToolTip(item.candidate_b_text or self.tr("Qwen3-ASR 无候选"))

        comparison_key = self._comparison_key(item, context)
        cached = self._compare_cache.get(item.item_id)
        cached_text = cached[1] if (cached is not None and cached[0] == comparison_key) else ""
        if not cached_text:
            persisted_text = self._persisted_compare_cache.get(self._persisted_compare_key(comparison_key), "")
            if persisted_text:
                cached_text = persisted_text
                self._compare_cache[item.item_id] = (comparison_key, persisted_text)
        if self._compare_request is not None and self._compare_request[:2] == (item.item_id, comparison_key):
            self.compare_result_label.setText(self.tr("正在结合前后中文语境分析两版差异，请稍候…"))
        elif cached_text:
            self.compare_result_label.setText(cached_text)
        else:
            has_two = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
            if has_two:
                self.compare_result_label.setText(
                    self.tr("检测到两版不同原文，点击「用中文对比」可结合前后中文剧情查看两版大概意思与倾向建议。")
                )
            elif item.official_text or item.candidate_a_text or item.candidate_b_text:
                self.compare_result_label.setText(
                    self.tr("一听就不对？点「千问快听」获取新候选，或点「看中文意思」。")
                )
            else:
                self.compare_result_label.setText(
                    self.tr("当前项暂无候选原文，可先点「试听此段」确认是否有人声。")
                )

        has_any_text = bool(item.candidate_a_text or item.candidate_b_text or
                            (item.official_text and not item.is_verification_region))
        has_pair = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
        self.compare_chinese_btn.setText(
            self.tr("中文对比") if has_pair else self.tr("看中文意思")
        )
        # Contextual primary buttons (3-5 focused actions) + secondary actions in "更多" dropdown
        show_multipass_primary = (has_row and not has_corr) or bool(item.live_region_rows(self.model._data))
        show_compare_primary = has_any_text and (has_pair or is_gap or not has_note)

        self.detail_audition_btn.setVisible(True)
        self.gap_add_translate_btn.setVisible(is_gap)
        self.gap_add_only_btn.setVisible(is_gap)
        self.detail_adopt_btn.setVisible(has_corr)
        self.detail_reject_btn.setVisible(has_corr)
        self.detail_clear_note_btn.setVisible(has_note)
        row_dur_ms = (
            max(0, int(row_seg.get("end_time", 0)) - int(row_seg.get("start_time", 0)))
            if row_seg is not None
            else 0
        )
        needs_split_hint = bool(
            has_row
            and (
                row_dur_ms >= 4500
                or (row_dur_ms >= 3000 and any(tok in f"{item.title} {item.plain_reason}" for tok in ("长段", "拆", "切分")))
                or (row_dur_ms >= 3500 and advisory and advisory.get("action") == "needs_human")
            )
        )
        self.detail_multipass_btn.setText(self.tr("逐行重听区间") if item.region_members else self.tr("千问快听"))
        self.detail_multipass_btn.setVisible(show_multipass_primary)
        self.detail_split_cue_btn.setVisible(needs_split_hint)
        self.compare_chinese_btn.setVisible(show_compare_primary)
        self.detail_retranslate_btn.setVisible(has_row)
        self.detail_dismiss_btn.setVisible(item.source != "manual")
        self.detail_dismiss_btn.setToolTip(
            self.tr("仅忽略当前主提示；同行其余独立提示会保留并继续显示")
            if other_alerts > 0
            else self.tr("忽略当前提示（保持现状）")
        )

        self._rebuild_detail_more_menu(
            item=item,
            has_row=has_row,
            has_any_text=has_any_text,
            is_ignored=is_ignored,
            show_multipass_primary=show_multipass_primary,
            show_compare_primary=show_compare_primary,
            can_adopt_advisory=bool(advisory and advisory["adoptable"]),
            can_unlock_advisory=bool(advisory and not advisory["adoptable"] and advisory.get("can_unlock_adopt")),
        )
        self._render_multipass_panel(item, row_seg)
        has_active_compare = (
            (self._compare_request is not None and self._compare_request[:2] == (item.item_id, comparison_key))
            or bool(cached_text)
        )
        self.compare_box.setVisible(has_active_compare or self.multipass_panel.isHidden())

    def _rebuild_detail_more_menu(
        self,
        *,
        item: ReviewQueueItem,
        has_row: bool,
        has_any_text: bool,
        is_ignored: bool,
        show_multipass_primary: bool,
        show_compare_primary: bool,
        can_adopt_advisory: bool,
        can_unlock_advisory: bool = False,
    ) -> None:
        menu = self._detail_more_menu
        menu.clear()
        # RoundMenu.clear removes actions, but addSeparator inserts plain view items.
        menu.view.clear()
        added = 0
        if item.item_id.startswith("delivery_sample:"):
            from app.core.subtitle_processor.review_detection import audit_key
            key = audit_key(self.model._data[str(item.row_index + 1)], self.workspace.effective_target_language())
            for status, label in (("missed", "抽查发现问题，加入高优先"), ("clean", "抽查未发现问题")):
                mark = Action(text=self.tr(label))
                mark.triggered.connect(lambda checked=False, s=status: self._mark_audit(item, key, s))
                menu.addAction(mark)
                added += 1
        for idx in item.related_rows[:20]:
            locate = Action(FIF.LINK, self.tr(f"查看关联第 {idx+1} 行"))
            locate.triggered.connect(lambda checked=False, row=idx: self._locate_related_row(item, row))
            menu.addAction(locate)
            added += 1
        adv = self.workspace.agent_advisories.get(item.item_id, {})
        if adv.get("suggestion", {}).get("kind") in ("split", "retime", "insert"):
            preview = Action(FIF.CUT, self.tr("预览时间轴建议"), menu)
            preview.triggered.connect(lambda: self._preview_timed_advice(item.item_id))
            menu.addAction(preview)
            added += 1
        if item.region_members:
            for idx in item.live_region_rows(self.model._data, include_frozen=True):
                locate = Action(FIF.LINK, self.tr(f"定位到第 {idx + 1} 行"))
                locate.triggered.connect(lambda checked=False, row=idx: self._locate_region_member(item, row))
                menu.addAction(locate)
                added += 1
        if can_adopt_advisory:
            adopt = Action(FIF.ACCEPT, self.tr("采纳核查建议"))
            adopt.triggered.connect(self._adopt_selected_agent_advisory)
            menu.addAction(adopt)
            added += 1
        elif can_unlock_advisory:
            adopt_prot = Action(FIF.ACCEPT, self.tr("确认覆盖受保护行并采纳建议"))
            adopt_prot.triggered.connect(lambda _checked=False: self._adopt_selected_agent_advisory(allow_protected=True))
            menu.addAction(adopt_prot)
            added += 1
        if has_row and not show_multipass_primary:
            mp_act = Action(FIF.MICROPHONE, self.tr("千问快听此行"))
            mp_act.triggered.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=False))
            menu.addAction(mp_act)
            added += 1
        if has_row:
            deep_act = Action(FIF.HEADPHONE, self.tr("深度补听（Whisper 扩窗）"))
            deep_act.triggered.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=True))
            menu.addAction(deep_act)
            added += 1
            if item.end_ms - item.start_ms >= 2500:
                split_act = Action(FIF.CUT, self.tr("智能拆句（按停顿自动拆行）"))
                split_act.triggered.connect(self.start_auto_split_selected_cue)
                menu.addAction(split_act)
                added += 1
        if has_any_text and not show_compare_primary:
            cmp_act = Action(FIF.LANGUAGE, self.compare_chinese_btn.text())
            cmp_act.triggered.connect(self.compare_selected_item_in_chinese)
            menu.addAction(cmp_act)
            added += 1
        if has_row and self.model.rowCount() > 1:
            nb_act = Action(FIF.LINK, self.tr("连邻行一起重听"))
            nb_act.triggered.connect(self._retranscribe_neighbor_rows)
            menu.addAction(nb_act)
            added += 1
        if has_row:
            if added:
                menu.addSeparator()
            self._add_reopen_action(menu, [item.row_index])
            if not is_ignored:
                ign_act = Action(FIF.MUTE, self.tr("标为免译/拟声"))
                ign_act.triggered.connect(self._ignore_selected_item_row)
                menu.addAction(ign_act)
                added += 1
            flag_act = Action(FIF.FLAG, self.tr("标为待核对"))
            flag_act.triggered.connect(self._flag_selected_item_row)
            menu.addAction(flag_act)
            added += 1
            menu.addSeparator()
            del_act = Action(FIF.DELETE, self.tr("删掉此行（幻觉/无人声）"))
            del_act.triggered.connect(self._delete_selected_item_row)
            menu.addAction(del_act)
            added += 1
        self.detail_more_btn.setVisible(added > 0)

    def _locate_related_row(self, item, row):
        if self._selected_item is not item or row not in item.related_rows:
            return
        target = self.model._data.get(str(row + 1))
        if target:
            self._set_subtitle_table_visible(True)
            self.locate_subtitle_at(target["start_time"], row_hint=row)

    def _mark_audit(self, item, expected, status):
        from app.core.subtitle_processor.review_detection import audit_key
        if self.is_processing or self._selected_item is not item:
            return
        self._commit_subtitle_editor()
        row = self.model._data.get(str(item.row_index + 1))
        if row and audit_key(row, self.workspace.effective_target_language()) == expected:
            self.workspace.review_audit[expected] = status
            self.workspace.review_metadata_dirty = True
            self._refresh_queue()

    def _locate_region_member(self, item, row):
        if self._selected_item is not item or row not in item.live_region_rows(self.model._data, include_frozen=True):
            return
        self._set_subtitle_table_visible(True)
        self.locate_subtitle_at(item.start_ms, row_hint=row)

    def show_queue_context_menu(self, pos) -> None:
        if self.is_processing:
            return
        items = self._selected_queue_items()
        if not items:
            return
        rows = self._editable_rows_from_items(items)
        corr_rows = [
            r for r in rows
            if (self.model._data.get(str(r + 1), {}).get("corrected_text") or "").strip()
        ]
        note_rows = [
            r for r in rows
            if (self.model._data.get(str(r + 1), {}).get("translation_note") or "").strip()
        ]
        dismissable = [item for item in items if item.source != "manual"]
        multi = len(items) > 1
        suffix = f" ({len(rows)})" if multi and rows else ""

        menu = RoundMenu(parent=self)
        if len(items) == 1:
            aud_act = Action(FIF.VOLUME, self.tr("试听此段"))
            aud_act.triggered.connect(self._audition_selected_item)
            menu.addAction(aud_act)
            selected = items[0]
            if selected.row_index >= 0 and self.workspace.subtitle_path:
                web_action = Action(FIF.LINK, self.tr("带本片背景联网核查该词…"))
                web_action.triggered.connect(lambda: self._research_term_from_row(selected.row_index))
                menu.addAction(web_action)
            payload = [(it.row_index, "", it.start_ms, it.end_ms, "") for it in self._all_items
                       if it.row_index >= 0 and not it.is_dismissed]
            for group in group_relisten_rows(set(payload)):
                if len(group) > 1 and any(row[0] == selected.row_index for row in group):
                    group_act = Action(FIF.VOLUME, self.tr("试听相邻疑点"))
                    group_act.triggered.connect(lambda _, a=group[0][2], b=max(row[3] for row in group): self.audition_span(a, b))
                    menu.addAction(group_act)
                    break
            menu.addSeparator()

        if corr_rows:
            adopt_act = Action(
                FIF.ACCEPT,
                self.tr(f"采用校正原文 ({len(corr_rows)})") if multi else self.tr("采用校正原文"),
            )
            adopt_act.triggered.connect(self.adopt_selected_queue_corrections)
            menu.addAction(adopt_act)

            reject_act = Action(
                FIF.CANCEL,
                self.tr(f"拒绝校正原文 ({len(corr_rows)})") if multi else self.tr("拒绝校正原文"),
            )
            reject_act.triggered.connect(self.reject_selected_queue_corrections)
            menu.addAction(reject_act)

        if note_rows:
            clear_act = Action(
                FIF.CHECKBOX,
                self.tr(f"标记为已复核 ({len(note_rows)})") if multi else self.tr("标记为已复核"),
            )
            clear_act.triggered.connect(self.clear_selected_queue_notes)
            menu.addAction(clear_act)

        if rows:
            rt_act = Action(FIF.SYNC, self.tr("重新翻译选中行") + suffix)
            rt_act.triggered.connect(self.retranslate_selected_queue_items)
            menu.addAction(rt_act)

            mp_act = Action(FIF.MICROPHONE, self.tr("千问快听选中项") + suffix)
            mp_act.triggered.connect(self.retranscribe_selected_queue_items)
            menu.addAction(mp_act)

            menu.addSeparator()

            ign_act = Action(FIF.MUTE, self.tr("标为免译/拟声") + suffix)
            ign_act.triggered.connect(self.ignore_selected_queue_items)
            menu.addAction(ign_act)

            del_act = Action(FIF.DELETE, self.tr("删除选中字幕行") + suffix)
            del_act.triggered.connect(self.delete_selected_queue_items)
            menu.addAction(del_act)

        if dismissable:
            menu.addSeparator()
            dis_act = Action(
                FIF.CLOSE,
                self.tr(f"忽略 / 保持现状 ({len(dismissable)})") if multi else self.tr("忽略 / 保持现状"),
            )
            dis_act.triggered.connect(self.dismiss_selected_queue_items)
            menu.addAction(dis_act)

        if len(self._visible_items) >= 2:
            menu.addSeparator()
            all_act = Action(FIF.CHECKBOX, self.tr("全选当前清单"))
            all_act.triggered.connect(self.queue_table.selectAll)
            menu.addAction(all_act)

        menu.exec(self.queue_table.viewport().mapToGlobal(pos))

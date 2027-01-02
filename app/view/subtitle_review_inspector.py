# -*- coding: utf-8 -*-
"""Review queue presentation, workflow guide, inspector details, and queue context menu for SubtitleReviewInterface."""

from __future__ import annotations

from typing import List, Optional, Sequence, TYPE_CHECKING, Tuple

from PyQt5.QtCore import QItemSelectionModel, QModelIndex, QObject, QSignalBlocker
from PyQt5.QtGui import QBrush
from PyQt5.QtWidgets import QTableWidgetItem
from qfluentwidgets import Action, FluentIcon as FIF, RoundMenu

from app.common.config import cfg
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
    PRIORITY_LOW,
    ReviewQueueItem,
    comparison_context,
    effective_char_count,
)
from app.core.subtitle_processor.review_policy import (
    REVIEW_TIER_LABELS,
    classify_review_tier,
    TIER_INFO,
    TIER_MUST_FIX,
    TIER_SUGGEST_REVIEW,
    deduplicate_row_alerts,
    filter_review_items,
    review_method,
    summarize_review_tiers,
)


_TIER_TONES = {
    TIER_MUST_FIX: "danger",
    TIER_SUGGEST_REVIEW: "warning",
    TIER_INFO: "success",
}

if TYPE_CHECKING:
    from app.application.review_queue_index import ReviewQueueIndex
    from app.view.subtitle_review_actions import SubtitleRowActions
    from app.view.subtitle_review_relisten import RelistenController
    from app.view.subtitle_review_agent import AgentReviewController
    from app.view.subtitle_review_interface import SubtitleReviewInterface


class ReviewInspector(QObject):
    """Queue filtering/population, workflow guide, inspector rendering, and queue menu."""

    def __init__(
        self, view: SubtitleReviewInterface, *,
        queue_index: ReviewQueueIndex,
        row_actions: SubtitleRowActions,
        relisten: RelistenController,
        agent: AgentReviewController,
    ):
        super().__init__(view)
        self.view = view
        self.queue_index = queue_index
        self.row_actions = row_actions
        self.relisten = relisten
        self.agent = agent
        self.review_service = view.review_service
        self.workspace = view.workspace
        self.model = view.model
        self.queue_render_keys = []
        self.syncing_selection = False
        self.merged_repetition_dismissals = {}

    def prepare_delivery_menu(self):
        self.view._commit_subtitle_editor()
        summary, groups = delivery_groups(self.view)
        menu = self.view.delivery_menu
        menu.clear()
        menu.view.clear()
        coverage = Action(text=self.view.tr(f"体检 {summary.covered}/{summary.total} 行 · 原文未核实 {len(summary.unverified)} 行"))
        coverage.setEnabled(False)
        menu.addAction(coverage)
        for mode, label in DELIVERY_FILTERS.items():
            if groups[mode]:
                action = Action(text=self.view.tr(f"{label} ({len(groups[mode])})"))
                action.triggered.connect(lambda checked=False, key=mode: self.view._set_queue_filter(key))
                menu.addAction(action)
        if not any(groups.values()):
            done = Action(text=self.view.tr("当前没有待核查项"))
            done.setEnabled(False)
            menu.addAction(done)
        if self.workspace.review_audit:
            counts = self.workspace.review_audit
            misses = sum(v == "missed" for v in counts.values())
            stats = Action(text=self.view.tr(f"累计抽查 {len(counts)} 次 · 人工发现问题 {misses} 次"))
            stats.setEnabled(False)
            menu.addAction(stats)
        if groups["delivery_translation"]:
            menu.addSeparator()
            translate = Action(FIF.LANGUAGE, self.view.tr("补翻缺译及过期行"))
            translate.setEnabled(not self.view.is_processing)
            translate.triggered.connect(self.translate_delivery_rows)
            menu.addAction(translate)

    def translate_delivery_rows(self):
        self.view._commit_subtitle_editor()
        _, groups = delivery_groups(self.view, "delivery_translation")
        self.view.retranslate_selected_rows([it.row_index for it in groups["delivery_translation"]])

    def refresh_workflow_guide(
        self, *, semantic_count: int = 0, unlockable_count: int = 0, untranslated_count: int = 0,
        incomplete: bool = False, pending_high: int = 0,
    ) -> None:
        if not hasattr(self.view, "workflow_guide_bar"):
            return
        if self.model.rowCount() == 0:
            self.view.guide_step1_label.setText(self.view.tr("① 源文清理：请先加载字幕"))
            self.view.guide_ignore_vocals_btn.hide()
            self.view.guide_jump_overlong_btn.hide()
            self.view.guide_step2_label.setText(self.view.tr("② 核查疑点：可逐条试听或批量重听"))
            self.view.delivery_filter.setText(self.view.tr("③ 交付概况"))
            self.view.delivery_filter.setEnabled(False)
            return

        vocal_rows = self.row_actions.vocal_loop_rows()
        overlong_rows = self.relisten.overlong_rows()
        overlong_cnt = len(overlong_rows)
        step1_parts = []
        if vocal_rows:
            step1_parts.append(f"{len(vocal_rows)} 拟声")
        if overlong_cnt:
            step1_parts.append(f"{overlong_cnt} 超长段")
        self.view.guide_step1_label.setText(
            self.view.tr(f"① 源文清理：{' · '.join(step1_parts)}") if step1_parts else self.view.tr("① 源文清理：已就绪 ✓")
        )
        self.view.guide_ignore_vocals_btn.setVisible(bool(vocal_rows))
        if vocal_rows:
            self.view.guide_ignore_vocals_btn.setText(self.view.tr(f"免译拟声 ({len(vocal_rows)})"))
        self.view.guide_jump_overlong_btn.setVisible(bool(overlong_cnt))
        if overlong_cnt:
            self.view.guide_jump_overlong_btn.setText(self.view.tr(f"定位超长段 ({overlong_cnt})"))

        has_scan = self.workspace.semantic_report is not None
        if unlockable_count > 0:
            self.view.guide_step2_label.setText(
                self.view.tr(f"② 核查疑点：{unlockable_count} 条受保护行高把握建议，可逐条确认或解锁采纳")
            )
        elif self.workspace.agent_advisories:
            pending = self.workspace.agent_advisories.values()
            human = sum(adv.get("action") == "needs_human" for adv in pending)
            self.view.guide_step2_label.setText(
                self.view.tr(f"② 核查疑点 · 人工核查 {human} 项 · 待确认建议 {len(pending) - human} 项")
            )
        elif semantic_count:
            self.view.guide_step2_label.setText(
                self.view.tr(f"② 语义疑点 {semantic_count} 项 · 可逐条核查，原声存疑时用「批量重听」")
            )
        elif incomplete:
            self.view.guide_step2_label.setText(self.view.tr("② 语义体检未覆盖全片，可继续体检或手动核查"))
        elif pending_high:
            self.view.guide_step2_label.setText(self.view.tr(f"② 高优先 {pending_high} 项 · 可逐条核查或批量重听"))
        elif has_scan:
            self.view.guide_step2_label.setText(self.view.tr("② 语义疑点已处理 ✓"))
        else:
            self.view.guide_step2_label.setText(self.view.tr("② 可直接核查清单，也可用「AI 语义体检」查找疑点"))

        self.view.delivery_filter.setEnabled(True)
        status = DELIVERY_FILTERS.get(self.view._queue_filter)
        if not status:
            status = "交付概况"
            if untranslated_count:
                status = f"交付 · 未译 {untranslated_count} 行"
            elif pending_high:
                status = f"交付 · 高优先 {pending_high} 项"
        self.view.delivery_filter.setText(self.view.tr(f"③ {status}"))

    def translation_alerts(self):
        # Filter before merging so a higher-priority ASR card cannot hide a proposal.
        return deduplicate_row_alerts(
            [it for it in self.view._all_items if it.category == CATEGORY_TRANSLATION], self.model._data
        )

    def filtered_items(self, display_items: Sequence[ReviewQueueItem]) -> List[ReviewQueueItem]:
        return filter_review_items(
            display_items, self.view._queue_filter,
            high_only=self.view.high_priority_only_checkbox.isChecked(),
            hide_low=self.view.hide_low_risk_checkbox.isChecked(),
            hide_dismissed=self.view.hide_dismissed_checkbox.isChecked(),
            fold_secondary=self.view.fold_secondary_asr_action.isChecked(),
            fold_acoustic_gaps=self.view.fold_acoustic_gaps_action.isChecked(),
        )

    def populate_queue_table(self, *, preserve_selection=False, counts=None, complete=None) -> None:
        selected = {it.item_id for it in self.view._selected_queue_items()} if preserve_selection else set()
        scroll = self.view.queue_table.verticalScrollBar().value()
        has_scan = self.workspace.semantic_report is not None
        if not has_scan and self.view._queue_filter == "semantic":
            self.view._queue_filter = "all"
            self.view.filter_all_btn.setChecked(True)
            self.view.filter_semantic_btn.setChecked(False)
        dedup_items, dedup_dismissals = deduplicate_row_alerts(self.view._all_items, self.model._data)
        translation_items, translation_dismissals = self.translation_alerts()
        raw_items, rep_map = self.queue_index.merge_repetitions(self.view._all_items)
        if self.view._queue_filter in ("all", "high"):
            display_items = dedup_items
            self.merged_repetition_dismissals = dedup_dismissals
        elif self.view._queue_filter == "translation":
            display_items = translation_items
            self.merged_repetition_dismissals = translation_dismissals
        else:
            display_items = raw_items
            self.merged_repetition_dismissals = {k: (v,) for k, v in rep_map.items()}
        active_items = [it for it in dedup_items if not it.is_dismissed]
        raw_active = [it for it in raw_items if not it.is_dismissed]
        semantic_count = sum(it.source == "semantic" for it in raw_active)
        incomplete = self.view._semantic_incomplete()
        can_export = semantic_count > 0 or incomplete or any(it.priority == PRIORITY_HIGH for it in raw_active)
        self.view.semantic_export_action.setEnabled(can_export)
        self.view.resume_local_action.setEnabled(bool(self.workspace.pending_audio_review))
        self.view.semantic_cli_action.setEnabled(can_export)
        unlockable_count = len(self.agent.unlockable_agent_advisory_ids())
        self.view.unlock_protected_advisories_btn.setVisible(unlockable_count > 0)
        if unlockable_count > 0:
            self.view.unlock_protected_advisories_btn.setText(self.view.tr(f"解锁采纳受保护建议 ({unlockable_count})"))
        high_cnt = sum(it.priority == PRIORITY_HIGH for it in active_items)
        self.refresh_workflow_guide(
            semantic_count=semantic_count,
            unlockable_count=unlockable_count,
            incomplete=incomplete,
            pending_high=high_cnt,
            untranslated_count=(counts if counts is not None else self.model.review_counts()).get("untranslated", 0),
        )
        self.view.filter_semantic_btn.setText(self.view.tr(f"语义疑点 ({semantic_count})"))
        self.view.filter_semantic_btn.setVisible(has_scan)
        tr_cnt = sum(not it.is_dismissed for it in translation_items)
        miss_cnt = sum(1 for it in raw_active if it.category == CATEGORY_MISSING)
        asr_cnt = sum(1 for it in raw_active if it.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT))
        low_folded = sum(1 for it in active_items if it.is_low_risk)

        self.view.filter_all_btn.setText(self.view.tr(f"全部 ({len(active_items)})"))
        self.view.filter_high_btn.setText(self.view.tr(f"高优先必看 ({high_cnt})"))
        self.view.filter_translation_btn.setText(self.view.tr(f"译文与校正 ({tr_cnt})"))
        self.view.filter_missing_btn.setText(self.view.tr(f"漏句候选 ({miss_cnt})"))
        acoustic_count = sum(1 for it in raw_active if it.acoustic_gap)
        self.view.filter_missing_btn.setToolTip(self.view.tr(
            f"其中 {acoustic_count} 项仅有声学信号，尚未复听。取消隐藏低风险可查看短空档和轻声。"
        ))
        self.view.filter_asr_btn.setText(self.view.tr(f"ASR 异常 ({asr_cnt})"))

        prev_item = self.view._selected_item
        prev_id = prev_item.item_id if prev_item else ""
        prev_visual_row = self.view.queue_table.currentRow()
        prev_manual_row = (
            prev_item.row_index
            if prev_item is not None and prev_item.item_id.startswith("manual-row:")
            else -1
        )
        delivery = self.view._queue_filter in DELIVERY_FILTERS
        if delivery:
            _, groups = delivery_groups(self.view, self.view._queue_filter, complete=complete)
            items = groups[self.view._queue_filter]
        else:
            items = self.filtered_items(display_items)
        for control in (self.view.high_priority_only_checkbox, self.view.hide_low_risk_checkbox, self.view.hide_dismissed_checkbox):
            control.setEnabled(not delivery)
        self.view._visible_items = items
        vis_high_cnt = sum(1 for it in items if it.priority == PRIORITY_HIGH)
        high_only = self.view.high_priority_only_checkbox.isChecked()
        filter_labels = {
            "all": "全部",
            "high": "高优先必看",
            "translation": "译文与校正",
            "semantic": "语义疑点",
            "missing": "漏句候选",
            "asr": "ASR 异常",
        }

        if self.model.rowCount() == 0:
            self.view.queue_summary_label.setText(self.view.tr("待核查清单 · 请先加载字幕"))
        elif delivery:
            label = DELIVERY_FILTERS[self.view._queue_filter]
            self.view.queue_summary_label.setText(self.view.tr(f"{label} · {len(items)} 项，点「全部」返回"))
        elif self.view._queue_filter != "all" or high_only:
            fname = filter_labels.get(self.view._queue_filter, "当前筛选")
            if high_only and self.view._queue_filter != "high":
                self.view.queue_summary_label.setText(
                    self.view.tr(f"{fname} · 仅高优先：共 {len(items)} 项（支持全选或点顶部「批量重听」）")
                )
            elif self.view._queue_filter == "high":
                self.view.queue_summary_label.setText(
                    self.view.tr(f"高优先必看：共 {len(items)} 项（点击条目自动定位主表并展示中文语境）")
                )
            else:
                self.view.queue_summary_label.setText(
                    self.view.tr(f"{fname}：显示 {len(items)} 项（其中高优先 {vis_high_cnt} 项 · 支持多选或「仅看高优先」）")
                )
        elif active_items:
            fold_hint = f" · 已折叠 {low_folded} 项低风险" if (low_folded and self.view.hide_low_risk_checkbox.isChecked()) else ""
            if acoustic_count and self.view.fold_acoustic_gaps_action.isChecked():
                fold_hint += " · 未复听空档见「漏句候选」"
            tier_counts = summarize_review_tiers(active_items)
            tier_hint = (
                f"（必看 {tier_counts[TIER_MUST_FIX]} · 建议 {tier_counts[TIER_SUGGEST_REVIEW]} · 参考 {tier_counts[TIER_INFO]}）"
            )
            self.view.queue_summary_label.setText(
                self.view.tr(f"待核查 {len(active_items)} 项 {tier_hint}{fold_hint}")
            )
        else:
            self.view.queue_summary_label.setText(
                self.view.tr("当前未发现待处理异常，可点击上方「漏句复查」扫描空档或直接确认合成")
            )

        self.view.select_high_queue_btn.setVisible(0 < vis_high_cnt < len(items))
        self.view.select_high_queue_btn.setText(self.view.tr(f"选高优先 ({vis_high_cnt})"))
        self.view.select_all_queue_btn.setVisible(len(items) >= 2 and self.view._queue_filter != "delivery_history")
        self.view.select_all_queue_btn.setText(self.view.tr("全选"))
        target, self.queue_render_keys = render_queue_rows(
            self.view.queue_table, items, self.queue_render_keys, prev_id=prev_id,
            prev_visual_row=prev_visual_row, prev_manual_row=prev_manual_row,
            focus_column=self.view._queue_focus_column, apply_colors=self.apply_priority_colors,
        )

        if len(selected) > 1:
            remaining = [i for i, item in enumerate(items) if item.item_id in selected]
            if remaining:
                selection = self.view.queue_table.selectionModel()
                with QSignalBlocker(self.view.queue_table):
                    selection.clearSelection()
                    for i in remaining:
                        selection.select(self.view.queue_table.model().index(i, 0),
                                         QItemSelectionModel.Select | QItemSelectionModel.Rows)
                    selection.setCurrentIndex(self.view.queue_table.model().index(
                        target if target in remaining else remaining[0], self.view._queue_focus_column),
                        QItemSelectionModel.NoUpdate)
                    self.view.queue_table.verticalScrollBar().setValue(scroll)
                self.on_queue_selection_changed()
                return
        if prev_manual_row >= 0:
            promoted_row = next(
                (r for r, it in enumerate(items) if it.row_index == prev_manual_row),
                -1,
            )
            if promoted_row >= 0:
                self.view.queue_table.blockSignals(True)
                try:
                    self.view.queue_table.setCurrentCell(promoted_row, self.view._queue_focus_column)
                finally:
                    self.view.queue_table.blockSignals(False)
                self.on_queue_row_selected(promoted_row)
            else:
                refreshed_manual = self.build_manual_row_item(prev_manual_row)
                if refreshed_manual is not None:
                    self.view._selected_item = refreshed_manual
                    self.view._update_inspector(refreshed_manual)
                elif items:
                    self.on_queue_row_selected(target)
                else:
                    self.view._selected_item = None
                    self.view._update_inspector(None)
        elif items:
            self.on_queue_row_selected(target)
        else:
            self.view._selected_item = None
            self.view._update_inspector(None)

    @staticmethod
    def apply_priority_colors(cell: QTableWidgetItem, tier: str) -> None:
        palette = DesignTokens.semantic(_TIER_TONES.get(tier, "neutral"))
        cell.setForeground(QBrush(palette["text"]))
        cell.setBackground(QBrush(palette["bg"]))

    def selected_queue_rows(self) -> List[int]:
        return sorted(
            {
                idx.row()
                for idx in self.view.queue_table.selectedIndexes()
                if 0 <= idx.row() < len(self.view._visible_items)
            }
        )

    def selected_queue_items(self) -> List[ReviewQueueItem]:
        if self.view._queue_filter == "delivery_history":
            return []
        return [self.view._visible_items[r] for r in self.selected_queue_rows()]

    def select_high_priority_queue_items(self) -> None:
        high_rows = [
            r for r, item in enumerate(self.view._visible_items)
            if item.priority == PRIORITY_HIGH
        ]
        if not high_rows:
            return
        sel_model = self.view.queue_table.selectionModel()
        if sel_model is None:
            return
        self.view.queue_table.blockSignals(True)
        try:
            sel_model.clearSelection()
            for r in high_rows:
                idx = self.view.queue_table.model().index(r, 0)
                sel_model.select(idx, QItemSelectionModel.Select | QItemSelectionModel.Rows)
            sel_model.setCurrentIndex(
                self.view.queue_table.model().index(high_rows[0], 0),
                QItemSelectionModel.NoUpdate,
            )
        finally:
            self.view.queue_table.blockSignals(False)
        self.on_queue_selection_changed()

    def toggle_select_all_queue(self) -> None:
        if not self.view._visible_items:
            return
        if len(self.selected_queue_rows()) == len(self.view._visible_items):
            self.clear_queue_multi_selection()
        else:
            self.view.queue_table.selectAll()

    def clear_queue_multi_selection(self) -> None:
        if not self.view._visible_items:
            return
        cur = self.view.queue_table.currentRow()
        target = cur if 0 <= cur < len(self.view._visible_items) else 0
        self.view.queue_table.clearSelection()
        self.view.queue_table.setCurrentCell(target, self.view._queue_focus_column)
        self.on_queue_row_selected(target)

    def on_queue_current_cell_changed(self, row: int, *_args) -> None:
        selected_rows = self.selected_queue_rows()
        if len(selected_rows) >= 2:
            self.update_batch_inspector([self.view._visible_items[r] for r in selected_rows])
            return
        if 0 <= row < len(self.view._visible_items):
            self.on_queue_row_selected(row)

    def on_queue_selection_changed(self) -> None:
        if self.view._queue_filter == "delivery_history":
            self.on_queue_row_selected(self.view.queue_table.currentRow())
            return
        selected_rows = self.selected_queue_rows()
        if self.view._visible_items:
            all_selected = len(selected_rows) == len(self.view._visible_items) and len(self.view._visible_items) >= 2
            self.view.select_all_queue_btn.setText(self.view.tr("取消全选") if all_selected else self.view.tr("全选"))
        if len(selected_rows) >= 2:
            items = [self.view._visible_items[r] for r in selected_rows]
            cur = self.view.queue_table.currentRow()
            self.view._selected_item = self.view._visible_items[cur] if cur in selected_rows else items[0]
            self.update_batch_inspector(items)
        elif len(selected_rows) == 1:
            self.on_queue_row_selected(selected_rows[0])
        else:
            cur = self.view.queue_table.currentRow()
            if 0 <= cur < len(self.view._visible_items):
                self.on_queue_row_selected(cur)
            elif self.view._selected_item is None or self.view._selected_item.source != "manual":
                self.view._selected_item = None
                self.view._update_inspector(None)

    def update_batch_inspector(self, items: Sequence[ReviewQueueItem]) -> None:
        self.view.single_inspector_widget.hide()
        self.view.batch_selection_panel.show()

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
            row_seg = self.review_service.editable_item_row(item)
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

        self.view.batch_title_label.setText(self.view.tr(f"已选中 {len(items)} 项核查记录"))
        parts = []
        if corr_rows:
            parts.append(f"{len(corr_rows)} 条有校正原文")
        if note_rows:
            parts.append(f"{len(note_rows)} 条需复核译文")
        if editable_rows:
            parts.append(f"共涉及 {len(editable_rows)} 行字幕")
        if gap_cnt:
            parts.append(f"{gap_cnt} 条漏句候选")
        self.view.batch_summary_label.setText(" · ".join(parts) or self.view.tr("可直接对选中项执行下方批量操作"))

        self.view.batch_adopt_btn.setText(self.view.tr(f"批量采用校正 ({len(corr_rows)})"))
        self.view.batch_adopt_btn.setVisible(bool(corr_rows))
        self.view.batch_reject_btn.setText(self.view.tr(f"批量拒绝校正 ({len(corr_rows)})"))
        self.view.batch_reject_btn.setVisible(bool(corr_rows))
        self.view.batch_clear_note_btn.setText(self.view.tr(f"批量标记已复核 ({len(note_rows)})"))
        self.view.batch_clear_note_btn.setVisible(bool(note_rows))
        self.view.batch_retranslate_btn.setText(self.view.tr(f"批量重译 ({len(editable_rows)})"))
        self.view.batch_retranslate_btn.setVisible(bool(editable_rows))
        self.view.batch_relisten_queue_btn.setText(self.view.tr(f"批量重听 ({len(editable_rows)})"))
        self.view.batch_relisten_queue_btn.setVisible(bool(editable_rows))
        self.view.batch_ignore_btn.setText(self.view.tr(f"批量标为免译 ({len(editable_rows)})"))
        self.view.batch_ignore_btn.setVisible(bool(editable_rows))
        self.view.batch_dismiss_btn.setText(self.view.tr(f"批量忽略 ({dismissable_cnt})"))
        self.view.batch_dismiss_btn.setVisible(dismissable_cnt > 0)
        self.view.batch_delete_btn.setText(self.view.tr(f"批量删除行 ({len(editable_rows)})"))
        self.view.batch_delete_btn.setVisible(bool(editable_rows))

        preview_lines = []
        for item in items[:6]:
            snippet = item.preview_text(compact=True)
            if len(snippet) > 48:
                snippet = snippet[:45] + "…"
            preview_lines.append(f"• [{_fmt_ms_short(item.start_ms)}] {item.title}" + (f"：{snippet}" if snippet else ""))
        if len(items) > 6:
            preview_lines.append(self.view.tr(f"……其余 {len(items) - 6} 项"))
        self.view.batch_preview_label.setText("\n".join(preview_lines))

    def on_queue_row_selected(self, row: int) -> None:
        if not (0 <= row < len(self.view._visible_items)):
            self.view._selected_item = None
            self.view._update_inspector(None)
            return
        item = self.view._visible_items[row]
        if item.source == "receipt":
            self.view._selected_item = None
            self.view._update_inspector(None)
            self.view.detail_title_label.setText(item.title)
            self.view.detail_reason_label.setText(item.plain_reason)
            self.view.compare_result_label.setText(self.view.tr("历史记录仅供查看。点「全部」返回当前核查清单。"))
            if item.segment_id:
                self.syncing_selection = True
                try:
                    self.row_actions.locate_subtitle_at(item.start_ms, item.segment_id)
                finally:
                    self.syncing_selection = False
            else:
                with QSignalBlocker(self.view.subtitle_table.selectionModel()):
                    self.view.subtitle_table.clearSelection()
                    self.view.subtitle_table.setCurrentIndex(QModelIndex())
            return
        previous = self.view._selected_item
        self.view._selected_item = item
        self.syncing_selection = True
        try:
            if item.is_verification_region:
                self.view.subtitle_table.clearSelection()
                self.view.subtitle_table.setCurrentIndex(QModelIndex())
            else:
                self.row_actions.locate_subtitle_at(item.start_ms, item.segment_id, row_hint=item.row_index)
        finally:
            self.syncing_selection = False
        self.view._update_inspector(
            item, keep_gap_text=bool(previous and previous.item_id == item.item_id and previous.raw_ref is item.raw_ref),
        )

    def build_manual_row_item(self, row: int) -> Optional[ReviewQueueItem]:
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

    def on_subtitle_row_changed(self, current, _previous=None) -> None:
        if self.syncing_selection or current is None or not current.isValid():
            return
        row = current.row()
        if not (0 <= row < self.model.rowCount()):
            return
        vis_idx = next((idx for idx, it in enumerate(self.view._visible_items) if it.row_index == row), -1)
        if vis_idx >= 0:
            self.view.queue_table.blockSignals(True)
            try:
                self.view.queue_table.clearSelection()
                self.view.queue_table.setCurrentCell(vis_idx, self.view._queue_focus_column)
            finally:
                self.view.queue_table.blockSignals(False)
            item = self.view._visible_items[vis_idx]
            previous = self.view._selected_item
            self.view._selected_item = item
            self.view._update_inspector(
                item,
                keep_gap_text=bool(previous and previous.item_id == item.item_id and previous.raw_ref is item.raw_ref),
            )
            return
        hidden_item = next(
            (it for it in self.view._all_items if it.row_index == row and not it.is_dismissed),
            None,
        )
        if hidden_item is not None:
            self.view._selected_item = hidden_item
            self.view._update_inspector(hidden_item)
            return
        manual_item = self.build_manual_row_item(row)
        if manual_item is not None:
            self.view._selected_item = manual_item
            self.view._update_inspector(manual_item)

    def surrounding_context(self, item: ReviewQueueItem, window: int = 2):
        context = comparison_context(self.model._data, item, window)
        return context["before"], context["after"]

    @staticmethod
    def format_context_line(prefix: str, pair: Optional[Tuple[str, str]]) -> str:
        if not pair:
            return f"{prefix}：—"
        orig, trans = pair[0].strip(), pair[1].strip()
        if trans and orig:
            return f"{prefix}：{trans}  ｜  {orig}"
        return f"{prefix}：{trans or orig or '—'}"

    def other_active_row_alerts(self, item: Optional[ReviewQueueItem]) -> int:
        if item is None or item.row_index < 0 or item.source in ("gap", "verification_region", "manual", "agent"):
            return 0
        rep_clones = set(self.queue_index.same_cause_repetition_dismissals.values())
        return sum(
            1
            for other in self.view._all_items
            if not other.is_dismissed
            and other.row_index == item.row_index
            and other.item_id != item.item_id
            and other.source not in ("gap", "verification_region", "manual", "agent")
            and (other.dismissal_key or other.item_id) not in rep_clones
        )

    def update_inspector(self, item: Optional[ReviewQueueItem], *, keep_gap_text: bool = False) -> None:
        self.view.batch_selection_panel.hide()
        self.view.single_inspector_widget.show()
        if item is None:
            self.view.detail_title_label.setText(self.view.tr("当前筛选下没有待核查项"))
            self.view.detail_reason_label.setText(
                self.view.tr("你可以直接点击上方字幕表任意一行试听/千问快听，或点「漏句复查」扫描空档，完成后确认导出。")
            )
            self.view.context_prev_label.setText(self.view.tr("前一句：—"))
            self.view.context_curr_label.setText(self.view.tr("当前项：—"))
            self.view.context_next_label.setText(self.view.tr("后一句：—"))
            self.view.gap_editor_row.hide()
            self.view.multipass_panel.hide()
            if hasattr(self.view, "waveform_timeline"):
                self.view.waveform_timeline.clear_cue()
                self.view.waveform_timeline.setVisible(False)
            self._waveform_binding = None
            self.view.compare_box.show()
            self.view.compare_result_label.setText(
                self.view.tr("选中任意字幕行或核查项后，可点「千问快听」或「中文对比」辅助判断；核查清单支持 Ctrl / Shift 多选批量处理。")
            )
            for btn in (
                self.view.detail_audition_btn,
                self.view.detail_multipass_btn,
                self.view.detail_split_cue_btn,
                self.view.compare_chinese_btn,
                self.view.gap_add_translate_btn,
                self.view.gap_add_only_btn,
                self.view.detail_adopt_btn,
                self.view.detail_reject_btn,
                self.view.detail_clear_note_btn,
                self.view.detail_retranslate_btn,
                self.view.detail_dismiss_btn,
                self.view.detail_more_btn,
            ):
                btn.hide()
            return

        badge_prefix = REVIEW_TIER_LABELS[classify_review_tier(item)]
        other_alerts = self.other_active_row_alerts(item) if self.view._queue_filter in ("all", "high") else 0
        other_badge = f"  ·  同行另有 {other_alerts} 项独立提示" if other_alerts > 0 else ""
        self.view.detail_title_label.setText(
            f"[{badge_prefix}] {item.title}  ({_fmt_ms_short(item.start_ms)} – {_fmt_ms_short(item.end_ms)}){other_badge}"
        )
        advisory = self.workspace.agent_advisories.get(item.item_id)
        details = [f"建议{review_method(item)} · {item.plain_reason}"]
        row_seg = self.review_service.editable_item_row(item)
        if row_seg and row_seg.get("original_asr_text") and row_seg["original_asr_text"] != item.official_text:
            details.append(f"初识原文：{row_seg['original_asr_text']}")
        if row_seg:
            note = self.relisten.quick_listen_note(item.row_index, row_seg.get("original_subtitle"))
            if note:
                details.append(note)
        if advisory:
            if advisory.get("suggestion", {}).get("kind") in ("split", "retime", "insert"):
                details.append(self.view.tr("可在更多操作中预览时间轴建议"))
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
        self.view.detail_reason_label.setText("\n".join(details))

        context = comparison_context(self.model._data, item)
        before, after = context["before"], context["after"]
        self.view.context_prev_label.setText(self.format_context_line("前一句", before[-1] if before else None))
        self.view.context_next_label.setText(self.format_context_line("后一句", after[0] if after else None))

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
        self.view.context_curr_label.setText("当前项：" + ("  ｜  ".join(curr_parts) if curr_parts else "（该时段暂无字幕原文）"))

        is_gap = item.source == "gap"
        has_row = row_seg is not None
        has_corr = bool(proposal)
        has_note = bool(row_seg and (row_seg.get("translation_note") or "").strip())
        is_ignored = bool(row_seg and row_seg.get("review_status") == "ignored")

        self.view.gap_editor_row.setVisible(is_gap)
        if is_gap:
            if not keep_gap_text:
                self.view.gap_text_edit.setText(item.official_text or item.candidate_a_text or item.candidate_b_text)
            self.view.gap_adopt_whisper_btn.setEnabled(bool(item.candidate_a_text))
            self.view.gap_adopt_whisper_btn.setToolTip(item.candidate_a_text or self.view.tr("Whisper 无候选"))
            self.view.gap_adopt_qwen_btn.setEnabled(bool(item.candidate_b_text))
            self.view.gap_adopt_qwen_btn.setToolTip(item.candidate_b_text or self.view.tr("Qwen3-ASR 无候选"))

        comparing, cached_text = self.relisten.comparison_state(item, context)
        if comparing:
            self.view.compare_result_label.setText(self.view.tr("正在结合前后中文语境分析两版差异，请稍候…"))
        elif cached_text:
            self.view.compare_result_label.setText(cached_text)
        else:
            has_two = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
            if has_two:
                self.view.compare_result_label.setText(
                    self.view.tr("检测到两版不同原文，点击「中文对比」可结合前后中文剧情查看两版大概意思与倾向建议。")
                )
            elif item.official_text or item.candidate_a_text or item.candidate_b_text:
                self.view.compare_result_label.setText(
                    self.view.tr("一听就不对？点「千问快听」获取新候选，或点「看中文意思」。")
                )
            else:
                self.view.compare_result_label.setText(
                    self.view.tr("当前项暂无候选原文，可先点「试听此段」确认是否有人声。")
                )

        has_any_text = bool(item.candidate_a_text or item.candidate_b_text or
                            (item.official_text and not item.is_verification_region))
        has_pair = bool(item.candidate_a_text and item.candidate_b_text and item.candidate_a_text != item.candidate_b_text)
        self.view.compare_chinese_btn.setText(
            self.view.tr("中文对比") if has_pair else self.view.tr("看中文意思")
        )
        # Contextual primary buttons (3-5 focused actions) + secondary actions in "更多" dropdown
        show_multipass_primary = (has_row and not has_corr) or bool(item.live_region_rows(self.model._data))
        show_compare_primary = has_any_text and (has_pair or is_gap or not has_note)

        self.view.detail_audition_btn.setVisible(True)
        if hasattr(self.view, "waveform_timeline"):
            if has_row and row_seg is not None:
                from app.core.bk_asr.audio_clips import extract_window_peaks, resolve_project_audio
                from app.core.bk_asr.vocal_separator import _project_audio

                s_ms = int(row_seg.get("start_time", item.start_ms))
                e_ms = int(row_seg.get("end_time", item.end_ms))
                pad_ms = 1500 if self.view.context_preview_checkbox.isChecked() else 500
                sub_path = getattr(self.view.workspace, "subtitle_path", None)
                med_path = self.workspace.project_service.resolve_media_path(persist_to_workspace=False)
                audio_key = (
                    getattr(self.workspace, "project_generation", 0),
                    str(sub_path or ""),
                    str(med_path or ""),
                    str(getattr(cfg, "vocal_separation_mode", None).value if hasattr(cfg, "vocal_separation_mode") else ""),
                )
                cached_audio = getattr(self, "_waveform_audio_cache", None)
                if cached_audio is not None and cached_audio[0] == audio_key:
                    audio_src, peaks_cache, media_fp = cached_audio[1]
                else:
                    audio_src = resolve_project_audio(sub_path, med_path)
                    peaks_cache = None
                    media_fp = ""
                    if sub_path and med_path and audio_src and audio_src.audio_track == "original":
                        try:
                            audio_folder, media_fp = _project_audio(str(sub_path), str(med_path))
                            peaks_cache = audio_folder / "peaks.json"
                        except Exception:
                            peaks_cache = None
                    self._waveform_audio_cache = (audio_key, (audio_src, peaks_cache, media_fp))
                peaks = (
                    extract_window_peaks(
                        audio_src.path,
                        max(0, s_ms - pad_ms),
                        e_ms + pad_ms,
                        cache_path=peaks_cache, media_fingerprint=media_fp,
                    )
                    if audio_src is not None
                    else []
                )
                row_idx = item.row_index if item.row_index is not None else -1
                min_s = None
                max_e = None
                if row_idx > 0:
                    prev_seg = self.model._data.get(str(row_idx))
                    if isinstance(prev_seg, dict):
                        prev_end = int(prev_seg.get("end_time", 0))
                        if prev_end <= s_ms:
                            min_s = prev_end
                if 0 <= row_idx < self.model.rowCount() - 1:
                    next_seg = self.model._data.get(str(row_idx + 2))
                    if isinstance(next_seg, dict):
                        next_start = int(next_seg.get("start_time", e_ms))
                        if next_start >= e_ms:
                            max_e = next_start
                self._waveform_binding = (
                    getattr(self.workspace, "project_generation", 0),
                    row_idx,
                    str(row_seg.get("segment_id") or ""),
                )
                self.view.waveform_timeline.set_cue(
                    s_ms,
                    e_ms,
                    pad_ms=pad_ms,
                    min_start_ms=min_s,
                    max_end_ms=max_e,
                    peaks=peaks,
                )
                self.view.waveform_timeline.setVisible(True)
                if audio_src and not peaks:
                    self.view.waveform_timeline.request_audio_window(audio_src.path)
            else:
                self._waveform_binding = None
                self.view.waveform_timeline.clear_cue()
                self.view.waveform_timeline.setVisible(False)
        self.view.gap_add_translate_btn.setVisible(is_gap)
        self.view.gap_add_only_btn.setVisible(is_gap)
        self.view.detail_adopt_btn.setVisible(has_corr)
        self.view.detail_reject_btn.setVisible(has_corr)
        self.view.detail_clear_note_btn.setVisible(has_note)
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
        self.view.detail_multipass_btn.setText(self.view.tr("逐行重听区间") if item.region_members else self.view.tr("千问快听"))
        self.view.detail_multipass_btn.setVisible(show_multipass_primary)
        self.view.detail_split_cue_btn.setVisible(needs_split_hint)
        self.view.compare_chinese_btn.setVisible(show_compare_primary)
        self.view.detail_retranslate_btn.setVisible(has_row)
        self.view.detail_dismiss_btn.setVisible(item.source != "manual")
        self.view.detail_dismiss_btn.setToolTip(
            self.view.tr("仅忽略当前主提示；同行其余独立提示会保留并继续显示")
            if other_alerts > 0
            else self.view.tr("忽略当前提示（保持现状）")
        )

        self.rebuild_detail_more_menu(
            item=item,
            has_row=has_row,
            has_any_text=has_any_text,
            is_ignored=is_ignored,
            show_multipass_primary=show_multipass_primary,
            show_compare_primary=show_compare_primary,
            can_adopt_advisory=bool(advisory and advisory["adoptable"]),
            can_unlock_advisory=bool(advisory and not advisory["adoptable"] and advisory.get("can_unlock_adopt")),
        )
        self.relisten.render_multipass_panel(item, row_seg)
        has_active_compare = comparing or bool(cached_text)
        self.view.compare_box.setVisible(has_active_compare or self.view.multipass_panel.isHidden())

    def rebuild_detail_more_menu(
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
        menu = self.view._detail_more_menu
        menu.clear()
        # RoundMenu.clear removes actions, but addSeparator inserts plain view items.
        menu.view.clear()
        added = 0
        if item.item_id.startswith("delivery_sample:"):
            from app.core.subtitle_processor.review_detection import audit_key
            key = audit_key(self.model._data[str(item.row_index + 1)], self.workspace.effective_target_language())
            for status, label in (("missed", "抽查发现问题，加入高优先"), ("clean", "抽查未发现问题")):
                mark = Action(text=self.view.tr(label))
                mark.triggered.connect(lambda checked=False, s=status: self.mark_audit(item, key, s))
                menu.addAction(mark)
                added += 1
        for idx in item.related_rows[:20]:
            locate = Action(FIF.LINK, self.view.tr(f"查看关联第 {idx+1} 行"))
            locate.triggered.connect(lambda checked=False, row=idx: self.locate_related_row(item, row))
            menu.addAction(locate)
            added += 1
        adv = self.workspace.agent_advisories.get(item.item_id, {})
        if adv.get("suggestion", {}).get("kind") in ("split", "retime", "insert"):
            preview = Action(FIF.CUT, self.view.tr("预览时间轴建议"), menu)
            preview.triggered.connect(lambda: self.agent.preview_timed_advice(item.item_id))
            menu.addAction(preview)
            added += 1
        if item.region_members:
            for idx in item.live_region_rows(self.model._data, include_frozen=True):
                locate = Action(FIF.LINK, self.view.tr(f"定位到第 {idx + 1} 行"))
                locate.triggered.connect(lambda checked=False, row=idx: self.locate_region_member(item, row))
                menu.addAction(locate)
                added += 1
        if can_adopt_advisory:
            adopt = Action(FIF.ACCEPT, self.view.tr("采纳核查建议"))
            adopt.triggered.connect(self.agent.adopt_selected_agent_advisory)
            menu.addAction(adopt)
            added += 1
        elif can_unlock_advisory:
            adopt_prot = Action(FIF.ACCEPT, self.view.tr("确认覆盖受保护行并采纳建议"))
            adopt_prot.triggered.connect(lambda _checked=False: self.agent.adopt_selected_agent_advisory(allow_protected=True))
            menu.addAction(adopt_prot)
            added += 1
        if has_row and not show_multipass_primary:
            mp_act = Action(FIF.MICROPHONE, self.view.tr("千问快听此行"))
            mp_act.triggered.connect(lambda _checked=False: self.relisten.start_inline_multipass_relisten(deep_whisper=False))
            menu.addAction(mp_act)
            added += 1
        if has_row:
            deep_act = Action(FIF.HEADPHONE, self.view.tr("深度补听（Whisper 扩窗）"))
            deep_act.triggered.connect(lambda _checked=False: self.relisten.start_inline_multipass_relisten(deep_whisper=True))
            menu.addAction(deep_act)
            added += 1
            if item.end_ms - item.start_ms >= 2500:
                split_act = Action(FIF.CUT, self.view.tr("智能拆句（按停顿自动拆行）"))
                split_act.triggered.connect(self.relisten.start_auto_split_selected_cue)
                menu.addAction(split_act)
                added += 1
        if has_any_text and not show_compare_primary:
            cmp_act = Action(FIF.LANGUAGE, self.view.compare_chinese_btn.text())
            cmp_act.triggered.connect(self.relisten.compare_selected_item_in_chinese)
            menu.addAction(cmp_act)
            added += 1
        if has_row and self.model.rowCount() > 1:
            nb_act = Action(FIF.LINK, self.view.tr("连邻行一起重听"))
            nb_act.triggered.connect(self.row_actions.retranscribe_neighbor_rows)
            menu.addAction(nb_act)
            added += 1
        if has_row:
            if added:
                menu.addSeparator()
            self.view._add_reopen_action(menu, [item.row_index])
            if not is_ignored:
                ign_act = Action(FIF.MUTE, self.view.tr("标为免译/拟声"))
                ign_act.triggered.connect(self.row_actions.ignore_selected_item_row)
                menu.addAction(ign_act)
                added += 1
            flag_act = Action(FIF.FLAG, self.view.tr("标为待核对"))
            flag_act.triggered.connect(self.row_actions.flag_selected_item_row)
            menu.addAction(flag_act)
            added += 1
            menu.addSeparator()
            del_act = Action(FIF.DELETE, self.view.tr("删掉此行（幻觉/无人声）"))
            del_act.triggered.connect(self.row_actions.delete_selected_item_row)
            menu.addAction(del_act)
            added += 1
        self.view.detail_more_btn.setVisible(added > 0)

    def locate_related_row(self, item, row):
        if self.view._selected_item is not item or row not in item.related_rows:
            return
        target = self.model._data.get(str(row + 1))
        if target:
            self.view._set_subtitle_table_visible(True)
            self.row_actions.locate_subtitle_at(target["start_time"], row_hint=row)

    def mark_audit(self, item, expected, status):
        from app.core.subtitle_processor.review_detection import audit_key
        if self.view.is_processing or self.view._selected_item is not item:
            return
        self.view._commit_subtitle_editor()
        row = self.model._data.get(str(item.row_index + 1))
        if row and audit_key(row, self.workspace.effective_target_language()) == expected:
            self.workspace.review_audit[expected] = status
            self.workspace.review_metadata_dirty = True
            self.view._refresh_queue()

    def locate_region_member(self, item, row):
        if self.view._selected_item is not item or row not in item.live_region_rows(self.model._data, include_frozen=True):
            return
        self.view._set_subtitle_table_visible(True)
        self.row_actions.locate_subtitle_at(item.start_ms, row_hint=row)

    def show_queue_context_menu(self, pos) -> None:
        if self.view.is_processing:
            return
        items = self.view._selected_queue_items()
        if not items:
            return
        rows = self.review_service.editable_rows_from_items(items)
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

        menu = RoundMenu(parent=self.view)
        if len(items) == 1:
            aud_act = Action(FIF.VOLUME, self.view.tr("试听此段"))
            aud_act.triggered.connect(self.view._audition_selected_item)
            menu.addAction(aud_act)
            selected = items[0]
            if selected.row_index >= 0 and self.workspace.subtitle_path:
                web_action = Action(FIF.LINK, self.view.tr("带本片背景联网核查该词…"))
                web_action.triggered.connect(lambda: self.row_actions.research_term_from_row(selected.row_index))
                menu.addAction(web_action)
            payload = [(it.row_index, "", it.start_ms, it.end_ms, "") for it in self.view._all_items
                       if it.row_index >= 0 and not it.is_dismissed]
            for group in group_relisten_rows(set(payload)):
                if len(group) > 1 and any(row[0] == selected.row_index for row in group):
                    group_act = Action(FIF.VOLUME, self.view.tr("试听相邻疑点"))
                    group_act.triggered.connect(lambda _, a=group[0][2], b=max(row[3] for row in group): self.view.audition_span(a, b))
                    menu.addAction(group_act)
                    break
            menu.addSeparator()

        if corr_rows:
            adopt_act = Action(
                FIF.ACCEPT,
                self.view.tr(f"采用校正原文 ({len(corr_rows)})") if multi else self.view.tr("采用校正原文"),
            )
            adopt_act.triggered.connect(self.row_actions.adopt_selected_queue_corrections)
            menu.addAction(adopt_act)

            reject_act = Action(
                FIF.CANCEL,
                self.view.tr(f"拒绝校正原文 ({len(corr_rows)})") if multi else self.view.tr("拒绝校正原文"),
            )
            reject_act.triggered.connect(self.row_actions.reject_selected_queue_corrections)
            menu.addAction(reject_act)

        if note_rows:
            clear_act = Action(
                FIF.CHECKBOX,
                self.view.tr(f"标记为已复核 ({len(note_rows)})") if multi else self.view.tr("标记为已复核"),
            )
            clear_act.triggered.connect(self.row_actions.clear_selected_queue_notes)
            menu.addAction(clear_act)

        if rows:
            rt_act = Action(FIF.SYNC, self.view.tr("重新翻译选中行") + suffix)
            rt_act.triggered.connect(self.row_actions.retranslate_selected_queue_items)
            menu.addAction(rt_act)

            mp_act = Action(FIF.MICROPHONE, self.view.tr("千问快听选中项") + suffix)
            mp_act.triggered.connect(self.row_actions.retranscribe_selected_queue_items)
            menu.addAction(mp_act)

            menu.addSeparator()

            ign_act = Action(FIF.MUTE, self.view.tr("标为免译/拟声") + suffix)
            ign_act.triggered.connect(self.row_actions.ignore_selected_queue_items)
            menu.addAction(ign_act)

            del_act = Action(FIF.DELETE, self.view.tr("删除选中字幕行") + suffix)
            del_act.triggered.connect(self.row_actions.delete_selected_queue_items)
            menu.addAction(del_act)

        if dismissable:
            menu.addSeparator()
            dis_act = Action(
                FIF.CLOSE,
                self.view.tr(f"忽略 / 保持现状 ({len(dismissable)})") if multi else self.view.tr("忽略 / 保持现状"),
            )
            dis_act.triggered.connect(self.row_actions.dismiss_selected_queue_items)
            menu.addAction(dis_act)

        if len(self.view._visible_items) >= 2:
            menu.addSeparator()
            all_act = Action(FIF.CHECKBOX, self.view.tr("全选当前清单"))
            all_act.triggered.connect(self.view.queue_table.selectAll)
            menu.addAction(all_act)

        menu.exec(self.view.queue_table.viewport().mapToGlobal(pos))

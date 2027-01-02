# -*- coding: utf-8 -*-
"""Dedicated `4 字幕核查` workbench page uniting translation review, speech gap scan,
Shadow ASR anomaly inspection, local dual-model re-listening, and read-only
Chinese-context candidate comparison for non-source-language speakers.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import List, Optional, Sequence, Tuple

from PyQt5.QtCore import QEvent, QSignalBlocker, QTime, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QShortcut,
    QTableWidgetItem,
    QWidget,
)
from qfluentwidgets import FluentIcon as FIF, InfoBar, InfoBarPosition

from app.application.review_queue_index import ReviewQueueIndex
from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.audition_controller import AuditionController
from app.components.gap_review_dialog import GapReviewThread
from app.components.page_style import (
    DesignTokens,
    RADIUS_MD,
    _connect_theme_listener,
    apply_page_font,
    rgba_css,
)
from app.components.review_delivery_filters import DELIVERY_FILTERS
from app.components.review_dialog_coordinator import ReviewDialogCoordinator
from app.components.subtitle_edit_controls import (
    SubtitleExportController, add_reopen_action, bind_subtitle_edit_shortcuts,
)
from app.components.subtitle_table_model import SubtitleTableModel
from app.components.ui_state import (
    load_bool_pref,
    restore_splitter_sizes,
    save_bool_pref,
    save_splitter_sizes,
)
from app.core.bk_asr.audio_clips import resolve_project_audio
from app.core.bk_asr.row_retranscriber import MultiPassRowResult
from app.core.entities import SupportedSubtitleFormats
from app.core.subtitle_processor.agent_reviewer import AgentReviewPackInfo
from app.core.subtitle_processor.review_assistant import ReviewQueueItem
from app.core.subtitle_processor.review_policy import classify_review_tier
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory, is_ocr_source
from app.core.utils.video_utils import is_audio_only_media
from app.thread.retranslate_rows_thread import RetranslateRowsThread
from app.thread.review_threads import (
    AgentCliReviewThread,
    AgentPackExportThread,
    AutoSplitCueThread,
    MultiPassRetranscribeThread,
    SemanticScanThread,
    ShadowVerifierJobs,
)
from app.view.subtitle_review_actions import SubtitleRowActions
from app.view.subtitle_review_agent import AgentReviewController, _semantic_agent_ids
from app.view.subtitle_review_inspector import ReviewInspector
from app.view.subtitle_review_relisten import RelistenController, _CURRENT_AUDIO
from app.view.subtitle_review_ui import build_review_layout


class SubtitleReviewInterface(QWidget):
    """Dedicated `4 字幕核查` workbench uniting ASR anomaly/gap checks and translation QA."""

    finished = pyqtSignal(str, str)
    burn_in_requested = pyqtSignal(str, str)
    review_completed = pyqtSignal(str)
    batch_review_confirmed = pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        *,
        workspace: Optional[SubtitleWorkspace] = None,
        translation_interface=None,
        review_scope: str = "all",
        audition_controller: Optional[AuditionController] = None,
    ):
        super().__init__(parent)
        self.setObjectName("SubtitleReviewInterface")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setAcceptDrops(True)

        # Deprecated: retained solely for legacy test fixtures; SubtitleReviewInterface
        # never invokes translation_interface directly and communicates via SubtitleWorkspace
        # and the shared Application Services.
        self.translation_interface = translation_interface
        self._review_scope = str(review_scope or "all")
        self._tab_active = True
        if workspace is None:
            model = SubtitleTableModel("")
            workspace = SubtitleWorkspace(model=model, parent=self)
            workspace.custom_prompt_text = cfg.custom_prompt_text.value
        elif workspace.model is None:
            workspace.model = SubtitleTableModel("")
        self.workspace = workspace
        self.model: SubtitleTableModel = workspace.model
        self.edit_service = workspace.edit_service
        self.project_service = workspace.project_service
        self.review_service = workspace.review_service
        self.exports = SubtitleExportController(self)
        self._queue_index = ReviewQueueIndex(self.review_service)

        self._queue_filter = "all"
        self._draft_time = ""
        self._compact_review = False
        self._table_visible_before_compact = True
        self._queue_refresh_pending = False
        self._queue_batch_depth = 0
        self._all_items: List[ReviewQueueItem] = []
        self._visible_items: List[ReviewQueueItem] = []
        self._selected_item: Optional[ReviewQueueItem] = None
        self._audition_row = -1
        self._local_worker: Optional[
            GapReviewThread
            | RetranslateRowsThread
            | MultiPassRetranscribeThread
            | AutoSplitCueThread
            | AgentCliReviewThread
            | AgentPackExportThread
            | SemanticScanThread
        ] = None
        self.row_actions = SubtitleRowActions(self, queue_index=self._queue_index)
        self.relisten = RelistenController(self, row_actions=self.row_actions)
        self.agent = AgentReviewController(self, relisten=self.relisten)
        self.inspector = ReviewInspector(
            self, queue_index=self._queue_index, row_actions=self.row_actions,
            relisten=self.relisten, agent=self.agent,
        )
        self.relisten.row_focus_requested.connect(self.inspector.on_subtitle_row_changed)
        self._shadow_jobs = ShadowVerifierJobs.for_workspace(workspace)
        self._shadow_jobs.completed.connect(self._on_shadow_result)
        self._operation_generation = -1
        self._last_bottom_error: str = ""
        self._owns_audition_controller = audition_controller is None
        self.audition_controller = audition_controller or AuditionController(
            self.workspace, self, prefix="caption-review-audition-"
        )
        self._audio_player = self.audition_controller.player
        self.dialog_coordinator = ReviewDialogCoordinator(
            self, self.workspace, self.audition_controller
        )

        self._init_ui()
        self._setup_signals()
        self._sync_processing_controls()
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        self._refresh_save_state_label()
        self.relisten.reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()
        apply_page_font(self)

    @property
    def is_processing(self) -> bool:
        return self.workspace.is_processing

    # ------------------------------------------------------------------ UI setup

    def _init_ui(self) -> None:
        build_review_layout(self)
        restore_splitter_sizes("review_vertical_splitter", self.vertical_splitter)
        restore_splitter_sizes("review_bottom_splitter", self.bottom_splitter)
        if not load_bool_pref("review_table_visible", True):
            self._table_visible_before_compact = False
            self._set_subtitle_table_visible(False)
        self.vertical_splitter.splitterMoved.connect(
            lambda *_: save_splitter_sizes("review_vertical_splitter", self.vertical_splitter)
        )
        self.bottom_splitter.splitterMoved.connect(
            lambda *_: save_splitter_sizes("review_bottom_splitter", self.bottom_splitter)
        )
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "subtitle_table") or not hasattr(self, "compact_review_bar"):
            return
        self.sync_compact_layout()

    def sync_compact_layout(self):
        compact = self.window().height() < 720 or self.width() < 760
        if compact != self._compact_review:
            if compact:
                self._table_visible_before_compact = not self.subtitle_table.isHidden()
            self._compact_review = compact
            self.compact_review_bar.setVisible(compact)
            if hasattr(self, "workflow_guide_bar"):
                self.workflow_guide_bar.setVisible(not compact)
            self.page_header.description_label.setVisible(not compact)
            self.queue_table.setColumnHidden(3, compact)
            # Keep column 0 (priority level) visible in compact mode with a slimmer width.
            self.queue_table.setColumnHidden(0, False)
            self.queue_table.setColumnWidth(0, 56 if compact else 86)
            header = self.queue_table.horizontalHeader()
            header.setSectionResizeMode(2, QHeaderView.Stretch if compact else QHeaderView.Interactive)
            if not compact:
                self.queue_table.setColumnWidth(2, 140)
            self.main_layout.setSpacing(6 if compact else 10)
            self._set_subtitle_table_visible(not compact and self._table_visible_before_compact)

    @property
    def _queue_focus_column(self):
        return 0

    def _next_review_item(self, step=1):
        if self.is_processing or not self._visible_items:
            return
        row = (self.queue_table.currentRow() + step) % len(self._visible_items)
        self.queue_table.setCurrentCell(row, self._queue_focus_column)
        self.queue_table.scrollToItem(self.queue_table.currentItem())

    def _style_bottom_message_label(self) -> None:
        bar = getattr(self, "bottom_error_bar", None)
        if self._last_bottom_error:
            pal = DesignTokens.semantic("danger")
            if bar is not None:
                bar.setStyleSheet(
                    f"#ReviewBottomNoticeBar {{"
                    f"  background-color: {rgba_css(pal['bg'])};"
                    f"  border: 1px solid {rgba_css(pal['border'])};"
                    f"  border-radius: 6px;"
                    f"}}"
                )
            self.bottom_error_label.setStyleSheet(
                f"color: {rgba_css(pal['text'])}; font-size: 12px; font-weight: 500; background: transparent;"
            )
        else:
            if bar is not None:
                bar.setStyleSheet("#ReviewBottomNoticeBar { background: transparent; border: none; }")
            muted = rgba_css(DesignTokens.text_muted())
            self.bottom_error_label.setStyleSheet(f"color: {muted}; font-size: 11px; background: transparent;")

    def _sync_bottom_error_bar(self) -> None:
        bar = getattr(self, "bottom_error_bar", None)
        if bar is None:
            return
        has_msg = bool(self.bottom_error_label.text().strip()) or bool(self._last_bottom_error)
        bar.setVisible(has_msg)

    def _set_persistent_error(self, title: str, message: str) -> None:
        full_text = f"{title}：{message}".strip("：") if message else title
        compact = " ".join(full_text.splitlines()).strip()
        if len(compact) > 160:
            compact = compact[:157] + "…"
        self._last_bottom_error = full_text
        self.bottom_error_label.setText(compact)
        self.bottom_error_label.setToolTip(full_text)
        self.bottom_error_label.show()
        self.copy_error_btn.show()
        self._style_bottom_message_label()
        self._sync_bottom_error_bar()

    def _clear_persistent_error(self) -> None:
        self._last_bottom_error = ""
        self.bottom_error_label.setText("")
        self.bottom_error_label.setToolTip("")
        self.copy_error_btn.hide()
        self._style_bottom_message_label()
        self._sync_bottom_error_bar()

    def _copy_last_bottom_error(self) -> None:
        if not self._last_bottom_error:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self._last_bottom_error)
        InfoBar.success(self.tr("已复制报错信息"), self.tr("可直接粘贴发给排查助手"), duration=2000, parent=self)

    def _apply_theme_style(self) -> None:
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        primary = rgba_css(DesignTokens.text_primary())
        info_pal = DesignTokens.semantic("info")
        accent_pal = DesignTokens.semantic("accent")
        card_bg = rgba_css(DesignTokens.surface_card())
        divider = rgba_css(DesignTokens.divider())
        self.vertical_splitter.setStyleSheet(
            f"QSplitter::handle {{ background-color: {divider}; }}"
        )
        self._style_bottom_message_label()
        self._refresh_save_state_label()
        if hasattr(self, "empty_hint_label"):
            self.empty_hint_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        if hasattr(self, "guide_step1_label"):
            self.guide_step1_label.setStyleSheet(f"color: {secondary}; font-size: 11px;")
            self.guide_step2_label.setStyleSheet(f"color: {primary}; font-size: 11px; font-weight: 500;")
            self.guide_arrow_1.setStyleSheet(f"color: {muted}; font-size: 11px;")
            self.guide_arrow_2.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.queue_summary_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.detail_reason_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.context_prev_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.context_curr_label.setStyleSheet(f"color: {primary}; font-size: 12px;")
        self.context_next_label.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.batch_selection_panel.setStyleSheet(
            f"#ReviewBatchSelectionPanel {{"
            f"  background-color: {rgba_css(accent_pal['bg'])};"
            f"  border: 1px solid {rgba_css(accent_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.batch_title_label.setStyleSheet(f"color: {primary};")
        self.batch_summary_label.setStyleSheet(f"color: {secondary}; font-size: 12px;")
        self.batch_preview_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
        self.compare_box.setStyleSheet(
            f"#ReviewCompareBox {{"
            f"  background-color: {rgba_css(info_pal['bg'])};"
            f"  border: 1px solid {rgba_css(info_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.compare_result_label.setStyleSheet(f"color: {primary}; font-size: 12px;")
        self.multipass_panel.setStyleSheet(
            f"#ReviewMultiPassPanel {{"
            f"  background-color: {rgba_css(accent_pal['bg'])};"
            f"  border: 1px solid {rgba_css(accent_pal['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
            f"QFrame#ReviewMultiPassCard {{"
            f"  background-color: {card_bg};"
            f"  border: 1px solid {divider};"
            f"  border-radius: 6px;"
            f"}}"
            f"QLabel#ReviewMultiPassHeader {{ color: {primary}; font-size: 12px; font-weight: 600; }}"
            f"QLabel#ReviewMultiPassGloss {{ color: {primary}; font-size: 12px; }}"
            f"QLabel#ReviewMultiPassMuted {{ color: {muted}; font-size: 11px; }}"
        )
        for r, item in enumerate(self._visible_items):
            cell = self.queue_table.item(r, 0)
            if cell is not None:
                self.inspector.apply_priority_colors(cell, classify_review_tier(item))
        self.subtitle_table.viewport().update()

    def _setup_signals(self) -> None:
        self.model.layoutChanged.connect(self._on_model_changed)
        self.model.modelReset.connect(self._on_model_changed)
        self.model.dataChanged.connect(self._on_model_data_changed)
        sel_model = self.subtitle_table.selectionModel()
        if sel_model is not None:
            sel_model.currentRowChanged.connect(self.inspector.on_subtitle_row_changed)
        self.subtitle_table.clicked.connect(lambda idx: self.inspector.on_subtitle_row_changed(idx))
        self.workspace.project_about_to_change.connect(self._commit_subtitle_editor)
        self.workspace.project_loaded.connect(self._on_workspace_project_loaded)
        self.workspace.project_context_loaded.connect(self._sync_original_audio_checkbox)
        self.workspace.shadow_report_changed.connect(self._refresh_queue)
        self.workspace.gap_scan_changed.connect(self.relisten.on_gap_review_changed)
        self.workspace.review_state_changed.connect(self._refresh_queue)
        self.workspace.relisten_cache_changed.connect(self.relisten.reload_persisted_relisten_cache)
        if self._review_scope == "all":
            self.workspace.corrections_adopted.connect(self.agent.recheck_adopted)
        self.workspace.gap_scan_changed.connect(self.agent.invalidate_agent_undo)
        self.workspace.review_state_changed.connect(self.agent.invalidate_agent_undo)
        self.workspace.shadow_report_changed.connect(self.agent.invalidate_agent_undo)
        self.workspace.processing_changed.connect(self._sync_processing_controls)
        self.workspace.dirty_changed.connect(lambda _: self._refresh_confirm_action_text())
        self.workspace.dirty_changed.connect(lambda _: self._refresh_save_state_label())
        self.workspace.dirty_changed.connect(self.agent.sync_agent_undo_controls)

        cfg.soft_subtitle.valueChanged.connect(self._refresh_confirm_action_text)
        cfg.need_video.valueChanged.connect(self._refresh_confirm_action_text)
        cfg.auto_save_on_exit.valueChanged.connect(self._refresh_save_state_label)
        cfg.subtitle_layout.valueChanged.connect(self._refresh_delivery_layout_button)
        self.workspace.batch_layout_changed.connect(self._refresh_delivery_layout_button)
        bind_subtitle_edit_shortcuts(self)

        self.audition_controller.state_changed.connect(self._on_audition_state_changed)
        self.audition_controller.playback_error.connect(self._on_audition_error)
        self.audition_controller.missing_audio.connect(self._show_missing_audio)
        self.audition_controller.use_original_audio_changed.connect(self._sync_original_audio_checkbox)

        self._audition_shortcut = QShortcut(QKeySequence("Alt+P"), self)
        self._audition_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._audition_shortcut.activated.connect(self._on_shortcut_audition)

        self._stop_audition_shortcut = QShortcut(QKeySequence("Escape"), self)
        self._stop_audition_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._stop_audition_shortcut.activated.connect(self.stop_audition)
        self._stop_audition_shortcut.setEnabled(False)

        for key, callback in (
            ("Alt+Up", lambda: self._next_review_item(-1)),
            ("Alt+Down", self._next_review_item),
            ("Alt+Return", self.row_actions.adopt_selected_item_correction),
            ("Alt+Enter", self.row_actions.adopt_selected_item_correction),
            ("Alt+Backspace", self.row_actions.reject_selected_item_correction),
            ("Alt+Delete", self.row_actions.dismiss_selected_item),
            ("Alt+L", lambda: self.relisten.start_inline_multipass_relisten(deep_whisper=False)),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)

        self._merge_shortcut = QShortcut(QKeySequence("Ctrl+M"), self)
        self._merge_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._merge_shortcut.activated.connect(self._on_shortcut_merge)

        self._retranslate_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
        self._retranslate_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._retranslate_shortcut.activated.connect(self._on_shortcut_retranslate)

        self.queue_table.setToolTip(
            self.tr(
                "Alt+↑/↓ 切换核查项 · 空格/Alt+P 试听 · Alt+回车采纳 · Alt+退格拒绝 · Alt+Del 忽略 · Alt+L 千问快听 · Ctrl+R 重译"
            )
        )
        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self._save_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self._on_shortcut_save)

    # ------------------------------------------------------------------ Lifecycle & sync

    def set_tab_active(self, active: bool) -> None:
        self._tab_active = bool(active)

    def _is_tab_sleeping(self) -> bool:
        if self._tab_active:
            return False
        host = self.parentWidget()
        return bool(host is not None and host.isVisible())

    def _sync_original_audio_checkbox(self, *_args) -> None:
        has_dialogue = self.audition_controller.has_dialogue_track()
        self.original_audio_checkbox.setVisible(has_dialogue)
        checked = self.audition_controller.use_original_audio if has_dialogue else False
        if self.original_audio_checkbox.isChecked() != checked:
            prev = self.original_audio_checkbox.blockSignals(True)
            self.original_audio_checkbox.setChecked(checked)
            self.original_audio_checkbox.blockSignals(prev)

    def on_activated(self) -> None:
        """Refresh the shared project on entry to subtitle review."""
        self._tab_active = True
        self.update_empty_state()
        self._refresh_save_state_label()
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        sub_path = self.workspace.subtitle_path
        self.relisten.reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()
        if sub_path:
            self._shadow_jobs.request()

    def _on_workspace_project_loaded(self, path: str) -> None:
        self.agent.cancel_pending_auto_review()
        if self._queue_filter in DELIVERY_FILTERS:
            self._queue_filter = "all"
            self.filter_all_btn.setChecked(True)
        self._draft_time = ""
        self._visible_items = []
        self._selected_item = None
        self.inspector.queue_render_keys = []
        self.queue_table.clearSelection()
        self._clear_persistent_error()
        self.relisten.reset_for_project()
        if hasattr(self, "waveform_timeline"):
            self.waveform_timeline.clear_cue()
            self.waveform_timeline.hide()
        self.inspector._waveform_binding = None
        self.inspector._waveform_audio_cache = None
        self.semantic_scan_btn.setToolTip(self._scan_tooltip)
        self.audition_controller.set_use_original_audio(False)
        self.stop_audition()
        self.update_empty_state()
        self._refresh_save_state_label()
        self.agent.sync_agent_undo_controls()
        if self._is_tab_sleeping():
            self._queue_refresh_pending = True
            return
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        self.relisten.reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()

    def _on_model_changed(self, *_) -> None:
        self.agent.invalidate_agent_undo()
        self.update_empty_state()
        self.stop_audition()
        self._refresh_queue()

    def _on_model_data_changed(self, top_left, bottom_right, roles) -> None:
        is_data_edit = (not roles) or (Qt.EditRole in roles)
        if is_data_edit:
            self.agent.invalidate_agent_undo()
        timing_changed = top_left.column() == 0 and bottom_right.column() == 1
        if timing_changed and top_left.row() <= self._audition_row <= bottom_right.row():
            self.stop_audition()
        if self.is_processing:
            self._queue_refresh_pending = True
            return
        if is_data_edit:
            self.workspace.dirty = True
        changed = (top_left.row(), bottom_right.row()) if is_data_edit else None
        self._refresh_queue(changed_rows=changed)

    def update_empty_state(self) -> None:
        self.empty_state.setVisible(self.model.rowCount() == 0)

    def _delivery_media(self):
        if self.workspace.pending_synthesis:
            return self.workspace.pending_synthesis[0]
        return (getattr(self.workspace.task, "video_path", None)
                or self.workspace.audition_media_path
                or (self._resolve_audition_media() if self.workspace.subtitle_path else None))

    def _is_subtitle_only_delivery(self, media_path=None) -> bool:
        media_path = media_path or self._delivery_media()
        return cfg.soft_subtitle.value or not media_path or is_audio_only_media(media_path)

    @pyqtSlot()
    @pyqtSlot(object)
    def _refresh_delivery_layout_button(self, *_):
        self.output_layout_button.setText(self.project_service.delivery_layout)

    def _set_delivery_layout(self, layout):
        if self.workspace.batch_review_file_path:
            self.workspace.batch_review_layout = layout
            self.workspace.batch_layout_changed.emit()
        else:
            cfg.set(cfg.subtitle_layout, layout)
            signalBus.subtitle_layout_changed.emit(layout)
        sub_config = getattr(self.workspace.task, "subtitle_config", None)
        if sub_config is not None:
            sub_config.subtitle_layout = layout

    def review_position(self) -> dict:
        row = self.subtitle_table.currentIndex().row()
        return {
            "row": row, "segment": self.workspace.segment_id_for_key(str(row + 1)) if row >= 0 else "",
            "item": self._selected_item.item_id if self._selected_item else "",
            "filter": self._queue_filter, "high_only": self.high_priority_only_checkbox.isChecked(),
            "hide_low": self.hide_low_risk_checkbox.isChecked(),
            "hide_dismissed": self.hide_dismissed_checkbox.isChecked(),
            "layout": None if self.workspace.batch_review_file_path else self.project_service.delivery_layout,
        }

    def restore_review_position(self, saved: dict) -> None:
        if not saved:
            return
        layout = saved.get("layout")
        if layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
            self._set_delivery_layout(layout)
        filters_changed = False
        for control, field in ((self.high_priority_only_checkbox, "high_only"),
                               (self.hide_low_risk_checkbox, "hide_low"),
                               (self.hide_dismissed_checkbox, "hide_dismissed")):
            if type(saved.get(field)) is bool and control.isChecked() != saved[field]:
                with QSignalBlocker(control):
                    control.setChecked(saved[field])
                filters_changed = True
        mode = str(saved.get("filter") or "all")
        if filters_changed or mode != self._queue_filter:
            self._set_queue_filter(mode)
        selected = next((i for i, item in enumerate(self._visible_items) if item.item_id == saved.get("item")), -1)
        if selected >= 0:
            self.queue_table.setCurrentCell(selected, self._queue_focus_column)
            self.queue_table.scrollToItem(self.queue_table.currentItem())
            return
        row = self.workspace.row_index_for_segment(str(saved.get("segment") or ""))
        if row < 0 and type(saved.get("row")) is int:
            row = saved["row"]
        if 0 <= row < self.model.rowCount():
            index = self.model.index(row, 2)
            self.subtitle_table.setCurrentIndex(index)
            self.subtitle_table.scrollTo(index)

    def _refresh_confirm_action_text(self, *_) -> None:
        media_path = self._delivery_media()
        ocr = is_ocr_source(self.workspace.subtitle_path)
        can_burn = bool(not self.workspace.batch_review_file_path and media_path
                        and not is_audio_only_media(media_path))
        self.burn_in_action.setEnabled(can_burn)
        self.burn_in_btn.setVisible(ocr and can_burn and (cfg.soft_subtitle.value or not cfg.need_video.value))
        self.link_video_button.setVisible(bool(self.workspace.subtitle_path and not media_path))
        self.confirm_synthesis_btn.setToolTip(self.tr("确认后冻结已有译文。Ctrl+S 可保存当前编辑，不执行定稿。"))
        if self.workspace.batch_review_file_path:
            self.confirm_synthesis_btn.setText(self.tr("保存并继续此批量任务"))
            return
        if not media_path:
            text = self.tr("确认并定稿") if any((row.get("translated_subtitle") or "").strip()
                and row.get("review_status") != "ignored" for row in self.model._data.values()) else self.tr("保存字幕")
        elif self._is_subtitle_only_delivery(media_path):
            text = self.tr("确认字幕并完成")
        elif cfg.need_video.value:
            text = self.tr("确认并压制" if ocr else "确认并合成视频")
        else:
            text = self.tr("保存并前往合成")
        self.confirm_synthesis_btn.setText(text)

    def _export_series_template(self):
        from app.application.project_tools import save_series_template
        context = self.workspace.active_project_context
        language = self.workspace.effective_target_language()
        if not context or not context.verified_glossary(language):
            InfoBar.warning("没有可导出的术语", "请先在术语表确认并保存当前语言的术语", parent=self)
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存系列术语表", "系列术语表.json", "JSON (*.json)")
        if path:
            try:
                count = save_series_template(context, language, path)
                InfoBar.success("系列术语表已保存", f"已导出 {count} 条已确认术语", parent=self)
            except (OSError, ValueError) as exc:
                InfoBar.error("保存失败", str(exc), parent=self)

    def note_draft_saved(self):
        self._draft_time = QTime.currentTime().toString("HH:mm:ss")
        self._refresh_save_state_label()

    def _refresh_save_state_label(self, *_) -> None:
        if not hasattr(self, "save_state_label"):
            return
        if not self.workspace.subtitle_path and self.model.rowCount() == 0:
            self.save_state_label.setText("")
            self.save_state_label.hide()
            return
        self.save_state_label.show()
        if not self.workspace.has_unsaved_changes:
            self._draft_time = ""
        work = self.project_service.resolve_save_target()
        target = self.project_service.resolve_save_target(publish=True) if not self.workspace.batch_review_file_path else None
        details = [self.tr("当前保存路径　") + str(work or "—")]
        if target and target != work:
            details.append(self.tr("定稿路径　") + str(target))
        if self._draft_time:
            details.append(self.tr("上次自动草稿　") + self._draft_time)
        self.save_state_label.setToolTip("\n".join(details))
        self.save_button.setToolTip("\n".join(details))
        if self.workspace.has_unsaved_changes:
            if self._draft_time:
                self.save_state_label.setText(self.tr("上次草稿 ") + self._draft_time)
                color = rgba_css(DesignTokens.text_muted())
            elif cfg.auto_save_on_exit.value:
                self.save_state_label.setText(self.tr("有修改 · 退出自动保存"))
                color = rgba_css(DesignTokens.text_muted())
            else:
                self.save_state_label.setText(self.tr("有未保存修改"))
                color = rgba_css(DesignTokens.semantic("warning")["text"])
        else:
            label = {"draft": "审校草稿", "published": "已发布"}.get(self.workspace.output_status, "已保存")
            self.save_state_label.setText(self.tr(label))
            color = rgba_css(DesignTokens.text_muted())
        self.save_state_label.setStyleSheet(f"color: {color}; font-size: 11px; padding-right: 4px;")

    def _toggle_subtitle_table_visible(self) -> None:
        show = self.subtitle_table.isHidden()
        self._set_subtitle_table_visible(show)
        self._table_visible_before_compact = show
        save_bool_pref("review_table_visible", show, widget=self)

    def _set_subtitle_table_visible(self, show):
        self.subtitle_table.setVisible(show)
        self.toggle_table_btn.setText(self.tr("收起全片表") if show else self.tr("展开全片表"))
        self.toggle_table_btn.setIcon(FIF.UP if show else FIF.DOWN)

    def _sync_processing_controls(self, *_) -> None:
        busy = self.is_processing
        for widget in (
            self.confirm_synthesis_btn,
            self.burn_in_btn,
            self.save_button,
            self.workflow_guide_bar,
            self.command_bar,
            self.batch_selection_panel,
            self.detail_actions_widget,
            self.compact_review_bar,
            self.multipass_panel,
            self.waveform_timeline,
        ):
            widget.setEnabled(not busy)
        self.subtitle_table.setEditTriggers(
            QAbstractItemView.NoEditTriggers
            if busy
            else (QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        )
        owns_operation = self.workspace.is_processing_for(self)
        self.cancel_button.setVisible(owns_operation)
        self.shortcut_hint_label.setVisible((not owns_operation) or bool(self._last_bottom_error))
        self.copy_error_btn.setVisible((not owns_operation) and bool(self._last_bottom_error))
        self._sync_bottom_error_bar()
        if not busy and self._queue_refresh_pending:
            self._refresh_queue()

    def _start_local_worker(self, worker) -> None:
        self._clear_persistent_error()
        self._local_worker = worker
        self._operation_generation = self.workspace.project_generation
        self.workspace.set_processing(self, True)
        try:
            worker.start()
        except Exception:
            self._local_worker = None
            self.workspace.set_processing(self, False)
            raise

    def _is_current_operation(self) -> bool:
        return (
            self._local_worker is not None
            and self.sender() is self._local_worker
            and self.workspace.is_processing_for(self)
        )

    def _accept_worker_update(self) -> bool:
        # Terminal signals must still release the worker after a project change.
        return (
            self._is_current_operation()
            and self._operation_generation == self.workspace.project_generation
            and not self._local_worker.cancel_token.event.is_set()
        )

    def _finish_local_worker(self) -> bool:
        if not self._is_current_operation():
            return False
        cancelled = self._local_worker.cancel_token.event.is_set()
        same_project = self._operation_generation == self.workspace.project_generation
        self._local_worker = None
        self.workspace.set_processing(self, False)
        self.cancel_button.setEnabled(True)
        if cancelled:
            self.task_progress.cancel(self.tr("已取消操作"))
        elif not same_project:
            self.task_progress.cancel(self.tr("工程已切换，已取消原任务"))
        return not cancelled and same_project

    # ------------------------------------------------------------------ Queue & Inspector

    def _set_queue_filter(self, mode: str) -> None:
        self._queue_filter = mode if mode in self._filter_buttons or mode in DELIVERY_FILTERS else "all"
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == self._queue_filter)
        if self._selected_item is not None and self._selected_item.source == "manual":
            self._selected_item = None
        self._populate_queue_table()

    @contextmanager
    def _batch_queue_refresh(self):
        """Coalesce synchronous signals, without delaying reads to the next event loop."""
        self._queue_batch_depth += 1
        try:
            yield
        finally:
            self._queue_batch_depth -= 1
            if not self._queue_batch_depth and not self._is_tab_sleeping():
                self.flush_pending_refresh()

    def flush_pending_refresh(self) -> None:
        if self._queue_refresh_pending:
            self._refresh_queue(force=True)

    def _refresh_queue(self, *, changed_rows=None, force=False, complete=None) -> None:
        if self.workspace.replacing_project_rows or (
            not force and (self._queue_batch_depth or self._is_tab_sleeping())
        ):
            self._queue_refresh_pending = True
            return
        if self._queue_refresh_pending:
            changed_rows = None
        self._queue_refresh_pending = False
        self._all_items, complete = self._queue_index.refresh(
            self._review_scope, changed_rows, complete=complete,
            include_all=self._queue_filter in DELIVERY_FILTERS,
        )
        self.agent.attach_gap_readings(self._all_items)
        self.agent.include_agent_advisories(complete)
        counts = self.model.review_counts()
        self.adopt_all_corrected_btn.setEnabled(counts["corrected"] > 0)
        self.adopt_all_corrected_btn.setText(
            self.tr(f"采纳全部校正原文 ({counts['corrected']})")
            if counts["corrected"] > 0
            else self.tr("采纳全部校正原文")
        )
        self.translate_untranslated_btn.setVisible(counts["untranslated"] > 0)
        self.translate_untranslated_btn.setText(
            self.tr(f"补翻未译行 ({counts['untranslated']})")
            if counts["untranslated"] > 0
            else self.tr("补翻未译行")
        )
        self._populate_queue_table(preserve_selection=True, counts=counts, complete=complete)

    def _report_local_error(self, title: str, message: str, *, duration: int = 8000) -> None:
        self.task_progress.fail(title)
        self._set_persistent_error(title, message)
        InfoBar.error(title, message, duration=duration, parent=self)

    # ------------------------------------------------------------------ Audio & Shortcuts

    def _resolve_audition_media(self) -> Optional[str]:
        return self.audition_controller.resolve_media()

    def _link_audition_media(self) -> None:
        self._commit_subtitle_editor()
        self.dialog_coordinator.link_media_interactive()
        self._refresh_confirm_action_text()

    def _show_missing_audio(self) -> None:
        self.shortcut_hint_label.setText(self.tr("找不到对应的原声，可右键字幕行选择「关联原音视频」"))
        self._sync_bottom_error_bar()

    def audition_span(self, start_ms: int, end_ms: int, *, row: int = -1) -> bool:
        pad_ms = 1500 if self.context_preview_checkbox.isChecked() else 300
        boost = self.boost_audio_checkbox.isChecked()
        started = self.audition_controller.play_span(
            start_ms,
            end_ms,
            row=row,
            pad_ms=pad_ms,
            boost_audio=boost,
            prompt_if_missing=True,
        )
        self._audition_row = self.audition_controller.active_row
        return started

    def _audition_selected_item(self) -> None:
        item = self._selected_item
        if item is not None:
            self.audition_span(item.start_ms, item.end_ms, row=item.row_index)
        else:
            self.audition_row()

    def _on_waveform_timing_changed(self, start_ms: int, end_ms: int) -> None:
        if self.workspace.is_processing:
            return
        binding = getattr(self.inspector, "_waveform_binding", None)
        if binding is None:
            return
        bound_gen, row, bound_sid = binding
        if bound_gen != self.workspace.project_generation:
            return
        if row is None or row < 0 or row >= self.model.rowCount():
            return
        cur_seg = self.model._data.get(str(row + 1))
        if isinstance(cur_seg, dict) and bound_sid and str(cur_seg.get("segment_id") or "") != bound_sid:
            return
        new_start = max(0, int(start_ms))
        new_end = int(end_ms)
        if isinstance(cur_seg, dict):
            cur_s = int(cur_seg.get("start_time", new_start))
            cur_e = int(cur_seg.get("end_time", new_end))
            if row > 0:
                prev_seg = self.model._data.get(str(row))
                if isinstance(prev_seg, dict) and int(prev_seg.get("end_time", 0)) <= cur_s:
                    new_start = max(new_start, int(prev_seg["end_time"]))
            if row < self.model.rowCount() - 1:
                next_seg = self.model._data.get(str(row + 2))
                if isinstance(next_seg, dict) and int(next_seg.get("start_time", new_end)) >= cur_e:
                    new_end = min(new_end, int(next_seg["start_time"]))
        if new_end <= new_start:
            return
        with self.edit_service.record_edit():
            if self.edit_service.update_timing(row, new_start, new_end):
                self.edit_service._sync_gap_records_if_present()

    def audition_row(self, row: Optional[int] = None, *, toggle: bool = True) -> bool:
        if self.subtitle_table.currentIndex().column() in (0, 1):
            self._commit_subtitle_editor()
        if row is None:
            row = self.row_actions.current_row()
        pad_ms = 1500 if self.context_preview_checkbox.isChecked() else 300
        boost = self.boost_audio_checkbox.isChecked()
        started = self.audition_controller.play_row(
            row,
            pad_ms=pad_ms,
            boost_audio=boost,
            toggle=toggle,
            prompt_if_missing=True,
        )
        self._audition_row = self.audition_controller.active_row
        return started

    def stop_audition(self) -> None:
        self.audition_controller.stop()

    def _on_audition_state_changed(self, state: str) -> None:
        active = state != "idle"
        self._stop_audition_shortcut.setEnabled(active)
        self.detail_audition_btn.setText(self.tr("停止试听") if active else self.tr("试听此段"))
        if active:
            self.shortcut_hint_label.setText(self.tr("正在试听  ·  按 Esc 停止"))
            if hasattr(self, "bottom_error_bar"):
                self.bottom_error_bar.setStyleSheet("#ReviewBottomNoticeBar { background: transparent; border: none; }")
            muted = rgba_css(DesignTokens.text_muted())
            self.shortcut_hint_label.setStyleSheet(f"color: {muted}; font-size: 11px; background: transparent;")
            self._sync_bottom_error_bar()
        else:
            self._audition_row = -1
            if self._last_bottom_error:
                compact = " ".join(self._last_bottom_error.splitlines()).strip()
                if len(compact) > 160:
                    compact = compact[:157] + "…"
                self.shortcut_hint_label.setText(compact)
                self.shortcut_hint_label.setToolTip(self._last_bottom_error)
            else:
                self.shortcut_hint_label.setText("")
                self.shortcut_hint_label.setToolTip("")
            self._style_bottom_message_label()
            self._sync_bottom_error_bar()

    def _on_audition_error(self, message: str) -> None:
        if self._tab_active:
            InfoBar.warning(self.tr("试听失败"), message, duration=3000, parent=self)

    def _on_shortcut_audition(self) -> None:
        if not self.isVisible():
            return
        if self._selected_item is not None and (
            self.subtitle_table.isHidden() or not self.subtitle_table.hasFocus()
        ):
            self._audition_selected_item()
        else:
            self.audition_row()

    def _on_shortcut_save(self) -> None:
        if self.isVisible():
            self.save_current_subtitle(notify=True)

    def _on_shortcut_merge(self) -> None:
        if not self.isVisible() or self.is_processing:
            return
        rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
        if len(rows) > 1:
            self.row_actions.merge_selected_rows(rows)

    def _on_shortcut_retranslate(self) -> None:
        if not self.isVisible() or self.is_processing:
            return
        if self.subtitle_table.hasFocus() and not self.subtitle_table.isHidden():
            rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
            if rows:
                self.retranslate_selected_rows(rows)
                return
        queue_rows = self.review_service.editable_rows_from_items(self._selected_queue_items())
        if queue_rows:
            self.retranslate_selected_rows(queue_rows)
            return
        rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
        if rows:
            self.retranslate_selected_rows(rows)

    def eventFilter(self, obj, event) -> bool:
        if (
            obj is getattr(self, "subtitle_table", None)
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and event.modifiers() == Qt.NoModifier
            and self.subtitle_table.state() != QAbstractItemView.EditingState
            and self.model.rowCount() > 0
        ):
            self.audition_row()
            return True
        if (
            obj is getattr(self, "queue_table", None)
            and event.type() == QEvent.KeyPress
            and event.key() == Qt.Key_Space
            and event.modifiers() == Qt.NoModifier
            and self._selected_item is not None
        ):
            self._audition_selected_item()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        if event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_M:
            rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
            if len(rows) > 1:
                self.row_actions.merge_selected_rows(rows)
            event.accept()
        elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_R:
            queue_rows = self.review_service.editable_rows_from_items(self._selected_queue_items())
            if self.queue_table.hasFocus():
                if queue_rows:
                    self.retranslate_selected_rows(queue_rows)
            else:
                rows = sorted(set(i.row() for i in self.subtitle_table.selectedIndexes()))
                if rows:
                    self.retranslate_selected_rows(rows)
            event.accept()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ File / Save / Synthesis

    def on_save_format_clicked(self, fmt: str) -> None:
        self.exports.save_as(fmt)

    def on_export_all_layouts_clicked(self) -> None:
        self.exports.export_all_layouts()

    def _add_reopen_action(self, menu, rows):
        add_reopen_action(self, menu, rows)

    def _commit_subtitle_editor(self, *, flush=True) -> None:
        if self.subtitle_table.state() == QAbstractItemView.EditingState:
            for editor in self.subtitle_table.viewport().findChildren(QLineEdit, options=Qt.FindDirectChildrenOnly):
                if not editor.isHidden():
                    self.subtitle_table.commitData(editor)
                    self.subtitle_table.closeEditor(editor, QAbstractItemDelegate.NoHint)
        if flush:
            self.flush_pending_refresh()

    def cancel_active_operation(self) -> None:
        if self.agent.cancel_pending_auto_review():
            return
        if self._local_worker is not None and self.workspace.is_processing_for(self):
            self._local_worker.stop()
            self.cancel_button.setEnabled(False)
            self.status_label.setText(self.tr("正在取消…"))

    def dragEnterEvent(self, event) -> None:
        event.accept() if event.mimeData().hasUrls() else event.ignore()

    def dropEvent(self, event) -> None:
        if self.is_processing:
            event.ignore()
            return
        supported = {fmt.value for fmt in SupportedSubtitleFormats}
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if os.path.isfile(path) and os.path.splitext(path)[1][1:].lower() in supported:
                if self.row_actions.load_subtitle_file(path):
                    InfoBar.success(
                        self.tr("导入成功"),
                        self.tr("已加载待核查字幕：") + os.path.basename(path),
                        duration=3000,
                        position=InfoBarPosition.BOTTOM,
                        parent=self,
                    )
                break
        event.accept()

    def closeEvent(self, event) -> None:
        save_splitter_sizes("review_vertical_splitter", self.vertical_splitter)
        save_splitter_sizes("review_bottom_splitter", self.bottom_splitter)
        for cfg_item, slot in (
            (cfg.soft_subtitle, self._refresh_confirm_action_text),
            (cfg.need_video, self._refresh_confirm_action_text),
            (cfg.auto_save_on_exit, self._refresh_save_state_label),
            (cfg.subtitle_layout, self._refresh_delivery_layout_button),
        ):
            try:
                cfg_item.valueChanged.disconnect(slot)
            except TypeError:
                pass
        self.agent.cancel_pending_auto_review()
        self._shadow_jobs.stop()
        self.relisten.stop_comparison()
        if hasattr(self, "waveform_timeline"):
            self.waveform_timeline.stop()
        if self._local_worker is not None:
            self._local_worker.stop()
            self._local_worker = None
        self.workspace.set_processing(self, False)
        if self._owns_audition_controller:
            self._audio_player.cleanup()
        super().closeEvent(event)

    def _agent_queue_selection(self, *, queue_only: bool = False, semantic_only: bool = False) -> Optional[Tuple[str, ...]]:
        if semantic_only:
            incomplete = self._semantic_incomplete()
            items = self.review_service.build_queue(scope="all")
            return _semantic_agent_ids(items, incomplete)
        items = self._selected_queue_items()
        if queue_only or len(items) >= 2:
            return tuple(item.item_id for item in self.agent.agent_eligible_queue_items(items))
        return None

    @property
    def notifications(self):
        return InfoBar

    @staticmethod
    def resolve_project_audio(subtitle_path, media_path):
        return resolve_project_audio(subtitle_path, media_path)

    @staticmethod
    def is_audio_only_media(path):
        return is_audio_only_media(path)

    def confirm_review_action(self, title, message, *, detail=None, explanation=None):
        prompt = QMessageBox(self)
        prompt.setWindowTitle(title)
        prompt.setTextFormat(Qt.PlainText)
        prompt.setText(message)
        if detail is not None:
            prompt.setDetailedText(detail)
        if explanation:
            prompt.setInformativeText(explanation)
        prompt.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        prompt.setDefaultButton(QMessageBox.No)
        return prompt.exec_() == QMessageBox.Yes

    # Keep the page API and Qt slot ownership stable. The worker identity checks
    # use this widget's sender() even when a controller handles the result.
    # ReviewInspector
    @property
    def _merged_repetition_dismissals(self):
        return self.inspector.merged_repetition_dismissals

    @_merged_repetition_dismissals.setter
    def _merged_repetition_dismissals(self, value):
        self.inspector.merged_repetition_dismissals = value

    @property
    def _same_cause_repetition_dismissals(self):
        return self._queue_index.same_cause_repetition_dismissals

    def _populate_queue_table(self, *, preserve_selection=False, counts=None, complete=None) -> None:
        self.inspector.populate_queue_table(
            preserve_selection=preserve_selection, counts=counts, complete=complete,
        )

    @staticmethod
    def _apply_priority_colors(cell: QTableWidgetItem, priority: str) -> None:
        ReviewInspector.apply_priority_colors(cell, priority)

    def _selected_queue_items(self) -> List[ReviewQueueItem]:
        return self.inspector.selected_queue_items()

    def _editable_rows_from_items(self, items: Sequence[ReviewQueueItem]) -> List[int]:
        return self.review_service.editable_rows_from_items(items)

    def _on_queue_selection_changed(self) -> None:
        self.inspector.on_queue_selection_changed()

    def _on_queue_row_selected(self, row: int) -> None:
        self.inspector.on_queue_row_selected(row)

    def _update_inspector(self, item: Optional[ReviewQueueItem], *, keep_gap_text: bool = False) -> None:
        self.inspector.update_inspector(item, keep_gap_text=keep_gap_text)

    def show_queue_context_menu(self, pos) -> None:
        self.inspector.show_queue_context_menu(pos)

    # RelistenController
    @property
    def _auto_gap_cache(self):
        return self.relisten.auto_gap_cache

    @property
    def _compare_worker(self):
        return self.relisten.compare_worker

    @property
    def _multipass_cache(self):
        return self.relisten.multipass_cache

    @property
    def _persisted_relisten_cache(self):
        return self.relisten.persisted_relisten_cache

    @_persisted_relisten_cache.setter
    def _persisted_relisten_cache(self, value):
        self.relisten.persisted_relisten_cache = value

    @property
    def _multipass_target(self):
        return self.relisten.multipass_target

    @_multipass_target.setter
    def _multipass_target(self, value):
        self.relisten.multipass_target = value

    @property
    def _multipass_audio_signature(self):
        return self.relisten.multipass_audio_signature

    @_multipass_audio_signature.setter
    def _multipass_audio_signature(self, value):
        self.relisten.multipass_audio_signature = value

    @property
    def _persisted_relisten_audio(self):
        return self.relisten.persisted_relisten_audio

    @_persisted_relisten_audio.setter
    def _persisted_relisten_audio(self, value):
        self.relisten.persisted_relisten_audio = value

    def _multipass_key(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple]:
        return self.relisten.multipass_key(row_index, audio_signature)

    def _reload_persisted_relisten_cache(self, *_args, refresh_inspector: bool = True) -> None:
        self.relisten.reload_persisted_relisten_cache(*_args, refresh_inspector=refresh_inspector)

    def _resolve_multipass_for_row(
        self, row_index: int, audio_signature=_CURRENT_AUDIO,
    ) -> Optional[tuple[tuple, MultiPassRowResult]]:
        return self.relisten.resolve_multipass_for_row(row_index, audio_signature)

    def compare_selected_item_in_chinese(self) -> None:
        self.relisten.compare_selected_item_in_chinese()

    def _take_comparison_request(self) -> Optional[tuple[str, tuple, str, str]]:
        return self.relisten.take_comparison_request()

    @pyqtSlot(object)
    def _on_compare_ready(self, result) -> None:
        self.relisten.on_compare_ready(result)

    @pyqtSlot(str)
    def _on_compare_error(self, message: str) -> None:
        self.relisten.on_compare_error(message)

    def start_gap_scan(self) -> None:
        self.relisten.start_gap_scan()

    @pyqtSlot(str)
    def _on_gap_scan_status(self, message: str) -> None:
        self.relisten.on_gap_scan_status(message)

    @pyqtSlot(list)
    def _on_gap_scan_ready(self, rows: list) -> None:
        self.relisten.on_gap_scan_ready(rows)

    @pyqtSlot(str)
    def _on_gap_scan_error(self, message: str) -> None:
        self.relisten.on_gap_scan_error(message)

    def _fill_gap_candidate(self, which: str) -> None:
        self.relisten.fill_gap_candidate(which)

    def _accept_selected_gap(self, *, translate_after: bool) -> None:
        self.relisten.accept_selected_gap(translate_after=translate_after)

    def refresh_shadow_diagnostics(self, *, notify_if_missing: bool = True) -> None:
        self.relisten.refresh_shadow_diagnostics(notify_if_missing=notify_if_missing)

    def _on_shadow_result(self, shadow, error):
        current = self.agent.resume_after_shadow()
        self.relisten.on_shadow_result(shadow, error, current=current)

    def open_shadow_verifier_dialog(self) -> None:
        self.relisten.open_shadow_verifier_dialog()

    def start_inline_multipass_relisten(self, *, deep_whisper: bool = False) -> None:
        self.relisten.start_inline_multipass_relisten(deep_whisper=deep_whisper)

    @pyqtSlot(int, str)
    def _on_multipass_progress(self, percent: int, message: str) -> None:
        self.relisten.on_multipass_progress(percent, message)

    @pyqtSlot()
    def _on_multipass_cancelled(self) -> None:
        self.relisten.on_multipass_cancelled()

    @pyqtSlot(list)
    def _on_multipass_finished(self, results: list) -> None:
        self.relisten.on_multipass_finished(results)

    def start_auto_split_selected_cue(self) -> None:
        self.relisten.start_auto_split_selected_cue()

    @pyqtSlot()
    def _on_auto_split_cancelled(self) -> None:
        self.relisten.on_auto_split_cancelled()

    @pyqtSlot(int, list)
    def _on_auto_split_finished(self, row_index: int, split_cues: list) -> None:
        self.relisten.on_auto_split_finished(row_index, split_cues)

    @pyqtSlot(str)
    def _on_auto_split_error(self, message: str) -> None:
        self.relisten.on_auto_split_error(message)

    @pyqtSlot(str)
    def _on_multipass_error(self, message: str) -> None:
        self.relisten.on_multipass_error(message)

    def _jump_to_next_overlong_row(self) -> None:
        self.relisten.jump_to_next_overlong_row()

    def _cache_status_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Tuple[bool, bool]:
        return self.relisten.cache_status_for_row(row_index, audio_signature)

    def _has_multipass_cache(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> bool:
        return self.relisten.has_multipass_cache(row_index, audio_signature)

    def _build_batch_relisten_candidates(self):
        return self.relisten.build_batch_relisten_candidates()

    def open_batch_relisten_picker(self) -> None:
        self.relisten.open_batch_relisten_picker()

    def batch_retranscribe_rows(self, *, max_rows: Optional[int]=None) -> None:
        self.relisten.batch_retranscribe_rows(max_rows=max_rows)

    # AgentReviewController
    def _preview_timed_advice(self, iid):
        return self.agent.preview_timed_advice(iid)

    def _has_agent_undo(self) -> bool:
        return self.agent.has_agent_undo()

    def _semantic_incomplete(self):
        return self.agent.semantic_incomplete()

    def start_post_translation_review(self, task) -> None:
        self.agent.start_post_translation_review(task)

    def start_semantic_scan(self, *, auto_listen=False, config=None) -> None:
        self.agent.start_semantic_scan(auto_listen=auto_listen, config=config)

    @pyqtSlot(str)
    def _on_semantic_error(self, message: str) -> None:
        self.agent.on_semantic_error(message)

    @pyqtSlot(object)
    def _on_semantic_finished(self, report) -> None:
        self.agent.on_semantic_finished(report)

    def _attach_gap_readings(self, items):
        return self.agent.attach_gap_readings(items)

    def _start_detection_listen(self, brief, *, partial):
        return self.agent.start_detection_listen(brief, partial=partial)

    @pyqtSlot(str)
    def _on_detection_listen_error(self, message):
        return self.agent.on_detection_listen_error(message)

    @pyqtSlot(list)
    def _on_detection_listened(self, results):
        return self.agent.on_detection_listened(results)

    def _accept_detection_results(self, worker, results):
        return self.agent.accept_detection_results(worker, results)

    def _agent_target_language(self) -> str:
        return self.review_service.target_language()

    def _build_agent_export_kwargs(self, selected_item_ids: Optional[Sequence[str]]=None) -> dict:
        return self.agent.build_agent_export_kwargs(selected_item_ids)

    def open_agent_review_config(self) -> None:
        self.agent.open_agent_review_config()

    def _prepare_agent_export(self, *, queue_only=False, semantic_only=False):
        return self.agent.prepare_agent_export(queue_only=queue_only, semantic_only=semantic_only)

    def start_agent_cli_review(self, *, queue_only: bool = False, semantic_only: bool = False) -> None:
        self.agent.start_agent_cli_review(queue_only=queue_only, semantic_only=semantic_only)

    def export_agent_review_pack(self, *, semantic_only: bool = False) -> None:
        self.agent.export_agent_review_pack(semantic_only=semantic_only)

    @pyqtSlot(int, str)
    def _on_agent_progress(self, percent: int, message: str) -> None:
        self.agent.on_agent_progress(percent, message)

    @pyqtSlot(object)
    def _on_agent_pack_exported(self, pack_info: AgentReviewPackInfo) -> None:
        self.agent.on_agent_pack_exported(pack_info)

    @pyqtSlot(object)
    def _on_agent_cli_finished(self, payload: tuple) -> None:
        self.agent.on_agent_cli_finished(payload)

    @pyqtSlot(str)
    def _on_agent_error(self, message: str) -> None:
        self.agent.on_agent_error(message)

    def _current_agent_project_id(self) -> str:
        return self.agent.current_agent_project_id()

    def import_agent_decisions(self, decisions_path: Optional[str] = None, *, choose_file: bool = False) -> bool:
        return self.agent.import_agent_decisions(decisions_path, choose_file=choose_file)

    def _build_unlock_confirmation_summary(self, ids: Sequence[str]) -> Tuple[str, str]:
        return self.agent.build_unlock_confirmation_summary(ids)

    def _unlockable_agent_advisory_ids(self) -> List[str]:
        return self.agent.unlockable_agent_advisory_ids()

    def adopt_unlockable_agent_advisories(self) -> int:
        return self.agent.adopt_unlockable_agent_advisories()

    def _adopt_selected_agent_advisory(self, *, allow_protected: bool = False) -> None:
        self.agent.adopt_selected_agent_advisory(allow_protected=allow_protected)

    def undo_last_agent_review(self) -> bool:
        return self.agent.undo_last_agent_review()

    # SubtitleRowActions
    def _current_row(self) -> int:
        return self.row_actions.current_row()

    def locate_subtitle_at(self, start_ms: int, segment_id: str = '', *, row_hint: int=-1) -> int:
        return self.row_actions.locate_subtitle_at(start_ms, segment_id, row_hint=row_hint)

    def _ignore_selected_item_row(self) -> None:
        self.row_actions.ignore_selected_item_row()

    def _flag_selected_item_row(self) -> None:
        self.row_actions.flag_selected_item_row()

    def mark_rows_ignored(self, rows, *, dismissals=()) -> int:
        return self.row_actions.mark_rows_ignored(rows, dismissals=dismissals)

    def _vocal_loop_rows(self) -> List[int]:
        return self.row_actions.vocal_loop_rows()

    def ignore_vocal_loops(self) -> None:
        self.row_actions.ignore_vocal_loops()

    def flag_rows_uncertain(self, rows) -> int:
        return self.row_actions.flag_rows_uncertain(rows)

    def adopt_selected_queue_corrections(self) -> int:
        return self.row_actions.adopt_selected_queue_corrections()

    def reject_selected_queue_corrections(self) -> int:
        return self.row_actions.reject_selected_queue_corrections()

    def clear_selected_queue_notes(self) -> int:
        return self.row_actions.clear_selected_queue_notes()

    def retranslate_selected_queue_items(self) -> None:
        self.row_actions.retranslate_selected_queue_items()

    def retranscribe_selected_queue_items(self, *, max_rows: Optional[int]=None) -> None:
        self.row_actions.retranscribe_selected_queue_items(max_rows=max_rows)

    def ignore_selected_queue_items(self) -> int:
        return self.row_actions.ignore_selected_queue_items()

    def dismiss_selected_queue_items(self) -> int:
        return self.row_actions.dismiss_selected_queue_items()

    def delete_selected_queue_items(self) -> int:
        return self.row_actions.delete_selected_queue_items()

    def _dismiss_selected_item(self) -> None:
        self.row_actions.dismiss_selected_item()

    def adopt_corrected_rows(self, rows, *, skip_high_risk: bool = False) -> int:
        return self.row_actions.adopt_corrected_rows(rows, skip_high_risk=skip_high_risk)

    def adopt_all_corrected_rows(self) -> None:
        self.row_actions.adopt_all_corrected_rows()

    def reject_corrected_rows(self, rows) -> None:
        self.row_actions.reject_corrected_rows(rows)

    def clear_review_notes_rows(self, rows) -> None:
        self.row_actions.clear_review_notes_rows(rows)

    def retranslate_untranslated_rows(self) -> None:
        self.row_actions.retranslate_untranslated_rows()

    def retranslate_selected_rows(self, rows, *, resume_keys=()) -> None:
        self.row_actions.retranslate_selected_rows(rows, resume_keys=resume_keys)

    @pyqtSlot(int, str)
    def _on_retranslate_progress(self, percent: int, message: str) -> None:
        self.row_actions.on_retranslate_progress(percent, message)

    @pyqtSlot(str, str)
    def _on_retranslate_row_updated(self, key: str, translated: str) -> None:
        self.row_actions.on_retranslate_row_updated(key, translated)

    @pyqtSlot(int)
    def _on_retranslate_finished(self, count: int) -> None:
        self.row_actions.on_retranslate_finished(count)

    @pyqtSlot(str)
    def _on_retranslate_error(self, error: str) -> None:
        self.row_actions.on_retranslate_error(error)

    def retranscribe_selected_rows(
        self, rows=None, *, multipass_mode: bool = True, auto_chinese_gloss: bool = False, deep_whisper:
        bool = False,
    ) -> None:
        self.row_actions.retranscribe_selected_rows(
            rows, multipass_mode=multipass_mode, auto_chinese_gloss=auto_chinese_gloss,
            deep_whisper=deep_whisper,
        )

    def _apply_retranscribed_rows(self, replacements: List[dict], *, write_guards=None) -> List[int]:
        return self.row_actions.apply_retranscribed_rows(replacements, write_guards=write_guards)

    def insert_row_below(self, row: int) -> None:
        self.row_actions.insert_row_below(row)

    def delete_selected_rows(self, rows) -> int:
        return self.row_actions.delete_selected_rows(rows)

    def merge_selected_rows(self, rows) -> None:
        self.row_actions.merge_selected_rows(rows)

    def on_file_select(self) -> None:
        self.row_actions.on_file_select()

    def _host_busy_reason(self, media_path=None):
        return self.row_actions.host_busy_reason(media_path)

    def load_subtitle_file(
        self, file_path: str, layout=None, *, task=None, video_path: Optional[str] = None,
        target_language: Optional[str] = None, work_output_path: Optional[str] = None,
        publish_output_path: Optional[str] = None,
    ) -> bool:
        return self.row_actions.load_subtitle_file(
            file_path, layout, task=task, video_path=video_path, target_language=target_language,
            work_output_path=work_output_path, publish_output_path=publish_output_path,
        )

    def save_current_subtitle(self, *, notify: bool = True, freeze_all: bool = False, publish: bool = False) -> Optional[str]:
        return self.row_actions.save_current_subtitle(notify=notify, freeze_all=freeze_all, publish=publish)

    def _refresh_after_export(self):
        self.agent.sync_agent_undo_controls()
        self._refresh_save_state_label()

    def on_open_folder_clicked(self) -> None:
        self.row_actions.on_open_folder_clicked()

    def _open_subtitle_folder(self, path: str) -> None:
        self.row_actions.open_subtitle_folder(path)

    def _confirm_untranslated_rows(self) -> bool:
        return self.row_actions.confirm_untranslated_rows()

    def confirm_and_proceed_to_synthesis(self, *, burn_in=False) -> None:
        self.row_actions.confirm_and_proceed_to_synthesis(burn_in=burn_in)

    def show_context_menu(self, pos) -> None:
        self.row_actions.show_context_menu(pos)

    def _quick_add_term_from_row(self, row_index: int, *, mode: str = 'glossary') -> None:
        self.row_actions.quick_add_term_from_row(row_index, mode=mode)

    def focus_subtitle_row(self, row_index: int, *, term_label: str = '') -> None:
        self.row_actions.focus_subtitle_row(row_index, term_label=term_label)

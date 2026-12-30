# -*- coding: utf-8 -*-
"""Dedicated `4 字幕核查` workbench page uniting translation review, speech gap scan,
Shadow ASR anomaly inspection, local dual-model re-listening, and read-only
Chinese-context candidate comparison for non-source-language speakers.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Optional, Sequence, Tuple

from PyQt5.QtCore import QTime, QEvent, QItemSelectionModel, QModelIndex, QSignalBlocker, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QShortcut,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    FluentIcon as FIF,
    InfoBar,
    InfoBarPosition,
    PushButton,
    RoundMenu,
    TransparentPushButton,
    setFont,
)

from app.application.project_service import ProjectSwitchCancelled
from app.common.config import cfg
from app.application.review_queue_index import ReviewQueueIndex
from app.common.signal_bus import signalBus
from app.components.audition_controller import AuditionController
from app.core.bk_asr.audio_clips import resolve_project_audio
from app.components.gap_review_dialog import GapReviewThread
from app.components.review_dialog_coordinator import ReviewDialogCoordinator
from app.components.review_delivery_filters import DELIVERY_FILTERS, delivery_groups
from app.components.subtitle_edit_controls import (
    bind_subtitle_edit_shortcuts, confirm_batch_subtitle_delete, confirm_subtitle_output,
    SubtitleExportMixin, prompt_shift_subtitle_rows,
)
from app.view.subtitle_review_actions import SubtitleReviewActionsMixin
from app.view.subtitle_review_agent import SubtitleReviewAgentMixin, _semantic_agent_ids
from app.view.subtitle_review_inspector import SubtitleReviewInspectorMixin, _PRIORITY_TONES
from app.view.subtitle_review_relisten import SubtitleReviewRelistenMixin, _CURRENT_AUDIO
from app.view.subtitle_review_ui import build_review_layout
from app.components.review_queue_table import _fmt_ms_short, render_queue_rows
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    DesignTokens,
    RADIUS_MD,
    _connect_theme_listener,
    apply_page_font,
    rgba_css,
)
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_verifier import deduplicate_against_gap_review
from app.core.bk_asr.gap_review import (
    gap_store_path,
    load_gap_store,
    replace_gap_scan_records,
    save_gap_store,
    sync_gap_records,
)
from app.core.bk_asr.relisten_groups import group_relisten_rows
from app.core.bk_asr.row_retranscriber import RELISTEN_DISPLAY_MODES, QWEN_FAST_MODE
from app.core.bk_asr.row_retranscriber import (
    MultiPassCandidate,
    MultiPassRowResult,
    RowRetranscribeResult,
    relisten_span_key,
    with_verification_spans,
)
from app.core.bk_asr.gap_verifier import GapReviewCue
from app.core.entities import SupportedSubtitleFormats
from app.core.subtitle_media import MEDIA_SUFFIXES, find_media, remember_media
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
    apply_agent_decisions_to_model_data,
    default_agent_pack_dir,
    is_row_protected_from_agent,
    load_agent_decisions,
    select_agent_review_items,
    validate_agent_manifest_items,
)
from app.core.subtitle_processor.agent_review.models import requires_review_audio
from app.core.storage.review_cleanup import managed_agent_roots
from app.core.subtitle_processor.review_policy import (
    deduplicate_row_alerts,
    filter_review_items,
    merge_repetition_alerts,
    review_sort_key,
)
from app.core.subtitle_processor.review_detection import audio_observation, timing_evidence, validated_audio_checks
from app.core.subtitle_processor.review_policy import review_method
from app.core.subtitle_processor.semantic_review import semantic_readings, semantic_coverage
from app.core.subtitle_processor.review_assistant import (
    comparison_context,
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    is_chinese_target_language,
    PRIORITY_HIGH,
    PRIORITY_LABELS,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    PRIORITY_ORDER,
    ReviewQueueItem,
    effective_char_count,
)
from app.thread.review_threads import (
    AgentCliReviewThread,
    AgentPackExportThread,
    AutoSplitCueThread,
    CompareCandidatesThread,
    MultiPassRetranscribeThread,
    SemanticScanThread,
    ShadowVerifierJobs,
)
from app.core.subtitle_processor.segment_identity import new_segment_id
from app.core.subtitle_processor.translation_context import ProjectTranslationContext, review_context_hash
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState,
    StateConflictError,
    load_review_subtitle,
    remember_translation_project,
)
from app.components.subtitle_table_model import (
    SubtitleTableModel,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory, is_ocr_source
from app.core.utils.get_subtitle_style import get_subtitle_style
from app.core.utils.video_utils import is_audio_only_media
from app.thread.retranslate_rows_thread import RetranslateRowsThread


class SubtitleReviewInterface(
    QWidget,
    SubtitleExportMixin,
    SubtitleReviewAgentMixin,
    SubtitleReviewRelistenMixin,
    SubtitleReviewInspectorMixin,
    SubtitleReviewActionsMixin,
):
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
        self._queue_index = ReviewQueueIndex(self.review_service)

        self._queue_filter = "all"
        self._draft_time = ""
        self._compact_review = False
        self._table_visible_before_compact = True
        self._merged_repetition_dismissals = {}
        self._same_cause_repetition_dismissals: dict[str, str] = {}
        self._queue_refresh_pending = False
        self._queue_batch_depth = 0
        self._syncing_selection = False
        self._all_items: List[ReviewQueueItem] = []
        self._auto_gap_cache = {}
        self._queue_render_keys = []
        self._visible_items: List[ReviewQueueItem] = []
        self._selected_item: Optional[ReviewQueueItem] = None
        self._compare_cache: dict[str, tuple[tuple, str]] = {}
        self._persisted_compare_cache: dict[str, str] = {}
        self._compare_request: Optional[tuple[str, tuple, str, str]] = None
        self._multipass_cache: dict[int, tuple[tuple, MultiPassRowResult]] = {}
        self._persisted_relisten_cache: dict[str, MultiPassRowResult | RowRetranscribeResult] = {}
        self._multipass_target: Optional[tuple[int, tuple]] = None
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
        self._split_write_guards = None
        self._split_target_item_id: str = ""
        self._shadow_jobs = ShadowVerifierJobs.for_workspace(workspace)
        self._shadow_jobs.completed.connect(self._on_shadow_result)
        self._pending_auto_review = None
        self._notify_shadow = False
        self._operation_generation = -1
        self._retranslate_applied_count = 0
        self._retranslate_rejected_count = 0
        self._compare_worker: Optional[CompareCandidatesThread] = None
        self._last_bottom_error: str = ""
        self._multipass_audio_signature = None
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
        self._reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()
        apply_page_font(self)

    @property
    def is_processing(self) -> bool:
        return self.workspace.is_processing

    # ------------------------------------------------------------------ UI setup

    def _init_ui(self) -> None:
        build_review_layout(self)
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
            self.queue_table.setColumnHidden(0, compact)
            header = self.queue_table.horizontalHeader()
            header.setSectionResizeMode(2, QHeaderView.Stretch if compact else QHeaderView.Interactive)
            if not compact:
                self.queue_table.setColumnWidth(2, 140)
            self.main_layout.setSpacing(6 if compact else 10)
            self._set_subtitle_table_visible(not compact and self._table_visible_before_compact)

    @property
    def _queue_focus_column(self):
        # Qt cannot scroll to the priority cell when compact mode hides it.
        return 1 if self._compact_review else 0

    def _next_review_item(self, step=1):
        if self.is_processing or not self._visible_items:
            return
        row = (self.queue_table.currentRow() + step) % len(self._visible_items)
        self.queue_table.setCurrentCell(row, self._queue_focus_column)
        self.queue_table.scrollToItem(self.queue_table.currentItem())

    def _style_bottom_message_label(self) -> None:
        if self._last_bottom_error:
            danger = rgba_css(DesignTokens.semantic("danger")["text"])
            self.bottom_error_label.setStyleSheet(
                f"color: {danger}; font-size: 12px; font-weight: 500;"
            )
        else:
            muted = rgba_css(DesignTokens.text_muted())
            self.bottom_error_label.setStyleSheet(f"color: {muted}; font-size: 11px;")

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

    def _clear_persistent_error(self) -> None:
        self._last_bottom_error = ""
        self.bottom_error_label.setText("")
        self.bottom_error_label.setToolTip("")
        self.copy_error_btn.hide()
        self._style_bottom_message_label()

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
                self._apply_priority_colors(cell, item.priority)
        self.subtitle_table.viewport().update()

    def _setup_signals(self) -> None:
        self.model.layoutChanged.connect(self._on_model_changed)
        self.model.modelReset.connect(self._on_model_changed)
        self.model.dataChanged.connect(self._on_model_data_changed)
        sel_model = self.subtitle_table.selectionModel()
        if sel_model is not None:
            sel_model.currentRowChanged.connect(self._on_subtitle_row_changed)
        self.subtitle_table.clicked.connect(lambda idx: self._on_subtitle_row_changed(idx))
        self.workspace.project_about_to_change.connect(self._commit_subtitle_editor)
        self.workspace.project_loaded.connect(self._on_workspace_project_loaded)
        self.workspace.project_context_loaded.connect(self._sync_original_audio_checkbox)
        self.workspace.shadow_report_changed.connect(self._refresh_queue)
        self.workspace.gap_scan_changed.connect(self._on_gap_review_changed)
        self.workspace.review_state_changed.connect(self._refresh_queue)
        self.workspace.relisten_cache_changed.connect(self._reload_persisted_relisten_cache)
        self.workspace.gap_scan_changed.connect(self._invalidate_agent_undo)
        self.workspace.review_state_changed.connect(self._invalidate_agent_undo)
        self.workspace.shadow_report_changed.connect(self._invalidate_agent_undo)
        self.workspace.processing_changed.connect(self._sync_processing_controls)
        self.workspace.dirty_changed.connect(lambda _: self._refresh_confirm_action_text())
        self.workspace.dirty_changed.connect(lambda _: self._refresh_save_state_label())
        self.workspace.dirty_changed.connect(self._sync_agent_undo_controls)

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

        for key, callback in (("Alt+Up", lambda: self._next_review_item(-1)),
                              ("Alt+Down", self._next_review_item),
                              ("Alt+Return", self._adopt_selected_item_correction)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
        self.queue_table.setToolTip(self.tr("Alt+↑/↓ 上一条或下一条 · 空格试听 · Alt+回车采纳校正 · Ctrl+R 重译"))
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
        self._reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()
        if sub_path:
            self._shadow_jobs.request()

    def _on_workspace_project_loaded(self, path: str) -> None:
        if self._pending_auto_review is not None:
            self.cancel_active_operation()
        if self._queue_filter in DELIVERY_FILTERS:
            self._queue_filter = "all"
            self.filter_all_btn.setChecked(True)
        self._draft_time = ""
        self._visible_items = []
        self._selected_item = None
        self._queue_render_keys = []
        self.queue_table.clearSelection()
        self._notify_shadow = False
        self._clear_persistent_error()
        self._stop_comparison()
        self._compare_cache.clear()
        self._persisted_compare_cache = {}
        self._multipass_cache.clear()
        self._persisted_relisten_cache = {}
        self._auto_gap_cache.clear()
        self.semantic_scan_btn.setToolTip(self._scan_tooltip)
        self._multipass_target = None
        self._multipass_audio_signature = None
        self.audition_controller.set_use_original_audio(False)
        self.stop_audition()
        self.update_empty_state()
        self._refresh_save_state_label()
        self._sync_agent_undo_controls()
        if self._is_tab_sleeping():
            self._queue_refresh_pending = True
            return
        self._sync_original_audio_checkbox()
        self._refresh_confirm_action_text()
        self._reload_persisted_relisten_cache(refresh_inspector=False)
        self._refresh_queue()

    def _on_model_changed(self, *_) -> None:
        self._invalidate_agent_undo()
        self.update_empty_state()
        self.stop_audition()
        self._refresh_queue()

    def _on_model_data_changed(self, top_left, bottom_right, roles) -> None:
        is_data_edit = (not roles) or (Qt.EditRole in roles)
        if is_data_edit:
            self._invalidate_agent_undo()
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
        self._set_subtitle_table_visible(self.subtitle_table.isHidden())
        if self._compact_review:
            self._table_visible_before_compact = not self.subtitle_table.isHidden()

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
        )
        self._attach_gap_readings(self._all_items)
        self._include_agent_advisories(complete)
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
        self._populate_queue_table(preserve_selection=True, counts=counts)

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

    def audition_row(self, row: Optional[int] = None, *, toggle: bool = True) -> bool:
        if self.subtitle_table.currentIndex().column() in (0, 1):
            self._commit_subtitle_editor()
        if row is None:
            row = self._current_row()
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
            muted = rgba_css(DesignTokens.text_muted())
            self.shortcut_hint_label.setStyleSheet(f"color: {muted}; font-size: 11px;")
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

    def _on_audition_error(self, message: str) -> None:
        if self._tab_active:
            InfoBar.warning(self.tr("试听失败"), message, duration=3000, parent=self)

    def _on_shortcut_audition(self) -> None:
        if self.isVisible():
            self.audition_row()

    def _on_shortcut_save(self) -> None:
        if self.isVisible():
            self.save_current_subtitle(notify=True)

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
                self.merge_selected_rows(rows)
            event.accept()
        elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_R:
            queue_rows = self._editable_rows_from_items(self._selected_queue_items())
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

    def _commit_subtitle_editor(self, *, flush=True) -> None:
        if self.subtitle_table.state() == QAbstractItemView.EditingState:
            for editor in self.subtitle_table.viewport().findChildren(QLineEdit, options=Qt.FindDirectChildrenOnly):
                if not editor.isHidden():
                    self.subtitle_table.commitData(editor)
                    self.subtitle_table.closeEditor(editor, QAbstractItemDelegate.NoHint)
        if flush:
            self.flush_pending_refresh()

    def cancel_active_operation(self) -> None:
        if self._pending_auto_review is not None:
            self._pending_auto_review = None
            self.workspace.set_processing(self, False)
            self.task_progress.cancel(self.tr("已取消自动体检和快听"))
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
                if self.load_subtitle_file(path):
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
        self._pending_auto_review = None
        self._shadow_jobs.stop()
        self._stop_comparison()
        if self._local_worker is not None:
            self._local_worker.stop()
            self._local_worker = None
        self.workspace.set_processing(self, False)
        if self._owns_audition_controller:
            self._audio_player.cleanup()
        super().closeEvent(event)

# -*- coding: utf-8 -*-
"""Reusable Fluent workbench & dialogs for Glossary, Do-Not-Translate, Hit Stats, and Affected-Row Retranslation."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.components.glossary_actions import GlossaryRuleController
from app.components.glossary_dialogs import (
    _match_mode_from_label,
    ExtractionPromptDialog,
    GlossaryHelpDialog,
    CompiledPromptPreviewDialog,
    QuickAddTermDialog,
    CastPairDialog,
    ProjectImportPickerDialog,
    AffectedRowsRetranslateDialog,
)
from app.components.glossary_stats_preview import GlossaryStatsPreview
from app.components.glossary_table import (
    RuleTable, dnt_items, glossary_items, invoke_rule, render_dnt_controls, render_glossary_controls, rule_index,
)
from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence, QStandardItem
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QPushButton,
    QMessageBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QShortcut,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    RoundMenu,
    TransparentDropDownPushButton,
    TransparentToolButton,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SearchLineEdit,
    SegmentedWidget,
    SingleDirectionScrollArea,
    StrongBodyLabel,
    SwitchButton,
    TableWidget,
    TextEdit,
    TransparentPushButton,
    setFont,
)

from app.common.config import cfg
from app.components.current_page_stack import CurrentPageStack
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    PAGE_SPACING,
    RADIUS_MD,
    apply_page_font,
    apply_table_polish,
    DesignTokens,
    SemanticBadge,
    SoftToggleButton,
    SurfaceCard,
    TaskBusyBar,
    rgba_css,
    _connect_theme_listener,
)
from app.core.entities import TargetLanguageEnum
from app.core.subtitle_processor.auto_glossary import (
    build_auto_glossary,
)
from app.core.subtitle_processor.term_rules import (
    AffectedRowImpact,
    compile_rule_pattern,
    compute_glossary_stats,
    find_affected_rows_for_glossary_changes,
    find_dnt_spans,
    mask_texts_for_dnt,
    match_glossary_for_texts,
    trim_subtitle_ending_protected,
    validate_match_pattern,
)
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry,
    GlossaryEntry,
    ProjectTranslationContext,
    format_dnt_lines,
    format_glossary_lines,
    resolve_glossary_conflicts,
    list_saved_project_contexts,
    load_default_context,
    normalize_glossary_language,
    save_default_context,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.thread.glossary_extract_thread import AutoGlossaryExtractThread

logger = setup_logger("glossary_workbench")


class _ScopeCombo(ComboBox):
    """Keep the full project name in the popup and shorten only the displayed text."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._display_name()

    def _display_name(self):
        label = self.currentText()
        self.setToolTip(label)
        QPushButton.setText(self, self.fontMetrics().elidedText(label, Qt.ElideMiddle, max(0, self.width() - 44)))


class GlossaryWorkbenchWidget(QWidget):
    """Full-featured Glossary, Do-Not-Translate, Hit Stats, and Background/Style editor widget."""

    context_saved = pyqtSignal(object)          # ProjectTranslationContext
    locate_row_requested = pyqtSignal(int, str) # 0-based row_index, term_label
    retranslate_rows_requested = pyqtSignal(list)

    def __init__(
        self,
        workspace: Optional[SubtitleWorkspace] = None,
        *,
        subtitle_path: Optional[str] = None,
        video_path: Optional[str] = None,
        show_save_button: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.workspace = workspace
        self._explicit_subtitle_path = subtitle_path
        self._explicit_video_path = video_path
        self._show_save_button = show_save_button

        self._ctx: Optional[ProjectTranslationContext] = None
        self._ctx_path: Optional[Path] = None
        self._loaded_paths = None
        self._loaded_revision: Optional[int] = None
        self._before_save_snapshot: Optional[ProjectTranslationContext] = None
        self._using_global_scope: bool = False
        self._global_selected = False
        self._extract_origin = None
        self._reload_pending = False
        self._discard_on_switch = False
        self._compact = True
        self._current_language: str = "简体中文"
        self._glossary_filter: str = "all"
        self._glossary_entries: List[GlossaryEntry] = []
        self._dnt_entries: List[DoNotTranslateEntry] = []
        self._extract_thread: Optional[AutoGlossaryExtractThread] = None
        self._loading_ui = False
        self._emitting_self_update = False

        self.stats = GlossaryStatsPreview(self)
        self.rules = GlossaryRuleController(self, self.stats)
        self.stats.tables_ready.connect(self.rules.render_glossary_table)
        self.stats.tables_ready.connect(self.rules.render_dnt_table)

        self._init_ui()
        self._bind_workspace()
        _connect_theme_listener(self, self._on_theme_changed)
        self.reload_context()

    @property
    def notifications(self):
        return InfoBar

    @property
    def _stats_by_index(self):
        return self.stats.by_index

    @property
    def _dnt_hit_rows(self):
        return self.stats.dnt_hits

    @property
    def _status_action_kind(self):
        return self.stats.status_action

    def _move_glossary_to_dnt(self, idx: int):
        return self.rules.move_glossary_to_dnt(idx)

    def _add_empty_glossary_row(self):
        return self.rules.add_empty_glossary_row()

    def _jump_next_unfollowed(self, real_idx: int):
        return self.rules.jump_next_unfollowed(real_idx)

    def _jump_next_hit(self, real_idx: int):
        return self.rules.jump_next_hit(real_idx)

    def _jump_next_dnt_hit(self, dnt_idx: int):
        return self.rules.jump_next_dnt_hit(dnt_idx)

    def _render_dnt_table(self):
        return self.rules.render_dnt_table()

    def _set_dnt_case(self, idx: int, case_sensitive: bool):
        return self.rules.set_dnt_case(idx, case_sensitive)

    def refresh_stats_only(self):
        return self.stats.refresh_stats_only()

    def _on_status_action_clicked(self):
        return self.stats.on_status_action_clicked()

    def _fill_glossary_test_sample(self):
        return self.stats.fill_glossary_test_sample()

    def _fill_dnt_preview_sample(self):
        return self.stats.fill_dnt_preview_sample()

    # ------------------------------------------------------------------ UI Setup

    def _init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # 1. Top Scope, Language & Live Status Card
        self.scope_card = SurfaceCard(self, radius=RADIUS_MD)
        scope_card_lay = QVBoxLayout(self.scope_card)
        scope_card_lay.setContentsMargins(12, 10, 12, 10)
        scope_card_lay.setSpacing(8)

        scope_lay = QHBoxLayout()
        scope_lay.setSpacing(8)

        self.scope_combo = _ScopeCombo(self.scope_card)
        self.scope_combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.scope_combo.setMinimumWidth(140)
        self.scope_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)

        self.lang_label = CaptionLabel(self.tr("目标语言："), self.scope_card)
        self.lang_combo = ComboBox(self.scope_card)
        self.lang_combo.setFixedWidth(128)
        self.lang_combo.setToolTip(self.tr("术语表按目标语言独立保存；禁翻表与背景风格在各语言间共享"))
        self.lang_combo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self._populate_language_combo()
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)

        self.transfer_btn = TransparentDropDownPushButton(self.tr("导入导出"), self.scope_card)
        self.transfer_btn.setToolTip(self.tr("从其他项目复制规则，或导入/导出 JSON 预设"))
        self.transfer_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        menu = RoundMenu(parent=self.transfer_btn)
        for icon, title, handler in (
            (FIF.LIBRARY, self.tr("从其他项目导入"), self._import_from_other_project),
            (FIF.DOWNLOAD, self.tr("导入 JSON 预设"), self._import_json_file),
            (FIF.SHARE, self.tr("导出 JSON 预设"), self._export_json_file),
        ):
            action = Action(icon, title, menu)
            action.triggered.connect(handler)
            menu.addAction(action)
        self.transfer_btn.setMenu(menu)

        self.save_btn = PrimaryPushButton(FIF.SAVE, self.tr("保存设置"), self.scope_card)
        self.save_btn.setToolTip(self.tr("保存当前全部修改；若当前字幕已翻译，保存后会自动检测受影响行并提示一键重译"))
        self.save_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.save_btn.clicked.connect(self.save_changes)
        self.save_btn.setVisible(self._show_save_button)

        scope_lay.addWidget(self.scope_combo, 1)
        scope_lay.addWidget(self.lang_label)
        scope_lay.addWidget(self.lang_combo)
        scope_lay.addWidget(self.transfer_btn)
        scope_lay.addWidget(self.save_btn)
        scope_card_lay.addLayout(scope_lay)

        # Dynamic plain-language context & dirty-state strip
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.scope_status_badge = SemanticBadge(self.tr("就绪"), self.scope_card, tone="info")
        self.scope_status_label = CaptionLabel("", self.scope_card)
        self.scope_status_label.setWordWrap(True)
        self.scope_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_action_btn = TransparentPushButton("", self.scope_card)
        self.status_action_btn.setFixedHeight(24)
        self.status_action_btn.clicked.connect(self.stats.on_status_action_clicked)
        self.status_action_btn.hide()
        status_row.addWidget(self.scope_status_badge)
        status_row.addWidget(self.scope_status_label, 1)
        status_row.addWidget(self.status_action_btn)
        scope_card_lay.addLayout(status_row)
        root.addWidget(self.scope_card)

        # 2. Sub-Tabs (Glossary | Do-Not-Translate | Background & Style)
        tab_bar_row = QHBoxLayout()
        self.pivot = SegmentedWidget(self)
        self.pivot.setFixedHeight(34)
        self.pivot.addItem("glossary", self.tr("术语表"))
        self.pivot.addItem("dnt", self.tr("禁翻表"))
        self.pivot.addItem("context", self.tr("背景与风格"))
        self.pivot.setCurrentItem("glossary")
        self.pivot.currentItemChanged.connect(self._on_tab_changed)
        tab_bar_row.addWidget(self.pivot)
        self.summary_caption = CaptionLabel("", self)
        self.summary_caption.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.summary_caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        tab_bar_row.addWidget(self.summary_caption, 1)
        root.addLayout(tab_bar_row)

        self.stack = CurrentPageStack(self)
        self.glossary_page = self._build_glossary_page()
        self.dnt_page = self._build_dnt_page()
        self.context_page = self._build_context_page()
        self.stack.addWidget(self.glossary_page)
        self.stack.addWidget(self.dnt_page)
        self.stack.addWidget(self.context_page)
        root.addWidget(self.stack, 1)

        self._apply_theme_styles()
        apply_page_font(self)

    @staticmethod
    def _empty_label(table):
        label = CaptionLabel("", table.viewport())
        label.setAlignment(Qt.AlignCenter)
        label.setAttribute(Qt.WA_TransparentForMouseEvents)
        label.setWordWrap(True)
        layout = QVBoxLayout(table.viewport())
        layout.setContentsMargins(4, 0, 4, 0)
        layout.addWidget(label)
        return label

    def _apply_theme_styles(self):
        muted = rgba_css(DesignTokens.text_muted())
        secondary = rgba_css(DesignTokens.text_secondary())
        danger = DesignTokens.semantic("danger")["text"].name()
        for lbl in (
            self.scope_status_label,
            self.glossary_guide_label,
            self.dnt_guide_label,
            self.context_guide_label,
            self.bg_hint_label,
            self.style_hint_label,
            self.bg_count_label,
            self.style_count_label,
            self.glossary_edit_hint,
            self.extract_status_label,
        ):
            lbl.setStyleSheet(f"color: {secondary};")
        self.summary_caption.setStyleSheet(f"color: {muted};")
        self.glossary_validation_label.setStyleSheet(f"color: {danger}; font-weight: 600;")
        self.dnt_validation_label.setStyleSheet(f"color: {danger}; font-weight: 600;")
        self.stats.update_extract_prompt_indicator()

    def _on_theme_changed(self, *_):
        self._apply_theme_styles()
        self.stats.update_glossary_test_preview()
        self.stats.update_dnt_preview()
        self._schedule_workspace_stats()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 840
        self.lang_label.setVisible(self.width() >= 680)
        if compact != self._compact:
            self._compact = compact
            self.stats.update_summary_caption()
            self.stats.update_extract_prompt_indicator()
            # Keep active delegate editors alive until commit.
            if self._editing_rule():
                self.stats.timer.start()
            else:
                self.rules.render_glossary_table()
                self.rules.render_dnt_table()

    def _populate_language_combo(self, extra_languages: Sequence[str] = ()):
        blocker = QSignalBlocker(self.lang_combo)
        current = self.lang_combo.currentText()
        langs: List[str] = [e.value for e in TargetLanguageEnum]
        for extra in extra_languages:
            clean = normalize_glossary_language(extra)
            if clean and clean not in langs:
                langs.insert(0, clean)
        self.lang_combo.clear()
        self.lang_combo.addItems(langs)
        if current and current in langs:
            self.lang_combo.setCurrentText(current)
        del blocker

    def _build_glossary_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # Contextual guide strip
        self.glossary_guide_label = CaptionLabel(
            self.tr("固定原文的指定译法（人名、专有名词等，按当前目标语言独立保存）。双击表格单元格可直接编辑；点「确认」升级为严格遵守告警。"),
            page,
        )
        self.glossary_guide_label.setWordWrap(True)
        self.glossary_guide_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.glossary_guide_label)

        # Toolbar row 1: Toggles & Extraction
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.glossary_enable_check = CheckBox(self.tr("启用术语表"), page)
        self.glossary_enable_check.setChecked(True)
        self.glossary_enable_check.setToolTip(self.tr("关闭后，翻译当前项目的该目标语言时将跳过整个术语表"))
        self.glossary_enable_check.stateChanged.connect(self._on_glossary_toggle_changed)

        self.auto_glossary_check = CheckBox(self.tr("翻译前自动添加"), page)
        self.auto_glossary_check.setChecked(True)
        self.auto_glossary_check.setToolTip(
            self.tr("开启后，翻译前会自动扫描字幕中的高频人名与专有名词并以「自动添加」加入（不会覆盖已确认或已忽略条目）")
        )
        self.auto_glossary_check.stateChanged.connect(self._on_auto_glossary_toggle_changed)

        self.edit_extract_prompt_btn = TransparentPushButton(FIF.EDIT, self.tr("提取提示词"), page)
        self.edit_extract_prompt_btn.setToolTip(self.tr("查看或自定义「立即提取 / 自动添加」使用的 AI 提取提示词"))
        self.edit_extract_prompt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.edit_extract_prompt_btn.clicked.connect(self._open_extraction_prompt_dialog)

        self.extract_now_btn = PushButton(FIF.SYNC, self.tr("立即提取"), page)
        self.extract_now_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.extract_now_btn.clicked.connect(self.extract_terms_now)

        self.paste_glossary_btn = TransparentPushButton(FIF.PASTE, self.tr("批量粘贴"), page)
        self.paste_glossary_btn.setToolTip(self.tr("支持每行「原文 -> 译文」或 Tab 分隔批量导入"))
        self.paste_glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.paste_glossary_btn.clicked.connect(self.rules.batch_paste_glossary)

        add_btn_cls = PushButton if self._show_save_button else PrimaryPushButton
        self.add_glossary_btn = add_btn_cls(FIF.ADD, self.tr("添加术语"), page)
        self.add_glossary_btn.setToolTip(self.tr("新增一条人工确认术语（自动进入编辑状态）"))
        self.add_glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.add_glossary_btn.clicked.connect(self.rules.add_empty_glossary_row)

        ctrl.addWidget(self.glossary_enable_check)
        ctrl.addWidget(self.auto_glossary_check)
        ctrl.addStretch(1)
        ctrl.addWidget(self.edit_extract_prompt_btn)
        self.web_research_btn = PushButton(FIF.LINK, self.tr("联网调查"), page)
        self.web_research_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.web_research_btn.clicked.connect(lambda: self.investigate_web())
        ctrl.addWidget(self.web_research_btn)
        ctrl.addWidget(self.extract_now_btn)
        lay.addLayout(ctrl)

        # Live extraction progress banner (hidden when idle)
        self.extract_progress_card = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
        ext_lay = QVBoxLayout(self.extract_progress_card)
        ext_lay.setContentsMargins(12, 4, 12, 4)
        ext_lay.setSpacing(6)
        ext_top = QHBoxLayout()
        ext_top.setSpacing(8)
        self.extract_status_label = CaptionLabel("", self.extract_progress_card)
        self.extract_status_label.setWordWrap(True)
        self.extract_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.cancel_extract_btn = TransparentPushButton(FIF.CANCEL, self.tr("取消提取"), self.extract_progress_card)
        self.cancel_extract_btn.setFixedHeight(24)
        self.cancel_extract_btn.clicked.connect(self._cancel_extraction)
        ext_top.addWidget(self.extract_status_label, 1)
        ext_top.addWidget(self.cancel_extract_btn)
        self.extract_busy_bar = TaskBusyBar(self.extract_progress_card, start=False)
        ext_lay.addLayout(ext_top)
        ext_lay.addWidget(self.extract_busy_bar)
        self.extract_progress_card.hide()
        lay.addWidget(self.extract_progress_card)

        # Toolbar row 2: Search + Rejected management + Add actions
        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)
        self.glossary_search = SearchLineEdit(page)
        self.glossary_search.setPlaceholderText(self.tr("搜索原文、译文或备注"))
        self.glossary_search.setFixedHeight(COMPACT_CONTROL_HEIGHT)

        self.show_rejected_check = CheckBox(self.tr("显示已忽略"), page)
        self.show_rejected_check.setToolTip(self.tr("显示被删除/屏蔽的术语（已忽略条目会阻止自动提取再次加回）"))
        self.show_rejected_check.stateChanged.connect(self._on_show_rejected_changed)

        self.clear_rejected_btn = TransparentToolButton(FIF.DELETE, page)
        self.clear_rejected_btn.setToolTip(self.tr("清空已忽略记录，允许下次提取时重新发现这些术语"))
        self.clear_rejected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.clear_rejected_btn.clicked.connect(self.rules.clear_rejected_entries)

        filter_row.addWidget(self.glossary_search, 1)
        filter_row.addWidget(self.show_rejected_check)
        filter_row.addWidget(self.clear_rejected_btn)
        filter_row.addWidget(self.paste_glossary_btn)
        filter_row.addWidget(self.add_glossary_btn)
        lay.addLayout(filter_row)

        # Quick status filter pills & batch confirm bar
        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        self.filter_all_btn = SoftToggleButton(self.tr("全部"), parent=page, tone="accent", pill=True, compact=True)
        self.filter_verified_btn = SoftToggleButton(
            self.tr("人工确认"), parent=page, tone="success", pill=True, show_dot=True, compact=True
        )
        self.filter_web_btn = SoftToggleButton(
            self.tr("联网核实"), parent=page, tone="info", pill=True, compact=True
        )
        self.filter_suggested_btn = SoftToggleButton(
            self.tr("自动待核对"), parent=page, tone="info", pill=True, show_dot=True, compact=True
        )
        self.filter_unfollowed_btn = SoftToggleButton(
            self.tr("未遵守"), parent=page, tone="danger", pill=True, show_dot=True, compact=True
        )
        self.filter_all_btn.setToolTip(self.tr("显示全部有效术语"))
        self.filter_verified_btn.setToolTip(self.tr("仅看「人工确认」术语（翻译严格遵循且启用未遵守告警）"))
        self.filter_suggested_btn.setToolTip(self.tr("仅看「自动添加」候选术语（待人工核对确认）"))
        self.filter_unfollowed_btn.setToolTip(self.tr("仅看当前已译字幕中尚未遵守指定译文的术语"))
        self.filter_all_btn.setChecked(True)

        self._filter_buttons = {
            "all": self.filter_all_btn,
            "verified": self.filter_verified_btn,
            "web": self.filter_web_btn,
            "suggested": self.filter_suggested_btn,
            "unfollowed": self.filter_unfollowed_btn,
        }
        for key, btn in self._filter_buttons.items():
            btn.clicked.connect(lambda _=False, k=key: self._set_glossary_filter(k))
            pills_row.addWidget(btn)

        pills_row.addStretch(1)
        self.confirm_all_auto_btn = TransparentPushButton(FIF.ACCEPT, self.tr("全部确认"), page)
        self.confirm_all_auto_btn.setFixedHeight(28)
        self.confirm_all_auto_btn.setToolTip(
            self.tr("将当前语言的全部「自动添加」术语一次性升级为「人工确认」（开启严格遵守检查）")
        )
        self.confirm_all_auto_btn.clicked.connect(self._confirm_all_suggested)
        self.confirm_all_auto_btn.hide()
        pills_row.addWidget(self.confirm_all_auto_btn)

        self.glossary_edit_hint = CaptionLabel(self.tr("双击编辑 · 悬停表头看说明"), page)
        pills_row.addWidget(self.glossary_edit_hint)
        lay.addLayout(pills_row)

        # Glossary Table
        self.glossary_table = RuleTable(page, 9, (1, 2, 3, 8))
        self.glossary_search.textChanged.connect(self.glossary_table.queue_search)
        self.glossary_table.searchApplied.connect(self.rules.update_glossary_empty)
        apply_table_polish(self.glossary_table, radius=RADIUS_MD)
        self.glossary_table.setMinimumHeight(124)
        headers = [
            (self.tr("启用"), self.tr("取消勾选可暂时停用该术语，但保留记录方便日后重新开启")),
            (self.tr("原文"), self.tr("字幕原文中要匹配的词（双击编辑；正则模式下填正则表达式）")),
            (self.tr("译文"), self.tr("期望模型在译文中固定使用的翻译结果（双击编辑）")),
            (self.tr("备注"), self.tr("可选说明（如角色身份/设定），会一并提供给模型帮助理解语境")),
            (self.tr("匹配方式"), self.tr("普通文本：精准匹配字面词；正则：用正则表达式匹配多种形态")),
            (
                self.tr("来源"),
                self.tr("人工确认：严格遵循并触发未遵守红标；自动添加：AI 候选建议，编辑或点「确认」后升级；已忽略：已屏蔽不再自动加回"),
            ),
            (
                self.tr("命中 / 未遵守"),
                self.tr("当前项目字幕中的命中行数与未遵守行数；点击可直接跳转到对应字幕行"),
            ),
            (
                self.tr("操作"),
                self.tr("确认：升级为人工术语；转禁翻：改为原样保留不翻译；删除：移入「已忽略」防止自动提取再次加回"),
            ),
            (self.tr("错听别名"), self.tr("用竖线 | 分隔多个别名。点击联网来源可打开网页核查。")),
        ]
        self.glossary_table.source.setHorizontalHeaderLabels([h[0] for h in headers])
        for col_idx, (_, tip) in enumerate(headers):
            item = self.glossary_table.source.horizontalHeaderItem(col_idx)
            if item is not None:
                item.setToolTip(tip)
        self.glossary_table.verticalHeader().setVisible(False)
        self.glossary_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.glossary_table.setAlternatingRowColors(True)
        self.glossary_table.source.itemChanged.connect(self.rules.on_glossary_item_edited)
        gh = self.glossary_table.horizontalHeader()
        gh.setMinimumSectionSize(42)
        gh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.glossary_table.setColumnWidth(0, 48)
        self.glossary_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        gh.setSectionResizeMode(1, QHeaderView.Stretch)
        gh.setSectionResizeMode(2, QHeaderView.Stretch)
        gh.setSectionResizeMode(3, QHeaderView.Stretch)
        for col in range(4, 8):
            gh.setSectionResizeMode(col, QHeaderView.Fixed)
        gh.setSectionResizeMode(8, QHeaderView.Interactive)
        gh.moveSection(8, 4)
        self.glossary_table.setColumnWidth(8, 110)
        self._glossary_empty = self._empty_label(self.glossary_table)
        self.glossary_validation_label = CaptionLabel("", page)
        self.glossary_validation_label.setVisible(False)
        self.glossary_validation_label.setWordWrap(True)
        self.glossary_validation_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.glossary_validation_label)
        lay.addWidget(self.glossary_table, 1)

        # Live match test bar
        test_card = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
        test_lay = QVBoxLayout(test_card)
        test_lay.setContentsMargins(12, 6, 12, 6)
        test_lay.setSpacing(4)
        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        test_row.addWidget(CaptionLabel(self.tr("命中测试："), test_card))
        self.glossary_test_input = LineEdit(test_card)
        self.glossary_test_input.setPlaceholderText(self.tr("输入一句字幕，实时验证哪些术语会命中"))
        self.glossary_test_input.setFixedHeight(28)
        self.glossary_test_input.textChanged.connect(self.stats.update_glossary_test_preview)
        self.glossary_fill_sample_btn = TransparentPushButton(self.tr("填入字幕示例"), test_card)
        self.glossary_fill_sample_btn.setFixedHeight(26)
        self.glossary_fill_sample_btn.setToolTip(self.tr("从当前项目自动选取一句字幕填入测试框"))
        self.glossary_fill_sample_btn.clicked.connect(self.stats.fill_glossary_test_sample)
        self.glossary_fill_sample_btn.hide()
        test_row.addWidget(self.glossary_test_input, 1)
        test_row.addWidget(self.glossary_fill_sample_btn)

        self.glossary_test_result = CaptionLabel("", test_card)
        self.glossary_test_result.setWordWrap(True)
        self.glossary_test_result.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        test_lay.addLayout(test_row)
        test_lay.addWidget(self.glossary_test_result)
        lay.addWidget(test_card)

        self._save_shortcut = QShortcut(QKeySequence("Ctrl+S"), self)
        self._save_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._save_shortcut.activated.connect(self._on_shortcut_save)
        return page

    def _on_shortcut_save(self):
        if self.isVisible() and self._ctx is not None:
            self.save_changes(prompt_retranslate=True)

    def _build_dnt_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.dnt_guide_label = CaptionLabel(
            self.tr("原样保留品牌名、缩写、特殊标签或口癖；翻译与去除句末标点时全程锁定不被修改。禁翻表在所有目标语言间共享，且优先级高于术语表。"),
            page,
        )
        self.dnt_guide_label.setWordWrap(True)
        self.dnt_guide_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.dnt_guide_label)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.dnt_enable_check = CheckBox(self.tr("启用禁翻表"), page)
        self.dnt_enable_check.setChecked(True)
        self.dnt_enable_check.setToolTip(self.tr("关闭后，翻译和去句末标点时将不再锁定下方禁翻内容"))
        self.dnt_enable_check.stateChanged.connect(self._on_dnt_toggle_changed)

        self.paste_dnt_btn = TransparentPushButton(FIF.PASTE, self.tr("批量粘贴"), page)
        self.paste_dnt_btn.setToolTip(self.tr("每行一条文本，批量添加到禁翻表"))
        self.paste_dnt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.paste_dnt_btn.clicked.connect(self.rules.batch_paste_dnt)

        add_btn_cls = PushButton if self._show_save_button else PrimaryPushButton
        self.add_dnt_btn = add_btn_cls(FIF.ADD, self.tr("添加禁翻项"), page)
        self.add_dnt_btn.setToolTip(self.tr("新增一条原样保留规则（自动进入编辑状态）"))
        self.add_dnt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.add_dnt_btn.clicked.connect(self.rules.add_empty_dnt_row)

        ctrl.addWidget(self.dnt_enable_check)
        ctrl.addStretch(1)
        ctrl.addWidget(self.paste_dnt_btn)
        ctrl.addWidget(self.add_dnt_btn)
        lay.addLayout(ctrl)

        self.dnt_table = RuleTable(page, 7, (1, 2))
        self.dnt_table.setMinimumHeight(124)
        apply_table_polish(self.dnt_table, radius=RADIUS_MD)
        dnt_headers = [
            (self.tr("启用"), self.tr("取消勾选可暂时停用该禁翻规则")),
            (self.tr("内容 / 规则"), self.tr("要原样锁死的文本或正则表达式（双击编辑）")),
            (self.tr("备注"), self.tr("可选说明，仅作记录方便管理")),
            (self.tr("匹配方式"), self.tr("普通文本：按字面精准匹配；正则：匹配一类格式（建议先在下方预览测试）")),
            (self.tr("区分大小写"), self.tr("勾选后仅匹配完全一致的大小写，例如 U.S.A. 不匹配 u.s.a.")),
            (self.tr("命中字幕"), self.tr("当前项目字幕中触发该禁翻规则的行数（点击可依次跳转核对）")),
            (self.tr("操作"), self.tr("删除该条禁翻规则")),
        ]
        self.dnt_table.source.setHorizontalHeaderLabels([h[0] for h in dnt_headers])
        for col_idx, (_, tip) in enumerate(dnt_headers):
            item = self.dnt_table.source.horizontalHeaderItem(col_idx)
            if item is not None:
                item.setToolTip(tip)
        self.dnt_table.verticalHeader().setVisible(False)
        self.dnt_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.dnt_table.setAlternatingRowColors(True)
        self.dnt_table.source.itemChanged.connect(self.rules.on_dnt_item_edited)
        dh = self.dnt_table.horizontalHeader()
        dh.setMinimumSectionSize(42)
        dh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.dnt_table.setColumnWidth(0, 48)
        dh.setSectionResizeMode(1, QHeaderView.Stretch)
        dh.setSectionResizeMode(2, QHeaderView.Stretch)
        for col in range(3, 7):
            dh.setSectionResizeMode(col, QHeaderView.Fixed)
        self.dnt_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self._dnt_empty = self._empty_label(self.dnt_table)
        self._dnt_empty.setText(self.tr("暂无禁翻项\n添加需要原样保留的品牌名、英文缩写、标签或特殊口癖"))
        lay.addWidget(self.dnt_table, 1)

        # Live DNT Preview Card
        preview_card = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
        p_lay = QVBoxLayout(preview_card)
        p_lay.setContentsMargins(12, 10, 12, 10)
        p_lay.setSpacing(6)
        self.dnt_validation_label = CaptionLabel("", preview_card)
        self.dnt_validation_label.setVisible(False)
        self.dnt_validation_label.setWordWrap(True)
        self.dnt_validation_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        in_row = QHBoxLayout()
        in_row.setSpacing(8)
        in_row.addWidget(CaptionLabel(self.tr("实时保护预览："), preview_card))
        self.dnt_preview_input = LineEdit(preview_card)
        self.dnt_preview_input.setPlaceholderText(
            self.tr("示例：こちらはProject SEKAIです。来自U.S.A.")
        )
        self.dnt_preview_input.setFixedHeight(28)
        self.dnt_preview_input.textChanged.connect(self.stats.update_dnt_preview)
        self.dnt_fill_sample_btn = TransparentPushButton(self.tr("填入字幕示例"), preview_card)
        self.dnt_fill_sample_btn.setFixedHeight(26)
        self.dnt_fill_sample_btn.setToolTip(self.tr("从当前项目自动选取一句字幕填入预览框"))
        self.dnt_fill_sample_btn.clicked.connect(self.stats.fill_dnt_preview_sample)
        self.dnt_fill_sample_btn.hide()
        in_row.addWidget(self.dnt_preview_input, 1)
        in_row.addWidget(self.dnt_fill_sample_btn)

        self.dnt_preview_output = CaptionLabel("", preview_card)
        self.dnt_preview_output.setWordWrap(True)
        self.dnt_preview_output.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        p_lay.addWidget(self.dnt_validation_label)
        p_lay.addLayout(in_row)
        p_lay.addWidget(self.dnt_preview_output)
        lay.addWidget(preview_card)
        return page

    def _build_context_page(self) -> QWidget:
        scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }")
        page = QWidget()
        scroll.setWidget(page)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 12, 0)
        lay.setSpacing(8)

        self.context_guide_label = CaptionLabel(
            self.tr("向 AI 说明作品背景、人物称呼与整体口吻，提升人称与语气一致性。此页内容在当前项目的所有目标语言间共享。"),
            page,
        )
        self.context_guide_label.setWordWrap(True)
        self.context_guide_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.context_guide_label)

        bg_header = QHBoxLayout()
        bg_header.setSpacing(8)
        bg_header.addWidget(StrongBodyLabel(self.tr("人工背景与人物关系"), page))
        self.bg_count_label = CaptionLabel(self.tr("0 字"), page)
        bg_header.addWidget(self.bg_count_label)
        bg_header.addStretch(1)
        self.context_preview_btn = TransparentPushButton(FIF.VIEW, self.tr("预览最终提示词"), page)
        self.context_preview_btn.setFixedHeight(28)
        self.context_preview_btn.setToolTip(self.tr("查看当前背景、风格与启用术语组合成的完整 AI 参考提示"))
        self.context_preview_btn.clicked.connect(self.open_prompt_preview)
        self.clear_context_btn = TransparentPushButton(FIF.DELETE, self.tr("清空背景与风格"), page)
        self.clear_context_btn.setFixedHeight(28)
        self.clear_context_btn.clicked.connect(self._confirm_clear_background_and_style)
        bg_header.addWidget(self.context_preview_btn)
        bg_header.addWidget(self.clear_context_btn)

        self.bg_hint_label = CaptionLabel(
            self.tr("建议 1–3 句话说明题材、主角称呼与人物关系；如需声优名校对，可写「角色名役 = 声优名」。"),
            page,
        )
        self.bg_hint_label.setWordWrap(True)
        self.bg_hint_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        self.background_edit = TextEdit(page)
        self.background_edit.setPlaceholderText(
            self.tr("例如：日本漫改剧情片，男主被称作“宅男（オタク）”，女主叫“黑田（黒田）”。也可填写「角色役 = 声优」。")
        )
        self.background_edit.setMinimumHeight(78)
        self.background_edit.textChanged.connect(self._on_context_text_changed)

        style_header = QHBoxLayout()
        style_header.setSpacing(8)
        style_header.addWidget(StrongBodyLabel(self.tr("翻译风格与特殊要求"), page))
        self.style_count_label = CaptionLabel(self.tr("0 字"), page)
        style_header.addWidget(self.style_count_label)
        style_header.addStretch(1)

        self.style_hint_label = CaptionLabel(
            self.tr("指定语气（口语/书面）、敬语与称谓习惯，或禁止添加译注等全局翻译规则。"),
            page,
        )
        self.style_hint_label.setWordWrap(True)
        self.style_hint_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        self.style_edit = TextEdit(page)
        self.style_edit.setPlaceholderText(
            self.tr("示例：保持自然口语，保留问答方向与语气，不添加译注。")
        )
        self.style_edit.setMinimumHeight(72)
        self.style_edit.textChanged.connect(self._on_context_text_changed)

        lay.addLayout(bg_header)
        lay.addWidget(self.bg_hint_label)
        lay.addWidget(self.background_edit, 1)
        web_row = QHBoxLayout()
        self.web_summary = TextEdit(page)
        self.web_summary.setReadOnly(True)
        self.web_summary.setFixedHeight(64)
        self.web_summary.setPlaceholderText(self.tr("联网检索摘要会单独保存在这里"))
        self.adopt_web_btn = TransparentPushButton(self.tr("采纳摘要"), page)
        self.adopt_web_btn.clicked.connect(self._adopt_summary)
        web_row.addWidget(self.web_summary, 1)
        web_row.addWidget(self.adopt_web_btn)
        lay.addLayout(web_row)
        cast_header = QHBoxLayout()
        self.cast_label = StrongBodyLabel(self.tr("角色与声优"), page)
        cast_header.addWidget(self.cast_label)
        cast_header.addStretch()
        add = TransparentPushButton(FIF.ADD, self.tr("新增"), page)
        add.clicked.connect(lambda: self._edit_cast_pair(-1))
        self.edit_cast_btn = TransparentPushButton(FIF.EDIT, self.tr("编辑"), page)
        self.edit_cast_btn.clicked.connect(lambda: self._edit_cast_pair(self.cast_table.currentRow()))
        self.delete_cast_btn = TransparentPushButton(FIF.DELETE, self.tr("删除"), page)
        self.delete_cast_btn.clicked.connect(self._delete_cast_pair)
        for button in (add, self.edit_cast_btn, self.delete_cast_btn):
            button.setFixedHeight(28)
            cast_header.addWidget(button)
        lay.addLayout(cast_header)
        self.cast_table = TableWidget(page)
        apply_table_polish(self.cast_table, radius=RADIUS_MD)
        self.cast_table.setColumnCount(4)
        self.cast_table.setHorizontalHeaderLabels([self.tr(x) for x in ("角色", "声优", "角色读音", "声优读音")])
        self.cast_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cast_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.cast_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cast_table.verticalHeader().hide()
        self.cast_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cast_table.setMinimumHeight(140)
        for editor in (self.background_edit, self.style_edit, self.cast_table):
            editor.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.cast_table.itemSelectionChanged.connect(self._cast_selection_changed)
        self.cast_table.cellDoubleClicked.connect(lambda row, _: self._edit_cast_pair(row))
        self.cast_empty = self._empty_label(self.cast_table)
        self.cast_empty.setText(self.tr("暂无配对，可手动新增或从联网核查结果和预设导入"))
        lay.addWidget(self.cast_table, 2)
        lay.addLayout(style_header)
        lay.addWidget(self.style_hint_label)
        lay.addWidget(self.style_edit, 1)
        return scroll

    def _cast_selection_changed(self):
        selected = bool(self.cast_table.selectedItems())
        self.edit_cast_btn.setEnabled(selected)
        self.delete_cast_btn.setEnabled(selected)

    def _render_cast_table(self, selected=-1):
        pairs = self._ctx.cast_pairs
        self.cast_label.setText(self.tr(f"角色与声优 ({len(pairs)})"))
        self.cast_table.setRowCount(0)
        self.cast_table.setRowCount(len(pairs))
        for row, pair in enumerate(pairs):
            for col, value in enumerate((pair.role_ja, pair.va_ja, pair.role_reading, pair.va_reading)):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.cast_table.setItem(row, col, item)
        self.cast_empty.setVisible(not pairs)
        if pairs and selected >= 0:
            self.cast_table.selectRow(min(selected, len(pairs) - 1))
        self._cast_selection_changed()

    def _edit_cast_pair(self, row):
        ctx = self._ctx
        if not ctx or row >= len(ctx.cast_pairs):
            return
        before = list(ctx.cast_pairs)
        origin = self._extraction_scope()
        dialog = CastPairDialog(before[row] if row >= 0 else None, self.window())
        if not dialog.exec_() or origin != self._extraction_scope():
            return
        ctx = self._ctx
        if not ctx or ctx.cast_pairs != before:
            return
        pair = dialog.pair()
        if not pair:
            return
        if any(i != row and (p.role_ja, p.va_ja) == (pair.role_ja, pair.va_ja) for i, p in enumerate(before)):
            InfoBar.warning(self.tr("配对已存在"), self.tr("请编辑已有配对。"), parent=self)
            return
        if row < 0:
            row = len(before)
            ctx.cast_pairs.append(pair)
        else:
            ctx.cast_pairs[row] = pair
        self._render_cast_table(row)
        self.stats.update_summary_caption()

    def _delete_cast_pair(self):
        row = self.cast_table.currentRow()
        if self._ctx and 0 <= row < len(self._ctx.cast_pairs):
            self._ctx.cast_pairs.pop(row)
            self._render_cast_table(row)
            self.stats.update_summary_caption()

    # ------------------------------------------------------------------ Workspace Binding & Reload

    def _bind_workspace(self):
        if self.workspace is None:
            return
        if not (self._explicit_subtitle_path or self._explicit_video_path):
            self.workspace.project_switch_requested.connect(self._confirm_project_switch)
        # Loading, re-linking media and reusing a project all emit this signal.
        self.workspace.project_context_loaded.connect(self._on_workspace_project_changed)
        self.workspace.project_context_updated.connect(self._on_external_context_updated)
        if self.workspace.model is not None:
            self.workspace.model.dataChanged.connect(self._schedule_workspace_stats)
            self.workspace.model.layoutChanged.connect(self._schedule_workspace_stats)
            self.workspace.model.modelReset.connect(self._schedule_workspace_stats)

    def commit_rule_editor(self):
        for table in (self.glossary_table, self.dnt_table):
            table.commit_active_editor()
        if self._editing_rule() and self.focusWidget():
            self.focusWidget().clearFocus()

    def _confirm_project_switch(self, votes):
        if self._reload_pending and self._discard_on_switch:
            return
        self._discard_on_switch = False
        self.commit_rule_editor()
        if not self.has_unsaved_changes():
            return
        # Fail closed if a save is cancelled or validation rejects the draft.
        votes.append(False)
        answer = QMessageBox.question(
            self, self.tr("术语表有未保存修改"),
            self.tr("当前术语表、禁翻表或背景风格有未保存修改，切换项目前是否先保存？"),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        if answer == QMessageBox.Save:
            votes[-1] = self.save_changes(prompt_retranslate=False)
        elif answer == QMessageBox.Discard:
            self._discard_on_switch = True
            self._discard_generation = self.workspace.project_generation
            votes[-1] = True

    def _on_workspace_project_changed(self, *_):
        # A failed load may be followed by an in-place task refresh. Consent to
        # discard applied only to the switch, not to subsequent edits here.
        if (self._discard_on_switch and self.workspace.project_generation == self._discard_generation
                and self._active_paths() == self._loaded_paths):
            self._discard_on_switch = False
        self.stats.timer.stop()
        self._reload_pending = True
        if self.isVisible():
            self._maybe_reload_for_project_switch()

    def _maybe_reload_for_project_switch(self):
        if not self._discard_on_switch and (self.has_unsaved_changes() or self._editing_rule()):
            # An in-place task/context refresh must never replace the draft.
            self._reload_pending = self._active_paths() != self._loaded_paths
            return
        self.reload_context()

    def _schedule_workspace_stats(self, *_):
        if self.isVisible():
            self.stats.timer.start()
        else:
            self.stats.pending = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._reload_pending:
            self._maybe_reload_for_project_switch()
        elif self.stats.pending:
            self.refresh_stats_only()

    def _on_external_context_updated(self, _ctx=None):
        if self._emitting_self_update:
            return
        editing = self.has_unsaved_changes() or self._editing_rule()
        if not self.isVisible() and not editing:
            self._reload_pending = True
            return
        if (self._ctx is not None and isinstance(_ctx, ProjectTranslationContext) and not self._using_global_scope
                and _ctx.project_id == self._ctx.project_id and _ctx.last_write_kind == "auto_glossary"):
            if _ctx.context_revision <= self._before_save_snapshot.context_revision:
                return
            if _ctx.last_manual_revision > self._loaded_revision:
                if not editing:
                    self.reload_context()
                return
            if editing:
                # The editor still refers to the old entry. Commit before replacing
                # the list so the merge sees the user's latest text and decisions.
                self.commit_rule_editor()
                # Merge only suggestions into the draft. Keep the loaded revision
                # so save() still catches intervening manual writes.
                temp = deepcopy(self._ctx)
                temp.do_not_translate = deepcopy(self._dnt_entries)
                temp.do_not_translate_enabled = self.dnt_enable_check.isChecked()
                temp.set_glossary_for_language(self._current_language, self._glossary_entries,
                                               claim_legacy_untagged=False)
                from app.core.subtitle_processor.web_research import ResearchResult
                new_pairs = [p for p in _ctx.cast_pairs if p not in self._before_save_snapshot.cast_pairs]
                for lang, entries in (_ctx.glossary_by_language or {self._current_language: []}).items():
                    evidence = [e for e in entries if e.source_urls and e.status in ("web_verified", "model_suggested")]
                    if evidence or _ctx.web_background or new_pairs:
                        temp.merge_web_research(lang, ResearchResult(
                            evidence, new_pairs, _ctx.web_background,
                        ))
                    if lang:
                        temp.merge_auto_glossary(lang, [
                            (e.source, e.target, e.effective_note()) for e in entries
                            if e.normalized_status() == "model_suggested" and e.enabled
                        ])
                if any(pair not in temp.cast_pairs for pair in new_pairs):
                    return  # Keep the previous snapshot so save detects the conflict.
                self._ctx = temp
            else:
                self._ctx = deepcopy(_ctx)
                self._loaded_revision = _ctx.context_revision
            self.web_summary.setPlainText(self._ctx.web_background)
            self._render_cast_table()
            self._before_save_snapshot = deepcopy(_ctx)
            self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
            self.refresh_stats_only()
            return
        if editing:
            return  # preserve the draft and check the disk revision at save time
        self.reload_context()

    def _active_paths(self) -> Tuple[Optional[str], Optional[str]]:
        if self._explicit_subtitle_path or self._explicit_video_path:
            return self._explicit_subtitle_path, self._explicit_video_path
        if self.workspace is not None:
            sub = self.workspace.subtitle_path
            vid = self.workspace.audition_media_path or getattr(self.workspace.task, "video_path", None)
            return sub, vid
        return None, None

    def _default_target_language(self) -> str:
        if self.workspace is not None:
            ws_lang = normalize_glossary_language(self.workspace.effective_target_language())
            if ws_lang:
                return ws_lang
        return normalize_glossary_language(cfg.target_language.value) or "简体中文"

    def refresh_on_return(self):
        if self._reload_pending or self._ctx is None or self._active_paths() != self._loaded_paths:
            self._maybe_reload_for_project_switch()
        else:
            self.refresh_stats_only()

    def reload_context(self):
        """Reload current project (or global default) context and refresh all UI tables & stats."""
        self._reload_pending = False
        self._discard_on_switch = False
        self.stats.timer.stop()
        self._loading_ui = True
        try:
            sub_path, vid_path = self._active_paths()
            self._loaded_paths = (sub_path, vid_path)
            has_project = bool(sub_path or vid_path)
            # No file at startup is not an explicit request to edit global defaults.
            self._using_global_scope = not has_project or self._global_selected

            blocker = QSignalBlocker(self.scope_combo)
            self.scope_combo.clear()
            if has_project:
                ctx, ctx_path = ProjectTranslationContext.load(sub_path, vid_path)
                self.scope_combo.addItem(f"当前项目：{ctx.project_label}", userData="project")
                self.scope_combo.addItem("全局默认模板", userData="global")
                if self._using_global_scope:
                    self.scope_combo.setCurrentIndex(1)
                    self._ctx = load_default_context()
                    self._ctx_path = None
                else:
                    self.scope_combo.setCurrentIndex(0)
                    self._ctx = ctx
                    self._ctx_path = ctx_path
            else:
                self._using_global_scope = True
                self.scope_combo.addItem("全局默认模板", userData="global")
                self.scope_combo.setCurrentIndex(0)
                self._ctx = load_default_context()
                self._ctx_path = None
            del blocker
            self.scope_combo._display_name()

            self._loaded_revision = self._ctx.context_revision if self._ctx is not None else 0
            self._before_save_snapshot = deepcopy(self._ctx)

            extra_langs = list((self._ctx.glossary_by_language or {}).keys()) if self._ctx else []
            preferred_lang = self._default_target_language()
            self._populate_language_combo([preferred_lang, *extra_langs])
            self._current_language = preferred_lang
            l_blocker = QSignalBlocker(self.lang_combo)
            if self.lang_combo.findText(self._current_language) >= 0:
                self.lang_combo.setCurrentText(self._current_language)
            del l_blocker

            self._load_ctx_into_widgets()
            self.stack.setEnabled(True)
            self.save_btn.setEnabled(True)
        except Exception as exc:
            # A failed load must never leave the previous project's file writable under a new label.
            self._ctx = self._ctx_path = None
            self.stack.setEnabled(False)
            self.save_btn.setEnabled(False)
            logger.warning("加载术语表上下文失败：%s", exc)
            InfoBar.error(self.tr("术语表加载失败"), str(exc), duration=6000, parent=self)
        finally:
            self._loading_ui = False

    def _load_ctx_into_widgets(self):
        ctx = self._ctx
        if ctx is None:
            return
        self._loading_ui = True
        try:
            self.extract_now_btn.setEnabled(not self._using_global_scope and self._extract_thread is None)
            self.extract_now_btn.setToolTip(
                self.tr("请先在主页加载字幕，并在上方切换到「当前项目」后再提取")
                if self._using_global_scope
                else self.tr("用 AI 扫描当前项目字幕，提取高频人名与专有名词（结果标为「自动添加」，核对后点击保存生效）")
            )
            self.glossary_enable_check.setChecked(bool(ctx.glossary_enabled))
            self.auto_glossary_check.setChecked(bool(ctx.auto_glossary_enabled))
            self.auto_glossary_check.setEnabled(bool(ctx.glossary_enabled))
            self.dnt_enable_check.setChecked(bool(ctx.do_not_translate_enabled))
            self.background_edit.setPlainText(ctx.background or "")
            self.web_summary.setPlainText(ctx.web_background)
            self._render_cast_table()
            self.web_research_btn.setEnabled(not self._using_global_scope and self._extract_thread is None)
            self.style_edit.setPlainText(ctx.style_notes or "")

            self._glossary_entries = deepcopy(ctx.glossary_for_language(self._current_language))
            self._dnt_entries = deepcopy(ctx.do_not_translate)
            self._glossary_filter = "all"
            for key, btn in self._filter_buttons.items():
                btn.setChecked(key == "all")
            self.rules.unfollowed_cursors.clear()
            self.rules.hit_cursors.clear()
            self.rules.dnt_cursors.clear()
        finally:
            self._loading_ui = False

        self.stats.update_context_counts()
        self.stats.update_extract_prompt_indicator()
        self.refresh_stats_only()

    def _matches_workspace_language(self):
        return self._current_language == self._default_target_language()

    def _workspace_rows(self) -> List[Dict[str, Any]]:
        if self._using_global_scope or self.workspace is None or self.workspace.model is None:
            return []
        return list((self.workspace.model._data or {}).values())

    @staticmethod
    def _canonical_glossary(entries: Sequence[GlossaryEntry]) -> Tuple[tuple, ...]:
        return tuple(
            (
                e.source.strip(),
                e.target.strip(),
                e.effective_note(),
                e.normalized_match_mode(),
                e.normalized_status(),
                bool(e.enabled),
                tuple(e.aliases),
                e.reading, e.superseded_by, e.source_urls, e.source_kind, e.trust_level,
                e.source_title, e.retrieved_at,
            )
            for e in entries
            if e.source.strip()
        )

    @staticmethod
    def _canonical_dnt(entries: Sequence[DoNotTranslateEntry]) -> Tuple[tuple, ...]:
        return tuple(
            (
                e.pattern,
                (e.note or "").strip(),
                e.normalized_match_mode(),
                bool(e.case_sensitive),
                bool(e.enabled),
            )
            for e in entries
            if e.pattern.strip()
        )

    def has_unsaved_changes(self) -> bool:
        if self._reload_pending and self._discard_on_switch:
            return False
        if self._ctx is None or self._before_save_snapshot is None:
            return False
        snap = self._before_save_snapshot
        if bool(self.glossary_enable_check.isChecked()) != bool(snap.glossary_enabled):
            return True
        if bool(self.auto_glossary_check.isChecked()) != bool(snap.auto_glossary_enabled):
            return True
        if bool(self.dnt_enable_check.isChecked()) != bool(snap.do_not_translate_enabled):
            return True
        if self.background_edit.toPlainText().strip() != (snap.background or "").strip():
            return True
        if self._ctx.web_background != snap.web_background or self._ctx.cast_pairs != snap.cast_pairs:
            return True
        if self.style_edit.toPlainText().strip() != (snap.style_notes or "").strip():
            return True
        if (self._ctx.auto_glossary_prompt_override or "").strip() != (
            snap.auto_glossary_prompt_override or ""
        ).strip():
            return True
        if self._canonical_dnt(self._dnt_entries) != self._canonical_dnt(snap.do_not_translate):
            return True
        langs = {
            lang
            for lang in (
                set((snap.glossary_by_language or {}).keys())
                | set((self._ctx.glossary_by_language or {}).keys())
                | {self._current_language}
            )
            if lang
        }
        for lang in langs:
            cur_entries = (
                self._glossary_entries
                if lang == self._current_language
                else self._ctx.glossary_for_language(lang)
            )
            if self._canonical_glossary(cur_entries) != self._canonical_glossary(snap.glossary_for_language(lang)):
                return True
        return False

    def open_help_dialog(self):
        dlg = GlossaryHelpDialog(parent=self.window())
        dlg.exec_()

    def open_prompt_preview(self):
        self.commit_rule_editor()
        if self._ctx is None:
            return
        temp = deepcopy(self._ctx)
        temp.glossary_enabled = self.glossary_enable_check.isChecked()
        temp.auto_glossary_enabled = self.auto_glossary_check.isChecked()
        temp.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        temp.background = self.background_edit.toPlainText().strip()
        temp.style_notes = self.style_edit.toPlainText().strip()
        temp.target_language = self._current_language
        temp.set_glossary_for_language(
            self._current_language,
            [deepcopy(e) for e in self._glossary_entries if e.source.strip()],
            claim_legacy_untagged=False,
        )
        temp.do_not_translate = [deepcopy(e) for e in self._dnt_entries if e.pattern.strip()]
        active_g = temp.active_glossary_entries(self._current_language, include_suggested=True)
        verified_cnt = sum(1 for e in active_g if e.normalized_status() == "user_verified")
        suggested_cnt = sum(1 for e in active_g if e.normalized_status() == "model_suggested")
        dnt_cnt = len(temp.active_do_not_translate())
        scope_label = self.tr("全局默认模板") if self._using_global_scope else (temp.project_label or self.tr("当前项目"))
        dlg = CompiledPromptPreviewDialog(
            scope_label=scope_label,
            target_language=self._current_language,
            prompt_text=temp.compile_prompt_text(self._current_language, include_suggested=True),
            verified_count=verified_cnt,
            suggested_count=suggested_cnt,
            dnt_count=dnt_cnt,
            glossary_enabled=temp.glossary_enabled,
            dnt_enabled=temp.do_not_translate_enabled,
            parent=self.window(),
        )
        dlg.exec_()

    def _editing_rule(self):
        return any(table.state() == QAbstractItemView.EditingState
                   for table in (self.glossary_table, self.dnt_table))

    # ------------------------------------------------------------------ Scope & Language Switching

    def _on_scope_changed(self, _index: int):
        if self._loading_ui:
            return
        self.commit_rule_editor()
        data = self.scope_combo.currentData()
        if self.has_unsaved_changes():
            answer = QMessageBox.question(
                self, self.tr("有未保存的修改"), self.tr("切换范围会丢弃未保存的修改。要继续吗？"),
                QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel,
            )
            if answer != QMessageBox.Discard:
                with QSignalBlocker(self.scope_combo):
                    self.scope_combo.setCurrentIndex(int(self._using_global_scope))
                self.scope_combo._display_name()
                return
        self._global_selected = data == "global"
        self.reload_context()

    def _on_language_changed(self, _index: int):
        if self._loading_ui or self._ctx is None:
            return
        self.commit_rule_editor()
        # Save in-memory edits for previous language bucket before switching
        self._ctx.set_glossary_for_language(
            self._current_language, deepcopy([e for e in self._glossary_entries if e.source.strip()]),
            claim_legacy_untagged=False,
        )
        self._current_language = normalize_glossary_language(self.lang_combo.currentText()) or "简体中文"
        self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
        self._glossary_filter = "all"
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == "all")
        self.rules.unfollowed_cursors.clear()
        self.rules.hit_cursors.clear()
        self.glossary_search.clear()
        self.refresh_stats_only()

    def _on_tab_changed(self, route_key: str):
        self.commit_rule_editor()
        mapping = {"glossary": 0, "dnt": 1, "context": 2}
        self.stack.setCurrentIndex(mapping.get(route_key, 0))
        self.stats.update_summary_caption()

    def _on_glossary_toggle_changed(self):
        enabled = self.glossary_enable_check.isChecked()
        self.auto_glossary_check.setEnabled(enabled)
        self.stats.update_glossary_test_preview()
        self.stats.update_summary_caption()
        if not self._loading_ui:
            self.stats.timer.start()

    def _on_auto_glossary_toggle_changed(self):
        if not self._loading_ui:
            self.stats.update_summary_caption()

    def _on_dnt_toggle_changed(self):
        self.stats.update_dnt_preview()
        self.stats.update_glossary_test_preview()
        self.stats.update_summary_caption()
        if not self._loading_ui:
            self.stats.timer.start()

    def _on_context_text_changed(self):
        self.stats.update_context_counts()
        if not self._loading_ui:
            self.stats.update_summary_caption()

    def _on_show_rejected_changed(self):
        self.commit_rule_editor()
        if self.show_rejected_check.isChecked() and self._glossary_filter != "all":
            self._set_glossary_filter("all")
            return
        self.rules.render_glossary_table()

    def _set_glossary_filter(self, filter_key: str):
        self.commit_rule_editor()
        self._glossary_filter = filter_key if filter_key in self._filter_buttons else "all"
        for key, btn in self._filter_buttons.items():
            # clicked (not toggled) drives _set_glossary_filter; letting toggled emit updates SoftToggleButton style
            btn.setChecked(key == self._glossary_filter)
        self.rules.render_glossary_table()

    def _confirm_all_suggested(self):
        self.commit_rule_editor()
        count = 0
        for entry in self._glossary_entries:
            if entry.enabled and entry.normalized_status() == "model_suggested":
                entry.status = "user_verified"
                count += 1
        if count:
            self.refresh_stats_only()
            InfoBar.success(
                self.tr("已批量确认"),
                self.tr(f"已确认 {count} 条术语，点击「保存设置」后生效。"),
                duration=3500,
                parent=self,
            )

    # ------------------------------------------------------------------ Auto Extraction

    def _open_extraction_prompt_dialog(self):
        if self._ctx is None:
            return
        dlg = ExtractionPromptDialog(self._ctx.auto_glossary_prompt_override, parent=self.window())
        if dlg.exec_():
            self._ctx.auto_glossary_prompt_override = dlg.get_override_prompt()
            self.stats.update_extract_prompt_indicator()
            self.stats.update_summary_caption()
            InfoBar.info(
                self.tr("提取提示词已更新"),
                self.tr("点击右上角「保存设置」后持久生效"),
                duration=2500,
                parent=self,
            )

    def _extraction_scope(self):
        return (
            self._ctx.project_id if self._ctx else None,
            self._using_global_scope, self._current_language,
            getattr(self.workspace, "project_generation", None), self._active_paths(),
        )

    def _cancel_extraction(self):
        # A finished worker can still have results queued for GUI delivery. Keep
        # the operation cancellable until _on_extract_finished releases it.
        if self._extract_thread is not None:
            self.cancel_extract_btn.setEnabled(False)
            self.extract_status_label.setText(self.tr("正在取消术语提取，请稍候…"))
            self._extract_thread.stop()

    def _adopt_summary(self):
        if self._ctx and self._ctx.web_background:
            text = self.background_edit.toPlainText().strip()
            self.background_edit.setPlainText((text + "\n" + self._ctx.web_background).strip())
            self._ctx.web_background = ""
            self.web_summary.clear()
            self.stats.update_summary_caption()

    def investigate_web(self, keyword=""):
        from app.components.web_research_dialog import QueryDialog, ResearchThread
        self.commit_rule_editor()
        if self._using_global_scope or not self._ctx or self._extract_thread is not None:
            InfoBar.warning("暂时无法核查", "请切换到当前项目，并等待正在执行的提取结束。", parent=self)
            return
        origin = self._extraction_scope()
        sub, vid = self._active_paths()
        media = vid or sub or self._ctx.project_label
        dialog = QueryDialog(media, keyword, self.window())
        if not dialog.exec_() or origin != self._extraction_scope():
            return
        texts = self._research_texts()
        options = dialog.options()
        options.update(background=self.background_edit.toPlainText(),
                       blocked=[x for e in self._glossary_entries if e.status in ("user_verified", "rejected")
                                for x in (e.source, *e.aliases)],
                       dnt=deepcopy(self._dnt_entries) if self.dnt_enable_check.isChecked() else [])
        self._extract_origin = origin
        self._extract_kind = "web"
        self._extract_thread = ResearchThread(media, texts, self._current_language, options)
        self._extract_thread.ready.connect(self._on_web_result)
        self._extract_thread.error.connect(self._on_extract_error)
        self._extract_thread.finished.connect(self._on_extract_finished)
        self.extract_now_btn.setEnabled(False)
        self.web_research_btn.setEnabled(False)
        self.cancel_extract_btn.setText(self.tr("取消调查"))
        self.cancel_extract_btn.setEnabled(True)
        self.extract_status_label.setText("正在核查来源、专名和错听别名…")
        self.glossary_guide_label.hide()
        self.extract_progress_card.show()
        self._extract_thread.start()

    def _research_texts(self):
        return [
            text for row in self._workspace_rows()
            if row.get("review_status") != "ignored"
            and (text := str(row.get("original_subtitle") or "").strip())
        ]

    def _on_web_result(self, result):
        from app.components.web_research_dialog import ResultDialog
        from app.core.subtitle_processor.web_research import trust_candidates
        from app.core.subtitle_processor.web_search_providers import SearchSettings
        worker, origin = self.sender(), self._extract_origin
        if (not self._ctx or worker is not self._extract_thread or origin != self._extraction_scope()
                or worker.cancel_token.event.is_set() or worker.texts != self._research_texts()):
            return
        if not result and not trust_candidates(result, SearchSettings.configured()):
            InfoBar.info("没有可核实的结果", "请检查搜索配置或补充官网链接和关键词。", parent=self)
            return
        save = not self.has_unsaved_changes()
        dlg = ResultDialog(result, self.window(), save=save)
        if not dlg.exec_() or origin != self._extraction_scope() or worker.texts != self._research_texts():
            return
        if not result:
            return  # The dialog only offered to save trusted domains.
        save = save and not self.has_unsaved_changes()
        self._sync_widgets_into_ctx()
        if self._ctx.merge_web_research(self._current_language, dlg.selected()):
            self._load_ctx_into_widgets()
            if save:
                self.save_changes(prompt_retranslate=True)
        else:
            InfoBar.info("没有新增术语", "现有确认、忽略和禁翻规则已保留。", parent=self)

    def extract_terms_now(self):
        self.commit_rule_editor()
        texts = self._research_texts()
        if not texts:
            InfoBar.warning(
                self.tr("无法提取术语"),
                self.tr("当前未加载字幕项目，请先在主页加载或转录视频字幕。"),
                duration=3500,
                parent=self,
            )
            return
        if self._extract_thread is not None:
            return

        rejected = [e.source for e in self._glossary_entries if e.normalized_status() == "rejected"]
        existing_ref = format_glossary_lines(self._glossary_entries, only_verified=True)
        dnt_rules = self._dnt_entries if self.dnt_enable_check.isChecked() else ()
        override = self._ctx.auto_glossary_prompt_override if self._ctx else ""

        self._extract_kind = "extract"
        self.extract_now_btn.setEnabled(False)
        self.extract_now_btn.setText(self.tr("提取中…"))
        self.cancel_extract_btn.setText(self.tr("取消提取"))
        self.cancel_extract_btn.setEnabled(True)
        self.extract_status_label.setText(
            self.tr(f"正在扫描 {len(texts)} 条字幕，提取人名与专有名词…")
        )
        self.glossary_guide_label.hide()
        self.extract_progress_card.show()

        self._extract_origin = self._extraction_scope()
        self._extract_thread = AutoGlossaryExtractThread(
            texts,
            target_language=self._current_language,
            existing_prompt=existing_ref,
            extraction_prompt=override,
            blocked_terms=rejected,
            do_not_translate_rules=dnt_rules,
        )
        self._extract_thread.extracted.connect(self._on_terms_extracted)
        self._extract_thread.error.connect(self._on_extract_error)
        self._extract_thread.finished.connect(self._on_extract_finished)
        self._extract_thread.start()

    def _accept_extraction_update(self):
        worker = self._extract_thread
        return (
            worker is not None
            and self.sender() is worker
            and self._extract_origin == self._extraction_scope()
            and not worker.cancel_token.event.is_set()
        )

    def _on_terms_extracted(self, entries: list, status: str, _fp: str):
        if self._ctx is None or not self._accept_extraction_update():
            return
        if self._extract_thread.texts != self._research_texts():
            InfoBar.info(
                self.tr("字幕原文已变化"),
                self.tr("本次提取结果已丢弃，请按当前字幕重新提取。"),
                duration=4000, parent=self,
            )
            return
        if status == "failed":
            self._on_extract_error(self.tr("提取请求失败，请检查模型配置和运行日志后重试。"))
            return
        if not entries:
            InfoBar.info(
                self.tr("未发现新术语"),
                self.tr("当前字幕中暂无可新增的高频人名或专有名词。"),
                duration=3000,
                parent=self,
            )
            return
        # Commit against the current rule objects before replacing them with merged copies.
        self.commit_rule_editor()
        temp_ctx = deepcopy(self._ctx)
        temp_ctx.set_glossary_for_language(self._current_language, deepcopy(self._glossary_entries), claim_legacy_untagged=False)
        temp_ctx.do_not_translate = deepcopy(self._dnt_entries)
        temp_ctx.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        added = temp_ctx.merge_auto_glossary(self._current_language, entries)
        self._glossary_entries = temp_ctx.glossary_for_language(self._current_language)
        self.refresh_stats_only()
        InfoBar.success(
            self.tr("自动提取完成"),
            self.tr(f"新增 {added} 条候选术语（标为「自动添加」），核对无误后点击右上角「保存设置」。"),
            duration=4500,
            parent=self,
        )

    def _on_extract_error(self, message: str):
        if not self._accept_extraction_update():
            return
        title = self.tr("联网调查失败") if getattr(self, "_extract_kind", "extract") == "web" else self.tr("提取术语失败")
        InfoBar.error(title, message, duration=6000, parent=self)

    def _on_extract_finished(self):
        if self.sender() is not self._extract_thread:
            return
        self._extract_thread = None
        self._extract_origin = None
        self._extract_kind = "extract"
        self.glossary_guide_label.show()
        self.extract_progress_card.hide()
        self.cancel_extract_btn.setText(self.tr("取消提取"))
        self.extract_now_btn.setEnabled(not self._using_global_scope)
        self.extract_now_btn.setText(self.tr("立即提取"))
        self.web_research_btn.setEnabled(not self._using_global_scope)

    # ------------------------------------------------------------------ Import / Export

    def _import_from_other_project(self):
        self.commit_rule_editor()
        projects = list_saved_project_contexts()
        cur_id = self._ctx.project_id if self._ctx else ""
        dlg = ProjectImportPickerDialog(projects, exclude_project_id=cur_id, parent=self.window())
        if not dlg.exec_():
            return
        src_path = dlg.selected_path()
        if not src_path:
            return
        try:
            payload = json.loads(Path(src_path).read_text(encoding="utf-8"))
            self._apply_imported_payload(payload, merge=dlg.should_merge())
        except Exception as exc:
            InfoBar.error(self.tr("导入失败"), str(exc), duration=5000, parent=self)

    def _import_json_file(self):
        self.commit_rule_editor()
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("导入术语与禁翻表 JSON"), "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_imported_payload(payload, merge=True)
        except Exception as exc:
            InfoBar.error(self.tr("导入 JSON 失败"), str(exc), duration=5000, parent=self)

    def _apply_imported_payload(self, payload: Dict[str, Any], *, merge: bool = True):
        if self._ctx is None:
            return
        self._ctx.set_glossary_for_language(
            self._current_language, deepcopy(self._glossary_entries), claim_legacy_untagged=False
        )
        self._ctx.do_not_translate = deepcopy(self._dnt_entries)
        g_cnt, d_cnt = self._ctx.import_rules_payload(payload, self._current_language, merge=merge)
        self._render_cast_table()
        pair_count = len(self._ctx.cast_pairs)
        self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
        self._dnt_entries = deepcopy(self._ctx.do_not_translate)
        self.refresh_stats_only()
        InfoBar.success(
            self.tr("导入成功"),
            self.tr(f"已导入术语 {g_cnt} 条、禁翻项 {d_cnt} 条，当前角色表共 {pair_count} 组。点击「保存设置」生效。"),
            duration=4000,
            parent=self,
        )

    def _export_json_file(self):
        self.commit_rule_editor()
        if self._ctx is None:
            return
        ok, err_msg = self.stats.validate_all_regexes(all_languages=True)
        if not ok:
            InfoBar.warning(
                self.tr("无法导出 JSON"),
                err_msg or self.tr("存在无效的正则表达式，请先修正后再导出。"),
                duration=5000,
                parent=self,
            )
            return
        self._sync_widgets_into_ctx()
        default_name = f"{self._ctx.project_label or 'glossary'}-术语禁翻表.json"
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("导出术语与禁翻表 JSON"), default_name, "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            payload = self._ctx.export_rules_payload(self._current_language)
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            InfoBar.success(self.tr("导出成功"), path, duration=3500, parent=self)
        except Exception as exc:
            InfoBar.error(self.tr("导出失败"), str(exc), duration=5000, parent=self)

    def _confirm_clear_background_and_style(self):
        has_content = any((
            self.background_edit.toPlainText().strip(),
            self.style_edit.toPlainText().strip(),
            self.web_summary.toPlainText().strip(),
        ))
        if has_content:
            ans = QMessageBox.question(
                self,
                self.tr("清空背景与风格"),
                self.tr("确定清空本片背景、翻译风格及联网摘要吗？（保存前可放弃改动）"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
        self._clear_background_and_style()

    def _clear_background_and_style(self):
        self.background_edit.clear()
        self.style_edit.clear()
        self.web_summary.clear()
        if self._ctx:
            self._ctx.web_background = ""
        self.stats.update_context_counts()
        self.stats.update_summary_caption()

    # ------------------------------------------------------------------ Save & Affected-Row Impact

    def _sync_widgets_into_ctx(self):
        if self._ctx is None:
            return
        self._ctx.glossary_enabled = self.glossary_enable_check.isChecked()
        self._ctx.auto_glossary_enabled = self.auto_glossary_check.isChecked()
        self._ctx.do_not_translate_enabled = self.dnt_enable_check.isChecked()
        self._ctx.background = self.background_edit.toPlainText().strip()
        self._ctx.style_notes = self.style_edit.toPlainText().strip()
        self._ctx.target_language = self._current_language

        cleaned_g = [e for e in self._glossary_entries if e.source.strip()]
        cleaned_d = [e for e in self._dnt_entries if e.pattern.strip()]
        resolve_glossary_conflicts(cleaned_g)
        self._ctx.set_glossary_for_language(self._current_language, cleaned_g)
        self._ctx.do_not_translate = cleaned_d

    def save_changes(self, *, prompt_retranslate: bool = True) -> bool:
        self.commit_rule_editor()
        ok, err = self.stats.validate_all_regexes(all_languages=True)
        if not ok:
            InfoBar.error(self.tr("无法保存"), err, duration=6000, parent=self)
            return False
        if self._ctx is None:
            return False

        old_snapshot = deepcopy(self._before_save_snapshot)
        self._sync_widgets_into_ctx()

        try:
            if self._using_global_scope or self._ctx_path is None:
                save_default_context(self._ctx)
                # Keep legacy cfg.custom_prompt_text synced for backward compatibility
                cfg.set(cfg.custom_prompt_text, self._ctx.compile_prompt_text(self._current_language))
            else:
                self._ctx.save(
                    self._ctx_path,
                    expected_revision=self._loaded_revision,
                    expected_cast_pairs=old_snapshot.cast_pairs if old_snapshot else None,
                    merge_background_for_language=self._current_language,
                    write_kind="manual",
                )
        except Exception as exc:
            InfoBar.error(self.tr("保存失败"), str(exc), duration=8000, parent=self)
            return False

        self._loaded_revision = self._ctx.context_revision
        self._before_save_snapshot = deepcopy(self._ctx)
        self._glossary_entries = deepcopy(self._ctx.glossary_for_language(self._current_language))
        self._dnt_entries = deepcopy(self._ctx.do_not_translate)

        if (self.workspace is not None and not self._using_global_scope
                and self._active_paths() == self._loaded_paths):
            self.workspace.active_project_context = deepcopy(self._ctx)
            self.workspace.base_prompt_text = self._ctx.compile_prompt_text(self._default_target_language())
            self.workspace.auto_glossary_prompt = ""
            self._emitting_self_update = True
            try:
                self.workspace.project_context_updated.emit(self._ctx)
            finally:
                self._emitting_self_update = False
        self.context_saved.emit(self._ctx)
        self.refresh_stats_only()

        save_target = self.tr("全局默认模板") if self._using_global_scope else f"「{self._ctx.project_label}」"
        InfoBar.success(
            self.tr("已保存"),
            self.tr(f"术语与禁翻配置已保存到{save_target}（版本 r{self._ctx.context_revision}）"),
            duration=2800,
            parent=self,
        )

        # Feature ②: detect impacted rows and offer one-click retranslate (protecting frozen & user-edited rows)
        if (prompt_retranslate and not self._using_global_scope and old_snapshot is not None
                and self._matches_workspace_language()):
            rows = self._workspace_rows()
            if rows and any(str(r.get("translated_subtitle") or "").strip() for r in rows):
                row_keys = list((self.workspace.model._data or {}).keys()) if (self.workspace and self.workspace.model) else None
                impacts = find_affected_rows_for_glossary_changes(
                    old_snapshot.glossary_for_language(self._current_language),
                    self._ctx.glossary_for_language(self._current_language),
                    rows,
                    row_keys=row_keys,
                    old_dnt_rules=old_snapshot.do_not_translate,
                    new_dnt_rules=self._ctx.do_not_translate,
                    old_glossary_enabled=old_snapshot.glossary_enabled,
                    new_glossary_enabled=self._ctx.glossary_enabled,
                    old_dnt_enabled=old_snapshot.do_not_translate_enabled,
                    new_dnt_enabled=self._ctx.do_not_translate_enabled,
                )
                if impacts:
                    dlg = AffectedRowsRetranslateDialog(impacts, parent=self.window())
                    origin = self._extraction_scope()
                    if dlg.exec_() and origin == self._extraction_scope() and self._matches_workspace_language():
                        chosen = dlg.selected_row_indices()
                        if chosen:
                            self.retranslate_rows_requested.emit(chosen)
        return True

    def stop_background_tasks(self):
        if self._extract_thread is not None:
            self._extract_thread.stop()
            if self._extract_thread.isRunning():
                self._extract_thread.wait(1500)
        self.glossary_guide_label.show()
        self.extract_progress_card.hide()

"""Qt layout construction for the subtitle review page."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontMetrics
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CheckBox,
    FluentIcon as FIF,
    FlowLayout,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    SingleDirectionScrollArea,
    TableView,
    TableWidget,
    TransparentDropDownPushButton,
    TransparentPushButton,
    TransparentToolButton,
    setFont,
)
from app.components.waveform_timeline import WaveformTimelineWidget
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CONTROL_HEIGHT,
    HorizontalSeparator,
    PageHeader,
    RADIUS_MD,
    SoftToggleButton,
    SurfaceCard,
    TaskProgressWidget,
    apply_table_polish,
    mono_font,
)
from app.core.entities import OutputSubtitleFormatEnum
from app.components.subtitle_table_model import SubtitleTableDelegate

if TYPE_CHECKING:
    from .subtitle_review_interface import SubtitleReviewInterface


def build_review_layout(page: SubtitleReviewInterface) -> None:
    """Build Qt controls once. The page owns the model, workers and action handlers."""
    page.main_layout = QVBoxLayout(page)
    page.main_layout.setContentsMargins(0, 0, 0, 0)
    page.main_layout.setSpacing(8)

    page.page_header = PageHeader(
        page.tr("字幕审校"),
        page.tr("复核译文校正、漏句与 ASR 异常 · 支持核查清单多选批量处理"),
        page,
    )
    _setup_header_actions(page)
    page.main_layout.addWidget(page.page_header)

    _setup_workflow_guide_bar(page)
    _setup_command_bar(page)
    _setup_filter_bar(page)
    _setup_compact_review_actions(page)
    _setup_splitter_workspace(page)
    _setup_bottom_bar(page)


def _setup_header_actions(page: SubtitleReviewInterface) -> None:
    page.save_state_label = CaptionLabel("", page.page_header)
    page.page_header.actions.addWidget(page.save_state_label)

    save_menu = RoundMenu(parent=page)
    save_menu.view.setMaxVisibleItems(10)
    save_current_action = Action(FIF.SAVE, page.tr("保存当前字幕 (Ctrl+S)"))
    save_current_action.triggered.connect(lambda: page.save_current_subtitle(notify=True))
    save_menu.addAction(save_current_action)
    save_menu.addSeparator()
    for fmt in OutputSubtitleFormatEnum:
        action = Action(text=fmt.value)
        action.triggered.connect(lambda checked, f=fmt.value: page.on_save_format_clicked(f))
        save_menu.addAction(action)
    save_menu.addSeparator()
    export_all_action = Action(FIF.LAYOUT, page.tr("导出全部排布 (.srt)"))
    export_all_action.triggered.connect(page.on_export_all_layouts_clicked)
    save_menu.addAction(export_all_action)
    page.burn_in_action = Action(FIF.VIDEO, page.tr("确认并压制视频…"))
    page.burn_in_action.triggered.connect(lambda: page.row_actions.confirm_and_proceed_to_synthesis(burn_in=True))
    save_menu.addAction(page.burn_in_action)
    save_template = Action(text=page.tr("另存为系列术语表…"))
    save_template.triggered.connect(page._export_series_template)
    save_menu.addAction(save_template)

    page.save_button = TransparentDropDownPushButton(page.tr("导出"), page, FIF.SAVE)
    page.save_button.setMenu(save_menu)
    page.save_button.setFixedHeight(CONTROL_HEIGHT)
    page.save_button.setToolTip(page.tr("保存或导出字幕文件"))
    page.page_header.actions.addWidget(page.save_button)

    page.burn_in_btn = TransparentPushButton(FIF.VIDEO, page.tr("确认并压制"), page)
    page.burn_in_btn.setFixedHeight(CONTROL_HEIGHT)
    page.burn_in_btn.setToolTip(page.tr("保存当前 OCR 字幕并压制到新视频，不更改默认合成设置"))
    page.burn_in_btn.clicked.connect(lambda: page.row_actions.confirm_and_proceed_to_synthesis(burn_in=True))
    page.burn_in_btn.hide()
    page.page_header.actions.addWidget(page.burn_in_btn)

    # Strictly 1 solid PrimaryPushButton on this page
    page.confirm_synthesis_btn = PrimaryPushButton(
        page.tr("确认并合成视频"), page, icon=FIF.VIDEO
    )
    page.confirm_synthesis_btn.setFixedHeight(CONTROL_HEIGHT)
    page.confirm_synthesis_btn.setToolTip(page.tr("同步保存当前字幕修改并进入视频合成"))
    page.confirm_synthesis_btn.clicked.connect(page.row_actions.confirm_and_proceed_to_synthesis)
    page.page_header.actions.addWidget(page.confirm_synthesis_btn)


def _setup_workflow_guide_bar(page: SubtitleReviewInterface) -> None:
    """Compact 3-step causal guide strip clarifying review order and active next action."""
    page.workflow_guide_bar = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
    guide_layout = QHBoxLayout(page.workflow_guide_bar)
    guide_layout.setContentsMargins(10, 4, 10, 4)
    guide_layout.setSpacing(8)

    page.guide_step1_label = CaptionLabel(page.tr("① 源文清理：待加载"), page.workflow_guide_bar)
    page.guide_step2_label = CaptionLabel(page.tr("② 核查疑点：可逐条试听或批量重听"), page.workflow_guide_bar)
    page.delivery_filter = TransparentDropDownPushButton(page.tr("③ 交付概况"), page.workflow_guide_bar)
    page.delivery_filter.setFixedHeight(24)
    setFont(page.delivery_filter, 12)
    page.delivery_filter.setToolTip(page.tr("按交付问题筛选下方清单，点「全部」返回"))
    page.delivery_menu = RoundMenu(parent=page.delivery_filter)
    page.delivery_filter.setMenu(page.delivery_menu)
    page.delivery_filter.clicked.connect(page.inspector.prepare_delivery_menu)
    page.guide_step2_label.setWordWrap(True)
    page.guide_step2_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    for lbl in (page.guide_step1_label, page.guide_step2_label):
        lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
    page.guide_arrow_1 = CaptionLabel("→", page.workflow_guide_bar)
    page.guide_arrow_2 = CaptionLabel("→", page.workflow_guide_bar)

    page.guide_ignore_vocals_btn = TransparentPushButton(FIF.MUTE, page.tr("一键免译拟声"), page.workflow_guide_bar)
    page.guide_ignore_vocals_btn.setFixedHeight(24)
    setFont(page.guide_ignore_vocals_btn, 11)
    page.guide_ignore_vocals_btn.setToolTip(page.tr("将纯拟声/重复叹词行标为免译，跳过后续翻译与复核"))
    page.guide_ignore_vocals_btn.clicked.connect(page.row_actions.ignore_vocal_loops)
    page.guide_ignore_vocals_btn.hide()

    page.guide_jump_overlong_btn = TransparentPushButton(FIF.CUT, page.tr("定位超长段"), page.workflow_guide_bar)
    page.guide_jump_overlong_btn.setFixedHeight(24)
    setFont(page.guide_jump_overlong_btn, 11)
    page.guide_jump_overlong_btn.setToolTip(page.tr("依次跳转到 ≥7 秒的超长字幕行，可在右侧直接点「智能拆句」"))
    page.guide_jump_overlong_btn.clicked.connect(page.relisten.jump_to_next_overlong_row)
    page.guide_jump_overlong_btn.hide()

    guide_layout.addWidget(page.guide_step1_label)
    guide_layout.addWidget(page.guide_ignore_vocals_btn)
    guide_layout.addWidget(page.guide_jump_overlong_btn)
    guide_layout.addWidget(page.guide_arrow_1)
    guide_layout.addWidget(page.guide_step2_label, 1)
    guide_layout.addWidget(page.guide_arrow_2)
    guide_layout.addWidget(page.delivery_filter)
    page.main_layout.addWidget(page.workflow_guide_bar)


def _setup_command_bar(page: SubtitleReviewInterface) -> None:
    page.command_bar = SurfaceCard(page, subtle=True, radius=RADIUS_MD)
    bar_layout = FlowLayout(page.command_bar, needAni=False, isTight=True)
    bar_layout.setContentsMargins(8, 4, 8, 4)
    bar_layout.setHorizontalSpacing(5)
    bar_layout.setVerticalSpacing(4)

    page.open_file_button = TransparentPushButton(FIF.FOLDER_ADD, page.tr("打开"), page.command_bar)
    page.open_file_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.open_file_button, 12)
    page.open_file_button.setToolTip(page.tr("打开字幕文件直接审校 (SRT / ASS / VTT)"))
    page.open_file_button.clicked.connect(page.row_actions.on_file_select)
    bar_layout.addWidget(page.open_file_button)

    page.open_folder_button = TransparentToolButton(FIF.FOLDER, page.command_bar)
    page.open_folder_button.setFixedSize(COMPACT_CONTROL_HEIGHT, COMPACT_CONTROL_HEIGHT)
    page.open_folder_button.setToolTip(page.tr("打开字幕所在文件夹"))
    page.open_folder_button.clicked.connect(page.row_actions.on_open_folder_clicked)
    bar_layout.addWidget(page.open_folder_button)

    page.gap_scan_button = SoftToggleButton(
        FIF.HEADPHONE, page.tr("漏句复查"), page.command_bar, tone="success", compact=True, checkable=False
    )
    page.gap_scan_button.setToolTip(page.tr("扫描字幕空档中的人声并双模型复听补漏，结果直接汇入下方核查清单"))
    page.gap_scan_button.clicked.connect(page.relisten.start_gap_scan)
    bar_layout.addWidget(page.gap_scan_button)

    page.shadow_audit_button = SoftToggleButton(
        FIF.SEARCH, page.tr("异常核查"), page.command_bar, tone="info", compact=True, checkable=False
    )
    page.shadow_audit_button.setToolTip(page.tr("加载/刷新 ASR Shadow 异常诊断（识别错误、幻觉、超长对齐）"))
    page.shadow_audit_button.clicked.connect(page.relisten.refresh_shadow_diagnostics)
    bar_layout.addWidget(page.shadow_audit_button)
    page.semantic_scan_btn = SoftToggleButton(
        FIF.SEARCH, page.tr("AI 语义体检"), page.command_bar, tone="accent", compact=True, checkable=False
    )
    page.semantic_scan_btn.setToolTip(page.tr(
        "将未忽略的双语字幕、项目背景和术语分批发送给当前翻译 LLM，按接口计费。只标记疑点，不发送音频或修改字幕。"
    ))
    page._scan_tooltip = page.semantic_scan_btn.toolTip()
    page.semantic_scan_btn.clicked.connect(page.start_semantic_scan)
    bar_layout.addWidget(page.semantic_scan_btn)
    page.scan_listen_btn = SoftToggleButton(
        FIF.HEADPHONE, page.tr("体检并重听"), page.command_bar, tone="accent", compact=True, checkable=False
    )
    page.scan_listen_btn.setToolTip(page.tr(
        "AI 体检按当前翻译接口计费，再用本地千问重听有原声疑点的片段。复用有效缓存，只展示证据，不改字幕。"
    ))
    page.scan_listen_btn.clicked.connect(lambda: page.start_semantic_scan(auto_listen=True))
    bar_layout.addWidget(page.scan_listen_btn)

    page.unlock_protected_advisories_btn = SoftToggleButton(
        FIF.ACCEPT, page.tr("解锁采纳受保护建议"), page.command_bar, tone="warning", compact=True, checkable=False
    )
    page.unlock_protected_advisories_btn.setToolTip(
        page.tr("一键解锁并应用本批高把握且已听原声的受保护行建议（支持一键撤销）")
    )
    page.unlock_protected_advisories_btn.clicked.connect(page.agent.confirm_unlockable_agent_advisories)
    page.unlock_protected_advisories_btn.hide()
    bar_layout.addWidget(page.unlock_protected_advisories_btn)

    page.batch_relisten_button = SoftToggleButton(
        FIF.MICROPHONE, page.tr("批量重听"), page.command_bar, tone="warning", compact=True, checkable=False
    )
    page.batch_relisten_button.setToolTip(
        page.tr("默认只用千问 Qwen3-ASR 重听有原声疑点的行。可在列表中调整范围")
    )
    page.batch_relisten_button.clicked.connect(page.relisten.open_batch_relisten_picker)
    bar_layout.addWidget(page.batch_relisten_button)

    page.adopt_all_corrected_btn = TransparentPushButton(FIF.ACCEPT, page.tr("采纳全部校正原文"), page.command_bar)
    page.adopt_all_corrected_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.adopt_all_corrected_btn, 12)
    page.adopt_all_corrected_btn.setEnabled(False)
    page.adopt_all_corrected_btn.clicked.connect(page.row_actions.adopt_all_corrected_rows)
    bar_layout.addWidget(page.adopt_all_corrected_btn)

    page.translate_untranslated_btn = TransparentPushButton(
        FIF.SYNC, page.tr("补翻未译行"), page.command_bar
    )
    page.translate_untranslated_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.translate_untranslated_btn, 12)
    page.translate_untranslated_btn.clicked.connect(page.row_actions.retranslate_untranslated_rows)
    page.translate_untranslated_btn.hide()
    bar_layout.addWidget(page.translate_untranslated_btn)

    page.link_video_button = TransparentPushButton(FIF.LINK, page.tr("关联视频"), page.command_bar)
    page.link_video_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.link_video_button, 12)
    page.link_video_button.clicked.connect(page._link_audition_media)
    page.link_video_button.hide()
    bar_layout.addWidget(page.link_video_button)

    page.output_layout_menu = RoundMenu(parent=page.command_bar)
    for label in ("原文在上", "译文在上", "仅原文", "仅译文"):
        choice = Action(text=page.tr(label))
        choice.triggered.connect(lambda _checked, layout=label: page._set_delivery_layout(layout))
        page.output_layout_menu.addAction(choice)
    page.output_layout_button = TransparentDropDownPushButton(
        page.project_service.delivery_layout, page.command_bar, FIF.LAYOUT
    )
    page.output_layout_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.output_layout_button, 12)
    page.output_layout_button.setToolTip(page.tr("当前导出与合成使用的字幕排布"))
    page.output_layout_button.setMenu(page.output_layout_menu)
    bar_layout.addWidget(page.output_layout_button)

    bulk_menu = RoundMenu(parent=page.command_bar)
    find_action = Action(FIF.SEARCH, page.tr("查找、替换或跳转（Ctrl+F）"))
    find_action.triggered.connect(lambda: page.find_subtitle_shortcut.activated.emit())
    bulk_menu.addAction(find_action)
    page.shadow_report_action = Action(FIF.DOCUMENT, page.tr("查看完整异常报告"), page)
    page.shadow_report_action.triggered.connect(page.relisten.open_shadow_verifier_dialog)
    bulk_menu.addAction(page.shadow_report_action)
    sample = Action(FIF.SEARCH, page.tr("漏检抽查（未标记字幕）"), page)
    sample.triggered.connect(lambda: page._set_queue_filter("delivery_sample"))
    bulk_menu.addAction(sample)

    link_media_action = Action(FIF.LINK, page.tr("关联原音视频"), page)
    link_media_action.triggered.connect(page._link_audition_media)
    bulk_menu.addAction(link_media_action)

    bulk_menu.addSeparator()

    ignore_vocals = Action(FIF.MUTE, page.tr("标记重复拟声为免译"), page)
    ignore_vocals.triggered.connect(page.row_actions.ignore_vocal_loops)
    bulk_menu.addAction(ignore_vocals)

    page.fold_secondary_asr_action = Action(page.tr("暂藏轻声和长跨度提示"), page)
    page.fold_secondary_asr_action.setCheckable(True)
    page.fold_secondary_asr_action.triggered.connect(lambda _checked: page._populate_queue_table())
    bulk_menu.addAction(page.fold_secondary_asr_action)
    page.fold_acoustic_gaps_action = Action(page.tr("仅在漏句候选中显示未复听空档"), page)
    page.fold_acoustic_gaps_action.setCheckable(True)
    page.fold_acoustic_gaps_action.setChecked(True)
    page.fold_acoustic_gaps_action.triggered.connect(lambda _checked: page._populate_queue_table())
    bulk_menu.addAction(page.fold_acoustic_gaps_action)

    bulk_menu.addSeparator()
    page.agent_menu = RoundMenu(page.tr("Agent 复核（可选）"), bulk_menu)
    page.agent_menu.setIcon(FIF.SHARE)
    page.semantic_export_action = Action(FIF.SHARE, page.tr("导出语义疑点与高风险复核包"), page)
    page.semantic_export_action.triggered.connect(lambda: page.export_agent_review_pack(semantic_only=True))
    page.agent_menu.addAction(page.semantic_export_action)
    export_pack = Action(FIF.SHARE, page.tr("导出当前范围复核包"), page)
    export_pack.triggered.connect(page.export_agent_review_pack)
    page.agent_menu.addAction(export_pack)
    page.agent_import_action = Action(FIF.DOWNLOAD, page.tr("导入并应用裁决"), page)
    page.agent_import_action.triggered.connect(lambda: page.import_agent_decisions())
    page.agent_menu.addAction(page.agent_import_action)
    import_review = Action(FIF.FOLDER, page.tr("选择其他裁决文件…"), page)
    import_review.triggered.connect(lambda: page.import_agent_decisions(choose_file=True))
    page.agent_menu.addAction(import_review)
    page.resume_local_action = Action(FIF.MICROPHONE, page.tr("停止等待裁决，改为本地核查"), page)
    page.resume_local_action.triggered.connect(page.agent.resume_local_review)
    page.agent_menu.addAction(page.resume_local_action)
    page.agent_undo_action = Action(FIF.HISTORY, page.tr("撤销上次外部核查修改"), page)
    page.agent_undo_action.setEnabled(False)
    page.agent_undo_action.triggered.connect(page.agent.undo_last_agent_review)
    page.agent_menu.addAction(page.agent_undo_action)
    page.agent_menu.addSeparator()
    run_review = Action(FIF.PLAY, page.tr("运行 CLI 核查（自动应用高置信裁决）"), page)
    run_review.triggered.connect(page.start_agent_cli_review)
    page.agent_menu.addAction(run_review)
    page.semantic_cli_action = Action(FIF.PLAY, page.tr("用已配置的 CLI 复核语义疑点"), page)
    page.semantic_cli_action.triggered.connect(lambda: page.start_agent_cli_review(semantic_only=True))
    page.semantic_cli_action.setEnabled(False)
    page.agent_menu.addAction(page.semantic_cli_action)
    configure_review = Action(FIF.SETTING, page.tr("配置外部核查工具"), page)
    configure_review.triggered.connect(page.agent.open_agent_review_config)
    page.agent_menu.addAction(configure_review)
    bulk_menu.addMenu(page.agent_menu)

    page.glossary_btn = TransparentPushButton(FIF.DICTIONARY, page.tr("术语表"), page.command_bar)
    page.glossary_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.glossary_btn, 12)
    page.glossary_btn.setToolTip(page.tr("打开当前项目的术语表与禁翻表管理页"))
    page.glossary_btn.clicked.connect(page.row_actions.open_glossary_workbench)
    bar_layout.addWidget(page.glossary_btn)

    page.bulk_review_btn = TransparentDropDownPushButton(page.tr("更多工具"), page.command_bar, FIF.MORE)
    page.bulk_review_btn.setMenu(bulk_menu)
    page.bulk_review_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.bulk_review_btn, 12)
    bar_layout.addWidget(page.bulk_review_btn)

    page.toggle_table_btn = TransparentPushButton(FIF.UP, page.tr("收起全片表"), page.command_bar)
    page.toggle_table_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.toggle_table_btn, 12)
    page.toggle_table_btn.setToolTip(page.tr("收起上方全片字幕表，让核查清单和详情区获得更大空间"))
    page.toggle_table_btn.clicked.connect(page._toggle_subtitle_table_visible)
    bar_layout.addWidget(page.toggle_table_btn)

    page.main_layout.addWidget(page.command_bar)


def _setup_filter_bar(page: SubtitleReviewInterface) -> None:
    page.filter_bar = QWidget(page)
    row = FlowLayout(page.filter_bar, needAni=False, isTight=True)
    row.setContentsMargins(0, 0, 0, 0)
    row.setHorizontalSpacing(6)
    row.setVerticalSpacing(4)

    page.filter_all_btn = SoftToggleButton(
        page.tr("全部"), parent=page.filter_bar, tone="accent", pill=True, show_dot=False, compact=True
    )
    page.filter_high_btn = SoftToggleButton(
        page.tr("高优先必看"), parent=page.filter_bar, tone="danger", pill=True, show_dot=True, compact=True
    )
    page.filter_translation_btn = SoftToggleButton(
        page.tr("译文与校正"), parent=page.filter_bar, tone="warning", pill=True, show_dot=True, compact=True
    )
    page.filter_missing_btn = SoftToggleButton(
        page.tr("漏句候选"), parent=page.filter_bar, tone="success", pill=True, show_dot=True, compact=True
    )
    page.filter_asr_btn = SoftToggleButton(
        page.tr("ASR 异常"), parent=page.filter_bar, tone="info", pill=True, show_dot=True, compact=True
    )
    page.filter_semantic_btn = SoftToggleButton(
        page.tr("语义疑点"), parent=page.filter_bar, tone="warning", pill=True, show_dot=True, compact=True
    )
    page.filter_semantic_btn.hide()
    page._filter_buttons = {
        "all": page.filter_all_btn,
        "high": page.filter_high_btn,
        "translation": page.filter_translation_btn,
        "semantic": page.filter_semantic_btn,
        "missing": page.filter_missing_btn,
        "asr": page.filter_asr_btn,
    }
    for key, btn in page._filter_buttons.items():
        btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        btn.clicked.connect(lambda checked, k=key: page._set_queue_filter(k))
        row.addWidget(btn)
    page.filter_all_btn.setChecked(True)

    page.high_priority_only_checkbox = CheckBox(page.tr("仅看高优先"), page.filter_bar)
    page.high_priority_only_checkbox.setChecked(False)
    page.high_priority_only_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    page.high_priority_only_checkbox.setToolTip(
        page.tr("与左侧分类标签叠加生效，例如选中「译文与校正」并勾选此项，即可只看译文与校正的高优先项")
    )
    page.high_priority_only_checkbox.stateChanged.connect(lambda _: page._populate_queue_table())
    row.addWidget(page.high_priority_only_checkbox)

    page.hide_low_risk_checkbox = CheckBox(page.tr("折叠低风险"), page.filter_bar)
    page.hide_low_risk_checkbox.setChecked(True)
    page.hide_low_risk_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    page.hide_low_risk_checkbox.setToolTip(
        page.tr("默认折叠读音几乎相同的写法差异、轻微对齐提醒和已抑制噪声，聚焦真正需人工判断的条目")
    )
    page.hide_low_risk_checkbox.stateChanged.connect(lambda _: page._populate_queue_table())
    row.addWidget(page.hide_low_risk_checkbox)

    page.hide_dismissed_checkbox = CheckBox(page.tr("隐藏已忽略"), page.filter_bar)
    page.hide_dismissed_checkbox.setChecked(True)
    page.hide_dismissed_checkbox.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    page.hide_dismissed_checkbox.stateChanged.connect(lambda _: page._populate_queue_table())
    row.addWidget(page.hide_dismissed_checkbox)

    page.main_layout.addWidget(page.filter_bar)


def _setup_compact_review_actions(page: SubtitleReviewInterface) -> None:
    page.compact_review_bar = QWidget(page)
    row = QHBoxLayout(page.compact_review_bar)
    row.setContentsMargins(0, 0, 0, 0)
    actions = (
        (FIF.VOLUME, page.tr("试听"), page._audition_selected_item),
        (FIF.SYNC, page.tr("重译"), page.row_actions.retranslate_selected_item_row),
        (FIF.UP, page.tr("上一条"), lambda: page._next_review_item(-1)),
        (FIF.DOWN, page.tr("下一条待审"), lambda: page._next_review_item()),
    )
    for icon, label, callback in actions:
        button = PushButton(icon, label, page.compact_review_bar)
        button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(button, 12)
        button.clicked.connect(callback)
        row.addWidget(button)
    row.addStretch(1)
    undo = PushButton(FIF.HISTORY, page.tr("撤销"), page.compact_review_bar)
    undo.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(undo, 12)
    undo.clicked.connect(lambda: page.undo_subtitle_shortcut.activated.emit())
    row.addWidget(undo)
    page.compact_review_bar.hide()
    page.main_layout.addWidget(page.compact_review_bar)


def _setup_splitter_workspace(page: SubtitleReviewInterface) -> None:
    page.vertical_splitter = QSplitter(Qt.Vertical, page)
    page.vertical_splitter.setChildrenCollapsible(False)

    _setup_subtitle_table(page)
    # Bottom pane: horizontal splitter (left triage queue, right non-Japanese inspector)
    page.bottom_splitter = QSplitter(Qt.Horizontal, page.vertical_splitter)
    page.bottom_splitter.setChildrenCollapsible(False)

    _setup_queue_card(page)
    _setup_inspector(page)
    page.bottom_splitter.setStretchFactor(0, 45)
    page.bottom_splitter.setStretchFactor(1, 55)
    page.bottom_splitter.setMinimumHeight(200)

    page.vertical_splitter.addWidget(page.bottom_splitter)
    page.vertical_splitter.setStretchFactor(0, 35)
    page.vertical_splitter.setStretchFactor(1, 65)
    page.vertical_splitter.setSizes([185, 365])

    page.main_layout.addWidget(page.vertical_splitter, 1)


def _setup_subtitle_table(page: SubtitleReviewInterface) -> None:
    # Top pane: shared 4-column subtitle table
    page.subtitle_table = TableView(page.vertical_splitter)
    page.subtitle_table.setModel(page.model)
    page.subtitle_table.setItemDelegate(SubtitleTableDelegate(page.subtitle_table))
    apply_table_polish(page.subtitle_table, radius=RADIUS_MD)
    page.subtitle_table.setWordWrap(True)
    page.subtitle_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    page.subtitle_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
    page.subtitle_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
    time_width = QFontMetrics(mono_font(12)).horizontalAdvance("00:00:00.000") + 42
    page.subtitle_table.setColumnWidth(0, time_width)
    page.subtitle_table.setColumnWidth(1, time_width)
    page.subtitle_table.verticalHeader().setVisible(True)
    page.subtitle_table.verticalHeader().setDefaultAlignment(Qt.AlignCenter)
    page.subtitle_table.verticalHeader().setDefaultSectionSize(44)
    page.subtitle_table.verticalHeader().setMinimumWidth(32)
    page.subtitle_table.setEditTriggers(
        QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
    )
    page.subtitle_table.setContextMenuPolicy(Qt.CustomContextMenu)
    page.subtitle_table.customContextMenuRequested.connect(page.row_actions.show_context_menu)
    page.subtitle_table.installEventFilter(page)
    page.subtitle_table.setMinimumHeight(140)

    page.empty_state = QWidget(page.subtitle_table.viewport())
    page.empty_state.setAttribute(Qt.WA_TransparentForMouseEvents, True)
    empty_layout = QVBoxLayout(page.empty_state)
    empty_layout.setAlignment(Qt.AlignVCenter)
    empty_layout.setSpacing(6)
    empty_title = BodyLabel(page.tr("还没有待核查字幕"), page.empty_state)
    empty_title.setAlignment(Qt.AlignCenter)
    empty_hint = CaptionLabel(
        page.tr("完成「字幕翻译」后会自动进入此页，也可直接拖入 SRT / ASS 文件独立审校"),
        page.empty_state,
    )
    empty_hint.setAlignment(Qt.AlignCenter)
    empty_hint.setWordWrap(True)
    page.empty_hint_label = empty_hint
    empty_layout.addWidget(empty_title)
    empty_layout.addWidget(empty_hint)
    vp_layout = QVBoxLayout(page.subtitle_table.viewport())
    vp_layout.addWidget(page.empty_state)

    page.vertical_splitter.addWidget(page.subtitle_table)


def _setup_queue_card(page: SubtitleReviewInterface) -> None:
    # Left: unified triage queue card (supports Ctrl/Shift multi-select & batch context menu)
    page.queue_card = SurfaceCard(page.bottom_splitter, subtle=True, radius=RADIUS_MD)
    page.queue_card.setMinimumWidth(0)
    queue_layout = QVBoxLayout(page.queue_card)
    queue_layout.setContentsMargins(10, 8, 10, 8)
    queue_layout.setSpacing(6)

    q_header = QHBoxLayout()
    q_header.setContentsMargins(0, 0, 0, 0)
    q_header.setSpacing(6)
    page.queue_summary_label = CaptionLabel(page.tr("待核查清单"), page.queue_card)
    page.queue_summary_label.setWordWrap(True)
    q_header.addWidget(page.queue_summary_label, 1)

    page.select_high_queue_btn = TransparentPushButton(page.tr("选高优先"), page.queue_card)
    page.select_high_queue_btn.setFixedHeight(24)
    setFont(page.select_high_queue_btn, 11)
    page.select_high_queue_btn.setToolTip(page.tr("一键选中当前筛选清单中的所有高优先项，便于直接批量重听或批量处理"))
    page.select_high_queue_btn.clicked.connect(page.inspector.select_high_priority_queue_items)
    page.select_high_queue_btn.hide()
    q_header.addWidget(page.select_high_queue_btn)

    page.select_all_queue_btn = TransparentPushButton(page.tr("全选"), page.queue_card)
    page.select_all_queue_btn.setFixedHeight(24)
    setFont(page.select_all_queue_btn, 11)
    page.select_all_queue_btn.setToolTip(page.tr("全选当前筛选出的核查项以批量处理（也支持 Ctrl / Shift 多选）"))
    page.select_all_queue_btn.clicked.connect(page.inspector.toggle_select_all_queue)
    page.select_all_queue_btn.hide()
    q_header.addWidget(page.select_all_queue_btn)
    queue_layout.addLayout(q_header)

    page.queue_table = TableWidget(page.queue_card)
    page.queue_table.setColumnCount(4)
    page.queue_table.setRowCount(0)
    page.queue_table.setHorizontalHeaderLabels([
        page.tr("级别"),
        page.tr("时间"),
        page.tr("核查项"),
        page.tr("中文 / 校正摘要"),
    ])
    page.queue_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    page.queue_table.setSelectionBehavior(QAbstractItemView.SelectRows)
    page.queue_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
    page.queue_table.setAlternatingRowColors(True)
    page.queue_table.setWordWrap(True)
    page.queue_table.setContextMenuPolicy(Qt.CustomContextMenu)
    page.queue_table.customContextMenuRequested.connect(page.inspector.show_queue_context_menu)
    page.queue_table.installEventFilter(page)
    page.queue_table.verticalHeader().hide()
    page.queue_table.verticalHeader().setDefaultSectionSize(44)
    qhdr = page.queue_table.horizontalHeader()
    qhdr.setSectionResizeMode(0, QHeaderView.Fixed)
    qhdr.setSectionResizeMode(1, QHeaderView.Fixed)
    qhdr.setSectionResizeMode(2, QHeaderView.Interactive)
    qhdr.setSectionResizeMode(3, QHeaderView.Stretch)
    page.queue_table.setColumnWidth(0, 86)
    page.queue_table.setColumnWidth(1, 98)
    page.queue_table.setColumnWidth(2, 140)
    apply_table_polish(page.queue_table, radius=RADIUS_MD)
    page.queue_table.itemSelectionChanged.connect(page.inspector.on_queue_selection_changed)
    page.queue_table.currentCellChanged.connect(page.inspector.on_queue_current_cell_changed)
    queue_layout.addWidget(page.queue_table, 1)
    page.bottom_splitter.addWidget(page.queue_card)


def _setup_inspector(page: SubtitleReviewInterface) -> None:
    # Right: Non-Japanese-friendly context & comparison inspector (smooth vertical scroll prevents clipping)
    page.inspector_card = SurfaceCard(page.bottom_splitter, subtle=True, radius=RADIUS_MD)
    page.inspector_card.setMinimumWidth(0)
    page.inspector_card.setToolTip(
        page.tr("异常检测与中文对比仅作只读参考，不会自动改写正式字幕；模型一致不等于正确。")
    )
    card_outer = QVBoxLayout(page.inspector_card)
    card_outer.setContentsMargins(0, 0, 0, 0)
    card_outer.setSpacing(0)

    page.inspector_scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=page.inspector_card)
    page.inspector_scroll.setWidgetResizable(True)
    page.inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    page.inspector_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

    page.inspector_content = QWidget(page.inspector_scroll)
    root_ins_layout = QVBoxLayout(page.inspector_content)
    root_ins_layout.setContentsMargins(12, 8, 12, 8)
    root_ins_layout.setSpacing(6)

    _setup_batch_actions(page, root_ins_layout)
    _setup_item_details(page, root_ins_layout)
    root_ins_layout.addStretch(1)

    page.inspector_scroll.setWidget(page.inspector_content)
    # setWidget enables background fill on the content. Let the themed card show through.
    page.inspector_content.setAutoFillBackground(False)
    page.inspector_scroll.viewport().setAutoFillBackground(False)
    card_outer.addWidget(page.inspector_scroll)

    page.bottom_splitter.addWidget(page.inspector_card)


def _setup_batch_actions(page: SubtitleReviewInterface, root_ins_layout: QVBoxLayout) -> None:
    # Multi-select batch action panel (shown when >= 2 queue items are selected)
    page.batch_selection_panel = QFrame(page.inspector_content)
    page.batch_selection_panel.setObjectName("ReviewBatchSelectionPanel")
    page.batch_selection_panel.setAttribute(Qt.WA_StyledBackground, True)
    batch_layout = QVBoxLayout(page.batch_selection_panel)
    batch_layout.setContentsMargins(12, 10, 12, 10)
    batch_layout.setSpacing(8)

    page.batch_title_label = BodyLabel(page.tr("已选中多项核查记录"), page.batch_selection_panel)
    setFont(page.batch_title_label, 14, QFont.DemiBold)
    page.batch_title_label.setWordWrap(True)
    batch_layout.addWidget(page.batch_title_label)

    page.batch_summary_label = CaptionLabel("", page.batch_selection_panel)
    page.batch_summary_label.setWordWrap(True)
    batch_layout.addWidget(page.batch_summary_label)

    page.batch_actions_widget = QWidget(page.batch_selection_panel)
    batch_btn_layout = FlowLayout(page.batch_actions_widget, needAni=False, isTight=True)
    batch_btn_layout.setContentsMargins(0, 2, 0, 2)
    batch_btn_layout.setHorizontalSpacing(6)
    batch_btn_layout.setVerticalSpacing(6)

    page.batch_adopt_btn = PushButton(FIF.ACCEPT, page.tr("批量采用校正"), page.batch_actions_widget)
    page.batch_reject_btn = TransparentPushButton(FIF.CANCEL, page.tr("批量拒绝校正"), page.batch_actions_widget)
    page.batch_clear_note_btn = PushButton(FIF.CHECKBOX, page.tr("批量标记已复核"), page.batch_actions_widget)
    page.batch_retranslate_btn = PushButton(FIF.SYNC, page.tr("批量重译"), page.batch_actions_widget)
    page.batch_relisten_queue_btn = PushButton(FIF.MICROPHONE, page.tr("批量重听"), page.batch_actions_widget)
    page.batch_ignore_btn = TransparentPushButton(FIF.MUTE, page.tr("批量标为免译"), page.batch_actions_widget)
    page.batch_dismiss_btn = TransparentPushButton(FIF.CLOSE, page.tr("批量忽略"), page.batch_actions_widget)
    page.batch_delete_btn = TransparentPushButton(FIF.DELETE, page.tr("批量删除行"), page.batch_actions_widget)
    page.batch_clear_sel_btn = TransparentPushButton(page.tr("取消多选"), page.batch_actions_widget)

    for btn in (
        page.batch_adopt_btn,
        page.batch_reject_btn,
        page.batch_clear_note_btn,
        page.batch_retranslate_btn,
        page.batch_relisten_queue_btn,
        page.batch_ignore_btn,
        page.batch_dismiss_btn,
        page.batch_delete_btn,
        page.batch_clear_sel_btn,
    ):
        btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(btn, 12)
        batch_btn_layout.addWidget(btn)

    page.batch_adopt_btn.clicked.connect(page.row_actions.adopt_selected_queue_corrections)
    page.batch_reject_btn.clicked.connect(page.row_actions.reject_selected_queue_corrections)
    page.batch_clear_note_btn.clicked.connect(page.row_actions.clear_selected_queue_notes)
    page.batch_retranslate_btn.clicked.connect(page.row_actions.retranslate_selected_queue_items)
    page.batch_relisten_queue_btn.clicked.connect(page.row_actions.retranscribe_selected_queue_items)
    page.batch_ignore_btn.clicked.connect(page.row_actions.ignore_selected_queue_items)
    page.batch_dismiss_btn.clicked.connect(page.row_actions.dismiss_selected_queue_items)
    page.batch_delete_btn.clicked.connect(page.row_actions.delete_selected_queue_items)
    page.batch_clear_sel_btn.clicked.connect(page.inspector.clear_queue_multi_selection)

    batch_layout.addWidget(page.batch_actions_widget)
    batch_layout.addWidget(HorizontalSeparator(page.batch_selection_panel))

    page.batch_preview_label = CaptionLabel("", page.batch_selection_panel)
    page.batch_preview_label.setWordWrap(True)
    page.batch_preview_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    batch_layout.addWidget(page.batch_preview_label)

    page.batch_selection_panel.hide()
    root_ins_layout.addWidget(page.batch_selection_panel)


def _setup_item_details(page: SubtitleReviewInterface, root_ins_layout: QVBoxLayout) -> None:
    # Single-item detail panel
    page.single_inspector_widget = QWidget(page.inspector_content)
    page.single_inspector_widget.setAutoFillBackground(False)
    ins_layout = QVBoxLayout(page.single_inspector_widget)
    ins_layout.setContentsMargins(0, 0, 0, 0)
    ins_layout.setSpacing(5)

    page.detail_title_label = BodyLabel(page.tr("选择左侧核查项查看前后中文语境与建议"), page.single_inspector_widget)
    setFont(page.detail_title_label, 13, QFont.DemiBold)
    page.detail_title_label.setWordWrap(True)
    ins_layout.addWidget(page.detail_title_label)

    page.detail_reason_label = CaptionLabel("", page.single_inspector_widget)
    page.detail_reason_label.setTextFormat(Qt.PlainText)
    page.detail_reason_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    page.detail_reason_label.setWordWrap(True)
    ins_layout.addWidget(page.detail_reason_label)

    ins_layout.addWidget(HorizontalSeparator(page.single_inspector_widget))

    page.context_prev_label = CaptionLabel(page.tr("前一句：—"), page.single_inspector_widget)
    page.context_prev_label.setWordWrap(True)
    page.context_curr_label = BodyLabel(page.tr("当前行：—"), page.single_inspector_widget)
    page.context_curr_label.setWordWrap(True)
    setFont(page.context_curr_label, 12)
    page.context_next_label = CaptionLabel(page.tr("后一句：—"), page.single_inspector_widget)
    page.context_next_label.setWordWrap(True)
    ins_layout.addWidget(page.context_prev_label)
    ins_layout.addWidget(page.context_curr_label)
    ins_layout.addWidget(page.context_next_label)

    # Inline editable gap text bar (only shown when inspecting a gap item)
    page.gap_editor_row = QWidget(page.single_inspector_widget)
    gap_ed_layout = QHBoxLayout(page.gap_editor_row)
    gap_ed_layout.setContentsMargins(0, 2, 0, 2)
    gap_ed_layout.setSpacing(6)
    page.gap_text_edit = LineEdit(page.gap_editor_row)
    page.gap_text_edit.setPlaceholderText(page.tr("可编辑待补漏原文，或点右侧采用 Whisper / Qwen 候选"))
    page.gap_text_edit.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    gap_ed_layout.addWidget(page.gap_text_edit, 1)
    page.gap_adopt_whisper_btn = TransparentPushButton(page.tr("用 Whisper"), page.gap_editor_row)
    page.gap_adopt_whisper_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.gap_adopt_whisper_btn, 11)
    page.gap_adopt_whisper_btn.clicked.connect(lambda: page.relisten.fill_gap_candidate("whisper"))
    gap_ed_layout.addWidget(page.gap_adopt_whisper_btn)
    page.gap_adopt_qwen_btn = TransparentPushButton(page.tr("用 Qwen"), page.gap_editor_row)
    page.gap_adopt_qwen_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
    setFont(page.gap_adopt_qwen_btn, 11)
    page.gap_adopt_qwen_btn.clicked.connect(lambda: page.relisten.fill_gap_candidate("qwen"))
    gap_ed_layout.addWidget(page.gap_adopt_qwen_btn)
    page.gap_editor_row.hide()
    ins_layout.addWidget(page.gap_editor_row)

    # Chinese context comparison advisory panel (read-only)
    page.compare_box = QFrame(page.single_inspector_widget)
    page.compare_box.setObjectName("ReviewCompareBox")
    page.compare_box.setAttribute(Qt.WA_StyledBackground, True)
    cmp_layout = QVBoxLayout(page.compare_box)
    cmp_layout.setContentsMargins(10, 6, 10, 6)
    cmp_layout.setSpacing(4)
    page.compare_result_label = CaptionLabel(
        page.tr("点下方「中文对比」可结合前后中文语境查看两版差异，或点「千问快听」复核识别。"),
        page.compare_box,
    )
    page.compare_result_label.setWordWrap(True)
    page.compare_result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    cmp_layout.addWidget(page.compare_result_label)
    ins_layout.addWidget(page.compare_box)

    # Inline multi-pass local re-listen results panel (hidden until run for current row)
    page.multipass_panel = QFrame(page.single_inspector_widget)
    page.multipass_panel.setObjectName("ReviewMultiPassPanel")
    page.multipass_panel.setAttribute(Qt.WA_StyledBackground, True)
    page.multipass_layout = QVBoxLayout(page.multipass_panel)
    page.multipass_layout.setContentsMargins(10, 8, 10, 8)
    page.multipass_layout.setSpacing(6)
    page.multipass_panel.hide()
    ins_layout.addWidget(page.multipass_panel)

    # Lightweight QPainter waveform bar for direct drag-to-retime adjustments
    page.waveform_timeline = WaveformTimelineWidget(page.single_inspector_widget)
    page.waveform_timeline.hide()
    page.waveform_timeline.timing_preview.connect(lambda *_: page.stop_audition())
    page.waveform_timeline.timing_changed.connect(page._on_waveform_timing_changed)
    ins_layout.addWidget(page.waveform_timeline)

    # Context audio options
    audio_opt_row = QHBoxLayout()
    audio_opt_row.setContentsMargins(0, 0, 0, 0)
    audio_opt_row.setSpacing(12)
    page.context_preview_checkbox = CheckBox(page.tr("试听含前后 1.5s 语境"), page.single_inspector_widget)
    page.context_preview_checkbox.setChecked(True)
    page.context_preview_checkbox.toggled.connect(
        lambda *_: page.inspector.update_inspector(page._selected_item, keep_gap_text=True)
        if page._selected_item is not None
        else None
    )
    page.boost_audio_checkbox = CheckBox(page.tr("轻声增强"), page.single_inspector_widget)
    page.boost_audio_checkbox.setChecked(False)
    audio_opt_row.addWidget(page.context_preview_checkbox)
    audio_opt_row.addWidget(page.boost_audio_checkbox)
    page.original_audio_checkbox = CheckBox(page.tr("试听原声轨"), page.single_inspector_widget)
    page.original_audio_checkbox.setToolTip(page.tr("项目有分离人声时，勾选可改听原声"))
    page.original_audio_checkbox.setVisible(False)
    page.original_audio_checkbox.toggled.connect(page.audition_controller.set_use_original_audio)
    audio_opt_row.addWidget(page.original_audio_checkbox)
    audio_opt_row.addStretch(1)
    ins_layout.addLayout(audio_opt_row)

    # Primary contextual actions + compact "更多" overflow menu for secondary row actions
    page.detail_actions_widget = QWidget(page.single_inspector_widget)
    act_layout = FlowLayout(page.detail_actions_widget, needAni=False, isTight=True)
    act_layout.setContentsMargins(0, 2, 0, 0)
    act_layout.setHorizontalSpacing(6)
    act_layout.setVerticalSpacing(4)

    page.detail_audition_btn = PushButton(FIF.VOLUME, page.tr("试听此段"), page.detail_actions_widget)
    page.detail_adopt_btn = PushButton(FIF.ACCEPT, page.tr("采用校正"), page.detail_actions_widget)
    page.detail_reject_btn = TransparentPushButton(FIF.CANCEL, page.tr("拒绝校正"), page.detail_actions_widget)
    page.detail_clear_note_btn = PushButton(FIF.CHECKBOX, page.tr("标记已复核"), page.detail_actions_widget)
    page.gap_add_translate_btn = PushButton(FIF.SYNC, page.tr("加入并补翻"), page.detail_actions_widget)
    page.gap_add_only_btn = TransparentPushButton(FIF.ADD, page.tr("仅加入原文"), page.detail_actions_widget)
    page.detail_multipass_btn = PushButton(FIF.MICROPHONE, page.tr("千问快听"), page.detail_actions_widget)
    page.detail_multipass_btn.setToolTip(
        page.tr("使用常驻 Qwen3-ASR 单模快速重听本行（不重跑 Whisper）；如需加跑 Whisper 扩窗请在「更多」中点深度补听")
    )
    page.detail_split_cue_btn = PushButton(FIF.CUT, page.tr("智能拆句"), page.detail_actions_widget)
    page.detail_split_cue_btn.setToolTip(
        page.tr("按停顿自动将超长段/多轮对白拆分为多条精准时间轴字幕并调用本地千问识别（支持 Ctrl+Z 一键撤销）")
    )
    page.detail_split_cue_btn.hide()
    page.compare_chinese_btn = PushButton(FIF.LANGUAGE, page.tr("中文对比"), page.detail_actions_widget)
    page.detail_retranslate_btn = PushButton(FIF.SYNC, page.tr("重译"), page.detail_actions_widget)
    page.detail_dismiss_btn = TransparentPushButton(FIF.CLOSE, page.tr("忽略"), page.detail_actions_widget)

    page.detail_more_btn = TransparentDropDownPushButton(page.tr("更多"), page.detail_actions_widget, FIF.MORE)
    page._detail_more_menu = RoundMenu(parent=page.detail_actions_widget)
    page.detail_more_btn.setMenu(page._detail_more_menu)

    for btn in (
        page.detail_audition_btn,
        page.gap_add_translate_btn,
        page.gap_add_only_btn,
        page.detail_adopt_btn,
        page.detail_reject_btn,
        page.detail_clear_note_btn,
        page.detail_multipass_btn,
        page.detail_split_cue_btn,
        page.compare_chinese_btn,
        page.detail_retranslate_btn,
        page.detail_dismiss_btn,
        page.detail_more_btn,
    ):
        btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        setFont(btn, 12)
        act_layout.addWidget(btn)

    page.detail_audition_btn.clicked.connect(page._audition_selected_item)
    page.detail_multipass_btn.clicked.connect(lambda _checked=False: page.relisten.start_inline_multipass_relisten(deep_whisper=False))
    page.detail_split_cue_btn.clicked.connect(page.relisten.start_auto_split_selected_cue)
    page.compare_chinese_btn.clicked.connect(page.relisten.compare_selected_item_in_chinese)
    page.gap_add_translate_btn.clicked.connect(lambda: page.relisten.accept_selected_gap(translate_after=True))
    page.gap_add_only_btn.clicked.connect(lambda: page.relisten.accept_selected_gap(translate_after=False))
    page.detail_adopt_btn.clicked.connect(page.row_actions.adopt_selected_item_correction)
    page.detail_reject_btn.clicked.connect(page.row_actions.reject_selected_item_correction)
    page.detail_clear_note_btn.clicked.connect(page.row_actions.clear_selected_item_note)
    page.detail_retranslate_btn.clicked.connect(page.row_actions.retranslate_selected_item_row)
    page.detail_dismiss_btn.clicked.connect(page.row_actions.dismiss_selected_item)

    ins_layout.addWidget(page.detail_actions_widget)
    root_ins_layout.addWidget(page.single_inspector_widget)


def _setup_bottom_bar(page: SubtitleReviewInterface) -> None:
    page.task_progress = TaskProgressWidget(page)
    page.bottom_layout = page.task_progress.layout()
    page.progress_bar = page.task_progress.progress_bar
    page.status_label = page.task_progress.status_label

    page.cancel_button = PushButton(page.tr("取消"), page, icon=FIF.CANCEL)
    page.cancel_button.setFixedHeight(CONTROL_HEIGHT)
    page.cancel_button.hide()
    page.cancel_button.clicked.connect(page.cancel_active_operation)
    page.bottom_layout.addWidget(page.cancel_button)

    page.main_layout.addWidget(page.task_progress)

    # Dedicated collapsible row for persistent errors / audition status so progress_bar keeps full width
    page.bottom_error_bar = QFrame(page)
    page.bottom_error_bar.setObjectName("ReviewBottomNoticeBar")
    page.bottom_error_bar.setAttribute(Qt.WA_StyledBackground, True)
    err_layout = QHBoxLayout(page.bottom_error_bar)
    err_layout.setContentsMargins(8, 3, 8, 3)
    err_layout.setSpacing(8)
    page.bottom_error_label = CaptionLabel("", page.bottom_error_bar)
    page.bottom_error_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    page.bottom_error_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    page.shortcut_hint_label = page.bottom_error_label
    err_layout.addWidget(page.bottom_error_label, 1)

    page.copy_error_btn = TransparentPushButton(FIF.COPY, page.tr("复制报错"), page.bottom_error_bar)
    page.copy_error_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT - 4)
    setFont(page.copy_error_btn, 11)
    page.copy_error_btn.hide()
    page.copy_error_btn.clicked.connect(page._copy_last_bottom_error)
    err_layout.addWidget(page.copy_error_btn)
    page.bottom_error_bar.hide()
    page.main_layout.addWidget(page.bottom_error_bar)

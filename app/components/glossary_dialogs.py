"""Standalone dialogs for terminology, context, and affected subtitle rows."""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon as FIF,
    InfoBar,
    LineEdit,
    MessageBoxBase,
    StrongBodyLabel,
    TableWidget,
    TextEdit,
    TransparentPushButton,
)
from app.components.page_style import RADIUS_MD, apply_table_polish, DesignTokens, SurfaceCard, rgba_css
from app.core.subtitle_processor.cast_validator import CastPair
from app.core.subtitle_processor.auto_glossary import DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT
from app.core.subtitle_processor.term_rules import AffectedRowImpact, validate_match_pattern
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry,
    GlossaryEntry,
    parse_dnt_lines,
    parse_glossary_lines,
)


def _match_mode_from_label(label: str) -> str:
    return "regex" if "正则" in str(label or "") else "literal"


class ExtractionPromptDialog(MessageBoxBase):
    """Edit the custom prompt used for automatic glossary extraction."""

    def __init__(self, current_prompt: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("自动术语提取提示词"))
        self.title_label = StrongBodyLabel(self.tr("自定义自动术语提取提示词"), self)
        self.hint_label = CaptionLabel(
            self.tr("留空或点击「恢复默认」将使用内置提示词；支持使用 ${target_language} 占位符代表当前目标语言。"),
            self,
        )
        self.hint_label.setWordWrap(True)

        header = QHBoxLayout()
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.reset_btn = TransparentPushButton(FIF.HISTORY, self.tr("恢复默认"), self)
        self.reset_btn.clicked.connect(self._reset_default)
        header.addWidget(self.reset_btn)

        self.prompt_edit = TextEdit(self)
        self.prompt_edit.setMinimumSize(560, 260)
        self.prompt_edit.setPlainText(current_prompt or DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT)

        self.viewLayout.addLayout(header)
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.prompt_edit)
        self.yesButton.setText(self.tr("应用"))
        self.cancelButton.setText(self.tr("取消"))

    def _reset_default(self):
        self.prompt_edit.setPlainText(DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT)

    def get_override_prompt(self) -> str:
        text = self.prompt_edit.toPlainText().strip()
        if not text or text == DEFAULT_AUTO_GLOSSARY_SYSTEM_PROMPT.strip():
            return ""
        return text


class BatchPasteRulesDialog(MessageBoxBase):
    """Multi-line paste dialog for Glossary (`src -> tgt`) or Do-Not-Translate rules."""

    def __init__(self, *, mode: str = "glossary", parent=None):
        super().__init__(parent)
        self._mode = mode
        if mode == "glossary":
            self.setWindowTitle(self.tr("批量粘贴术语"))
            title = self.tr("批量添加术语（每行一条）")
            hint = self.tr("支持格式：原文 -> 译文、原文 = 译文，或用 Tab 分隔「原文\t译文\t备注」。")
            placeholder = "Alice -> 爱丽丝\nBlack Rose -> 黑蔷薇\n魔導具\t魔导具\t世界观术语"
        else:
            self.setWindowTitle(self.tr("批量粘贴禁翻项"))
            title = self.tr("批量添加禁翻内容（每行一条）")
            hint = self.tr("每行一条原样保留的文本（例如特殊标记、英文缩写、拟声词或口癖）。")
            placeholder = "Project SEKAI\nU.S.A.\nCo., Ltd.\n[笑]"

        self.title_label = StrongBodyLabel(title, self)
        self.hint_label = CaptionLabel(hint, self)
        self.hint_label.setWordWrap(True)
        self.text_edit = TextEdit(self)
        self.text_edit.setMinimumSize(500, 220)
        self.text_edit.setPlaceholderText(placeholder)
        self.parse_status_label = CaptionLabel("", self)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.text_edit)
        self.viewLayout.addWidget(self.parse_status_label)
        self.yesButton.setText(self.tr("添加"))
        self.cancelButton.setText(self.tr("取消"))
        self.text_edit.textChanged.connect(self._update_parse_preview)
        self._update_parse_preview()

    def _update_parse_preview(self):
        parsed = self.parsed_glossary() if self._mode == "glossary" else self.parsed_dnt()
        raw_lines = [ln for ln in self.text_edit.toPlainText().splitlines() if ln.strip()]
        self.yesButton.setEnabled(bool(parsed))
        if not raw_lines:
            self.parse_status_label.setText("")
        elif not parsed:
            self.parse_status_label.setText(self.tr("未识别到有效条目，请检查分隔符（-> / = / Tab）"))
            self.parse_status_label.setStyleSheet(f"color: {rgba_css(DesignTokens.semantic('warning')['text'])};")
        else:
            self.parse_status_label.setText(self.tr("可添加 {0} 条规则").format(len(parsed)))
            self.parse_status_label.setStyleSheet(f"color: {rgba_css(DesignTokens.text_muted())};")

    def parsed_glossary(self) -> List[GlossaryEntry]:
        entries: List[GlossaryEntry] = []
        for raw_line in self.text_edit.toPlainText().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "\t" in line:
                cols = [c.strip() for c in line.split("\t")]
                if cols[0]:
                    src = cols[0]
                    tgt = cols[1] if len(cols) > 1 and cols[1] else src
                    note = cols[2] if len(cols) > 2 else ""
                    entries.append(
                        GlossaryEntry(
                            source=src,
                            target=tgt,
                            note=note,
                            category=note,
                            status="user_verified",
                            match_mode="literal",
                            enabled=True,
                        )
                    )
                continue
            entries.extend(parse_glossary_lines(line, default_status="user_verified"))
        return entries

    def parsed_dnt(self) -> List[DoNotTranslateEntry]:
        return parse_dnt_lines(self.text_edit.toPlainText())


class GlossaryHelpDialog(MessageBoxBase):
    """Concise, scannable mental-model guide for Glossary, DNT, statuses, and effect timing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("术语表与禁翻表使用说明"))
        title = StrongBodyLabel(self.tr("30 秒看懂术语表工作台"), self)
        self.viewLayout.addWidget(title)

        sections = (
            (
                self.tr("1. 三个标签页分别干什么？"),
                self.tr(
                    "• 术语表：固定某个词的指定译法（例如人名、专有名词），按「目标语言」独立保存。\n"
                    "• 禁翻表：原样锁死不翻译、也不删句末标点（例如品牌名、英文缩写、特殊标签），"
                    "在当前项目的所有目标语言间共享，且优先级高于术语表。\n"
                    "• 背景与风格：告诉 AI 剧情背景、人物关系与整体口吻，同样在所有目标语言间共享。"
                ),
            ),
            (
                self.tr("2. 「人工确认」「自动添加」「已忽略」有什么区别？"),
                self.tr(
                    "• 人工确认：翻译时严格遵循；如果译文未出现指定译文，会标红提示「未遵守」并支持一键跳转核对。\n"
                    "• 自动添加：AI 扫描字幕自动发现的候选词，仅作软参考，不触发「未遵守」红标；"
                    "双击修改或点「确认」即可升级为「人工确认」。\n"
                    "• 已忽略：点击「删除」后移入此状态——翻译时停用，且阻止自动提取再次把该词加回。"
                ),
            ),
            (
                self.tr("3. 修改后什么时候生效？"),
                self.tr(
                    "• 所有编辑需点击右上角「保存设置」后写入配置（有未保存改动时顶部会显示黄色提醒）。\n"
                    "• 尚未翻译的字幕：保存后在下次翻译时自动生效。\n"
                    "• 已经翻译的字幕：保存后会自动检测受影响行并弹窗提供「一键仅重译受影响行」，"
                    "已冻结定稿和人工编辑过的行会自动受保护。"
                ),
            ),
        )
        for heading, body in sections:
            card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
            card_lay = QVBoxLayout(card)
            card_lay.setContentsMargins(12, 10, 12, 10)
            card_lay.setSpacing(4)
            h_lbl = StrongBodyLabel(heading, card)
            b_lbl = CaptionLabel(body, card)
            b_lbl.setWordWrap(True)
            b_lbl.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")
            card_lay.addWidget(h_lbl)
            card_lay.addWidget(b_lbl)
            self.viewLayout.addWidget(card)

        self.widget.setMinimumWidth(560)
        self.yesButton.setText(self.tr("我知道了"))
        self.cancelButton.hide()


class CompiledPromptPreviewDialog(MessageBoxBase):
    """Read-only preview showing the actual base prompt and rule counts sent to the LLM."""

    def __init__(
        self,
        *,
        scope_label: str,
        target_language: str,
        prompt_text: str,
        verified_count: int,
        suggested_count: int,
        dnt_count: int,
        glossary_enabled: bool,
        dnt_enabled: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(self.tr("最终发给 AI 的提示词预览"))
        title = StrongBodyLabel(
            self.tr(f"当前生效配置预览 · {scope_label}（{target_language}）"),
            self,
        )

        summary_card = SurfaceCard(self, subtle=True, radius=RADIUS_MD)
        s_lay = QVBoxLayout(summary_card)
        s_lay.setContentsMargins(12, 9, 12, 9)
        s_lay.setSpacing(4)
        g_state = (
            self.tr(f"已启用（人工确认 {verified_count} 条 / 自动添加 {suggested_count} 条）")
            if glossary_enabled
            else self.tr("已停用")
        )
        d_state = self.tr(f"已启用（{dnt_count} 条）") if dnt_enabled else self.tr("已停用")
        meta = CaptionLabel(
            self.tr(
                f"术语表：{g_state}    |    禁翻表：{d_state}\n"
                "说明：下方为当前配置生成的完整参考提示；实际分批翻译时，术语表与禁翻保护会按每批字幕实际命中的词条动态注入，不会浪费无关 token。"
            ),
            summary_card,
        )
        meta.setWordWrap(True)
        meta.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")
        s_lay.addWidget(meta)

        self.preview_edit = TextEdit(self)
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setMinimumSize(560, 260)
        self.preview_edit.setPlainText(
            prompt_text.strip()
            or self.tr("（当前未填写作品背景、翻译风格，也暂无启用的术语条目；翻译时将使用默认系统提示词。）")
        )

        self.viewLayout.addWidget(title)
        self.viewLayout.addWidget(summary_card)
        self.viewLayout.addWidget(self.preview_edit)
        copy_row = QHBoxLayout()
        copy_row.addStretch(1)
        self.copy_prompt_btn = TransparentPushButton(FIF.COPY, self.tr("复制提示词"), self)
        self.copy_prompt_btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.copy_prompt_btn.clicked.connect(self._copy_prompt)
        copy_row.addWidget(self.copy_prompt_btn)
        self.viewLayout.addLayout(copy_row)
        self.yesButton.setText(self.tr("关闭"))
        self.cancelButton.hide()

    def _copy_prompt(self):
        from PyQt5.QtWidgets import QApplication
        from qfluentwidgets import InfoBar
        QApplication.clipboard().setText(self.preview_edit.toPlainText())
        InfoBar.success(self.tr("已复制提示词"), "", duration=1800, parent=self)


class QuickAddTermDialog(MessageBoxBase):
    """Compact dialog invoked from Subtitle Review right-click menu to add a Glossary or DNT rule."""

    def __init__(
        self,
        *,
        mode: str = "glossary",
        initial_source: str = "",
        initial_target: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._mode = mode
        is_glossary = mode == "glossary"
        self.setWindowTitle(self.tr("添加到术语表") if is_glossary else self.tr("添加到禁翻表"))
        self.title_label = StrongBodyLabel(
            self.tr("快速添加到当前项目术语表") if is_glossary else self.tr("快速添加到当前项目禁翻表"),
            self,
        )
        self.hint_label = CaptionLabel(
            self.tr("保存后立即作为「人工确认」术语写入当前项目，后续翻译严格遵循并开启未遵守检查。")
            if is_glossary
            else self.tr("保存后立即写入当前项目禁翻表，所有目标语言共享并原样保留，优先级高于术语表。"),
            self,
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")

        self.trim_tip_label = CaptionLabel(
            self.tr("提示：已自动带入整句内容，建议删去多余文字，只保留需要固定处理的词组或人名。")
            if is_glossary
            else self.tr("提示：已自动带入整句内容，建议只保留需要原样锁死的品牌名、缩写或片段。"),
            self,
        )
        self.trim_tip_label.setWordWrap(True)
        warn_pal = DesignTokens.semantic("warning")
        self.trim_tip_label.setStyleSheet(f"color: {warn_pal['text'].name()};")
        self.trim_tip_label.setVisible(len(initial_source.strip()) > 8)

        form = QFormLayout()
        form.setSpacing(10)

        self.source_edit = LineEdit(self)
        self.source_edit.setMinimumWidth(380)
        self.source_edit.setText(initial_source.strip())
        self.source_edit.setPlaceholderText(
            self.tr("例如：佐々木 / Alice / Black Rose") if is_glossary else self.tr("例如：Project SEKAI / U.S.A.")
        )
        form.addRow(self.tr("原文 / 规则") if not is_glossary else self.tr("原文"), self.source_edit)

        self.target_edit = LineEdit(self)
        self.target_edit.setMinimumWidth(380)
        self.target_edit.setText(initial_target.strip())
        if is_glossary:
            self.target_edit.setPlaceholderText(self.tr("例如：佐佐木 / 爱丽丝"))
            form.addRow(self.tr("译文"), self.target_edit)
        else:
            self.target_edit.hide()

        self.note_edit = LineEdit(self)
        self.note_edit.setPlaceholderText(self.tr("备注说明（可选，会提供给 AI 帮助理解语境）"))
        form.addRow(self.tr("备注"), self.note_edit)

        self.mode_combo = ComboBox(self)
        self.mode_combo.addItems(["普通文本", "正则"])
        form.addRow(self.tr("匹配方式"), self.mode_combo)

        self.case_check = CheckBox(self.tr("区分大小写"), self)
        self.case_check.setChecked(True)
        if not is_glossary:
            form.addRow("", self.case_check)
        else:
            self.case_check.hide()

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.hint_label)
        self.viewLayout.addWidget(self.trim_tip_label)
        self.viewLayout.addLayout(form)
        self.yesButton.setText(self.tr("立即保存"))
        self.cancelButton.setText(self.tr("取消"))

    def validate(self) -> bool:
        raw = self.source_edit.text()
        src = raw.strip() if self._mode == "glossary" else raw
        mode = _match_mode_from_label(self.mode_combo.currentText())
        ok, err = validate_match_pattern(src, mode, case_sensitive=self.case_check.isChecked())
        if not ok:
            InfoBar.warning(self.tr("规则无效"), err, duration=4000, parent=self)
            return False
        if self._mode == "glossary" and not self.target_edit.text().strip():
            InfoBar.warning(self.tr("译文不能为空"), self.tr("请填写期望的固定译文"), duration=4000, parent=self)
            return False
        return True

    def build_glossary_entry(self) -> GlossaryEntry:
        note = self.note_edit.text().strip()
        return GlossaryEntry(
            source=self.source_edit.text().strip(),
            target=self.target_edit.text().strip(),
            note=note,
            category=note,
            match_mode=_match_mode_from_label(self.mode_combo.currentText()),
            status="user_verified",
            enabled=True,
        )

    def build_dnt_entry(self) -> DoNotTranslateEntry:
        return DoNotTranslateEntry(
            pattern=self.source_edit.text(),
            note=self.note_edit.text().strip(),
            match_mode=_match_mode_from_label(self.mode_combo.currentText()),
            case_sensitive=self.case_check.isChecked(),
            enabled=True,
        )


class CastPairDialog(MessageBoxBase):
    """Edit an entire pair atomically so a half-entered name never enters the draft."""

    def __init__(self, pair, parent):
        super().__init__(parent)
        self.viewLayout.addWidget(StrongBodyLabel(self.tr("角色与声优配对"), self))
        form = QFormLayout()
        self.fields = {}
        for key, label in (
            ("role_ja", "角色原名"), ("va_ja", "声优原名"),
            ("role_reading", "角色读音"), ("va_reading", "声优读音"),
            ("role_zh", "角色中文名"), ("va_zh", "声优中文名"),
            ("role_aliases", "角色别名"), ("va_aliases", "声优别名"),
        ):
            edit = LineEdit(self)
            edit.setMinimumWidth(280)
            value = getattr(pair, key, "")
            if key.endswith("_aliases"):
                edit.setPlaceholderText(self.tr("多个别名用 | 分隔"))
                value = " | ".join(value)
            elif key.endswith("_reading"):
                edit.setPlaceholderText(self.tr("日文假名，可留空"))
            edit.setText(value)
            edit.textChanged.connect(self._check)
            self.fields[key] = edit
            form.addRow(self.tr(label), edit)
        self.viewLayout.addLayout(form)
        self.yesButton.setText(self.tr("确定"))
        self.cancelButton.setText(self.tr("取消"))
        self._check()

    def _check(self):
        self.yesButton.setEnabled(all(self.fields[k].text().strip() for k in ("role_ja", "va_ja")))

    def pair(self):
        values = {k: edit.text().strip() for k, edit in self.fields.items()}
        for key in ("role_aliases", "va_aliases"):
            values[key] = values[key].split("|")
        return CastPair.from_dict(values)


class ProjectImportPickerDialog(MessageBoxBase):
    """Pick another saved project to copy its glossary and DNT rules into the current project."""

    def __init__(self, projects: Sequence[Dict[str, Any]], *, exclude_project_id: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("从其他项目导入术语与禁翻表"))
        self._projects = [p for p in projects if p.get("project_id") != exclude_project_id]

        self.title_label = StrongBodyLabel(self.tr("选择来源项目（仅复制副本，不建立跨项目关联）"), self)
        from qfluentwidgets import SearchLineEdit
        self.search_input = SearchLineEdit(self)
        self.search_input.setPlaceholderText(self.tr("搜索项目名称…"))
        self.search_input.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.search_input.textChanged.connect(self._filter_projects)
        self._visible_projects = list(self._projects)

        self.table = TableWidget(self)
        apply_table_polish(self.table, radius=RADIUS_MD)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels([
            self.tr("项目名称"),
            self.tr("术语数"),
            self.tr("禁翻数"),
            self.tr("更新时间"),
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumSize(min(580, max(400, parent.width() - 64)) if parent else 580, 240)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)

        self.empty_label = CaptionLabel(self.tr("暂无可导入的其他已保存项目"), self)
        self.empty_label.setAlignment(Qt.AlignCenter)

        self.merge_check = CheckBox(self.tr("合并术语、禁翻项与角色表（取消勾选则覆盖）"), self)
        self.merge_check.setChecked(True)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.search_input)
        self.viewLayout.addWidget(self.table)
        self.viewLayout.addWidget(self.empty_label)
        self.viewLayout.addWidget(self.merge_check)
        self.yesButton.setText(self.tr("导入"))
        self.cancelButton.setText(self.tr("取消"))
        self._filter_projects("")

    def _filter_projects(self, text: str):
        q = (text or "").strip().lower()
        self._visible_projects = [
            p for p in self._projects if not q or q in str(p.get("project_label") or "").lower()
        ]
        self.table.setRowCount(len(self._visible_projects))
        for row, info in enumerate(self._visible_projects):
            self.table.setItem(row, 0, QTableWidgetItem(str(info.get("project_label") or "")))
            self.table.setItem(row, 1, QTableWidgetItem(str(info.get("glossary_count", 0))))
            self.table.setItem(row, 2, QTableWidgetItem(str(info.get("dnt_count", 0))))
            self.table.setItem(row, 3, QTableWidgetItem(str(info.get("updated_at") or "")))
        has_rows = bool(self._visible_projects)
        self.empty_label.setVisible(not has_rows)
        self.yesButton.setEnabled(has_rows)
        if has_rows:
            self.table.selectRow(0)

    def selected_path(self) -> Optional[str]:
        row = self.table.currentRow()
        if 0 <= row < len(self._visible_projects):
            return str(self._visible_projects[row]["path"])
        return None

    def should_merge(self) -> bool:
        return self.merge_check.isChecked()


class AffectedRowsRetranslateDialog(MessageBoxBase):
    """List subtitle rows impacted by glossary/DNT edits and offer one-click retranslation."""

    def __init__(self, impacts: Sequence[AffectedRowImpact], parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("检测到受影响的字幕"))
        self._impacts = list(impacts)
        self._checks: List[CheckBox] = []

        retranslatable = sum(1 for x in self._impacts if x.default_selected)
        protected = sum(1 for x in self._impacts if x.is_frozen or x.is_user_edited)
        self.title_label = StrongBodyLabel(
            self.tr(
                f"共命中 {len(self._impacts)} 条字幕（默认勾选 {retranslatable} 条可重译，"
                f"{protected} 条已冻结或人工编辑已自动保护）"
            ),
            self,
        )
        hint_row = QHBoxLayout()
        self.hint_label = CaptionLabel(
            self.tr("已冻结定稿行不可自动覆盖；人工编辑过的行默认不勾选以防覆盖您的修改。"),
            self,
        )
        self.hint_label.setWordWrap(True)
        self.select_default_btn = TransparentPushButton(self.tr("勾选可重译"), self)
        self.select_default_btn.setFixedHeight(26)
        self.select_default_btn.clicked.connect(self._select_default)
        self.clear_select_btn = TransparentPushButton(self.tr("全不选"), self)
        self.clear_select_btn.setFixedHeight(26)
        self.clear_select_btn.clicked.connect(self._clear_selection)
        hint_row.addWidget(self.hint_label, 1)
        hint_row.addWidget(self.select_default_btn)
        hint_row.addWidget(self.clear_select_btn)

        self.table = TableWidget(self)
        apply_table_polish(self.table, radius=RADIUS_MD)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels([
            self.tr("重译"),
            self.tr("行号"),
            self.tr("原文"),
            self.tr("当前译文"),
            self.tr("变更与保护状态"),
        ])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        min_w = min(700, max(460, parent.width() - 64)) if parent else 700
        self.table.setMinimumSize(min_w, 280)
        self.table.setRowCount(len(self._impacts))

        warn_color = DesignTokens.semantic("warning")["text"]
        for row, item in enumerate(self._impacts):
            cb = CheckBox(self.table)
            cb.setChecked(item.default_selected)
            if item.is_frozen:
                cb.setEnabled(False)
                cb.setToolTip(self.tr("该行已冻结定稿，受严格保护"))
            elif item.is_user_edited:
                cb.setToolTip(self.tr("该行曾被人工编辑，默认跳过保护，如需重译请手动勾选"))
            cb.stateChanged.connect(self._update_button_text)
            self._checks.append(cb)

            cell_wrap = QWidget(self.table)
            wrap_lay = QHBoxLayout(cell_wrap)
            wrap_lay.setContentsMargins(8, 0, 0, 0)
            wrap_lay.addWidget(cb)
            wrap_lay.setAlignment(Qt.AlignCenter)
            self.table.setCellWidget(row, 0, cell_wrap)

            self.table.setItem(row, 1, QTableWidgetItem(f"#{item.row_index + 1}"))
            src_item = QTableWidgetItem(item.source_text)
            src_item.setToolTip(item.source_text)
            self.table.setItem(row, 2, src_item)
            tr_text = item.current_translation or "（未翻译）"
            tr_item = QTableWidgetItem(tr_text)
            tr_item.setToolTip(tr_text)
            self.table.setItem(row, 3, tr_item)
            detail = "；".join(item.changed_terms)
            if item.protect_reason:
                detail = f"[{item.protect_reason}] {detail}"
            detail_item = QTableWidgetItem(detail)
            detail_item.setToolTip(detail)
            if item.is_frozen or item.is_user_edited:
                detail_item.setForeground(warn_color)
            self.table.setItem(row, 4, detail_item)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        header.setSectionResizeMode(4, QHeaderView.Stretch)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addLayout(hint_row)
        self.viewLayout.addWidget(self.table)
        self.cancelButton.setText(self.tr("暂不重译"))
        self._update_button_text()

    def _select_default(self):
        for item, cb in zip(self._impacts, self._checks):
            if cb.isEnabled():
                cb.setChecked(item.default_selected)

    def _clear_selection(self):
        for cb in self._checks:
            if cb.isEnabled():
                cb.setChecked(False)

    def _update_button_text(self):
        count = len(self.selected_row_indices())
        self.yesButton.setText(self.tr(f"一键重译选中行 ({count})"))
        self.yesButton.setEnabled(count > 0)

    def selected_row_indices(self) -> List[int]:
        return [
            self._impacts[i].row_index
            for i, cb in enumerate(self._checks)
            if cb.isEnabled() and cb.isChecked()
        ]

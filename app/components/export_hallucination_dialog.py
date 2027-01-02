"""A short, explicit decision list for likely ASR hallucinations before publication."""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QShortcut,
    QSplitter, QTableWidgetItem, QVBoxLayout,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, FluentIcon as FIF, PlainTextEdit, PrimaryPushButton,
    PushButton, SubtitleLabel, TableWidget, TransparentPushButton, isDarkTheme,
)

from app.components.page_style import (
    DesignTokens,
    RADIUS_MD,
    _connect_theme_listener,
    apply_fluent_dialog_chrome,
    apply_table_polish,
    mono_font,
    rgba_css,
)
from app.core.bk_asr.row_retranscriber import RELISTEN_DISPLAY_MODES, relisten_span_key


def _timestamp(ms):
    seconds = ms // 1000
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}.{ms % 1000:03d}"


def _readings(risk, cache):
    span = relisten_span_key(risk.start, risk.end, risk.text, is_merged=False)
    lines = []
    if risk.reading:
        lines.append("初次核验  " + risk.reading)
    for mode in RELISTEN_DISPLAY_MODES:
        entry = cache.get(f"{mode}|{span}")
        if entry is None or entry.is_merged or not entry.decode_succeeded:
            continue
        if (entry.start_ms, entry.end_ms, entry.current_text.strip()) != (risk.start, risk.end, risk.text):
            continue
        for model, text in (("Qwen", entry.qwen_text), ("Whisper", entry.whisper_text)):
            if text and text != risk.text and text not in risk.reading:
                lines.append(f"{model} 复听  {text}")
            elif text == risk.text:
                lines.append(f"{model} 复听  与当前原文相同")
        break
    return lines


class ExportHallucinationDialog(QDialog):
    """Stage choices locally. Closing or cancelling never changes the workspace."""

    def __init__(self, view, risks):
        super().__init__(view)
        self.view = view
        self.risks = risks
        self.actions = ["待决定"] * len(risks)
        self.setWindowTitle("导出前核查 · 疑似幻觉")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(10)
        layout.addWidget(SubtitleLabel(f"有 {len(risks)} 行疑似幻觉待确认", self))
        hint = BodyLabel("核对高风险套话、静音误识、异常复读和连续错听。可按 Ctrl/Shift 多选，快捷键：Alt+P 试听 · K 保留 · D 删除 · R 重识。", self)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        tools = QHBoxLayout()
        self.keep = PushButton("保留选中", self)
        self.remove = PushButton("删除选中", self)
        self.retry = PushButton("重新识别选中", self)
        self.reset_action_btn = TransparentPushButton("重置待决定", self)
        self.rest = PushButton("其余全部保留", self)
        self.listen = PushButton(FIF.VOLUME, "试听当前行", self)
        self.stop_listen = TransparentPushButton(FIF.PAUSE, "停止试听", self)
        self.select_group = PushButton("选中整组错听", self)
        self.select_group.setVisible(any(risk.group_rows for risk in risks))
        self.select_group.clicked.connect(self._select_group)
        self.keep.clicked.connect(lambda: self._mark("保留"))
        self.remove.clicked.connect(lambda: self._mark("删除"))
        self.retry.clicked.connect(lambda: self._mark("重新识别"))
        self.reset_action_btn.clicked.connect(lambda: self._mark("待决定"))
        self.rest.clicked.connect(lambda: self._mark("保留", remaining=True))
        self.listen.clicked.connect(self._listen)
        self.stop_listen.clicked.connect(self.view.stop_audition)
        for button in (self.select_group, self.keep, self.remove, self.retry, self.reset_action_btn, self.rest):
            tools.addWidget(button)
        tools.addStretch()
        tools.addWidget(self.listen)
        tools.addWidget(self.stop_listen)
        layout.addLayout(tools)

        self.splitter = QSplitter(Qt.Vertical, self)
        self.splitter.setChildrenCollapsible(False)

        table = self.table = TableWidget(self.splitter)
        table.setColumnCount(6)
        table.setHorizontalHeaderLabels(["处理", "行号", "开始时间", "命中原因", "当前原文", "当前译文"])
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.setWordWrap(False)
        table.verticalHeader().hide()
        apply_table_polish(table, radius=RADIUS_MD)
        for col, width in enumerate((96, 64, 128, 194)):
            table.setColumnWidth(col, width)
        header = table.horizontalHeader()
        header.setMinimumSectionSize(56)
        for col in (4, 5):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
        table.setRowCount(len(risks))
        cache = view.workspace.project_service.load_relisten_cache(read_only=True)
        self.readings = []
        ts_font = mono_font(11)
        for i, risk in enumerate(risks):
            self.readings.append(_readings(risk, cache))
            for col, value in enumerate((self.actions[i], str(risk.row + 1), _timestamp(risk.start),
                                         " · ".join(risk.reasons), risk.text, risk.translation)):
                cell = QTableWidgetItem(value.replace("\n", " "))
                cell.setToolTip(value)
                if col in (1, 2):
                    cell.setFont(ts_font)
                table.setItem(i, col, cell)
        self.splitter.addWidget(table)

        self.detail = PlainTextEdit(self.splitter)
        self.detail.setReadOnly(True)
        self.detail.setMinimumHeight(96)
        self.splitter.addWidget(self.detail)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        layout.addWidget(self.splitter, 1)
        self.help = CaptionLabel(self)
        self.help.setWordWrap(True)
        layout.addWidget(self.help)
        footer = QHBoxLayout()
        self.summary = BodyLabel(self)
        footer.addWidget(self.summary)
        footer.addStretch()
        self.cancel = PushButton("取消", self)
        self.confirm = PrimaryPushButton("确认并继续", self)
        self.cancel.clicked.connect(self.reject)
        self.confirm.clicked.connect(self.accept)
        for button in (self.cancel, self.confirm):
            footer.addWidget(button)
        for button in (self.select_group, self.keep, self.remove, self.retry, self.reset_action_btn, self.rest, self.listen, self.stop_listen, self.cancel, self.confirm):
            button.setAutoDefault(False)
        layout.addLayout(footer)
        self.finished.connect(lambda _: self.view.stop_audition())
        table.currentCellChanged.connect(self._show_detail)
        table.setCurrentCell(0, 0)
        table.selectRow(0)
        QShortcut(QKeySequence("Alt+P"), self).activated.connect(self._listen)
        QShortcut(QKeySequence("K"), self).activated.connect(lambda: self._mark("保留"))
        QShortcut(QKeySequence("D"), self).activated.connect(lambda: self._mark("删除"))
        QShortcut(QKeySequence("R"), self).activated.connect(lambda: self._mark("重新识别"))
        apply_fluent_dialog_chrome(
            self,
            persist_key="export_hallucination_dialog",
            default_size=(1000, 590),
            min_size=(700, 470),
        )
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)
        self._refresh()

    def _apply_theme_style(self):
        divider = rgba_css(DesignTokens.divider())
        self.splitter.setStyleSheet(f"QSplitter::handle {{ background-color: {divider}; }}")
        self._recolor_actions()

    def _recolor_actions(self):
        tone_map = {"保留": "success", "删除": "danger", "重新识别": "info"}
        for i, action in enumerate(self.actions):
            cell = self.table.item(i, 0)
            if cell is None:
                continue
            tone = tone_map.get(action)
            if tone:
                cell.setForeground(DesignTokens.semantic(tone)["text"])
            else:
                cell.setForeground(DesignTokens.text_muted())

    def _select_group(self):
        from PyQt5.QtCore import QItemSelectionModel
        i = self.table.currentRow()
        if i < 0 or not self.risks[i].group_rows:
            return
        self.table.clearSelection()
        for index, risk in enumerate(self.risks):
            if risk.group_rows == self.risks[i].group_rows:
                self.table.selectionModel().select(
                    self.table.model().index(index, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows
                )

    def _listen(self):
        i = self.table.currentRow()
        if i >= 0:
            self.view.audition_row(self.risks[i].row)

    def _show_detail(self, i, *_):
        if i < 0:
            return
        risk = self.risks[i]
        self.select_group.setEnabled(bool(risk.group_rows))
        rows = self.view.model._data
        lines = [f"#{risk.row + 1}   {_timestamp(risk.start)} – {_timestamp(risk.end)}   "
                 + " · ".join(risk.reasons) + ("   已冻结" if risk.frozen else "")]
        for offset, label in ((-1, "上句"), (0, "本句"), (1, "下句")):
            row = rows.get(str(risk.row + offset + 1))
            if row and row.get("review_status") != "ignored":
                line = row.get("translated_subtitle") or row.get("original_subtitle") or ""
                if not offset and risk.translation:
                    line = f"{risk.text}  /  {risk.translation}"
                lines.append(f"{label}  {line}")
        lines.extend(self.readings[i])
        self.detail.setPlainText("\n".join(lines))

    def _mark(self, action, *, remaining=False):
        indices = ([i for i, value in enumerate(self.actions) if value == "待决定"] if remaining else
                   [idx.row() for idx in self.table.selectionModel().selectedRows()])
        for i in indices:
            self.actions[i] = action
            cell = self.table.item(i, 0)
            cell.setText(action)
        self._recolor_actions()
        self._refresh()

    def _refresh(self):
        pending = self.actions.count("待决定")
        retry = self.actions.count("重新识别")
        self.rest.setEnabled(bool(pending))
        self.summary.setText("   ".join(f"{action} {self.actions.count(action)}"
                                       for action in ("待决定", "保留", "删除", "重新识别")))
        self.help.setText(
            "确认后先应用保留和删除，再对选中行运行双模型识别。导出将暂停，采纳结果后请再次导出。"
            if retry else "点确认后才会应用选择。删除会移除整行原文和译文，取消则放弃本次选择。"
        )
        self.confirm.setText("应用并重新识别" if retry else "确认并继续")
        self.confirm.setEnabled(bool(retry or not pending))

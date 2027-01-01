"""A short, explicit decision list for likely ASR hallucinations before publication."""
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QPlainTextEdit,
    QTableWidgetItem, QVBoxLayout,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, FluentIcon as FIF, PrimaryPushButton, PushButton,
    SubtitleLabel, TableWidget, isDarkTheme,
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
        self.resize(1000, 590)
        self.setMinimumSize(700, 470)
        self.setStyleSheet("QDialog { background: #202020; }" if isDarkTheme()
                           else "QDialog { background: #f8f9fb; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(10)
        layout.addWidget(SubtitleLabel(f"有 {len(risks)} 行疑似幻觉待确认", self))
        hint = BodyLabel("核对高风险套话、静音误识、异常复读和连续错听。可按 Ctrl 或 Shift 多选。", self)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        tools = QHBoxLayout()
        self.keep = PushButton("保留选中", self)
        self.remove = PushButton("删除选中", self)
        self.retry = PushButton("重新识别选中", self)
        self.rest = PushButton("其余全部保留", self)
        self.listen = PushButton(FIF.VOLUME, "试听当前行", self)
        self.select_group = PushButton("选中整组错听", self)
        self.select_group.setVisible(any(risk.group_rows for risk in risks))
        self.select_group.clicked.connect(self._select_group)
        self.keep.clicked.connect(lambda: self._mark("保留"))
        self.remove.clicked.connect(lambda: self._mark("删除"))
        self.retry.clicked.connect(lambda: self._mark("重新识别"))
        self.rest.clicked.connect(lambda: self._mark("保留", remaining=True))
        self.listen.clicked.connect(self._listen)
        for button in (self.select_group, self.keep, self.remove, self.retry, self.rest):
            tools.addWidget(button)
        tools.addStretch()
        tools.addWidget(self.listen)
        layout.addLayout(tools)

        table = self.table = TableWidget(self)
        table.setColumnCount(6)
        table.setHorizontalHeaderLabels(["处理", "行号", "开始时间", "命中原因", "当前原文", "当前译文"])
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        table.setWordWrap(False)
        table.verticalHeader().hide()
        for col, width in enumerate((96, 64, 128, 194)):
            table.setColumnWidth(col, width)
        header = table.horizontalHeader()
        header.setMinimumSectionSize(56)
        for col in (4, 5):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
        table.setRowCount(len(risks))
        cache = view.workspace.project_service.load_relisten_cache(read_only=True)
        self.readings = []
        for i, risk in enumerate(risks):
            self.readings.append(_readings(risk, cache))
            for col, value in enumerate((self.actions[i], str(risk.row + 1), _timestamp(risk.start),
                                         " · ".join(risk.reasons), risk.text, risk.translation)):
                cell = QTableWidgetItem(value.replace("\n", " "))
                cell.setToolTip(value)
                table.setItem(i, col, cell)
        layout.addWidget(table, 3)

        self.detail = QPlainTextEdit(self)
        self.detail.setReadOnly(True)
        self.detail.setMinimumHeight(96)
        self.detail.setStyleSheet(
            "QPlainTextEdit { border: 1px solid rgba(128,128,128,65); border-radius: 7px; padding: 6px;"
            + (" color: #eee; background: #292929;" if isDarkTheme() else " color: #243444; background: white;")
            + " font-size: 14px; }"
        )
        layout.addWidget(self.detail, 2)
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
        for button in (self.select_group, self.keep, self.remove, self.retry, self.rest, self.listen, self.cancel, self.confirm):
            button.setAutoDefault(False)
        layout.addLayout(footer)
        self.finished.connect(lambda _: self.view.stop_audition())
        table.currentCellChanged.connect(self._show_detail)
        table.setCurrentCell(0, 0)
        table.selectRow(0)
        self._refresh()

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
            colors = {"保留": ("#10734a", "#75e1af"), "删除": ("#b42318", "#ff998f"),
                      "重新识别": ("#1763a5", "#87caff")}
            cell.setForeground(QColor(colors[action][int(isDarkTheme())]))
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

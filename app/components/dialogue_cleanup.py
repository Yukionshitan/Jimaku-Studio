"""Review verified deliveries before moving selected dialogue tracks to the recycle bin."""
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel, CheckBox, InfoBar, MessageBoxBase, SingleDirectionScrollArea, SubtitleLabel,
)

from app.application.project_tools import scan_delivered_tracks
from app.core.entities import BatchTaskStatus


def _size(size):
    return f"{size / 1024**3:.2f} GiB" if size >= 1024**3 else f"{size / 1024**2:.1f} MiB"


class DialogueCleanupDialog(MessageBoxBase):
    def __init__(self, tracks, found, parent):
        super().__init__(parent)
        self.widget.setMinimumWidth(min(600, max(360, parent.width() - 48)))
        self.viewLayout.addWidget(SubtitleLabel("清理已交付工程的人声轨", self))
        note = BodyLabel(
            f"找到 {found} 份人声轨，可清理 {len(tracks)} 份。其余工程将保留。\n"
            "只移走所选工程的 dialogue_16k.wav。再次使用分离人声时可能需要重新生成。",
            self,
        )
        note.setWordWrap(True)
        self.viewLayout.addWidget(note)
        area = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self)
        area.setWidgetResizable(True)
        area.setFixedHeight(min(300, max(80, parent.height() - 320), 36 * len(tracks) + 12))
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setAlignment(Qt.AlignTop)
        self.choices = []
        for item in tracks:
            row = QHBoxLayout()
            box = CheckBox(content)
            name = item.state_file.parent.name
            box.setText(box.fontMetrics().elidedText(name, Qt.ElideMiddle, self.widget.minimumWidth() - 205))
            box.setToolTip(str(item.track))
            box.setChecked(True)
            box.toggled.connect(self._refresh)
            self.choices.append((box, item))
            row.addWidget(box, 1)
            row.addWidget(BodyLabel(_size(item.size), content))
            layout.addLayout(row)
        area.setWidget(content)
        area.enableTransparentBackground()
        self.viewLayout.addWidget(area)
        self.total = BodyLabel(self)
        self.viewLayout.addWidget(self.total)
        self.yesButton.setText("移入回收站")
        self.cancelButton.setText("取消")
        self.cancelButton.setFocus()
        self._refresh()

    def selected(self):
        return [track for box, track in self.choices if box.isChecked()]

    def _refresh(self):
        selected = self.selected()
        self.total.setText(f"已选 {len(selected)} 份，共 {_size(sum(item.size for item in selected))}")
        self.yesButton.setEnabled(bool(selected))


def open_track_cleanup(page):
    window = page.window()
    home = getattr(window, "homeInterface", None)
    batch = getattr(window, "batchProcessInterface", None)
    if (home and home.is_processing) or (batch and batch.is_processing):
        InfoBar.warning("正在处理任务", "请在任务结束或暂停后再扫描人声轨", parent=page)
        return
    protected = set()
    if home:
        ws = home.subtitle_workspace
        if ws.subtitle_path and (ws.has_unsaved_changes or ws.batch_review_file_path):
            protected.add(Path(ws.subtitle_path).resolve())
    if batch:
        protected.update(Path(task.source_subtitle_path).resolve()
                         for task in batch.batch_thread.current_tasks.values()
                         if task.status == BatchTaskStatus.NEEDS_REVIEW and task.source_subtitle_path)
    try:
        tracks, found = scan_delivered_tracks()
    except OSError as error:
        InfoBar.warning("无法扫描工作目录", str(error), parent=page)
        return
    tracks = [item for item in tracks if item.source.resolve() not in protected]
    if not tracks:
        InfoBar.info("没有可清理的人声轨", f"共找到 {found} 份，未能核实交付或仍在审校。", parent=page)
        return
    dialog = DialogueCleanupDialog(tracks, found, window)
    selected = dialog.selected() if dialog.exec_() else []
    dialog.deleteLater()
    if not selected:
        return
    moved, failed = [], []
    for item in selected:
        try:
            item.recycle()
            moved.append(item)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as error:
            failed.append(f"{item.source.parent.parent.name}（{error}）")
    summary = f"已移入回收站 {len(moved)} 份，共 {_size(sum(item.size for item in moved))}"
    if failed:
        InfoBar.warning(summary, f"保留 {len(failed)} 份，" + "、".join(failed[:3]), parent=page, duration=8000)
    else:
        InfoBar.success("人声轨清理完成", summary, parent=page)

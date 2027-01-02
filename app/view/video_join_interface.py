"""Standalone local video concatenation. Joining never completes a subtitle task."""
from pathlib import Path

from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QDrag
from PyQt5.QtWidgets import (
    QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QSizePolicy, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, CardWidget, FluentIcon as FIF, InfoBar, LineEdit,
    PrimaryPushButton, PushButton, SingleDirectionScrollArea, SubtitleLabel, TableWidget,
    TransparentToolButton,
)

from app.common.config import cfg
from app.components.page_style import (
    CONTROL_HEIGHT, PAGE_MARGINS, PAGE_SPACING, PageHeader, TaskErrorBar, TaskProgressWidget,
    apply_page_font, apply_table_polish,
)
from app.core.entities import SupportedVideoFormats
from app.core.utils.video_join import Clip, default_output, natural_key, transcode_reason
from app.core.utils.video_utils import available_video_output
from app.thread.video_join_thread import ClipProbeThread, VideoJoinThread

_VIDEO_SUFFIXES = {"." + fmt.value for fmt in SupportedVideoFormats}


def _timecode(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _accept_file_copy(event):
    # Qt falls back to the proposed action when CopyAction isn't offered.
    # Never tell an external source that it may remove the original files.
    if not event.mimeData().hasUrls() or not event.possibleActions() & Qt.CopyAction:
        event.ignore()
        return False
    event.setDropAction(Qt.CopyAction)
    event.accept()
    return True


class _ClipTable(TableWidget):
    moved = pyqtSignal(int, int)
    removed = pyqtSignal(int)
    files_dropped = pyqtSignal(list)

    def __init__(self, parent):
        super().__init__(parent)
        self.setColumnCount(5)
        self.setHorizontalHeaderLabels(["序号", "文件名", "视频规格", "时长", ""])
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(46)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.ElideMiddle)
        header = self.horizontalHeader()
        header.setFixedHeight(36)
        header.setSectionResizeMode(QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        for col, width in ((0, 64), (2, 186), (3, 98), (4, 44)):
            self.setColumnWidth(col, width)
        self.setSelectionMode(self.SingleSelection)
        self.setEditTriggers(self.NoEditTriggers)
        self.setDragDropMode(self.DragDrop)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDragDropOverwriteMode(False)
        self.setMinimumHeight(138)
        self.setToolTip("拖动行或按 Ctrl + ↑ / ↓ 调整顺序，按 Delete 移除")
        apply_table_polish(self)

    def startDrag(self, actions):
        # Own the move ourselves. Qt's default move would clear the source cells.
        drag = QDrag(self)
        drag.setMimeData(self.model().mimeData(self.selectedIndexes()))
        drag.exec_(Qt.MoveAction)
        drag.deleteLater()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            _accept_file_copy(event)
        elif event.source() is self:
            super().dragEnterEvent(event)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            _accept_file_copy(event)
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            if _accept_file_copy(event):
                self.files_dropped.emit([u.toLocalFile() for u in event.mimeData().urls()])
            return
        elif event.source() is self:
            source = self.currentRow()
            target = self.rowAt(event.pos().y())
            if target < 0:
                target = self.rowCount()
            elif event.pos().y() >= self.rowViewportPosition(target) + self.rowHeight(target) / 2:
                target += 1
            self.moved.emit(source, target - int(source < target))
        else:
            event.ignore()
            return
        event.accept()

    def keyPressEvent(self, event):
        row = self.currentRow()
        if event.key() == Qt.Key_Delete:
            self.removed.emit(row)
        elif event.modifiers() == Qt.ControlModifier and event.key() in (Qt.Key_Up, Qt.Key_Down):
            self.moved.emit(row, row + (1 if event.key() == Qt.Key_Down else -1))
        else:
            super().keyPressEvent(event)


class VideoJoinInterface(QWidget):
    transcription_requested = pyqtSignal(str)
    processing_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("VideoJoinInterface")
        self.setWindowTitle("视频拼接")
        self.setAcceptDrops(True)
        self.paths: list[Path] = []
        self.clips: dict[Path, Clip] = {}
        self.errors: dict[Path, str] = {}
        self.probe = self.worker = None
        self.result_path = None
        self._custom_output = self._retry_transcode = False
        self._setup_ui()
        self._refresh()
        apply_page_font(self)

    @property
    def is_processing(self):
        return self.worker is not None

    def _setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(*PAGE_MARGINS)
        outer.setSpacing(PAGE_SPACING)
        header = PageHeader("视频拼接", "将多段视频按顺序合并为一个文件，无需字幕", self)
        self.add_button = PushButton("添加视频", self, icon=FIF.ADD)
        self.start_button = PrimaryPushButton("开始拼接", self, icon=FIF.PLAY)
        self.cancel_button = PushButton("取消拼接", self, icon=FIF.CLOSE)
        self.cancel_button.hide()
        for button in (self.add_button, self.start_button, self.cancel_button):
            header.actions.addWidget(button)
        outer.addWidget(header)

        # Keep cancel, progress and the result reachable even when the clip list overflows.
        scroll = SingleDirectionScrollArea(orient=Qt.Vertical, parent=self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        content = QWidget()
        scroll.setWidget(content)
        scroll.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        outer.addWidget(scroll, 1)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(PAGE_SPACING)

        self.list_card = CardWidget(self)
        column = QVBoxLayout(self.list_card)
        column.setContentsMargins(18, 14, 18, 14)
        column.setSpacing(10)
        tools = QHBoxLayout()
        tools.addWidget(SubtitleLabel("视频分段", self))
        tools.addStretch()
        self.move_up_button = TransparentToolButton(FIF.UP, self)
        self.move_up_button.setToolTip("上移选中分段 (Ctrl+↑)")
        self.move_down_button = TransparentToolButton(FIF.DOWN, self)
        self.move_down_button.setToolTip("下移选中分段 (Ctrl+↓)")
        self.remove_invalid_button = PushButton("移除异常分段", self, icon=FIF.DELETE)
        self.remove_invalid_button.hide()
        self.sort_button = PushButton("按文件名排序", self)
        self.clear_button = PushButton("清空列表", self, icon=FIF.DELETE)
        tools.addWidget(self.move_up_button)
        tools.addWidget(self.move_down_button)
        tools.addWidget(self.remove_invalid_button)
        tools.addWidget(self.sort_button)
        tools.addWidget(self.clear_button)
        column.addLayout(tools)
        self.table = _ClipTable(self)
        column.addWidget(self.table, 1)
        self.hint = BodyLabel("拖入两个或更多视频，或点击右上角「添加视频」", self)
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(110)
        self.hint.setCursor(Qt.PointingHandCursor)
        self.hint.mouseReleaseEvent = lambda ev: self._browse_inputs() if ev.button() == Qt.LeftButton else None
        column.addWidget(self.hint, 1)
        self.drag_tip = CaptionLabel("可继续拖入视频。拖动行或按 Ctrl + ↑ / ↓ 调整顺序。", self)
        column.addWidget(self.drag_tip)
        summary = QHBoxLayout()
        self.total = BodyLabel(self)
        self.mode = CaptionLabel(self)
        self.mode.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.mode.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.mode.setWordWrap(True)
        summary.addWidget(self.total)
        summary.addWidget(self.mode, 1)
        column.addLayout(summary)
        layout.addWidget(self.list_card, 1)

        self.output_card = CardWidget(self)
        out = QVBoxLayout(self.output_card)
        out.setContentsMargins(18, 14, 18, 14)
        line = QHBoxLayout()
        line.addWidget(BodyLabel("保存到", self))
        self.output = LineEdit(self)
        self.output.setAcceptDrops(False)
        self.output.setPlaceholderText("添加分段后自动生成输出路径，可另存为 MP4 或 MKV")
        self.browse_button = PushButton("浏览", self)
        line.addWidget(self.output, 1)
        line.addWidget(self.browse_button)
        out.addLayout(line)
        out.addWidget(CaptionLabel("保留原视频，文件重名时自动编号。", self))
        layout.addWidget(self.output_card)
        self.task_error = TaskErrorBar(self)
        self.task_progress = TaskProgressWidget(self)
        outer.addWidget(self.task_error)
        outer.addWidget(self.task_progress)
        self.result_bar = QWidget(self)
        result = QHBoxLayout(self.result_bar)
        result.setContentsMargins(0, 0, 0, 0)
        result.addStretch()
        self.open_button = PushButton("打开文件夹", self, icon=FIF.FOLDER)
        self.transcribe_button = PrimaryPushButton("转到语音转录", self, icon=FIF.MICROPHONE)
        result.addWidget(self.open_button)
        result.addWidget(self.transcribe_button)
        outer.addWidget(self.result_bar)
        self.result_bar.hide()
        self.task_progress.hide()
        for widget in (self.add_button, self.start_button, self.cancel_button, self.sort_button,
                       self.clear_button, self.remove_invalid_button, self.output, self.browse_button,
                       self.open_button, self.transcribe_button):
            widget.setFixedHeight(CONTROL_HEIGHT)

        self.add_button.clicked.connect(self._browse_inputs)
        self.browse_button.clicked.connect(self._browse_output)
        self.output.textEdited.connect(self._edit_output)
        self.move_up_button.clicked.connect(lambda: self._shift_selected(-1))
        self.move_down_button.clicked.connect(lambda: self._shift_selected(1))
        self.remove_invalid_button.clicked.connect(self._remove_invalid)
        self.sort_button.clicked.connect(self._sort)
        self.clear_button.clicked.connect(self._clear)
        self.table.currentCellChanged.connect(lambda *_: self._sync_reorder_buttons())
        self.table.files_dropped.connect(self.add_files)
        self.table.moved.connect(self._move)
        self.table.removed.connect(self._remove)
        self.start_button.clicked.connect(self.start_join)
        self.cancel_button.clicked.connect(self.cancel_join)
        self.open_button.clicked.connect(self._open_folder)
        self.transcribe_button.clicked.connect(self._transcribe)

    def _browse_inputs(self):
        pattern = " ".join("*" + ext for ext in sorted(_VIDEO_SUFFIXES))
        paths, _ = QFileDialog.getOpenFileNames(self, "添加视频分段", "", f"视频文件 ({pattern})")
        if paths:
            self.add_files(paths)

    def _browse_output(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "保存拼接视频", self.output.text(), "MP4 视频 (*.mp4);;MKV 视频 (*.mkv)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if path:
            self.output.setText(path)
            self._edit_output(path)

    def _edit_output(self, text):
        self._custom_output = bool(text.strip())
        self._invalidate()
        self._summary()

    def dragEnterEvent(self, event):
        if self.is_processing:
            event.ignore()
        else:
            _accept_file_copy(event)

    def dropEvent(self, event):
        if self.is_processing:
            event.ignore()
        elif _accept_file_copy(event):
            self.add_files([u.toLocalFile() for u in event.mimeData().urls()])

    def add_files(self, paths):
        if self.is_processing:
            return
        added = []
        seen = set(self.paths)
        for raw in paths:
            path = Path(raw).absolute()
            if path.suffix.lower() in _VIDEO_SUFFIXES and path.is_file() and path not in seen:
                seen.add(path)
                added.append(path)
        if len(added) < len(paths):
            InfoBar.warning("已跳过部分文件", "重复、缺失或格式不支持的视频不会加入列表。",
                            duration=3500, parent=self)
        if added:
            self.paths.extend(sorted(added, key=natural_key))
            self._refresh()
            self._probe_pending()

    def _probe_pending(self):
        if self.probe:
            self.probe.stop()
            self.probe = None
        pending = [p for p in self.paths if p not in self.clips and p not in self.errors]
        if pending:
            self.probe = ClipProbeThread(pending)
            self.probe.inspected.connect(self._inspected)
            self.destroyed.connect(self.probe.stop)
            self.probe.start()

    def _inspected(self, path, clip, error):
        if self.sender() is not self.probe or path not in self.paths:
            return
        if error:
            self.errors[path] = error
        else:
            self.clips[path] = clip
        self._fill_row(self.paths.index(path), path)
        self._summary()

    def _clear(self):
        self.paths.clear()
        self.clips.clear()
        self.errors.clear()
        self._custom_output = False
        self._probe_pending()
        self._refresh()

    def _remove(self, row):
        if self.is_processing or not 0 <= row < len(self.paths):
            return
        path = self.paths.pop(row)
        self.clips.pop(path, None)
        self.errors.pop(path, None)
        if not self.paths:
            self._clear()
        else:
            self._refresh()

    def _move(self, source, target):
        if self.is_processing or not (0 <= source < len(self.paths) and 0 <= target < len(self.paths)):
            return
        if source != target:
            self.paths.insert(target, self.paths.pop(source))
            self._refresh()
            self.table.selectRow(target)

    def _sort(self):
        self.paths.sort(key=natural_key)
        self._refresh()

    def _invalidate(self):
        self._retry_transcode = False
        self.result_path = None
        self.result_bar.hide()
        self.task_error.clear()
        self.task_progress.hide()

    def _shift_selected(self, delta: int):
        row = self.table.currentRow()
        if 0 <= row < len(self.paths):
            target = row + delta
            if 0 <= target < len(self.paths):
                self._move(row, target)

    def _remove_invalid(self):
        bad = [p for p in self.paths if p in self.errors]
        if not bad:
            return
        self.paths = [p for p in self.paths if p not in self.errors]
        for p in bad:
            self.errors.pop(p, None)
        self._refresh()

    def _sync_reorder_buttons(self):
        row = self.table.currentRow()
        count = len(self.paths)
        enabled = not self.is_processing and count >= 2 and 0 <= row < count
        self.move_up_button.setEnabled(enabled and row > 0)
        self.move_down_button.setEnabled(enabled and row < count - 1)

    def _refresh(self):
        self._invalidate()
        count = len(self.paths)
        self.table.setVisible(bool(count))
        self.drag_tip.setVisible(bool(count))
        self.hint.setVisible(not count)
        self.sort_button.setEnabled(count >= 2)
        self.clear_button.setEnabled(bool(count))
        self.remove_invalid_button.setVisible(bool(self.errors))
        self.table.setRowCount(count)
        for row, path in enumerate(self.paths):
            self._fill_row(row, path)
            remove = TransparentToolButton(FIF.CLOSE, self.table)
            remove.setToolTip("移除此分段")
            remove.clicked.connect(lambda _, i=row: self._remove(i))
            self.table.setCellWidget(row, 4, remove)
        if not self._custom_output:
            self.output.setText(str(available_video_output(default_output(self.paths))) if count else "")
        self._sync_reorder_buttons()
        self._summary()

    def _fill_row(self, row, path):
        from app.components.page_style import DesignTokens, mono_font
        clip = self.clips.get(path)
        error = self.errors.get(path)
        spec = "无法读取" if error else "正在读取…"
        duration = "—"
        tip = str(path)
        if clip:
            spec = f"{clip.width} × {clip.height}" + (f"  ·  {clip.fps:g} fps" if clip.fps else "")
            duration = _timecode(clip.duration)
            tip += f"\n{clip.video}  ·  {', '.join(clip.audio) or '无音轨'}"
        dur_font = mono_font(11)
        for col, text in enumerate((str(row + 1), path.name, spec, duration)):
            item = QTableWidgetItem(text)
            item.setToolTip(error or tip)
            if col != 1:
                item.setTextAlignment(Qt.AlignCenter)
            if col == 3:
                item.setFont(dur_font)
            if error and col in (1, 2):
                item.setForeground(DesignTokens.semantic("danger")["text"])
            item.setFlags(item.flags() & ~Qt.ItemIsDropEnabled)
            self.table.setItem(row, col, item)

    def _reason(self):
        if self._retry_transcode:
            return "上次直接拼接失败"
        return transcode_reason([self.clips[p] for p in self.paths], Path(self.output.text().strip()).suffix)

    def _summary(self):
        from app.components.page_style import DesignTokens, rgba_css
        count = len(self.paths)
        ready = count >= 2 and len(self.clips) == count
        self.remove_invalid_button.setVisible(bool(self.errors) and not self.is_processing)
        self.start_button.setEnabled(ready and bool(self.output.text().strip()) and not self.is_processing)
        self.start_button.setText("转码重试" if self._retry_transcode else "开始拼接")
        self.total.setText(f"{count} 段视频" if count else "")
        if self.errors:
            text = "请移除无法读取的分段，悬停在该行可查看原因"
            self.mode.setStyleSheet(f"color: {rgba_css(DesignTokens.semantic('danger')['text'])};")
        elif len(self.clips) < count:
            text = f"正在读取分段 {len(self.clips)}/{count}"
            self.mode.setStyleSheet(f"color: {rgba_css(DesignTokens.text_muted())};")
        elif ready:
            duration = sum(c.duration for c in self.clips.values())
            self.total.setText(f"{count} 段视频    ·    总时长  {_timecode(duration)}")
            reason = self._reason()
            text = f"{reason}，需转码" if reason else "可直接拼接，无需重新编码"
            self.mode.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())};")
        else:
            text = "请再添加一个视频" if count else ""
            self.mode.setStyleSheet(f"color: {rgba_css(DesignTokens.text_muted())};")
        self.mode.setText(text)

    def _confirm(self, clips, reason):
        lines = []
        if reason:
            lines.append(f"{reason}。将按第一段画面尺寸和帧率转为 H.264，保持比例并补黑边。"
                         "转码需要更多时间，画质可能变化。")
            if any(c.audio for c in clips):
                lines.append("每段使用第一条音轨，转为 AAC 立体声。无声片段会补静音。")
        if any(c.extra_tracks for c in clips):
            lines.append("仅保留主画面和音频，额外画面、内嵌字幕及附件不会写入成片。")
        if not lines:
            return True
        prompt = QMessageBox(self)
        prompt.setWindowTitle("确认转码拼接" if reason else "确认保留的轨道")
        prompt.setText("\n\n".join(lines))
        start = prompt.addButton("转码拼接" if reason else "继续拼接", QMessageBox.AcceptRole)
        cancel = prompt.addButton("取消", QMessageBox.RejectRole)
        prompt.setDefaultButton(cancel)
        prompt.exec_()
        return prompt.clickedButton() is start

    def start_join(self):
        if self.is_processing or len(self.paths) < 2 or len(self.clips) != len(self.paths):
            return
        output = Path(self.output.text().strip())
        if not output.is_absolute() or output.suffix.lower() not in (".mp4", ".mkv"):
            self.task_error.show_error("请指定完整的 MP4 或 MKV 输出路径")
            return
        if output in self.paths or output.is_dir():
            self.task_error.show_error("请另选输出文件，不能使用原视频或文件夹路径")
            return
        clips = [self.clips[p] for p in self.paths]
        reason = self._reason()
        if not self._confirm(clips, reason):
            return
        if not self._custom_output and self.result_path == output:
            output = default_output(self.paths)
        self._invalidate()
        self.worker = VideoJoinThread(clips, output, transcode=bool(reason), gpu=cfg.video_encoder.value == "nvenc")
        self.worker.progress.connect(self._progress)
        self.worker.completed.connect(self._completed)
        self.worker.cancelled.connect(self._cancelled)
        self.worker.error.connect(self._failed)
        self.destroyed.connect(self.worker.stop)
        self.task_progress.show()
        self.task_progress.begin("准备拼接")
        self._busy(True)
        try:
            self.worker.start()
        except Exception as exc:
            self._failed(str(exc))

    def _busy(self, busy):
        self.list_card.setEnabled(not busy)
        self.output_card.setEnabled(not busy)
        self.add_button.setEnabled(not busy)
        self.start_button.setVisible(not busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        if not busy:
            self.worker = None
            self._summary()
        self.processing_changed.emit()

    def cancel_join(self):
        if self.worker and self.cancel_button.isEnabled():
            self.cancel_button.setEnabled(False)
            self.task_progress.status_label.setText("正在取消拼接")
            self.worker.stop()

    def _progress(self, percent, text):
        if self.worker and self.cancel_button.isEnabled():
            self.task_progress.update_progress(percent, text)

    def _completed(self, path):
        self._busy(False)
        self.result_path = Path(path)
        self.output.setText(path)
        self.output.setCursorPosition(len(path))
        self.result_bar.show()
        self.task_progress.finish("拼接完成")
        self.transcribe_button.setEnabled(any(c.audio for c in self.clips.values()))
        self.transcribe_button.setToolTip("加载成片，由你确认开始转录" if self.transcribe_button.isEnabled()
                                          else "视频没有音轨")
        if not self.isVisible() and self.window().isVisible():
            InfoBar.success("视频拼接完成", self.result_path.name, duration=4500, parent=self.window())

    def _cancelled(self):
        self._busy(False)
        self.task_progress.cancel("已取消拼接")

    def _failed(self, message):
        self._retry_transcode = bool(self.worker and self.worker.can_retry_transcode)
        self._busy(False)
        self.task_progress.fail("拼接失败")
        self.task_error.show_error(message)
        if not self.isVisible() and self.window().isVisible():
            InfoBar.error("视频拼接失败", "请在「视频拼接」页查看详情。", duration=5000, parent=self.window())

    def _open_folder(self):
        if self.result_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result_path.parent)))

    def _transcribe(self):
        if self.result_path and self.result_path.is_file():
            self.transcription_requested.emit(str(self.result_path))
        else:
            self.task_error.show_error("找不到已拼接的视频，请检查文件是否已移动")

    def begin_shutdown(self):
        if self.probe:
            self.probe.stop()
            self.probe = None
        if self.worker:
            self.worker.stop()

    def closeEvent(self, event):
        self.begin_shutdown()
        super().closeEvent(event)

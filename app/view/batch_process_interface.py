import json
from datetime import datetime
from copy import copy, deepcopy
from dataclasses import asdict
from PyQt5.QtCore import QEvent, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QProgressBar,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
)
from PyQt5.QtGui import QBrush, QDesktopServices, QColor, QFont
from qfluentwidgets import (
    BodyLabel,
    ComboBox,
    CaptionLabel,
    PushButton,
    TableWidget,
    PrimaryPushButton,
    InfoBar,
    InfoBarPosition,
    RoundMenu,
    Action,
    FluentIcon as FIF,
    FlowLayout,
)
import os
from pathlib import Path

from app.common.config import cfg
from app.application.project_tools import load_series_template, validated_series_template
from app.view.batch_activity import BatchActivity
from app.config import APPDATA_PATH
from app.core.task_factory import TaskFactory
from app.core.subtitle_processor.translation_state import atomic_write_json
from app.core.utils.logger import setup_logger

from app.thread.batch_process_thread import (
    BatchProcessThread,
    BatchTask,
    BatchTaskStatus,
)
from app.core.entities import (
    SupportedAudioFormats,
    SupportedVideoFormats,
    SupportedSubtitleFormats,
)
from app.core.entities import BatchTaskType, SubtitleConfig, SynthesisConfig
from app.components.page_style import (
    CONTROL_HEIGHT,
    DesignTokens,
    PAGE_MARGINS,
    PAGE_SPACING,
    PageHeader,
    RADIUS_MD,
    SoftToggleButton,
    TaskProgressBar,
    _connect_theme_listener,
    apply_page_font,
    apply_table_polish,
    mono_font,
    rgba_css,
)


logger = setup_logger("batch_process_interface")


class TaskProgressCell(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(8)
        self.bar = TaskProgressBar(self)
        self.percent = CaptionLabel("0%", self)
        self.percent.setFont(mono_font(12))
        self.percent.setFixedWidth(44)
        self.percent.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.percent)

    def setValue(self, value):
        value = max(0, min(int(value), 100))
        self.bar.setValue(value)
        self.percent.setText(f"{value}%")


class BatchProcessInterface(QWidget):
    open_review_requested = pyqtSignal(str, str)  # subtitle_path, video_path
    review_removed = pyqtSignal(str)  # Empty path means the whole queue was cleared.

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("batchProcessInterface")
        self.setWindowTitle(self.tr("批量处理"))
        self.setAcceptDrops(True)
        self.batch_thread = BatchProcessThread()
        self.activity = BatchActivity(self)
        self._paused_tasks: dict[str, BatchTask] = {}
        self._home_conflict_checker = None
        self._queue_path = APPDATA_PATH / "batch_queue.json"
        self._restoring_queue = False
        self._closing = False
        self.series_template = None
        self.series_name = ""

        self.init_ui()
        self.setup_connections()
        self._load_queue()
        self._apply_theme_style()
        _connect_theme_listener(self, self._apply_theme_style)
        self._refresh_queue_summary()
        apply_page_font(self)

    def init_ui(self):
        # 创建主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(*PAGE_MARGINS)
        main_layout.setSpacing(PAGE_SPACING)
        self.page_header = PageHeader(self.tr("批量处理"), self.tr("添加多个文件，按队列完成转录与字幕处理"), self)
        main_layout.addWidget(self.page_header)

        # 顶部控制区域
        toolbar = QWidget(self)
        top_layout = FlowLayout(toolbar, needAni=False, isTight=True)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setHorizontalSpacing(8)
        top_layout.setVerticalSpacing(6)

        # 任务类型选择（仅影响后续添加的文件，不影响列表中已有任务）
        self.task_type_combo = ComboBox()
        self.task_type_combo.addItems([str(task_type) for task_type in BatchTaskType])
        self.task_type_combo.setCurrentText(str(BatchTaskType.FULL_PROCESS))
        self.task_type_combo.setToolTip(self.tr("选择新添加文件的处理类型，不会影响已在列表中的任务"))

        # 控制按钮
        self.add_file_btn = PushButton("添加文件", icon=FIF.ADD)
        self.series_btn = SoftToggleButton(FIF.BOOK_SHELF, "沿用系列术语表", parent=toolbar, tone="accent", checkable=False)
        self.series_btn.clicked.connect(self._choose_series)
        self._set_series(None)
        self.start_all_btn = PrimaryPushButton("开始处理", icon=FIF.PLAY)
        self.clear_btn = PushButton("清空列表", icon=FIF.DELETE)
        self.stop_all_btn = PushButton(self.tr("停止全部"), icon=FIF.CLOSE)
        self.retry_failed_btn = PushButton(self.tr("重试失败项"), icon=FIF.SYNC)
        for control in (self.task_type_combo, self.add_file_btn, self.series_btn, self.start_all_btn,
                        self.stop_all_btn, self.retry_failed_btn, self.clear_btn):
            control.setFixedHeight(CONTROL_HEIGHT)

        # 添加到顶部布局
        top_layout.addWidget(self.task_type_combo)
        top_layout.addWidget(self.add_file_btn)
        top_layout.addWidget(self.series_btn)
        top_layout.addWidget(self.start_all_btn)
        top_layout.addWidget(self.stop_all_btn)
        top_layout.addWidget(self.retry_failed_btn)
        top_layout.addWidget(self.clear_btn)

        # 创建任务表格
        self.task_table = TableWidget()
        self.task_table.setColumnCount(4)
        self.task_table.setHorizontalHeaderLabels(["文件名", "任务类型", "进度", "状态"])

        # 设置表格样式
        self.task_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.task_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.task_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Interactive)
        self.task_table.setColumnWidth(1, 110)
        self.task_table.setColumnWidth(2, 176)
        self.task_table.setColumnWidth(3, 236)

        # 隐藏垂直行号列，与全站表格保持一致
        self.task_table.verticalHeader().hide()
        self.task_table.verticalHeader().setDefaultSectionSize(40)

        # 设置表格边框与统一表头样式
        apply_table_polish(self.task_table, radius=RADIUS_MD)

        # 设置表格不可编辑
        self.task_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.task_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.task_table.installEventFilter(self)

        # 设置表格大小策略
        self.task_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.task_table.setMinimumHeight(200)

        # 空列表拖拽提示覆盖层
        self.empty_state = QWidget(self.task_table.viewport())
        self.empty_state.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        empty_lay = QVBoxLayout(self.empty_state)
        empty_lay.setAlignment(Qt.AlignVCenter)
        empty_lay.setSpacing(6)
        self.empty_title = BodyLabel(self.tr("拖拽音视频或字幕文件到此处，或点击「添加文件」"), self.empty_state)
        self.empty_title.setAlignment(Qt.AlignCenter)
        self.empty_hint = CaptionLabel(self.tr("支持按队列连续处理 · 双击待审校行打开审校，双击失败行查看报错，Delete 移除选中行"), self.empty_state)
        self.empty_hint.setAlignment(Qt.AlignCenter)
        self.empty_hint.setWordWrap(True)
        empty_lay.addWidget(self.empty_title)
        empty_lay.addWidget(self.empty_hint)
        vp_lay = QVBoxLayout(self.task_table.viewport())
        vp_lay.addWidget(self.empty_state)

        # 连接双击信号
        self.task_table.doubleClicked.connect(self.on_table_double_clicked)

        # 添加到主布局
        main_layout.addWidget(toolbar)
        self.queue_summary_label = CaptionLabel("", self)
        self.queue_summary_label.hide()
        main_layout.addWidget(self.queue_summary_label)
        self.quota_banner = QFrame(self)
        self.quota_banner.setObjectName("BatchQuotaBanner")
        self.quota_banner.setAttribute(Qt.WA_StyledBackground, True)
        qb_lay = QHBoxLayout(self.quota_banner)
        qb_lay.setContentsMargins(12, 6, 12, 6)
        self.quota_notice = CaptionLabel(self.quota_banner)
        self.quota_notice.setWordWrap(True)
        self.quota_notice.hide()
        qb_lay.addWidget(self.quota_notice, 1)
        self.quota_banner.hide()
        main_layout.addWidget(self.quota_banner)
        self.quota_timer = QTimer(self)
        self.quota_timer.setInterval(1000)
        self.quota_timer.timeout.connect(self._refresh_quota)
        main_layout.addWidget(self.task_table)

        # 连接信号
        self.add_file_btn.clicked.connect(self.on_add_file_clicked)
        self.start_all_btn.clicked.connect(self.start_all_tasks)
        self.clear_btn.clicked.connect(self.clear_tasks)
        self.stop_all_btn.clicked.connect(self.stop_all_tasks)
        self.retry_failed_btn.clicked.connect(self.retry_failed_tasks)
        self.task_type_combo.currentTextChanged.connect(self.on_task_type_changed)

    def setup_connections(self):
        # 批处理线程信号连接
        self.batch_thread.task_progress.connect(self.update_task_progress)
        self.batch_thread.task_error.connect(self.on_task_error)
        self.batch_thread.task_completed.connect(self.on_task_completed)
        self.batch_thread.task_needs_review.connect(self.on_task_needs_review)
        self.batch_thread.task_checkpoint.connect(self._save_queue)
        self.batch_thread.network_paused.connect(self._refresh_quota)
        self.task_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.task_table.customContextMenuRequested.connect(self.show_context_menu)

    def _set_series(self, template, name=""):
        self.series_template = template
        self.series_name = name
        if template:
            count = len(template["glossary"])
            self.series_btn.setText(f"已沿用 {count} 条术语")
            self.series_btn.setToolTip(f"{name} · {template['target_language']}\n点击更换或取消。仅影响接下来启动的翻译。")
            self.series_btn.set_active_highlight(True)
        else:
            self.series_btn.setText("沿用系列术语表")
            self.series_btn.setToolTip("选择审校页导出的术语表，在本队列每个工程翻译前合并已确认术语")
            self.series_btn.set_active_highlight(False)

    def _apply_theme_style(self):
        muted = rgba_css(DesignTokens.text_muted())
        self.empty_hint.setStyleSheet(f"color: {muted}; font-size: 12px;")
        self.queue_summary_label.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())}; font-size: 12px;")
        warn = DesignTokens.semantic("warning")
        self.quota_banner.setStyleSheet(
            f"#BatchQuotaBanner {{"
            f"  background-color: {rgba_css(warn['bg'])};"
            f"  border: 1px solid {rgba_css(warn['border'])};"
            f"  border-radius: {RADIUS_MD}px;"
            f"}}"
        )
        self.quota_notice.setStyleSheet(f"color: {rgba_css(warn['text'])}; font-weight: 500; background: transparent;")
        self._restyle_all_status_cells()

    def _style_status_item(self, item: QTableWidgetItem | None, text: str = ""):
        if item is None:
            return
        label = text or item.text()
        if label == str(BatchTaskStatus.FAILED):
            tone = "danger"
        elif label.startswith(("待审校", "待补翻", str(BatchTaskStatus.NEEDS_REVIEW))):
            tone = "warning"
        elif label.startswith(("已完成", str(BatchTaskStatus.COMPLETED))):
            tone = "success"
        elif label in (str(BatchTaskStatus.WAITING), "等待发布", "等待合成"):
            tone = "neutral"
        else:
            tone = "accent"
        color = DesignTokens.text_muted() if tone == "neutral" else DesignTokens.semantic(tone)["text"]
        item.setForeground(QBrush(color))

    def _restyle_all_status_cells(self):
        for row in range(self.task_table.rowCount()):
            self._style_status_item(self.task_table.item(row, 3))

    def _refresh_queue_summary(self):
        total = self.task_table.rowCount()
        self.empty_state.setVisible(total == 0)
        waiting = running = review = failed = completed = 0
        for row in range(total):
            status = (self.task_table.item(row, 3).text() if self.task_table.item(row, 3) else "")
            if status == str(BatchTaskStatus.FAILED):
                failed += 1
            elif status.startswith(("待审校", "待补翻", str(BatchTaskStatus.NEEDS_REVIEW))):
                review += 1
            elif status.startswith(("已完成", str(BatchTaskStatus.COMPLETED))):
                completed += 1
            elif status == str(BatchTaskStatus.WAITING):
                waiting += 1
            else:
                running += 1
        if total:
            parts = [f"共 {total} 项"]
            if running:
                parts.append(f"运行中 {running}")
            if waiting:
                parts.append(f"等待 {waiting}")
            if review:
                parts.append(f"待审校 {review}")
            if failed:
                parts.append(f"失败 {failed}")
            if completed:
                parts.append(f"已完成 {completed}")
            self.queue_summary_label.setText(" · ".join(parts))
            self.queue_summary_label.show()
        else:
            self.queue_summary_label.hide()
        self.start_all_btn.setEnabled(waiting > 0 or (total > 0 and not running and completed < total and failed == 0 and review == 0))
        self.stop_all_btn.setEnabled(self.is_processing)
        self.retry_failed_btn.setEnabled(failed > 0)
        self.clear_btn.setEnabled(total > 0)

    def eventFilter(self, obj, event):
        if obj is self.task_table and event.type() == QEvent.KeyPress and event.key() == Qt.Key_Delete:
            if not event.isAutoRepeat() and event.modifiers() == Qt.NoModifier:
                paths = [self.task_table.item(idx.row(), 0).toolTip()
                         for idx in self.task_table.selectionModel().selectedRows()
                         if self.task_table.item(idx.row(), 0) is not None]
                for path in paths:
                    self.cancel_task(path)
            return True
        return super().eventFilter(obj, event)

    def _choose_series(self):
        if self.is_processing:
            InfoBar.warning("队列正在处理", "请先停止全部任务再更换系列术语表", parent=self)
            return
        if self.series_template:
            menu = RoundMenu(parent=self)
            menu.setAttribute(Qt.WA_DeleteOnClose)
            replace = Action(FIF.FOLDER, "更换系列术语表")
            replace.triggered.connect(self._pick_series)
            clear = Action(FIF.CLOSE, "取消后续任务沿用")
            clear.triggered.connect(self._clear_series)
            menu.addActions([replace, clear])
            menu.exec_(self.series_btn.mapToGlobal(self.series_btn.rect().bottomLeft()))
            return
        self._pick_series()

    def _clear_series(self):
        self._set_series(None)
        self._save_queue()

    def _pick_series(self):
        path, _ = QFileDialog.getOpenFileName(self, "为批量翻译选择系列术语表", "", "JSON (*.json)")
        if not path:
            return
        try:
            template = load_series_template(path, cfg.target_language.value)
        except (ValueError, TypeError, OSError) as exc:
            InfoBar.error("无法读取系列术语表", str(exc), parent=self)
            return
        self._set_series(template, Path(path).stem)
        self._save_queue()

    def _refresh_quota(self):
        quota = self.batch_thread.daily_quota
        if self._closing or not self.activity.active or not quota.remaining():
            self.quota_timer.stop()
            self.quota_notice.hide()
            self.quota_banner.hide()
            return
        reset = datetime.fromtimestamp(quota.resume_at)
        self.quota_notice.setText(f"Gemini 日额度已用完，网络任务将在本机时间 {reset:%m-%d %H:%M} 继续。GPU 和本地任务照常运行。")
        self.quota_notice.show()
        self.quota_banner.show()
        if not self.quota_timer.isActive():
            self.quota_timer.start()

    def on_add_file_clicked(self):
        task_type = BatchTaskType(self.task_type_combo.currentText())
        file_filter = ""
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            # 获取所有支持的音视频格式
            audio_formats = [f"*.{fmt.value}" for fmt in SupportedAudioFormats]
            video_formats = [f"*.{fmt.value}" for fmt in SupportedVideoFormats]
            formats = audio_formats + video_formats
            file_filter = f"音视频文件 ({' '.join(formats)})"
        elif task_type == BatchTaskType.SUBTITLE:
            # 获取所有支持的字幕格式
            subtitle_formats = [f"*.{fmt.value}" for fmt in SupportedSubtitleFormats]
            file_filter = f"字幕文件 ({' '.join(subtitle_formats)})"

        files, _ = QFileDialog.getOpenFileNames(self, "选择文件", "", file_filter)
        if files:
            self.add_files(files)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        self.add_files(files)

    def add_files(self, file_paths):
        task_type = BatchTaskType(self.task_type_combo.currentText())
        files = sorted((path for path in file_paths if path), key=lambda path: Path(path).name.casefold())
        present = [path for path in files if Path(path).is_file()]
        if not self.task_table.rowCount() and present:
            first = present[0].lower()
            if any(first.endswith(f".{item.value}") for item in SupportedSubtitleFormats):
                task_type = BatchTaskType.SUBTITLE
                self.task_type_combo.setCurrentText(str(task_type))

        supported = set(self.filter_files(present, task_type))
        existing = {os.path.normcase(os.path.realpath(self.task_table.item(row, 0).toolTip()))
                    for row in range(self.task_table.rowCount())}
        skipped = []
        for path in files:
            name = Path(path).name
            identity = os.path.normcase(os.path.realpath(path))
            if identity in existing:
                skipped.append(f"{name}（已在列表中）")
            elif path not in supported:
                reason = "格式与任务类型不符" if path in present else "找不到文件"
                skipped.append(f"{name}（{reason}）")
            else:
                self.add_task_to_table(path, task_type)
                existing.add(identity)
        if skipped:
            detail = "\n".join(skipped[:8])
            if len(skipped) > 8:
                detail += self.tr("\n另有 {0} 项").format(len(skipped) - 8)
            InfoBar.warning(self.tr("有文件未加入队列"), detail, duration=4500, parent=self)
        self._save_queue()

    def _row_task_type(self, row: int) -> BatchTaskType:
        item = self.task_table.item(row, 0)
        bound = item.data(Qt.UserRole) if item is not None else None
        if isinstance(bound, BatchTaskType):
            return bound
        return BatchTaskType(self.task_type_combo.currentText())

    def _find_row(self, file_path: str) -> int:
        for row in range(self.task_table.rowCount()):
            item = self.task_table.item(row, 0)
            if item is not None and item.toolTip() == file_path:
                return row
        return -1

    def filter_files(self, file_paths, task_type: BatchTaskType):
        valid_extensions = {}

        # 根据任务类型设置有效的扩展名
        if task_type in [
            BatchTaskType.TRANSCRIBE,
            BatchTaskType.TRANS_SUB,
            BatchTaskType.FULL_PROCESS,
        ]:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedAudioFormats} | {
                f".{fmt.value}" for fmt in SupportedVideoFormats
            }
        elif task_type == BatchTaskType.SUBTITLE:
            valid_extensions = {f".{fmt.value}" for fmt in SupportedSubtitleFormats}

        return [
            f
            for f in file_paths
            if any(f.lower().endswith(ext) for ext in valid_extensions)
        ]

    def add_task_to_table(self, file_path, task_type: BatchTaskType = None):
        bound_type = task_type or BatchTaskType(self.task_type_combo.currentText())
        row = self.task_table.rowCount()
        self.task_table.insertRow(row)

        # 文件名（将任务类型绑定到当前行）
        file_name = QTableWidgetItem(os.path.basename(file_path))
        file_name.setToolTip(file_path)
        file_name.setData(Qt.UserRole, bound_type)
        self.task_table.setItem(row, 0, file_name)

        # 任务类型
        type_item = QTableWidgetItem(str(bound_type))
        type_item.setTextAlignment(Qt.AlignCenter)
        self.task_table.setItem(row, 1, type_item)

        # 进度条
        progress_bar = TaskProgressCell()
        self.task_table.setCellWidget(row, 2, progress_bar)

        # 状态
        status = QTableWidgetItem(str(BatchTaskStatus.WAITING))
        status.setTextAlignment(Qt.AlignCenter)
        self._style_status_item(status, str(BatchTaskStatus.WAITING))
        self.task_table.setItem(row, 3, status)
        self._refresh_queue_summary()

    def show_context_menu(self, pos):
        row = self.task_table.rowAt(pos.y())
        if row < 0:
            return

        menu = RoundMenu(parent=self)
        file_path = self.task_table.item(row, 0).toolTip()
        status = self.task_table.item(row, 3).text()
        task = self.batch_thread.current_tasks.get(file_path)
        is_needs_review = bool(
            (task is not None and task.status == BatchTaskStatus.NEEDS_REVIEW)
            or status.startswith(str(BatchTaskStatus.NEEDS_REVIEW))
        )

        if is_needs_review:
            review_action = Action(FIF.EDIT, "打开字幕审校")
            review_action.triggered.connect(lambda: self._open_task_in_review(file_path))
            menu.addAction(review_action)

            if not getattr(task, "wants_auto_review", False):
                resume_action = Action(FIF.PLAY, "补齐后继续任务")
                resume_action.triggered.connect(lambda: self.resume_synthesis_task(file_path))
                menu.addAction(resume_action)
        else:
            if status == str(BatchTaskStatus.FAILED):
                err_action = Action(FIF.INFO, "查看报错详情")
                err_action.triggered.connect(lambda: self._show_task_error(file_path))
                menu.addAction(err_action)
            start_action = Action(FIF.PLAY, "重试" if status == str(BatchTaskStatus.FAILED) else "开始")
            start_action.triggered.connect(lambda: self.start_task(file_path))
            if status not in (str(BatchTaskStatus.WAITING), str(BatchTaskStatus.FAILED)):
                start_action.setEnabled(False)
            menu.addAction(start_action)

        is_running = task is not None and task.status == BatchTaskStatus.RUNNING
        cancel_action = Action(FIF.CLOSE, "停止并移除" if is_running else "从列表移除")
        cancel_action.triggered.connect(lambda: self.cancel_task(file_path))
        menu.addAction(cancel_action)

        menu.addSeparator()
        open_folder_action = Action(FIF.FOLDER, "打开输出文件夹")
        open_folder_action.triggered.connect(lambda: self.open_output_folder(file_path))
        menu.addAction(open_folder_action)

        menu.exec_(self.task_table.viewport().mapToGlobal(pos))

    def _review_path(self, file_path):
        task = self.batch_thread.current_tasks.get(file_path)
        if not task or task.status != BatchTaskStatus.NEEDS_REVIEW or not Path(file_path).is_file():
            return None
        # A translated-only draft cannot stand in for a missing original.
        source = task.source_subtitle_path or task.subtitle_output_path
        return source if source and Path(source).is_file() else None

    def open_next_review(self, current):
        position = self._find_row(current)
        if position < 0 or self._closing:
            return False
        count = self.task_table.rowCount()
        for offset in range(1, count):
            path = self.task_table.item((position + offset) % count, 0).toolTip()
            task = self.batch_thread.current_tasks.get(path)
            if task and task.status == BatchTaskStatus.NEEDS_REVIEW and self._review_path(path):
                self._open_task_in_review(path)
                return path
        return False

    def _open_task_in_review(self, file_path: str):
        sub_path = self._review_path(file_path)
        if not sub_path:
            InfoBar.warning("无法打开审校", "请检查该任务的原文件和字幕是否仍在原位置", duration=3000, parent=self)
            return
        self.open_review_requested.emit(str(sub_path), str(file_path))

    def open_output_folder(self, file_path: str):
        task = self.batch_thread.current_tasks.get(file_path)
        row = self._find_row(file_path)
        task_type = (
            task.task_type
            if task
            else (self._row_task_type(row) if row >= 0 else BatchTaskType(self.task_type_combo.currentText()))
        )
        if task and (task.video_output_path or task.subtitle_output_path):
            directory = Path(task.video_output_path or task.subtitle_output_path).parent
        elif task_type in (BatchTaskType.TRANS_SUB, BatchTaskType.FULL_PROCESS):
            isolated = TaskFactory.work_project_dir(file_path) / "subtitle"
            legacy = Path(cfg.work_dir.value) / Path(file_path).stem / "subtitle"
            directory = isolated if isolated.is_dir() or not legacy.is_dir() else legacy
        else:
            directory = Path(file_path).parent
        if directory.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve())))
        else:
            InfoBar.warning("输出文件夹尚未生成", str(directory), duration=3000, parent=self)

    def update_task_progress(self, file_path: str, progress: int, status: str):
        # Signals from the scheduler may already be queued when Stop/Restart
        # runs on the GUI thread. Never restore an old worker's display state.
        task = self.batch_thread.current_tasks.get(file_path)
        if status != str(BatchTaskStatus.WAITING) and (not task or task.status != BatchTaskStatus.RUNNING):
            return
        row = self._find_row(file_path)
        if row >= 0:
            self.task_table.cellWidget(row, 2).setValue(progress)
            status_item = self.task_table.item(row, 3)
            status_item.setText(status)
            status_item.setToolTip(status)
            self._style_status_item(status_item, status)
        self._refresh_queue_summary()

    def on_task_error(self, file_path: str, error: str):
        task = self.batch_thread.current_tasks.get(file_path)
        if not task or task.status != BatchTaskStatus.FAILED:
            return
        self.activity.finished(file_path)
        row = self._find_row(file_path)
        if row >= 0:
            status_item = self.task_table.item(row, 3)
            status_item.setText(str(BatchTaskStatus.FAILED))
            status_item.setToolTip(error)
            self._style_status_item(status_item, str(BatchTaskStatus.FAILED))
            self.task_table.cellWidget(row, 2).bar.error()
        self._refresh_queue_summary()
        self._save_queue()

    def on_task_needs_review(self, file_path: str, missing_count: int):
        task = self.batch_thread.current_tasks.get(file_path)
        if not task or task.status != BatchTaskStatus.NEEDS_REVIEW:
            return
        self.activity.finished(file_path)
        row = self._find_row(file_path)
        if row >= 0:
            status_item = self.task_table.item(row, 3)
            stale = len(getattr(task, "stale_rows", ()))
            label = f"待审校 · 缺译 {max(0, missing_count - stale)} · 过期 {stale}" if stale else f"待补翻（{missing_count} 行）"
            risks = getattr(task, "hallucination_rows", ())
            if risks:
                label = (f"{label} · " if missing_count else "待审校 · ") + f"疑似幻觉 {len(risks)} 行"
            lines = []
            if getattr(task, "review_summary", ""):
                lines.append(task.review_summary)
                label = "待审校 · 体检未完成" if task.review_incomplete else "待审校 · 已体检"
                if risks:
                    label = f"待审校 · 疑似幻觉 {len(risks)} 行"
                elif stale:
                    label = f"待审校 · 过期 {stale} 行"
                elif missing_count:
                    label = f"待审校 · 缺译 {missing_count} 行"
                elif not task.review_incomplete:
                    skipped = {entry["row_key"] for entry in task.review_rows
                               if entry.get("stage") == "translate" and entry.get("row_key")}
                    if skipped:
                        label = f"待审校 · 跳过翻译 {len(skipped)} 行"
            if task.error_message:
                label = "待审校 · 需重新确认"
                lines.insert(0, task.error_message)
            if getattr(task, "verification_pending", False):
                label = "待审校 · 原声待核验"
                lines.append("请打开字幕审校，等待原声核验更新后再继续。")
            status_item.setText(self.tr(label))
            if risks:
                lines.append(f"高风险幻觉待确认：第 {', '.join(risks[:12])} 行")
            if task and task.untranslated_rows:
                lines.append(f"缺译或译文已过期：第 {', '.join(task.untranslated_rows[:12])} 行")
            if task and task.review_rows:
                lines.extend(
                    f"第 {entry['row_key']} 行：{entry['reason']}"
                    for entry in task.review_rows[:10]
                    if entry.get("row_key")
                )
            lines.append("双击打开审校，点「保存并继续此批量任务」核查并确认")
            status_item.setToolTip("\n".join(lines))
            self._style_status_item(status_item, status_item.text())
            self.task_table.cellWidget(row, 2).setValue(66)
        self._refresh_queue_summary()
        self._save_queue()

    def on_task_completed(self, file_path: str):
        task = self.batch_thread.current_tasks.get(file_path)
        if not task or task.status != BatchTaskStatus.COMPLETED:
            return
        self.activity.finished(file_path)
        row = self._find_row(file_path)
        if row >= 0:
            item = self.task_table.item(row, 3)
            item.setText(str(BatchTaskStatus.COMPLETED))
            if task and task.review_rows:
                keys = {entry["row_key"] for entry in task.review_rows}
                item.setText(self.tr(f"已完成 · {len(keys)} 行待复核"))
                item.setToolTip("\n".join(f"第 {entry['row_key']} 行：{entry['reason']}" for entry in task.review_rows))
            else:
                item.setToolTip("")
            self._style_status_item(item, item.text())
            self.task_table.cellWidget(row, 2).setValue(100)
        self._refresh_queue_summary()
        self._save_queue()

    def set_home_conflict_checker(self, checker):
        self._home_conflict_checker = checker

    def _may_start(self, file_path: str, *, notify=True) -> bool:
        if self._home_conflict_checker is None:
            return True
        reason = self._home_conflict_checker(file_path)
        if reason and notify:
            InfoBar.warning(self.tr("已暂停启动"), reason, duration=4000, parent=self)
        return not reason

    def _series_language_conflict(self, path):
        if (not self.series_template or not cfg.need_translate.value
                or self.series_template["target_language"] == cfg.target_language.value.value):
            return False
        task = self.batch_thread.current_tasks.get(path) or self._paused_tasks.get(path)
        if task and (task.synthesis_only or task.status == BatchTaskStatus.NEEDS_REVIEW):
            return False
        row = self._find_row(path)
        kind = task.task_type if task else self._row_task_type(row) if row >= 0 else None
        return kind != BatchTaskType.TRANSCRIBE

    def _warn_series_language(self):
        InfoBar.warning("系列术语表与目标语言不匹配", "请切换目标语言、更换术语表或取消沿用。", parent=self)

    def start_all_tasks(self):
        return self._start_rows({str(BatchTaskStatus.WAITING)})

    def retry_failed_tasks(self):
        return self._start_rows({str(BatchTaskStatus.FAILED)})

    def _start_rows(self, statuses):
        selected = [self.task_table.item(row, 0).toolTip() for row in range(self.task_table.rowCount())
                    if self.task_table.item(row, 3).text() in statuses]
        conflicts = {path for path in selected if self._series_language_conflict(path)}
        if conflicts:
            self._warn_series_language()
            selected = [path for path in selected if path not in conflicts]
        blocked = [file_path for file_path in selected if not self._may_start(file_path, notify=False)]
        started = sum(self.start_task(file_path, notify=False) for file_path in selected if file_path not in blocked)
        if blocked:
            names = "、".join(Path(path).name for path in blocked[:5])
            InfoBar.warning(self.tr("已有文件在主页处理或审校"), names, duration=4500, parent=self)
        if started:
            InfoBar.success(self.tr("已加入运行队列"), self.tr("{0} 项").format(started), duration=2000, parent=self)
        elif not blocked and not conflicts:
            InfoBar.info(self.tr("没有可启动的任务"), "", duration=2000, parent=self)
        return started

    def resume_synthesis_task(self, file_path: str, *, force: bool = False, notify=True, from_review=False) -> bool:
        if not from_review and not self._may_start(file_path, notify=notify):
            return False
        if not self.batch_thread.resume_synthesis(file_path, force=force, from_review=from_review):
            task = self.batch_thread.current_tasks.get(file_path)
            if notify and task is not None and task.error_message:
                InfoBar.warning(self.tr("无法继续合成"), task.error_message, duration=4500, parent=self)
            elif notify and task is not None and getattr(task, "verification_pending", False):
                InfoBar.warning("原声待核验", "请打开字幕审校，等待原声核验更新后再继续。", duration=4500, parent=self)
            elif notify and task is not None and task.hallucination_rows:
                InfoBar.warning("仍有疑似幻觉待确认", "双击打开审校，点「保存并继续此批量任务」集中处理。",
                                duration=4500, parent=self)
            elif notify and task is not None and task.untranslated_rows:
                rows_preview = ", ".join(task.untranslated_rows[:10])
                InfoBar.warning(
                    title="仍有缺译或过期译文",
                    content=f"第 {rows_preview} 行需要补翻或重译，请右键「打开字幕审校」修订并保存后再继续合成",
                    duration=4500,
                    position=InfoBarPosition.TOP,
                    parent=self,
                )
            return False
        row = self._find_row(file_path)
        if row >= 0:
            cell = self.task_table.cellWidget(row, 2)
            cell.bar.resume()
            cell.setValue(66)
            status = self.task_table.item(row, 3)
            status.setText(self.tr("等待发布" if self._row_task_type(row) == BatchTaskType.TRANS_SUB else "等待合成"))
            status.setToolTip("")
        self.activity.started(file_path, from_review=from_review)
        self._refresh_quota()
        self._save_queue()
        if notify:
            InfoBar.success(
                self.tr("继续批量任务"), os.path.basename(file_path), duration=2000, parent=self,
            )
        return True

    def start_task(self, file_path: str, *, notify=True) -> bool:
        previous = self.batch_thread.current_tasks.get(file_path)
        if previous is not None and (previous.status == BatchTaskStatus.NEEDS_REVIEW or (
            previous.status == BatchTaskStatus.FAILED and previous.synthesis_only
            and self.batch_thread._resolve_latest_subtitle_for_synthesis(previous)
        )):
            return self.resume_synthesis_task(file_path, notify=notify)
        if self._series_language_conflict(file_path):
            if notify:
                self._warn_series_language()
            return False
        if not self._may_start(file_path, notify=notify):
            return False
        row = self._find_row(file_path)
        task_type = previous.task_type if previous else self._row_task_type(row) if row >= 0 else BatchTaskType(self.task_type_combo.currentText())
        paused = self._paused_tasks.get(file_path)
        task = copy(paused) if paused is not None else BatchTask(file_path, task_type)
        if not task.synthesis_only and task_type != BatchTaskType.TRANSCRIBE:
            task.series_template = deepcopy(self.series_template)
            # Recreate translation settings on restart, including provider and key.
            task.subtitle_config = None
        task.current_thread = None
        task.cancelled = False
        if not self.batch_thread.add_task(task):
            return False
        self.activity.started(file_path)
        self._refresh_quota()
        self._paused_tasks.pop(file_path, None)
        if row >= 0:
            cell = self.task_table.cellWidget(row, 2)
            cell.bar.resume()
            cell.setValue(66 if task.synthesis_only else 0)
            status = self.task_table.item(row, 3)
            status.setText(str(BatchTaskStatus.WAITING))
            status.setToolTip("")
        self._save_queue()
        if notify:
            InfoBar.success(self.tr("开始处理"), os.path.basename(file_path), duration=2000, parent=self)
        return True

    @property
    def is_processing(self) -> bool:
        return any(task.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING)
                   for task in list(self.batch_thread.current_tasks.values()))

    def cancel_task(self, file_path: str):
        self.activity.finished(file_path, cancelled=True)
        self.batch_thread.stop_task(file_path)
        if not self.activity.active:
            self.batch_thread.reset_daily_quota()
            self._refresh_quota()
        self._paused_tasks.pop(file_path, None)
        row = self._find_row(file_path)
        if row >= 0:
            self.task_table.removeRow(row)
        self._refresh_queue_summary()
        self._save_queue()
        self.review_removed.emit(file_path)

    def stop_all_tasks(self):
        self.activity.stop()
        active = [task for task in self.batch_thread.current_tasks.values()
                  if task.status in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING)]
        for task in active:
            self.batch_thread.stop_task(task.file_path)
            if task.review_job is not None:
                # Leave the cancelled worker with its original task identity.
                pending = copy(task)
                pending.interrupt_review()
                self.batch_thread.current_tasks[task.file_path] = pending
                self.on_task_needs_review(task.file_path, len(pending.untranslated_rows))
                continue
            task.status = BatchTaskStatus.WAITING
            task.progress = 66 if task.synthesis_only else 0
            self._paused_tasks[task.file_path] = task
            self.update_task_progress(task.file_path, task.progress, str(task.status))
        self.batch_thread.reset_daily_quota()
        self._refresh_quota()
        self._refresh_queue_summary()
        self._save_queue()

    def clear_tasks(self):
        if not self.task_table.rowCount():
            self.batch_thread.reset_daily_quota()
            self._refresh_quota()
            self._clear_series()
            return
        answer = QMessageBox.question(
            self, self.tr("清空批量列表"),
            self.tr("清空会停止正在运行的任务，并从列表移除待补翻、失败和已完成条目。继续清空？"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.activity.stop()
        self.batch_thread.stop_all()
        self._refresh_quota()
        self._paused_tasks.clear()
        self.task_table.setRowCount(0)
        self._clear_series()
        self._refresh_queue_summary()
        self.review_removed.emit("")

    def on_task_type_changed(self, task_type):
        # 仅更新后续添加文件所使用的默认任务类型，不取消或清空已有任务
        self.add_file_btn.setToolTip(
            self.tr(f"按「{task_type}」添加文件（不影响列表中已有任务）")
        )

    def _save_queue(self):
        if self._restoring_queue or self._closing:
            return
        rows = []
        for row in range(self.task_table.rowCount()):
            path = self.task_table.item(row, 0).toolTip()
            task = self.batch_thread.current_tasks.get(path) or self._paused_tasks.get(path)
            task = task or BatchTask(path, self._row_task_type(row))
            # A translated draft is already durable. If interrupted during the
            # optional review, restore the draft for manual review, never publish it.
            if task.review_job is not None:
                task = copy(task)
                task.interrupt_review()
            sub_cfg = task.subtitle_config
            subtitle = None
            if sub_cfg:
                language = sub_cfg.target_language
                subtitle = {"need_translate": sub_cfg.need_translate, "subtitle_layout": sub_cfg.subtitle_layout,
                            "target_language": getattr(language, "value", language),
                            "export_all_layouts": sub_cfg.export_all_layouts}
            rows.append({
                "path": path, "type": task.task_type.name, "status": task.status.name,
                "source_subtitle": task.source_subtitle_path, "subtitle_output": task.subtitle_output_path,
                "video_output": task.video_output_path, "synthesis_only": task.synthesis_only,
                "confirmed_delivery": task.confirmed_delivery,
                "approved_missing": bool(task.confirmed_delivery and task.force_synthesis),
                "review_before_synthesis": task.review_before_synthesis,
                "auto_review_after_translation": task.auto_review_after_translation,
                "review_summary": task.review_summary,
                "review_incomplete": task.review_incomplete,
                "untranslated_rows": list(task.untranslated_rows),
                "stale_rows": list(task.stale_rows),
                "hallucination_rows": list(task.hallucination_rows),
                "verification_pending": task.verification_pending,
                "review_rows": list(task.review_rows),
                "error": task.error_message,
                "subtitle_config": subtitle,
                "synthesis_config": asdict(task.synthesis_config) if task.synthesis_config else None,
            })
        try:
            payload = {"tasks": rows}
            if rows and self.series_template:
                payload.update(series_template=self.series_template, series_name=self.series_name)
            atomic_write_json(self._queue_path, payload)
        except OSError:
            logger.exception("无法保存批量队列")

    def _load_queue(self):
        try:
            payload = json.loads(self._queue_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (ValueError, OSError):
            logger.warning("无法加载批量队列", exc_info=True)
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list):
            return
        self._restoring_queue = True
        try:
            template = payload.get("series_template")
            if template is not None:
                try:
                    self._set_series(validated_series_template(template, template.get("target_language")),
                                     str(payload.get("series_name") or "系列术语表"))
                except (ValueError, TypeError, AttributeError):
                    InfoBar.warning("系列术语表无效", "已保留队列，请重新选择术语表", parent=self)
            for entry in payload["tasks"]:
                try:
                    path = entry["path"]
                    if not isinstance(path, str) or not path or self._find_row(path) >= 0:
                        continue
                    task = BatchTask(path, BatchTaskType[entry["type"]],
                                     review_before_synthesis=entry.get("review_before_synthesis"),
                                     auto_review_after_translation=entry.get("auto_review_after_translation"))
                    task.review_summary = str(entry.get("review_summary") or "")
                    task.review_incomplete = bool(entry.get("review_incomplete"))
                    status = BatchTaskStatus[entry["status"]]
                    task.status = BatchTaskStatus.WAITING if status == BatchTaskStatus.RUNNING else status
                    task.source_subtitle_path = entry.get("source_subtitle")
                    task.subtitle_output_path = entry.get("subtitle_output")
                    task.video_output_path = entry.get("video_output")
                    task.synthesis_only = bool(entry.get("synthesis_only"))
                    task.confirmed_delivery = str(entry.get("confirmed_delivery") or "")
                    task.force_synthesis = bool(task.confirmed_delivery and entry.get("approved_missing") is True)
                    task.untranslated_rows = list(entry.get("untranslated_rows") or [])
                    task.stale_rows = list(entry.get("stale_rows") or [])
                    task.hallucination_rows = list(entry.get("hallucination_rows") or [])
                    task.verification_pending = bool(entry.get("verification_pending"))
                    task.review_rows = list(entry.get("review_rows") or [])
                    task.error_message = str(entry.get("error") or "")
                    if entry.get("subtitle_config"):
                        task.subtitle_config = SubtitleConfig(**entry["subtitle_config"])
                    if entry.get("synthesis_config"):
                        task.synthesis_config = SynthesisConfig(**entry["synthesis_config"])
                except (KeyError, TypeError, ValueError):
                    continue
                self.add_task_to_table(path, task.task_type)
                if task.status == BatchTaskStatus.WAITING:
                    if task.synthesis_only:
                        self.update_task_progress(path, 66, str(task.status))
                    self._paused_tasks[path] = task
                    continue
                self.batch_thread.current_tasks[path] = task
                if task.status == BatchTaskStatus.NEEDS_REVIEW:
                    self.on_task_needs_review(path, len(task.untranslated_rows))
                elif task.status == BatchTaskStatus.FAILED:
                    self.on_task_error(path, task.error_message)
                elif task.status == BatchTaskStatus.COMPLETED:
                    self.on_task_completed(path)
        finally:
            self._restoring_queue = False

    def begin_shutdown(self):
        if self._closing:
            return
        # A queued checkpoint after stop_all() must not replace the last
        # recoverable snapshot with the now empty scheduler state.
        self._save_queue()
        self._closing = True
        self.activity.stop()
        self.batch_thread.stop_all(wait_for_scheduler=False)

    def closeEvent(self, event):
        self.begin_shutdown()
        if not self.batch_thread.wait(0):
            event.ignore()
            QTimer.singleShot(100, self.close)
            return
        super().closeEvent(event)

    def _show_task_error(self, file_path):
        task = self.batch_thread.current_tasks.get(file_path)
        row = self._find_row(file_path)
        error = task.error_message if task else self.task_table.item(row, 3).toolTip()
        prompt = QMessageBox(self)
        prompt.setWindowTitle(self.tr("批量任务失败"))
        prompt.setText(Path(file_path).name)
        prompt.setDetailedText(error)
        copy = prompt.addButton(self.tr("复制报错"), QMessageBox.ActionRole)
        prompt.addButton(QMessageBox.Close)
        prompt.exec_()
        if prompt.clickedButton() is copy:
            QApplication.clipboard().setText(error)

    def on_table_double_clicked(self, index):
        row = index.row()
        file_path = self.task_table.item(row, 0).toolTip()
        status = self.task_table.item(row, 3).text()
        if status.startswith((str(BatchTaskStatus.NEEDS_REVIEW), "待审校")):
            self._open_task_in_review(file_path)
        elif status == str(BatchTaskStatus.FAILED):
            self._show_task_error(file_path)
        else:
            self.open_output_folder(file_path)

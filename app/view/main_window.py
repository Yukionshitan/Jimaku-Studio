import logging
import os
import threading

from PyQt5.QtCore import QEasingCurve, QEventLoop, QSize, QTimer, Qt
from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget, QHBoxLayout, QVBoxLayout
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    TransparentPushButton,
    FluentWindow,
    NavigationItemPosition,
    SplashScreen,
)

from app.common.config import cfg
from app.components.page_style import ElidedStatusLabel
from app.components.ui_state import restore_widget_geometry, save_widget_geometry
from app.config import APP_NAME, APPDATA_PATH, CACHE_PATH, LOG_PATH
from app.core.storage.review_cleanup import cleanup_review_files, managed_agent_root
from app.core.subtitle_media import prune_stale_links
from app.core.storage.constants import CACHE_CONFIG
from app.core.utils.cancellation import terminate_tracked_processes
from app.qt_runtime import configure_application, enable_gui_fault_log
from app.thread.cancellable_thread import CancellableThread
from app.view.batch_process_interface import BatchProcessInterface
from app.view.glossary_interface import GlossaryInterface
from app.view.home_interface import HomeInterface
from app.view.log_interface import LogInterface
from app.view.setting_interface import SettingInterface
from app.view.subtitle_style_interface import SubtitleStyleInterface
from app.view.video_join_interface import VideoJoinInterface


class MainWindow(FluentWindow):

    def __init__(self):
        enable_gui_fault_log()
        configure_application(QApplication.instance(), cfg.get(cfg.language).value)
        super().__init__()
        self._close_on_ready = False
        self.initWindow()

        # 创建子界面
        self.homeInterface = HomeInterface(self)
        QApplication.instance().aboutToQuit.connect(self.homeInterface.flush_subtitle_draft)
        self.glossaryInterface = GlossaryInterface(
            workspace=self.homeInterface.subtitle_workspace, parent=self
        )
        self.glossaryInterface.locate_row_requested.connect(self._locate_row_from_glossary)
        self.glossaryInterface.retranslate_rows_requested.connect(self._retranslate_rows_from_glossary)
        self.settingInterface = SettingInterface(self)
        self.subtitleStyleInterface = SubtitleStyleInterface(self)
        self.logInterface = LogInterface(self)
        self.batchProcessInterface = BatchProcessInterface(self)
        self.videoJoinInterface = VideoJoinInterface(self)
        self.videoJoinInterface.transcription_requested.connect(self._load_joined_video)
        self.homeInterface.set_batch_conflict_checker(self._batch_conflict_reason)
        self.batchProcessInterface.set_home_conflict_checker(self._home_conflict_reason)
        self.batchProcessInterface.open_review_requested.connect(self._open_batch_item_in_review)
        self.batchProcessInterface.review_removed.connect(self.homeInterface.detach_batch_review)
        self.homeInterface.subtitle_review_interface.batch_review_confirmed.connect(
            self._on_batch_review_confirmed
        )

        # 初始化导航界面
        self.initNavigation()
        self._setup_task_strip()
        self.splashScreen.finish()

        # 后台静默清理过期缓存与孤立证据
        self._start_background_cache_cleanup()
        self._exit_confirmed = False
        self._pages_closed = False
        self._close_retry = QTimer(self)
        self._close_retry.setSingleShot(True)
        self._close_retry.timeout.connect(self.close)
        self._shutdown_prompt = None
        self._shutdown_timeout = QTimer(self)
        self._shutdown_timeout.setInterval(10_000)
        self._shutdown_timeout.setSingleShot(True)
        self._shutdown_timeout.timeout.connect(self._offer_shutdown_choice)
        QApplication.instance().aboutToQuit.connect(self._finish_shutdown)
        if self._close_on_ready:
            self._close_retry.start(0)

        # 注册退出处理， 清理进程
        import atexit

        atexit.register(self.stop)

    def _setup_task_strip(self):
        self.widgetLayout.removeWidget(self.stackedWidget)
        column = QVBoxLayout()
        column.setSpacing(0)
        self.widgetLayout.addLayout(column)
        column.addWidget(self.stackedWidget, 1)
        self.task_strip = QWidget(self)
        row = QHBoxLayout(self.task_strip)
        row.setContentsMargins(12, 3, 12, 3)
        self.task_summary = ElidedStatusLabel(self.task_strip, mode=Qt.ElideRight)
        self.task_return = TransparentPushButton(self.tr("查看任务"), self.task_strip)
        self.task_cancel = TransparentPushButton(self.tr("取消当前任务"), self.task_strip)
        self.batch_return = TransparentPushButton(self.tr("批量队列"), self.task_strip)
        self.join_return = TransparentPushButton(self.task_strip)
        row.addWidget(self.task_summary, 1)
        for button in (self.task_return, self.task_cancel, self.join_return, self.batch_return):
            row.addWidget(button)
        column.addWidget(self.task_strip)
        self.task_strip.hide()
        self._task_target = None
        self.task_return.clicked.connect(self._return_to_task)
        self.task_cancel.clicked.connect(self._cancel_visible_task)
        self.batch_return.clicked.connect(lambda: self.switchTo(self.batchProcessInterface))
        self.join_return.clicked.connect(lambda: self.switchTo(self.videoJoinInterface))
        self.videoJoinInterface.processing_changed.connect(self._refresh_task_strip)
        self.stackedWidget.currentChanged.connect(self._refresh_task_strip)
        self.homeInterface.stackedWidget.currentChanged.connect(self._refresh_task_strip)
        self._task_timer = QTimer(self)
        self._task_timer.timeout.connect(self._refresh_task_strip)
        self._task_timer.start(400)

    def _running_page(self):
        home = self.homeInterface
        if home.transcription_interface.is_processing:
            return home.transcription_interface
        if home.video_synthesis_interface.is_processing:
            return home.video_synthesis_interface
        if home.task_creation_interface.is_downloading:
            return home.task_creation_interface
        for page in (home.subtitle_optimization_interface, home.subtitle_review_interface):
            if home.subtitle_workspace.is_processing_for(page):
                return page
        return None

    def _refresh_task_strip(self):
        home = self.homeInterface
        page = self._running_page()
        if self.stackedWidget.currentWidget() is home and home.stackedWidget.currentWidget() is page:
            page = None
        join = self.videoJoinInterface
        show_join = self.stackedWidget.currentWidget() is not join and join.is_processing
        self.join_return.setVisible(show_join and page is not None)
        if show_join:
            self.join_return.setText(self.tr("视频拼接 ") + join.task_progress.percent_label.text())
            if page is None:
                page = join
        self._task_target = page
        batch = self.batchProcessInterface
        show_batch = self.stackedWidget.currentWidget() is not batch and batch.is_processing
        self.task_strip.setVisible(bool(page or show_batch))
        self.batch_return.setVisible(show_batch)
        self.task_return.setVisible(page is not None)
        self.task_cancel.setVisible(page is not None)
        if page is None:
            if show_batch:
                from app.core.entities import BatchTaskStatus
                active = [t for t in list(batch.batch_thread.current_tasks.values())
                          if t.status in (BatchTaskStatus.RUNNING, BatchTaskStatus.WAITING)]
                running = next((t for t in active if t.status == BatchTaskStatus.RUNNING), None)
                label = self.tr(f"批量队列 · {len(active)} 项")
                if running:
                    index = batch._find_row(running.file_path)
                    if index >= 0:
                        label += f"　{batch.task_table.cellWidget(index, 2).percent.text()}　{os.path.basename(running.file_path)}"
                self.task_summary.setText(label)
            return
        panel = getattr(page, "video_info_card", page)
        if page is join:
            status = join.task_progress.status_label.text()
            percent = join.task_progress.percent_label.text()
        elif page is home.transcription_interface:
            status = panel.progress_status.text()
            percent = panel.progress_label.text()
        elif page is home.task_creation_interface:
            status = panel.status_label.full_text
            value = panel.progress_bar.value()
            percent = f"{value}%" if value > 0 else ""
        else:
            status = page.status_label.text()
            percent = page.task_progress.percent_label.text()
        title = page.windowTitle() if page is join else home.pivot.items[page.objectName()].text()
        text = f"{title}  ·  {percent}  {status}" if percent else f"{title}  ·  {status}"
        self.task_summary.setText(text)
        self.task_cancel.setEnabled(self._cancel_control(page).isEnabled())

    def _cancel_control(self, page):
        if page is self.homeInterface.task_creation_interface:
            return page.cancel_download_button
        return getattr(page, "video_info_card", page).cancel_button

    def _cancel_visible_task(self):
        page = self._task_target
        if page is self.videoJoinInterface:
            page.cancel_join()
        elif page is not None and page is self._running_page():
            self._cancel_control(page).click()
        self._refresh_task_strip()

    def _return_to_task(self):
        target = self._task_target
        if target is self.videoJoinInterface:
            self.switchTo(self.videoJoinInterface)
        elif target is not None:
            self.switchTo(self.homeInterface)
            self.homeInterface.stackedWidget.setCurrentWidget(target)

    def initNavigation(self):
        """初始化导航栏"""
        # 添加导航项
        self.addSubInterface(self.homeInterface, FIF.HOME, self.tr("主页"))
        self.addSubInterface(self.batchProcessInterface, FIF.VIDEO, self.tr("批量处理"))
        if hasattr(self, "videoJoinInterface"):
            self.addSubInterface(self.videoJoinInterface, FIF.MOVIE, self.tr("视频拼接"))
        self.addSubInterface(self.glossaryInterface, FIF.DICTIONARY, self.tr("术语表"))
        self.addSubInterface(self.subtitleStyleInterface, FIF.FONT, self.tr("字幕样式"))
        if hasattr(self, "logInterface"):
            self.addSubInterface(self.logInterface, FIF.DOCUMENT, self.tr("日志"))

        self.navigationInterface.addSeparator()

        # 在底部添加设置导航项
        self.addSubInterface(
            self.settingInterface,
            FIF.SETTING,
            self.tr("设置"),
            NavigationItemPosition.BOTTOM,
        )

        # 设置默认界面
        self.switchTo(self.homeInterface)

    def switchTo(self, interface):
        if interface.windowTitle():
            self.setWindowTitle(f"{interface.windowTitle()} - {APP_NAME}")
        else:
            self.setWindowTitle(APP_NAME)
        view = self.stackedWidget.view
        previous = view.currentWidget()
        index = view.indexOf(interface)
        if previous is interface or index < 0:
            return
        if previous is self.homeInterface:
            self.homeInterface.audition_controller.stop()

        # Fluent starts from the page's last position, even after an interrupted slide.
        interface.move(0, 0)
        animate = self.isVisible() and QApplication.isEffectEnabled(Qt.UI_General)
        view.aniInfos[index].deltaY = 12 if animate else 0
        view.setCurrentWidget(interface, duration=160 if animate else 0, easingCurve=QEasingCurve.OutCubic)

    def _load_joined_video(self, path):
        """Prepare the speech page without starting a recognition or consuming a pending OCR selection."""
        from app.core.task_factory import TaskFactory

        home = self.homeInterface
        busy = home.busy_reason(media_path=path)
        if busy:
            self.videoJoinInterface.task_error.show_error(busy)
            return
        try:
            task = TaskFactory.create_transcribe_task(path, need_next_task=True)
            if home.transcription_interface.set_task(task):
                self.switchTo(home)
                home.stackedWidget.setCurrentWidget(home.transcription_interface)
        except Exception as exc:
            self.videoJoinInterface.task_error.show_error(str(exc))

    def open_glossary_page(self):
        """Switch the left sidebar directly to the Glossary & Do-Not-Translate workbench."""
        if hasattr(self, "glossaryInterface"):
            self.glossaryInterface.refresh()
            self.switchTo(self.glossaryInterface)

    def open_log_page(self):
        """Switch the left sidebar directly to the Logs viewer page."""
        if hasattr(self, "logInterface"):
            self.logInterface.update_log()
            self.switchTo(self.logInterface)

    def _locate_row_from_glossary(self, row_index: int, term_label: str):
        self.switchTo(self.homeInterface)
        self.homeInterface.focus_subtitle_row(row_index, term_label=term_label)

    def _retranslate_rows_from_glossary(self, row_indices: list):
        self.switchTo(self.homeInterface)
        self.homeInterface.retranslate_subtitle_rows(row_indices)

    def _batch_conflict_reason(self, media_path=None):
        batch_iface = getattr(self, "batchProcessInterface", None)
        if batch_iface is None or not media_path:
            return None
        from app.core.task_factory import TaskFactory
        from app.thread.batch_process_thread import BatchTaskStatus

        target_norm = os.path.normcase(os.path.abspath(str(media_path)))
        target_work = os.path.normcase(os.path.abspath(str(TaskFactory.work_project_dir(str(media_path)))))
        for task in batch_iface.batch_thread.current_tasks.values():
            if task.status not in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING):
                continue
            task_norm = os.path.normcase(os.path.abspath(str(task.file_path)))
            task_work = os.path.normcase(os.path.abspath(str(TaskFactory.work_project_dir(str(task.file_path)))))
            if task_norm == target_norm or task_work == target_work:
                return self.tr("批量队列正在处理同一媒体文件，请等待该批量任务完成后再操作")
        return None

    def _home_conflict_reason(self, file_path: str):
        from app.core.task_factory import TaskFactory

        home = self.homeInterface
        workspace = home.subtitle_workspace
        active_paths = []
        if home.transcription_interface.is_processing:
            active_paths.append(getattr(home.transcription_interface.task, "file_path", None))
        if home.video_synthesis_interface.is_processing:
            synthesis = home.video_synthesis_interface.task
            active_paths.extend((getattr(synthesis, "video_path", None), getattr(synthesis, "subtitle_path", None)))
        editing = home.stackedWidget.currentWidget() in (
            home.asr_review_interface, home.subtitle_optimization_interface, home.subtitle_review_interface,
        )
        if workspace.is_processing or workspace.has_unsaved_changes or editing:
            active_paths.extend((workspace.subtitle_path, workspace.audition_media_path,
                                 getattr(workspace.task, "video_path", None)))
        candidate = os.path.normcase(os.path.realpath(file_path))
        project = os.path.normcase(str(TaskFactory.work_project_dir(file_path).resolve()))
        for path in filter(None, active_paths):
            if candidate == os.path.normcase(os.path.realpath(path)):
                return self.tr("此文件正在主页处理或审校")
            if project == os.path.normcase(str(TaskFactory.work_project_dir(str(path)).resolve())):
                return self.tr("此项目正在主页处理或审校")
        return None

    def _open_batch_item_in_review(self, subtitle_path: str, video_path: str):
        self.switchTo(self.homeInterface)
        task = self.batchProcessInterface.batch_thread.current_tasks.get(video_path)
        work_out = str(task.subtitle_output_path or "") if task is not None else ""
        if self.homeInterface.resume_last_session(
            subtitle_path,
            video_path,
            work_output_path=work_out,
            batch_review=True,
            batch_config=getattr(task, "subtitle_config", None),
        ):
            review = self.homeInterface.subtitle_review_interface
            layout = getattr(getattr(task, "subtitle_config", None), "subtitle_layout", None)
            review._set_delivery_layout(layout or cfg.subtitle_layout.value)
            review._refresh_confirm_action_text()
            self.homeInterface._remember_last_session()

    def _on_batch_review_confirmed(self, batch_file_path: str):
        task = self.batchProcessInterface.batch_thread.current_tasks.get(batch_file_path)
        workspace = self.homeInterface.subtitle_workspace
        if task is None or workspace.batch_review_file_path != batch_file_path:
            return
        layout = workspace.batch_review_layout or cfg.subtitle_layout.value
        config = task.subtitle_config
        if config is not None:
            config.subtitle_layout = layout
        # The review page emits this signal only after the export check was accepted.
        # A complete table must still get the ordinary missing-row check on dequeue.
        needs_translation = getattr(config, "need_translate", cfg.need_translate.value) and (
            layout != "仅原文" or getattr(config, "export_all_layouts", cfg.export_all_layouts.value)
        )
        allow_missing = needs_translation and any(
            row.get("review_status") != "ignored" and (row.get("original_subtitle") or "").strip()
            and not (row.get("translated_subtitle") or "").strip()
            for row in workspace.model._data.values()
        )
        review = self.homeInterface.subtitle_review_interface
        if not self.batchProcessInterface.resume_synthesis_task(
                batch_file_path, force=allow_missing, from_review=True):
            review.task_progress.fail(task.error_message or review.tr("草稿已保存，请处理待审校项后再继续批量任务"))
            return
        review.review_completed.emit(workspace.subtitle_path or "")
        self.homeInterface.detach_batch_review(batch_file_path)
        next_path = self.batchProcessInterface.open_next_review(batch_file_path)
        if not next_path or workspace.batch_review_file_path != next_path:
            self.switchTo(self.batchProcessInterface)

    def initWindow(self):
        """初始化窗口"""
        # 整行留给标题栏，导航菜单从标题栏下方开始。
        self.navigationInterface.setReturnButtonVisible(False)
        self.hBoxLayout.setContentsMargins(0, self.titleBar.height(), 0, 0)
        self.widgetLayout.setContentsMargins(0, 0, 0, 0)
        self.titleBar.hBoxLayout.setContentsMargins(15, 0, 0, 0)
        self.resize(1050, 800)
        self.setMinimumWidth(700)
        self.setWindowIcon(QApplication.windowIcon())
        self.setWindowTitle(APP_NAME)

        self.setMicaEffectEnabled(cfg.get(cfg.micaEnabled))

        # 创建启动画面
        self.splashScreen = SplashScreen(self.windowIcon(), self)
        self.splashScreen.setIconSize(QSize(106, 106))
        self.splashScreen.raise_()

        # 恢复上次窗口尺寸和位置，首次打开默认 1050×800 居中
        if not restore_widget_geometry("main_window", self, restore_pos=True, restore_maximized=True):
            desktop = QApplication.desktop().availableGeometry()
            w, h = desktop.width(), desktop.height()
            self.move(w // 2 - self.width() // 2, h // 2 - self.height() // 2)

        self.show()
        QApplication.processEvents()

    def resizeEvent(self, e):
        # FluentWindow 默认在每次缩放时为返回按钮预留 46px。
        self.titleBar.setGeometry(0, 0, self.width(), self.titleBar.height())
        if hasattr(self, "splashScreen"):
            self.splashScreen.resize(self.size())
        if hasattr(self, "homeInterface"):
            self.homeInterface.subtitle_review_interface.sync_compact_layout()

    def _begin_shutdown(self):
        if self._exit_confirmed:
            return
        save_widget_geometry("main_window", self)
        self._exit_confirmed = True
        self._task_timer.stop()
        self.setEnabled(False)
        self._shutdown_timeout.start()
        self.batchProcessInterface.begin_shutdown()
        self.videoJoinInterface.begin_shutdown()
        self.settingInterface.stop_background_tasks()
        self.subtitleStyleInterface.stop_background_tasks()
        self.homeInterface.begin_shutdown()

    def _shutdown_pending(self):
        # Check the producer first: it may still be constructing a worker
        # inside a slow media probe when stop_all() returns.
        scheduler = self.batchProcessInterface.batch_thread
        scheduler_done = scheduler.wait(0)
        workers_pending = CancellableThread.stop_pending()
        ocr_pending = self.homeInterface.transcription_interface.ocr_shutdown_pending()
        return not scheduler_done or workers_pending or ocr_pending or self._cleanup_thread.is_alive()

    def _offer_shutdown_choice(self):
        if self._pages_closed or self._shutdown_prompt is not None or not self._shutdown_pending():
            return
        prompt = QMessageBox(self)
        self._shutdown_prompt = prompt
        prompt.setAttribute(Qt.WA_DeleteOnClose)
        prompt.setAttribute(Qt.WA_QuitOnClose, False)
        prompt.setWindowTitle(self.tr("后台任务仍在停止"))
        prompt.setIcon(QMessageBox.Warning)
        prompt.setText(self.tr("后台任务尚未结束。强制退出可能导致未保存的修改丢失或输出文件不完整。"))
        wait = prompt.addButton(self.tr("继续等待"), QMessageBox.RejectRole)
        prompt.addButton(self.tr("强制退出"), QMessageBox.DestructiveRole)
        prompt.setDefaultButton(wait)
        prompt.setEscapeButton(wait)
        prompt.finished.connect(self._shutdown_choice_made)
        prompt.show()

    def _shutdown_choice_made(self):
        prompt = self._shutdown_prompt
        self._shutdown_prompt = None
        if self._pages_closed or not self._shutdown_pending():
            return
        if prompt.buttonRole(prompt.clickedButton()) == QMessageBox.DestructiveRole:
            # Only an explicit force exit may bypass Qt teardown with live threads.
            self.stop()
            os._exit(1)
        self._shutdown_timeout.start()

    def _finish_shutdown(self):
        # A direct QApplication.quit() can bypass closeEvent entirely.
        self._begin_shutdown()
        self._close_retry.stop()
        # Keep processing timers, QProcess completion and the timeout choice
        # until all native workers have stopped, even during aboutToQuit.
        loop = QEventLoop()
        while self._shutdown_pending():
            QTimer.singleShot(100, loop.quit)
            loop.exec_()
        self._close_pages()

    def _close_pages(self):
        if self._pages_closed:
            return
        self._pages_closed = True
        self._shutdown_timeout.stop()
        if self._shutdown_prompt is not None:
            self._shutdown_prompt.reject()
        for page in (self.homeInterface, self.glossaryInterface, self.logInterface, self.videoJoinInterface,
                     self.batchProcessInterface, self.subtitleStyleInterface, self.settingInterface):
            page.close()

    def closeEvent(self, event):
        # The splash screen pumps events before all task owners exist.
        if not hasattr(self, "_close_retry"):
            self._close_on_ready = True
            event.ignore()
            return
        if not self._exit_confirmed:
            if not self._confirm_subtitle_close():
                event.ignore()
                return
            self._begin_shutdown()
        if self._shutdown_pending():
            event.ignore()
            self.setWindowTitle(self.tr("正在停止后台任务，请稍候…"))
            if not self._close_retry.isActive():
                self._close_retry.start(100)
            return
        self._close_retry.stop()
        super().closeEvent(event)
        if event.isAccepted():
            self._close_pages()
            QApplication.quit()

    def _save_workspace_for_exit(self, home) -> bool:
        workspace = home.subtitle_workspace
        error_parent = self if isinstance(self, QWidget) else home
        if not workspace.dirty and workspace.review_metadata_dirty:
            return home.asr_review_interface.save_review_dismissals(error_parent=error_parent)
        if workspace.editing_source_subtitle:
            return home.asr_review_interface.save_source_subtitle(error_parent=error_parent)
        return bool(home.subtitle_review_interface.save_current_subtitle(notify=False))

    def _confirm_glossary_close(self) -> bool:
        glossary_iface = getattr(self, "glossaryInterface", None)
        workbench = getattr(glossary_iface, "workbench", None)
        if workbench is None:
            return True
        workbench.commit_rule_editor()
        if not workbench.has_unsaved_changes():
            return True
        parent = self if isinstance(self, QWidget) else None
        prompt = QMessageBox(parent)
        prompt.setWindowTitle(self.tr("术语表有未保存的修改"))
        prompt.setText(self.tr("当前术语表、禁翻表或背景风格有未保存修改，退出前是否保存？"))
        save = prompt.addButton(self.tr("保存并退出"), QMessageBox.AcceptRole)
        discard = prompt.addButton(self.tr("放弃修改"), QMessageBox.DestructiveRole)
        cancel = prompt.addButton(self.tr("取消"), QMessageBox.RejectRole)
        prompt.setDefaultButton(save)
        prompt.setEscapeButton(cancel)
        prompt.exec_()
        clicked = prompt.clickedButton()
        if clicked is save:
            return bool(workbench.save_changes(prompt_retranslate=False))
        return clicked is discard

    def _confirm_subtitle_close(self) -> bool:
        style = getattr(self, "subtitleStyleInterface", None)
        if getattr(style, "_style_dirty", False):
            answer = QMessageBox.question(
                self, self.tr("字幕样式有未保存修改"), self.tr("退出前是否保存当前字幕样式？"),
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel,
            )
            if answer == QMessageBox.Save:
                style._save_selected_style()
                if getattr(style, "_style_dirty", False):
                    return False
            elif answer != QMessageBox.Discard:
                return False
        if not MainWindow._confirm_glossary_close(self):
            return False
        home = getattr(self, "homeInterface", None)
        if home is None:
            return True
        review = home.subtitle_review_interface
        review._commit_subtitle_editor()
        home.subtitle_optimization_interface._commit_subtitle_editor()
        workspace = home.subtitle_workspace
        busy = home.is_processing or any(
            getattr(getattr(self, name, None), "is_processing", False)
            for name in ("batchProcessInterface", "videoJoinInterface")
        )
        if not workspace.has_unsaved_changes and not busy:
            return True

        if cfg.auto_save_on_exit.value and not busy:
            if MainWindow._save_workspace_for_exit(self, home):
                return True

        prompt = QMessageBox(self if isinstance(self, QWidget) else home)
        if not workspace.has_unsaved_changes:
            prompt.setWindowTitle(self.tr("后台任务正在运行"))
            prompt.setText(self.tr("退出会停止正在运行的任务。"))
            quit_button = prompt.addButton(self.tr("停止任务并退出"), QMessageBox.DestructiveRole)
            cancel = prompt.addButton(self.tr("取消"), QMessageBox.RejectRole)
            prompt.setDefaultButton(cancel)
            prompt.setEscapeButton(cancel)
            prompt.exec_()
            return prompt.clickedButton() is quit_button

        prompt.setWindowTitle(self.tr("字幕有未保存的修改"))
        prompt.setText(self.tr("退出会停止后台任务。可以保留草稿，下次继续审校。") if busy else
                       self.tr("保存当前修改，或保留草稿，下次打开同一字幕继续审校。"))
        save = prompt.addButton(self.tr("保存"), QMessageBox.AcceptRole)
        draft = prompt.addButton(self.tr("保存草稿并退出"), QMessageBox.ActionRole)
        discard = prompt.addButton(self.tr("放弃修改"), QMessageBox.DestructiveRole)
        cancel = prompt.addButton(self.tr("取消"), QMessageBox.RejectRole)
        prompt.setDefaultButton(draft)
        prompt.setEscapeButton(cancel)
        save.setEnabled(not busy)
        prompt.exec_()
        if prompt.clickedButton() is draft:
            if home.save_subtitle_draft_on_exit():
                return True
            QMessageBox.warning(self, self.tr("草稿未保存"), self.tr("当前无法保存草稿。请留在窗口，等待任务结束或检查保存目录。"))
            return False
        if prompt.clickedButton() is save and not busy:
            saved = MainWindow._save_workspace_for_exit(self, home)
            if saved and hasattr(home, "mark_exit_draft_finalized"):
                home.mark_exit_draft_finalized()
            return bool(saved)
        if prompt.clickedButton() is discard:
            try:
                workspace.project_service.discard_review_draft()
            except OSError as error:
                QMessageBox.warning(self, self.tr("无法放弃字幕草稿"), str(error))
                return False
            workspace.dirty = False
            workspace.review_metadata_dirty = False
            if hasattr(home, "mark_exit_draft_finalized"):
                home.mark_exit_draft_finalized()
            return True
        return False

    @staticmethod
    def _run_startup_cache_cleanup(cache_path=None, log_path=None):
        """在后台清理过期缓存与孤立 ASR 证据，不阻塞启动，失败仅忽略。"""
        target_dir = str(cache_path or CACHE_PATH)
        try:
            cleanup_review_files(target_dir, LOG_PATH if cache_path is None and log_path is None else log_path,
                                 agent_root=managed_agent_root() if cache_path is None else None)
            if cache_path is None:
                prune_stale_links(APPDATA_PATH)
        except Exception:
            logging.getLogger(__name__).exception("启动时清理审校文件失败")
        db_file = os.path.join(target_dir, CACHE_CONFIG["db_filename"])
        if not os.path.isfile(db_file):
            return
        manager = None
        try:
            from app.core.storage.cache_manager import CacheManager

            manager = CacheManager(target_dir)
            manager.cleanup_old_cache()
        except Exception:
            logging.getLogger(__name__).exception("启动时清理数据库缓存失败")
        finally:
            if manager is not None:
                try:
                    manager.db_manager.close()
                except Exception:
                    pass

    def _start_background_cache_cleanup(self):
        self._cleanup_thread = threading.Thread(
            target=self._run_startup_cache_cleanup,
            name="startup-cache-cleanup",
            daemon=True,
        )
        self._cleanup_thread.start()

    def stop(self):
        # 仅终止应用登记的任务子进程，避免误杀系统打开的浏览器或文件夹等无关进程
        terminate_tracked_processes(timeout=2.0)

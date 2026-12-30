"""Batch lifecycle effects owned by the GUI thread, including the Windows power request."""
import ctypes
import sys

from PyQt5.QtCore import QObject, QTimer
from PyQt5.QtWidgets import QApplication, QStyle, QSystemTrayIcon

from app.common.config import cfg
from app.core.entities import BatchTaskStatus
from app.core.utils.logger import setup_logger

logger = setup_logger("batch_activity")


def set_keep_awake(enabled):
    if sys.platform != "win32":
        return False
    # ES_CONTINUOUS with ES_SYSTEM_REQUIRED only. Set and clear on the same thread.
    try:
        if ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | int(enabled)):
            return True
    except OSError:
        logger.exception("Windows 批量防睡眠调用失败")
        return False
    logger.warning("Windows 未能更新批量防睡眠状态")
    return False


class BatchActivity(QObject):
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.active = set()
        self.held = False
        self.tray = None
        self._review_only = False
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self._hide_tray)
        cfg.batch_keep_awake.valueChanged.connect(self.sync_power)
        QApplication.instance().aboutToQuit.connect(self.stop)

    def sync_power(self):
        wanted = bool(self.active and cfg.batch_keep_awake.value)
        if self.held != wanted and set_keep_awake(wanted):
            self.held = wanted

    def started(self, path, *, from_review=False):
        self._review_only = from_review and (not self.active or self._review_only)
        self.active.add(path)
        self.sync_power()

    def finished(self, path, *, cancelled=False):
        if path not in self.active:
            return
        tasks = self.page.batch_thread.current_tasks
        task = tasks.get(path)
        self.active.remove(path)
        self.sync_power()
        if cancelled:
            return
        if task and task.status == BatchTaskStatus.NEEDS_REVIEW:
            QApplication.alert(self.page.window(), 5000)
        if self.active or self.page.window().isActiveWindow():
            return
        rows = list(tasks.values())
        waiting = [t for t in rows if t.status == BatchTaskStatus.NEEDS_REVIEW]
        if self._review_only and waiting and task and task.status == BatchTaskStatus.COMPLETED:
            return
        counts = (
            ("已完成", sum(t.status == BatchTaskStatus.COMPLETED for t in rows)),
            ("待审校", len(waiting)),
            ("体检未完成", sum(t.review_incomplete for t in waiting)),
            ("失败", sum(t.status == BatchTaskStatus.FAILED for t in rows)),
        )
        summary = " · ".join(f"{count} 部{label}" for label, count in counts if count)
        if summary:
            self.notify(summary)

    def _activate(self, reason=QSystemTrayIcon.Trigger):
        if reason not in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            return
        window = self.page.window()
        if window.isMinimized():
            window.showNormal()
        else:
            window.show()
        window.raise_()
        window.activateWindow()
        self._hide_tray()

    def _hide_tray(self):
        self._hide_timer.stop()
        if self.tray is not None:
            self.tray.hide()

    def notify(self, summary):
        if (QApplication.platformName() == "offscreen" or not QSystemTrayIcon.isSystemTrayAvailable()
                or not QSystemTrayIcon.supportsMessages()):
            return
        if self.tray is None:
            icon = self.page.window().windowIcon()
            if icon.isNull():
                icon = self.page.style().standardIcon(QStyle.SP_ComputerIcon)
            self.tray = QSystemTrayIcon(icon, self)
            self.tray.setToolTip("批量处理")
            self.tray.messageClicked.connect(self._activate)
            self.tray.activated.connect(self._activate)
        self.tray.show()
        self.tray.showMessage("批量队列已结束", summary, QSystemTrayIcon.Information, 8000)
        self._hide_timer.start(12000)

    def stop(self):
        self.active.clear()
        self.sync_power()
        self._hide_tray()
        if self.tray is not None:
            self.tray.deleteLater()
            self.tray = None

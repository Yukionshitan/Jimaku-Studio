"""One QApplication for the entire unittest process, including discovery."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import isolated_app_data  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.qt_runtime import configure_qt_platform
configure_qt_platform()
from PyQt5 import sip
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QApplication

if QApplication.instance() is None:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
application = QApplication.instance() or QApplication([])


class IsolatedQtTestCase(unittest.TestCase):
    """Keep UI tests from saving settings or leaking them to the next test."""

    delete_widgets = False

    def setUp(self):
        from app.common.config import cfg
        from qfluentwidgets.common.config import QConfig

        self.app = application
        self._widgets = []
        self.enterContext(patch.object(QConfig, "save"))
        items = (getattr(type(cfg), name) for name in dir(type(cfg)))
        self._original_cfg = [(item, item.value) for item in items
                              if hasattr(item, "serialize") and hasattr(item, "value")]

    def tearDown(self):
        from app.common.config import cfg

        try:
            for widget in reversed(self._widgets):
                if not sip.isdeleted(widget):
                    widget.close()
                    if self.delete_widgets:
                        widget.deleteLater()
            if self.delete_widgets:
                self.app.sendPostedEvents(None, QEvent.DeferredDelete)
            self.app.processEvents()
        finally:
            for item, value in self._original_cfg:
                if item.value != value:
                    cfg.set(item, value, save=False)

import threading
from unittest.mock import Mock, patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import QObject, Qt, pyqtSignal

from app.view.subtitle_review_interface import SubtitleReviewInterface


class ReviewWorker(QObject):
    progress = pyqtSignal(int, str)
    updated = pyqtSignal(str, str)
    done = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.cancel_token = Mock(event=threading.Event())

    def start(self):
        pass


class ReviewWorkerGenerationTests(IsolatedQtTestCase):
    def test_queued_progress_and_row_cannot_escape_to_next_project(self):
        page = SubtitleReviewInterface()
        self._widgets.append(page)
        worker = ReviewWorker()
        worker.progress.connect(page._on_retranslate_progress, Qt.QueuedConnection)
        worker.updated.connect(page._on_retranslate_row_updated, Qt.QueuedConnection)
        worker.done.connect(page._on_retranslate_finished, Qt.QueuedConnection)
        page._start_local_worker(worker)
        with patch.object(page.edit_service, "apply_retranslate_result") as apply_row:
            worker.progress.emit(51, "previous project")
            worker.updated.emit("1", "old result")
            page.workspace.reset_review_ephemera()
            self.app.processEvents()
            stale_status = page.status_label.text()
            worker.done.emit(1)
            self.app.processEvents()
            self.assertFalse(page.workspace.is_processing)
            self.assertIsNone(page._local_worker)
            self.assertNotEqual(stale_status, "previous project")
            apply_row.assert_not_called()

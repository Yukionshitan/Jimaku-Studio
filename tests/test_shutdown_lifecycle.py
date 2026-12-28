"""Run the real Qt event loop in a child so quit() cannot end the test runner."""
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def exercise_shutdown(mode):
    sys.path.insert(0, str(ROOT / "tests"))
    import isolated_app_data  # noqa: F401
    from qt_test_support import application
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtWidgets import QMessageBox
    from app.core.task_scheduler import ResourceLane
    from app.thread.batch_process_thread import BatchTask, BatchTaskType
    from app.thread.cancellable_thread import CancellableThread, _running_threads
    from app.view.main_window import MainWindow

    direct = mode.startswith("direct")
    slow = mode.endswith("timeout")
    release = threading.Event()
    preparing = threading.Event()
    results = []

    class Worker(CancellableThread):
        finished = pyqtSignal(str)

        def run(self):
            self.finished.emit("result")
            if direct and not slow:
                self.cancel_token.event.wait(5)
            else:
                release.wait(5)

    def prepare(task):
        preparing.set()
        release.wait(5)
        return ResourceLane.GPU, "transcription"

    with patch.object(MainWindow, "show", lambda w: w.setAttribute(Qt.WA_DontShowOnScreen)):
        window = MainWindow()
    page = window.batchProcessInterface
    scheduler = page.batch_thread
    worker = Worker()
    worker.finished.connect(results.append)
    worker.start()
    request = BatchTask("example.mp4", BatchTaskType.TRANSCRIBE)
    request.subtitle_output_path = "preserve.srt"
    page.add_task_to_table(request.file_path, request.task_type)
    state = []
    prompts = []

    def handle_timeout(prompt):
        prompt.setAttribute(Qt.WA_DontShowOnScreen)
        show_message(prompt)
        prompts.append(prompt)
        assert prompt.isEnabled() and prompt.defaultButton().isEnabled()
        assert prompt.buttonRole(prompt.defaultButton()) == QMessageBox.RejectRole
        assert worker.isRunning() and not window._pages_closed
        if len(prompts) == 1:
            QTimer.singleShot(0, prompt.defaultButton().click)
        else:
            if direct:
                force = next(b for b in prompt.buttons() if prompt.buttonRole(b) == QMessageBox.DestructiveRole)
                QTimer.singleShot(0, force.click)
            QTimer.singleShot(15, release.set)
            window._shutdown_timeout.setInterval(5000)

    show_message = QMessageBox.show
    if slow:
        window._shutdown_timeout.setInterval(50)
    try:
        with patch.object(scheduler, "_prepare_entry_stage", side_effect=prepare), \
                patch.object(QMessageBox, "show", handle_timeout), \
                patch.object(window, "stop") as clean_children, \
                patch("app.view.main_window.os._exit") as force_exit, \
                patch.object(window, "_confirm_subtitle_close", side_effect=[False, True]) as confirm:
            if not direct:
                scheduler.add_task(request)
                assert preparing.wait(3)
            application.processEvents()
            assert results == ["result"] and worker in _running_threads
            if direct:
                QTimer.singleShot(0, application.quit)
            else:
                assert not window.close()  # decline the first prompt
                assert not worker.cancel_token.event.is_set() and not request.cancelled
                assert not window.close()  # confirmed, worker and scheduler still busy
                assert worker.cancel_token.event.is_set() and request.cancelled
                assert not window.close()  # repeated close must not prompt again
                page.batch_thread.task_checkpoint.emit()
                if not slow:
                    QTimer.singleShot(180, release.set)
                application.aboutToQuit.connect(
                    lambda: state.append((worker.isRunning(), scheduler.isRunning(), release.is_set()))
                )
            QTimer.singleShot(7000, lambda: application.exit(2))
            assert application.exec_() == 0
            assert worker.cancel_token.event.is_set() and worker.wait(0)
            assert len(prompts) == (2 if slow else 0), len(prompts)
            assert window._shutdown_prompt is None and window._pages_closed
            if direct and slow:
                clean_children.assert_called_once_with()
                force_exit.assert_called_once_with(1)
            else:
                clean_children.assert_not_called()
                force_exit.assert_not_called()
            if not direct:
                assert confirm.call_count == 2
                assert state == [(False, False, True)], state
                assert not scheduler.scheduler.pending_count()
                saved = json.loads(page._queue_path.read_text(encoding="utf-8"))
                assert saved["tasks"][0]["subtitle_output"] == "preserve.srt"
    finally:
        release.set()
        worker.stop()
        worker.wait(3000)
        scheduler.stop_all()
        scheduler.wait(3000)


class ShutdownLifecycleTests(unittest.TestCase):
    def test_cancelled_download_cannot_deliver_queued_result_to_next_request(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import isolated_app_data  # noqa: F401
        from qt_test_support import application
        from app.view.task_creation_interface import TaskCreationInterface, VideoDownloadThread

        def finish(thread):
            name = thread.url.rsplit("/", 1)[-1]
            thread.progress.emit(90, name)
            thread.download_finished.emit(name + ".mp4", name + ".srt")

        page = TaskCreationInterface()
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.close)
        with patch.object(VideoDownloadThread, "run", finish), \
                patch("app.view.task_creation_interface.InfoBar.warning"), \
                patch("app.view.task_creation_interface.InfoBar.info"), \
                patch.object(page, "on_video_download_finished") as delivered, \
                patch.object(page, "on_create_task_progress") as progress:
            page._process_url("https://example.com/old")
            self.assertTrue(page.video_download_thread.wait(3000))
            page.cancel_downloads()  # native completion is already queued
            page._process_url("https://example.com/new")
            self.assertTrue(page.video_download_thread.wait(3000))
            progress.reset_mock()
            application.processEvents()
            delivered.assert_called_once_with("new.mp4", "new.srt")
            progress.assert_called_once_with(90, "new")
            self.assertFalse(page.is_downloading)
            self.assertTrue(page.start_button.isEnabled())

    def test_download_signals_after_native_page_deletion_are_discarded(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import isolated_app_data  # noqa: F401
        from qt_test_support import application
        from PyQt5 import sip
        from PyQt5.QtCore import QCoreApplication, QEvent
        from app.view.task_creation_interface import TaskCreationInterface, VideoDownloadThread

        ready, release = threading.Event(), threading.Event()

        def late_result(thread):
            thread.progress.emit(20, "starting")
            ready.set()
            release.wait(5)
            thread.progress.emit(90, "late")
            thread.error.emit("late")
            thread.download_finished.emit("late.mp4", "")
            thread.cancelled.emit()

        page = TaskCreationInterface()
        with patch.object(VideoDownloadThread, "run", late_result), \
                patch("app.view.task_creation_interface.InfoBar.warning"), \
                patch("app.view.task_creation_interface.InfoBar.info"), \
                patch.object(sys, "excepthook") as errors, \
                patch.object(page, "_complete_download", wraps=page._complete_download) as complete:
            page._process_url("https://example.com/delayed")
            worker = page.video_download_thread
            try:
                self.assertTrue(ready.wait(3))
                page.close()
                page.deleteLater()
                QCoreApplication.sendPostedEvents(page, QEvent.DeferredDelete)
                self.assertTrue(sip.isdeleted(page))
                self.assertTrue(worker.cancel_token.event.is_set())
            finally:
                release.set()
                self.assertTrue(worker.wait(3000))
                application.processEvents()
            errors.assert_not_called()
            complete.assert_not_called()

    def run_probe(self, mode):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", __file__, mode],
            cwd=ROOT, capture_output=True, timeout=35, encoding="utf-8", errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Destroyed while thread is still running", result.stderr)

    def test_cancel_then_close_joins_workers_and_keeps_batch_snapshot(self):
        self.run_probe("close")

    def test_programmatic_quit_stops_detached_worker(self):
        self.run_probe("direct")

    def test_close_timeout_allows_wait_and_dismisses_prompt_on_completion(self):
        self.run_probe("close-timeout")

    def test_direct_quit_timeout_requires_explicit_force_choice(self):
        self.run_probe("direct-timeout")


if __name__ == "__main__":
    if sys.argv[1:] in (["close"], ["direct"], ["close-timeout"], ["direct-timeout"]):
        exercise_shutdown(sys.argv[1])
    else:
        unittest.main()

"""Exercise the optional VLC adapter with real Qt widgets and fake native handles."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QEvent, QObject, Qt, QUrl
from PyQt5.QtWidgets import QWidget
from app.common.signal_bus import signalBus
from app.core.entities import SubtitleTask
from app.view.subtitle_interface import SubtitleInterface


class FakeQtPlayer(QObject):
    MediaStatus = State = int


class VideoPlayerLifecycleTests(unittest.TestCase):
    def setUp(self):
        # The portable runtime omits the optional Qt multimedia backend.
        self.vlc = Mock()
        self.modules = patch.dict(sys.modules, {
            "vlc": self.vlc,
            "PyQt5.QtMultimedia": SimpleNamespace(QMediaPlayer=FakeQtPlayer, QMediaContent=object),
            "PyQt5.QtMultimediaWidgets": SimpleNamespace(QGraphicsVideoItem=object),
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.addCleanup(self.flush_deletions)
        from app.components.MyVideoWidget import MyVideoWidget
        self.widget = MyVideoWidget
        self.instance = self.vlc.Instance.return_value
        self.player = self.instance.media_player_new.return_value
        self.player.get_time.return_value = 0
        self.player.get_length.return_value = 5000
        self.player.audio_get_volume.return_value = 80
        self.player.is_playing.return_value = True
        self.url = QUrl.fromLocalFile("example.mp4")

    def flush_deletions(self):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        application.processEvents()

    def test_segment_timeout_replaced_or_cancelled_and_release_is_idempotent(self):
        first, second = Mock(), Mock()
        self.instance.media_new.side_effect = [first, second]
        widget = self.widget()
        self.addCleanup(widget.deleteLater)
        widget.setVideo(self.url)
        player = widget.player
        self.player.get_time.return_value = 900
        player.playSegment(20, 50)
        player.playSegment(30, 100)
        player._on_timer_update()  # old sample before the backwards seek completes
        self.player.get_time.return_value = 930  # the old timeline may still advance
        player._on_timer_update()
        self.player.get_time.return_value = 60
        player._on_timer_update()
        self.player.set_pause.assert_not_called()
        self.player.get_time.return_value = 120
        player._on_timer_update()
        player._on_timer_update()
        self.player.set_pause.assert_called_once_with(1)
        self.player.event_manager.assert_not_called()
        for cancel in (lambda: player.setPosition(200), player.stop,
                       lambda: widget.setVideo(QUrl.fromLocalFile("other.mp4"))):
            player.playSegment(0, 80)
            cancel()
            player._on_timer_update()
        self.player.set_pause.assert_called_once_with(1)
        first.release.assert_called_once_with()
        widget.playBar.close()
        widget.close()
        player.release()
        self.assertFalse(player._update_timer.isActive())
        self.player.release.assert_called_once_with()
        second.release.assert_called_once_with()
        self.instance.release.assert_called_once_with()
        self.player.reset_mock()
        signalBus.play_video()
        signalBus.stop_video()
        signalBus.set_video_source(self.url)
        player._on_timer_update()
        self.assertFalse(self.player.mock_calls)

    def test_failed_backward_seek_cannot_play_forever(self):
        widget = self.widget()
        self.addCleanup(widget.close)
        widget.setVideo(self.url)
        self.player.get_time.return_value = 900
        with patch("time.monotonic", return_value=1):
            widget.player.playSegment(20, 100)
        with patch("time.monotonic", return_value=3):
            widget.player._on_timer_update()
        self.player.set_pause.assert_called_once_with(1)

    def test_task_video_and_subtitles_follow_project_lifetime(self):
        page = SubtitleInterface()
        self.addCleanup(page.close)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(self.widget, "show", lambda w: w.setAttribute(Qt.WA_DontShowOnScreen)), \
                patch.object(self.widget, "raise_"), patch.object(self.widget, "activateWindow"):
            video = Path(folder) / "sample.mp4"
            video.touch()
            page.task = SubtitleTask(video_path=str(video))
            page.show_video_player()
            window = page.video_player
            self.assertEqual(window.player.source(), QUrl.fromLocalFile(str(video)))
            page.model.update_all({"1": {"start_time": 0, "end_time": 500,
                                         "original_subtitle": "hello", "translated_subtitle": "你好"}})
            self.assertIn("hello", Path(window.subtitle_path).read_text(encoding="utf-8-sig"))
            self.player.add_slave.assert_called_once()
            page.show_video_player()
            self.player.add_slave.assert_called_once()
            page.model.update_all({})
            self.player.video_set_spu.assert_called_once_with(-1)
            self.assertIsNone(window.subtitle_file)
            page.workspace.project_loaded.emit("other.srt")
            self.assertIsNone(page.video_player)
            self.player.release.assert_called_once_with()

    def test_polling_failure_closes_dead_preview_and_allows_retry(self):
        page = SubtitleInterface()
        self.addCleanup(page.close)
        with patch.object(self.widget, "show", lambda w: w.setAttribute(Qt.WA_DontShowOnScreen)), \
                patch.object(self.widget, "raise_"), patch.object(self.widget, "activateWindow"):
            page.show_video_player()
            old = page.video_player
            self.player.get_time.side_effect = OSError("lost VLC")
            with self.assertLogs("app.components.MyVideoWidget", level="ERROR"):
                old.player._on_timer_update()
            self.assertIsNone(page.video_player)
            self.player.get_time.side_effect = None
            page.show_video_player()
            self.assertIsNot(page.video_player, old)
            self.assertTrue(page.video_player.player._update_timer.isActive())

    def test_parent_destruction_releases_player_without_close_event(self):
        parent = QWidget()
        widget = self.widget(parent)
        widget.setVideo(self.url)
        parent.deleteLater()
        QCoreApplication.sendPostedEvents(parent, QEvent.DeferredDelete)
        self.assertTrue(sip.isdeleted(widget))
        self.player.release.assert_called_once_with()
        self.instance.media_new.return_value.release.assert_called_once_with()
        self.instance.release.assert_called_once_with()

    def test_failed_source_switch_and_timer_failure_release_handles_once(self):
        first, second = Mock(), Mock()
        self.instance.media_new.side_effect = [first, None, second]
        widget = self.widget()
        self.addCleanup(widget.close)
        self.assertTrue(widget.setVideo(self.url))
        self.assertFalse(widget.setVideo(self.url))
        self.player.set_media.side_effect = OSError("set_media")
        with self.assertLogs("app.components.MyVideoWidget", level="ERROR"):
            self.assertFalse(widget.setVideo(QUrl.fromLocalFile("other.mp4")))
            self.assertEqual(widget.player.source(), self.url)
            second.release.assert_called_once_with()
            first.release.assert_not_called()
            self.player.get_time.side_effect = OSError("get_time")
            widget.player._on_timer_update()
        self.assertFalse(widget.player._update_timer.isActive())
        first.release.assert_called_once_with()
        self.player.release.assert_called_once_with()
        self.instance.release.assert_called_once_with()

    def test_reopen_does_not_duplicate_preview_connections(self):
        page = SubtitleInterface()
        self.addCleanup(page.close)
        with patch.object(self.widget, "show", lambda w: w.setAttribute(Qt.WA_DontShowOnScreen)), \
                patch.object(self.widget, "raise_"), patch.object(self.widget, "activateWindow"):
            page.show_video_player()
            first = page.video_player
            page.show_video_player()
            self.assertIs(page.video_player, first)
            self.vlc.Instance.assert_called_once()
            first.close()
            self.assertIsNone(page.video_player)
            page.show_video_player()
            second = page.video_player
            self.assertIsNot(second, first)
            page.model._data = {"1": {"start_time": 0, "end_time": 500,
                                      "original_subtitle": "example", "translated_subtitle": "示例"}}
            with patch.object(second, "addSubtitle") as add:
                page.model.layoutChanged.emit()
                add.assert_called_once_with(second.subtitle_path)
                self.assertTrue(Path(second.subtitle_path).is_file())
            page.close()
            self.assertIsNone(page.video_player)
            self.assertEqual(self.player.release.call_count, 2)

    def test_unavailable_player_warns_and_does_not_leave_a_live_player(self):
        page = SubtitleInterface()
        self.addCleanup(page.close)
        self.instance.media_player_new.return_value = None
        with patch("app.view.subtitle_interface.InfoBar.warning") as warning:
            page.show_video_player()
            warning.assert_called_once()
        self.assertIsNone(page.video_player)
        self.instance.release.assert_called_once_with()
        self.flush_deletions()
        self.assertEqual(page.findChildren(self.widget), [])

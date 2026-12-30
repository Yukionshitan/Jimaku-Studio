"""Offline integration tests using disposable clips and the shipped FFmpeg."""
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import QEvent, QEventLoop, QMimeData, QPoint, QTimer, QUrl, Qt
from PyQt5.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QKeyEvent
from PyQt5.QtWidgets import QApplication, QMessageBox

from app.config import BIN_PATH
from app.core.utils import video_join
from app.core.utils.cancellation import CancellationToken, TaskCancelled, cancellation_scope
from app.core.utils.video_join import default_output, join_videos, natural_key, probe_clip, transcode_reason
from app.view.video_join_interface import VideoJoinInterface

FFMPEG = BIN_PATH / "ffmpeg.exe"


def ffmpeg(*args):
    return subprocess.check_output(
        [str(FFMPEG), "-v", "error", "-nostdin", *map(str, args)],
        timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def make_part(path, color, *, audio=True, size="320x240", rate=25):
    args = ["-f", "lavfi", "-i", f"color=c={color}:s={size}:r={rate}:d=1"]
    if audio:
        args += ["-f", "lavfi", "-i", "aevalsrc=0.2:s=48000:d=1", "-c:a", "aac"]
    ffmpeg(*args, "-c:v", "libx264", "-pix_fmt", "yuv420p", path)
    return path


def frame(path, second):
    return ffmpeg("-ss", second, "-i", path, "-frames:v", "1", "-vf", "scale=1:1",
                  "-pix_fmt", "rgb24", "-f", "rawvideo", "-")


def join(clips, output, transcode=False):
    return join_videos(clips, output, transcode=transcode, gpu=False, progress=lambda *_: None)


def wait_for(predicate):
    deadline = time.monotonic() + 12
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for the join worker")
        loop = QEventLoop()
        QTimer.singleShot(15, loop.quit)
        loop.exec_()


class NameTests(unittest.TestCase):
    def test_numeric_order_and_shared_name(self):
        paths = [Path(f"旅行日记_Part{i}.mp4") for i in (10, 1, 2)]
        self.assertEqual(sorted(paths, key=natural_key), [paths[1], paths[2], paths[0]])
        self.assertEqual(default_output(paths).name, "旅行日记_合并.mp4")
        self.assertEqual(default_output([Path("夜-01.mkv"), Path("夜-02.mkv")]).name, "夜_合并.mkv")


@unittest.skipUnless(FFMPEG.is_file(), "requires bundled FFmpeg")
class JoinTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.red = make_part(self.folder / "剧 场's 01.mp4", "red")
        self.blue = make_part(self.folder / "剧 场's 02.mp4", "blue")
        self.clips = [probe_clip(self.red), probe_clip(self.blue)]
        self.output = self.folder / "成片.mp4"

    def test_stream_copy_preserves_packets_and_order_without_overwrite(self):
        self.assertFalse(transcode_reason(self.clips, ".mp4"))
        self.output.write_bytes(b"existing")
        result = join(self.clips, self.output)
        self.assertEqual(result.name, "成片 (2).mp4")
        self.assertEqual(self.output.read_bytes(), b"existing")
        self.assertGreater(frame(result, 0.5)[0], 220)
        self.assertGreater(frame(result, 1.5)[2], 220)
        self.assertAlmostEqual(probe_clip(result).duration, 2, delta=.06)

        def packet_hashes(path):
            data = ffmpeg("-i", path, "-map", "0:v", "-c", "copy", "-bsf:v", "h264_mp4toannexb",
                          "-f", "framehash", "-").splitlines()
            return [line.split(b",")[5].strip() for line in data if not line.startswith(b"#")]
        self.assertEqual(packet_hashes(result), packet_hashes(self.red) + packet_hashes(self.blue))
        self.assertFalse(list(self.folder.glob(".jimaku-join-*")))

    def test_transcode_different_sizes_and_missing_audio_in_either_position(self):
        silent = probe_clip(make_part(self.folder / "silent.mp4", "blue", audio=False,
                                      size="480x270", rate=30))
        clips = [self.clips[0], silent]
        with self.assertRaisesRegex(ValueError, "分辨率"):
            join(clips, self.output)
        for ordered in (clips, clips[::-1]):
            result = join(ordered, self.output, True)
            info = probe_clip(result)
            self.assertEqual((info.width, info.height), (ordered[0].width, ordered[0].height))
            self.assertEqual(info.audio, ("aac",))
            self.assertAlmostEqual(info.duration, 2, delta=.1)
            for index, part in enumerate(ordered):
                audio = ffmpeg("-ss", index + .4, "-i", result, "-t", .1, "-f", "u8", "-")
                self.assertTrue(audio)
                self.assertEqual(max(audio) > 130, bool(part.audio))
                self.assertGreater(frame(result, index + .5)[0 if part.audio else 2], 180)

    def test_nonzero_starts_do_not_add_pauses_or_shorten_mp4(self):
        clips = []
        for source, offset in [(self.red, 4), (self.blue, 9)]:
            path = source.with_suffix(".mkv")
            ffmpeg("-i", source, "-c", "copy", "-output_ts_offset", offset, path)
            clip = probe_clip(path)
            self.assertAlmostEqual(clip.duration, 1, delta=.05)
            clips.append(clip)
        for transcode in (False, True):
            result = join(clips, self.output, transcode)
            self.assertAlmostEqual(probe_clip(result).duration, 2, delta=.1)
            self.assertGreater(frame(result, 1.5)[2], 220)
        shifted = self.folder / "shifted.mp4"
        ffmpeg("-i", self.red, "-c", "copy", "-output_ts_offset", .5, shifted)
        self.assertAlmostEqual(probe_clip(shifted).duration, 1, delta=.05)

    def test_portrait_transcode_rotates_once_and_preserves_last_frames(self):
        original = self.folder / "halves.mp4"
        rotated = self.folder / "portrait.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=red:s=320x240:r=25:d=1,"
               "drawbox=x=0:y=0:w=160:h=240:color=blue:t=fill", "-c:v", "libx264", original)
        ffmpeg("-display_rotation:v:0", 90, "-i", original, "-c", "copy", rotated)
        parts = [probe_clip(rotated), probe_clip(original)]
        result = join(parts, self.output, True)
        info = probe_clip(result)
        self.assertEqual((info.width, info.height, info.rotation), (240, 320, 0))
        pixels = ffmpeg("-i", result, "-map", "0:V:0", "-vf", "crop=40:40:0:0,scale=1:1",
                        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
        self.assertEqual(len(pixels), 50 * 3)
        self.assertGreater(pixels[0], 220)  # the right half rotated to the top
        self.assertLess(max(pixels[-3:]), 15)  # top letterbox on the landscape clip

    def test_refuses_replaced_input_and_input_as_destination(self):
        with self.assertRaisesRegex(ValueError, "原视频"):
            join(self.clips, self.red)
        self.blue.write_bytes(b"new file")
        with self.assertRaisesRegex(ValueError, "已更改"):
            join(self.clips, self.output)
        with self.assertRaises(ValueError):
            probe_clip(self.blue)
        self.assertFalse(self.output.exists())

    def test_cancel_running_process_and_reject_failed_verification(self):
        token = CancellationToken()
        spawn = video_join.start_process
        processes = []

        def cancel_after_launch(*args, **kwargs):
            processes.append(spawn(*args, **kwargs))
            token.cancel()
            return processes[-1]

        with patch.object(video_join, "start_process", cancel_after_launch), cancellation_scope(token):
            with self.assertRaises(TaskCancelled):
                join(self.clips, self.output)
        self.assertIsNotNone(processes[0].poll())
        with patch.object(video_join, "_verify", side_effect=ValueError("无效成片")):
            with self.assertRaisesRegex(video_join.DirectJoinError, "无效成片"):
                join(self.clips, self.output)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.folder.glob(".jimaku-join-*")))

    def test_gpu_fallback_and_no_audio_tracks(self):
        silent = probe_clip(make_part(self.folder / "silent.mp4", "red", audio=False))
        with patch.object(video_join, "_nvenc_available", return_value=False) as nvenc:
            result = join_videos([silent, silent], self.output.with_suffix(".mkv"),
                                 transcode=True, gpu=True, progress=lambda *_: None)
        nvenc.assert_called_once()
        self.assertFalse(probe_clip(result).audio)

    def test_multiple_audio_tracks_and_extra_subtitles(self):
        sub = self.folder / "sub.srt"
        sub.write_text("1\n00:00:00,000 --> 00:00:00,700\n测试\n", encoding="utf-8")
        part = self.folder / "tracks.mkv"
        ffmpeg("-i", self.red, "-i", sub, "-map", "0:v", "-map", "0:a", "-map", "0:a",
               "-map", "1:s", "-c", "copy", part)
        clip = probe_clip(part)
        self.assertTrue(clip.extra_tracks)
        self.assertEqual(clip.audio, ("aac", "aac"))
        result = join([clip, clip], self.output.with_suffix(".mkv"))
        self.assertEqual(probe_clip(result).audio, clip.audio)

    def test_large_timestamp_reset_fails_without_publication(self):
        warning = "[aost#0:1/copy @ 0] [warning] Non-monotonic DTS; previous: 48000, current: 1000"
        with patch.object(video_join, "start_process") as spawn:
            spawn.return_value.stdout.__iter__.return_value = iter([warning])
            with self.assertRaisesRegex(video_join.DirectJoinError, "时间戳"):
                join(self.clips, self.output)
        self.assertFalse(self.output.exists())

    def test_transcode_keeps_av_sync_when_audio_exceeds_video(self):
        longer_audio = self.folder / "audio_longer.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=c=red:s=320x240:r=25:d=1.0",
               "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=1.6",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", longer_audio)
        part2 = self.folder / "part2_blue.mp4"
        ffmpeg("-f", "lavfi", "-i", "color=c=blue:s=480x270:r=25:d=1.0",
               "-f", "lavfi", "-i", "sine=f=880:r=48000:d=1.0",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", part2)
        result = join([probe_clip(longer_audio), probe_clip(part2)], self.output, True)
        self.assertGreater(frame(result, 1.4)[0], 200)
        self.assertLess(frame(result, 1.4)[2], 30)
        early_audio = ffmpeg("-ss", "1.4", "-i", result, "-t", "0.1", "-ac", "1", "-ar", "8000", "-f", "u8", "-")
        self.assertLessEqual(max(abs(b - 128) for b in early_audio), 2)
        self.assertGreater(frame(result, 1.8)[2], 200)
        late_audio = ffmpeg("-ss", "1.8", "-i", result, "-t", "0.1", "-ac", "1", "-ar", "8000", "-f", "u8", "-")
        self.assertGreater(max(abs(b - 128) for b in late_audio), 5)

    def test_he_aac_priming_and_warning_mentioning_error_in_filename_are_tolerated(self):
        lines = [
            "[mov @ 0] [warning] Opening '[error] part1.mp4'",
            "[aost#0:1/copy @ 0] [warning] Non-monotonic DTS; previous: 48000, current: 45952",
        ]
        with patch.object(video_join, "start_process") as spawn:
            spawn.return_value.stdout.__iter__.return_value = iter(lines)
            spawn.return_value.wait.return_value = 0
            spawn.return_value.poll.return_value = 0
            video_join._render(["-c", "copy"], self.output, self.clips, "ok", lambda *_: None, transcode=False)
        with patch.object(video_join, "start_process") as spawn:
            spawn.return_value.stdout.__iter__.return_value = iter(["[mp4 @ 0] [error] mux failed"])
            spawn.return_value.poll.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "mux failed"):
                video_join._render(["-c", "copy"], self.output, self.clips, "ok", lambda *_: None, transcode=False)

    def test_probe_skips_attached_pic_before_main_video_for_fps(self):
        cover = self.folder / "cover.png"
        ffmpeg("-f", "lavfi", "-i", "color=c=yellow:s=64x64:d=1", "-frames:v", "1", cover)
        with_cover = self.folder / "cover_first.mp4"
        ffmpeg("-i", cover, "-i", self.red, "-map", "0:v", "-map", "1:v", "-map", "1:a",
               "-c:v:0", "png", "-disposition:v:0", "attached_pic", "-c:v:1", "copy", "-c:a", "copy", with_cover)
        clip = probe_clip(with_cover)
        self.assertAlmostEqual(clip.fps, 25.0, delta=0.01)
        self.assertEqual((clip.width, clip.height), (320, 240))


@unittest.skipUnless(FFMPEG.is_file(), "requires bundled FFmpeg")
class JoinPageTests(IsolatedQtTestCase):
    def setUp(self):
        super().setUp()
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = [make_part(self.folder / f"旅行_Part{i}.mp4", color)
                      for i, color in ((10, "red"), (2, "blue"))]
        self.page = VideoJoinInterface()
        self._widgets.append(self.page)
        self.page.setAttribute(Qt.WA_DontShowOnScreen)
        self.page.resize(650, 610)
        self.page.show()
        self.app.processEvents()

    def test_short_page_keeps_errors_progress_and_result_visible_without_scrolling(self):
        page = self.page
        page.resize(651, 401)
        page.add_files(self.paths)
        wait_for(page.start_button.isEnabled)
        output = page.output.text()
        page.output.setText("invalid")
        page.start_button.click()
        self.app.processEvents()
        self.assertFalse(page.task_error.message.visibleRegion().isEmpty())
        page.output.setText(output)
        page.start_button.click()
        wait_for(lambda: not page.is_processing)
        self.app.processEvents()
        self.assertTrue(page.result_path, page.task_error._error)
        for control in (page.start_button, page.task_progress.percent_label,
                        page.open_button, page.transcribe_button):
            self.assertTrue(control.visibleRegion().contains(control.rect()), control.objectName())

    def test_drop_sort_reorder_join_and_load_result(self):
        page = self.page
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(p)) for p in self.paths])
        enter = QDragEnterEvent(QPoint(20, 40), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
        drop = QDropEvent(QPoint(20, 40), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
        for event in (enter, drop):
            QApplication.sendEvent(page, event)
            self.assertTrue(event.isAccepted())
        wait_for(page.start_button.isEnabled)
        self.assertEqual(page.paths, self.paths[::-1])
        page.table.selectRow(0)
        QApplication.sendEvent(page.table, QKeyEvent(QEvent.KeyPress, Qt.Key_Down, Qt.ControlModifier))
        self.assertEqual(page.paths, self.paths)
        page.sort_button.click()
        self.assertEqual(page.paths, self.paths[::-1])
        self.assertEqual(page.table.item(0, 1).text(), self.paths[1].name)
        self.assertIn("00:00:02", page.total.text())
        self.assertIn("无需重新编码", page.mode.text())
        self.assertEqual(Path(page.output.text()), self.folder / "旅行_合并.mp4")
        page.start_button.click()
        self.assertTrue(page.is_processing)
        self.assertFalse(page.table.isEnabled())
        page.hide()
        wait_for(lambda: not page.is_processing)
        page.show()
        self.assertTrue(page.result_path, page.task_error._error)
        self.assertGreater(frame(page.result_path, .5)[2], 220)
        self.assertTrue(page.result_bar.isVisible())
        received = []
        page.transcription_requested.connect(received.append)
        page.transcribe_button.click()
        self.assertEqual(received, [str(page.result_path)])
        page.table.cellWidget(0, 4).click()
        self.assertIsNone(page.result_path)
        self.assertFalse(page.start_button.isEnabled())
        self.assertEqual(page.paths, [self.paths[0]])

    def test_external_drop_cannot_acknowledge_moving_the_source_files(self):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in self.paths])
        for target in (self.page, self.page.table):
            for event_type, handler in ((QDragEnterEvent, target.dragEnterEvent),
                                        (QDropEvent, target.dropEvent)):
                event = event_type(QPoint(20, 40), Qt.MoveAction, mime, Qt.LeftButton, Qt.ShiftModifier)
                handler(event)
                self.assertFalse(event.isAccepted())
        self.assertFalse(self.page.paths)

    def test_cancel_prompt_does_not_start_transcoding_or_write_file(self):
        page = self.page
        silent = make_part(self.folder / "silent.mp4", "red", audio=False)
        page.add_files([self.paths[0], silent])
        wait_for(page.start_button.isEnabled)
        self.assertIn("转码", page.mode.text())
        with patch("app.view.video_join_interface.QMessageBox") as dialog:
            dialog.return_value.clickedButton.return_value = None
            page.start_button.click()
            dialog.return_value.exec_.assert_called_once()
        self.assertFalse(page.is_processing)
        self.assertFalse(Path(page.output.text()).exists())

    def test_direct_failure_requires_consent_to_retry_then_completes(self):
        page = self.page
        page.add_files(self.paths)
        wait_for(page.start_button.isEnabled)
        with patch.object(video_join, "_verify", side_effect=ValueError("检查失败")):
            page.start_button.click()
            wait_for(lambda: not page.is_processing)
        self.assertEqual(page.start_button.text(), "转码重试")
        self.assertFalse(Path(page.output.text()).exists())
        with patch.object(QMessageBox, "exec_", return_value=0), patch.object(
                QMessageBox, "clickedButton", lambda box: box.buttons()[0]):
            page.start_button.click()
        self.assertTrue(page.worker.transcode)
        wait_for(lambda: not page.is_processing)
        self.assertTrue(page.result_path, page.task_error._error)
        self.assertTrue(page.result_path.is_file())

    def test_internal_drag_reorders_and_keeps_selection(self):
        page = self.page
        page.add_files(self.paths)
        wait_for(page.start_button.isEnabled)
        table = page.table
        table.selectRow(0)
        mime = table.model().mimeData(table.selectedIndexes())
        pos = QPoint(110, table.rowViewportPosition(1) + table.rowHeight(1) - 2)
        for base in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
            event_type = type("RowEvent", (base,), {"source": lambda _: table})
            event = event_type(pos, Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
            QApplication.sendEvent(table.viewport(), event)
            self.assertTrue(event.isAccepted())
        self.assertEqual(page.paths, self.paths)
        self.assertEqual(table.currentRow(), 1)

    def test_invalid_input_blocks_join_and_stale_probe_cannot_restore_cleared_rows(self):
        page = self.page
        bad = self.folder / "bad.mp4"
        bad.write_bytes(b"not video")
        page.add_files([*self.paths, bad])
        wait_for(lambda: len(page.clips) == 2 and bool(page.errors))
        self.assertFalse(page.start_button.isEnabled())
        page.table.cellWidget(page.paths.index(bad), 4).click()
        self.assertTrue(page.start_button.isEnabled())
        page.clear_button.click()
        page.add_files(self.paths)
        previous = page.probe
        page.clear_button.click()
        wait_for(lambda: previous.isFinished())
        self.app.processEvents()
        self.assertFalse(page.paths or page.clips or page.errors)
        self.assertFalse(page.start_button.isEnabled())


if __name__ == "__main__":
    unittest.main()

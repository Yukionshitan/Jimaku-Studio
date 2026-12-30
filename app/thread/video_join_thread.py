"""Cancellable workers for the standalone video joining page."""
from pathlib import Path

from PyQt5.QtCore import pyqtSignal

from app.core.utils.cancellation import check_cancelled
from app.core.utils.video_join import DirectJoinError, join_videos, probe_clip
from app.thread.cancellable_thread import CancellableThread, cancellable_run


class ClipProbeThread(CancellableThread):
    inspected = pyqtSignal(object, object, str)

    def __init__(self, paths):
        super().__init__()
        self.paths = tuple(paths)

    @cancellable_run
    def run(self):
        for path in self.paths:
            check_cancelled()
            try:
                clip = probe_clip(path)
            except Exception as exc:
                check_cancelled()
                self.inspected.emit(path, None, str(exc))
            else:
                self.inspected.emit(path, clip, "")


class VideoJoinThread(CancellableThread):
    progress = pyqtSignal(int, str)
    completed = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, clips, output, *, transcode, gpu):
        super().__init__()
        self.clips = tuple(clips)
        self.output = Path(output)
        self.transcode = transcode
        self.gpu = gpu
        self.can_retry_transcode = False

    @cancellable_run
    def run(self):
        try:
            result = join_videos(self.clips, self.output, transcode=self.transcode, gpu=self.gpu,
                                 progress=self.progress.emit)
        except DirectJoinError as exc:
            self.can_retry_transcode = True
            self.error.emit(str(exc))
            return
        self.completed.emit(str(result))

"""Lightweight QPainter waveform timeline bar with draggable start/end handles for retiming cues."""

from __future__ import annotations

from typing import Optional, Sequence

from PyQt5.QtCore import QEvent, QProcess, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFontMetrics, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from app.components.page_style import DesignTokens, _connect_theme_listener, mono_font


def _fmt_ms(ms: int) -> str:
    val = max(0, int(ms))
    secs, millis = divmod(val, 1000)
    mins, secs = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}.{millis:03d}"
    return f"{mins:02d}:{secs:02d}.{millis:03d}"


class WaveformTimelineWidget(QWidget):
    """Compact waveform strip letting reviewers drag subtitle start/end boundaries directly."""

    timing_preview = pyqtSignal(int, int)
    timing_changed = pyqtSignal(int, int)

    MIN_CUE_DURATION_MS = 100
    HANDLE_HIT_PX = 9

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._label_font = mono_font(11)
        self._label_height = max(14, QFontMetrics(self._label_font).height() + 2)
        self.setFixedHeight(max(46, self._label_height + 28))
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self._window_start_ms = 0
        self._window_end_ms = 3000
        self._min_start_ms = 0
        self._max_end_ms = 3000
        self._cue_start_ms = 500
        self._cue_end_ms = 2000
        self._peaks: list[float] = []
        self._decoder = None
        self._dying_decoders: set[QProcess] = set()
        self._media = ""
        self._pending_decode = False
        self._decoding = False
        self._loaded_window: Optional[tuple[str, int, int]] = None
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._decode_window)
        self._dragging: Optional[str] = None  # "start" | "end" | None
        self._hover_handle: Optional[str] = None
        self._active_handle: str = "start"
        self._dirty = False
        self.setToolTip(
            "拖动左右手柄可微调当前字幕起止时间；点击波形后可用 ←/→（±50ms，按住 Shift ±200ms）微调，Tab 切换起止手柄"
        )
        _connect_theme_listener(self, self.update)

    @property
    def cue_start_ms(self) -> int:
        return self._cue_start_ms

    @property
    def cue_end_ms(self) -> int:
        return self._cue_end_ms

    def set_cue(
        self,
        start_ms: int,
        end_ms: int,
        *,
        window_start_ms: Optional[int] = None,
        window_end_ms: Optional[int] = None,
        min_start_ms: Optional[int] = None,
        max_end_ms: Optional[int] = None,
        peaks: Optional[Sequence[float]] = None,
        pad_ms: int = 1500,
    ) -> None:
        self._cancel_decode()
        s = max(0, int(start_ms))
        e = max(s + 1, int(end_ms))
        w_start = max(0, s - int(pad_ms)) if window_start_ms is None else max(0, min(s, int(window_start_ms)))
        w_end = max(e + int(pad_ms), w_start + 500) if window_end_ms is None else max(e, int(window_end_ms))
        self._window_start_ms = w_start
        self._window_end_ms = w_end
        self._min_start_ms = w_start if min_start_ms is None else max(w_start, min(s, int(min_start_ms)))
        self._max_end_ms = w_end if max_end_ms is None else min(w_end, max(e, int(max_end_ms)))
        self._cue_start_ms = s
        self._cue_end_ms = e
        if peaks is not None:
            self._peaks = [max(0.0, min(1.0, float(v))) for v in peaks]
            self._loaded_window = None
        else:
            self._peaks = []
            self._loaded_window = None
        self._dragging = None
        self._dirty = False
        self.update()

    def _cancel_decode(self):
        self._debounce.stop()
        self._pending_decode = False
        self._decoding = False
        old, self._decoder = self._decoder, None
        if old is not None:
            self._dying_decoders.add(old)
            old.kill()

    def stop(self) -> None:
        """Stop timers and wait synchronously for any ffmpeg decoder subprocess to exit."""
        self._cancel_decode()
        for proc in list(self._dying_decoders):
            try:
                if proc.state() != QProcess.NotRunning:
                    proc.kill()
                    proc.waitForFinished(1000)
            except RuntimeError:
                pass
            self._dying_decoders.discard(proc)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._pending_decode and self._media and not self._peaks:
            self._pending_decode = False
            self._debounce.start(140)

    def hideEvent(self, event) -> None:
        self.stop()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)

    def request_audio_window(self, media: str):
        """Older video projects may have neither dialogue WAV nor a peak sidecar."""
        media_str = str(media or "")
        self._media = media_str
        key = (media_str, self._window_start_ms, self._window_end_ms)
        if not media_str or (self._peaks and self._loaded_window == key):
            self._pending_decode = False
            return
        if not self.isVisible():
            self._pending_decode = True
            return
        self._pending_decode = False
        self._debounce.start(140)

    def _decode_window(self):
        from app.config import BIN_PATH
        self._cancel_decode()
        if not self.isVisible():
            self._pending_decode = bool(self._media)
            return
        start = self._window_start_ms / 1000
        duration = (self._window_end_ms - self._window_start_ms) / 1000
        if not self._media or not 0 < duration <= 120:
            return
        req_key = (self._media, self._window_start_ms, self._window_end_ms)
        self._decoding = True
        self.update()
        proc = self._decoder = QProcess(self)
        proc._jimaku_window_key = req_key
        proc.finished.connect(self._finish_decode)
        proc.errorOccurred.connect(self._decode_error)
        proc.start(str(BIN_PATH / "ffmpeg.exe"), [
            "-nostdin", "-v", "error", "-ss", str(start), "-i", self._media,
            "-t", str(duration), "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
        ])

    def _decode_error(self, error):
        if error == QProcess.FailedToStart:
            self._finish_decode(-1)

    def _finish_decode(self, code, *_):
        from array import array
        from app.core.bk_asr.audio_clips import compute_waveform_peaks
        proc = self.sender()
        if proc is not None:
            self._dying_decoders.discard(proc)
            proc.deleteLater()
        if proc is not self._decoder:
            return
        self._decoder = None
        self._decoding = False
        if code == 0:
            raw = bytes(proc.readAllStandardOutput())
            if raw and len(raw) % 2 == 0:
                self._peaks = compute_waveform_peaks(array("h", raw))
                self._loaded_window = getattr(proc, "_jimaku_window_key", None)
        self.update()

    def clear_cue(self) -> None:
        self._cancel_decode()
        self._media = ""
        self._peaks = []
        self._loaded_window = None
        self._dragging = None
        self._dirty = False
        self.update()

    def _ms_to_x(self, ms: int) -> float:
        span = max(1, self._window_end_ms - self._window_start_ms)
        usable_w = max(1.0, float(self.width() - 12))
        frac = (float(ms) - self._window_start_ms) / float(span)
        return 6.0 + max(0.0, min(1.0, frac)) * usable_w

    def _x_to_ms(self, x: float) -> int:
        span = max(1, self._window_end_ms - self._window_start_ms)
        usable_w = max(1.0, float(self.width() - 12))
        frac = max(0.0, min(1.0, (float(x) - 6.0) / usable_w))
        return int(round(self._window_start_ms + frac * span))

    def _apply_drag_x(self, handle: str, x: float) -> None:
        target_ms = self._x_to_ms(x)
        min_dur = min(self.MIN_CUE_DURATION_MS, max(1, self._cue_end_ms - self._cue_start_ms))
        if handle == "start":
            lo = max(self._window_start_ms, self._min_start_ms)
            clamped = max(lo, min(target_ms, self._cue_end_ms - min_dur))
            if clamped != self._cue_start_ms:
                self._cue_start_ms = clamped
                self._dirty = True
                self.timing_preview.emit(self._cue_start_ms, self._cue_end_ms)
                self.update()
        elif handle == "end":
            hi = min(self._window_end_ms, self._max_end_ms)
            clamped = min(hi, max(target_ms, self._cue_start_ms + min_dur))
            if clamped != self._cue_end_ms:
                self._cue_end_ms = clamped
                self._dirty = True
                self.timing_preview.emit(self._cue_start_ms, self._cue_end_ms)
                self.update()

    def drag_handle_to_x(self, handle: str, x: float) -> tuple[int, int]:
        """Programmatic helper for tests and keyboard/mouse precision retiming."""
        self._apply_drag_x(handle, x)
        if self._dirty:
            self._dirty = False
            self.timing_changed.emit(self._cue_start_ms, self._cue_end_ms)
        return self._cue_start_ms, self._cue_end_ms

    def _hit_handle(self, x: float) -> Optional[str]:
        sx = self._ms_to_x(self._cue_start_ms)
        ex = self._ms_to_x(self._cue_end_ms)
        ds = abs(x - sx)
        de = abs(x - ex)
        if ds <= self.HANDLE_HIT_PX and ds <= de:
            return "start"
        if de <= self.HANDLE_HIT_PX:
            return "end"
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            handle = self._hit_handle(float(event.x()))
            if handle is not None:
                self._dragging = handle
                self._active_handle = handle
                self._dirty = False
                self.setFocus(Qt.MouseFocusReason)
                self.update()
                event.accept()
                return
            self.setFocus(Qt.MouseFocusReason)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        x = float(event.x())
        if self._dragging is not None:
            self._apply_drag_x(self._dragging, x)
            event.accept()
            return
        hit = self._hit_handle(x)
        if hit != self._hover_handle:
            self._hover_handle = hit
            self.update()
        if hit is not None:
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_handle is not None:
            self._hover_handle = None
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._dragging is not None:
            self._dragging = None
            if self._dirty:
                self._dirty = False
                self.timing_changed.emit(self._cue_start_ms, self._cue_end_ms)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def event(self, event):
        # QWidget consumes Tab for focus traversal before keyPressEvent when
        # there are sibling inputs. Leave Shift+Tab available to exit the bar.
        if (event.type() == QEvent.KeyPress and event.key() == Qt.Key_Tab
                and event.modifiers() == Qt.NoModifier):
            self.keyPressEvent(event)
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Tab and event.modifiers() == Qt.NoModifier:
            self._active_handle = "end" if self._active_handle == "start" else "start"
            self.update()
            event.accept()
            return
        if key in (Qt.Key_Left, Qt.Key_Right):
            step = 200 if (event.modifiers() & Qt.ShiftModifier) else 50
            delta = -step if key == Qt.Key_Left else step
            min_dur = min(self.MIN_CUE_DURATION_MS, max(1, self._cue_end_ms - self._cue_start_ms))
            changed = False
            if self._active_handle == "start":
                lo = max(self._window_start_ms, self._min_start_ms)
                clamped = max(lo, min(self._cue_start_ms + delta, self._cue_end_ms - min_dur))
                if clamped != self._cue_start_ms:
                    self._cue_start_ms = clamped
                    changed = True
            else:
                hi = min(self._window_end_ms, self._max_end_ms)
                clamped = min(hi, max(self._cue_end_ms + delta, self._cue_start_ms + min_dur))
                if clamped != self._cue_end_ms:
                    self._cue_end_ms = clamped
                    changed = True
            if changed:
                self.timing_preview.emit(self._cue_start_ms, self._cue_end_ms)
                self.timing_changed.emit(self._cue_start_ms, self._cue_end_ms)
                self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w = max(1, self.width())
        h = max(1, self.height())
        dark = DesignTokens.is_dark()
        accent = DesignTokens.accent()
        wave_top = self._label_height + 2
        wave_h = max(12, h - wave_top - 4)
        mid_y = wave_top + wave_h / 2.0

        # Theme-adaptive rounded background track
        track_bg = QColor(28, 31, 38) if dark else QColor(244, 246, 249)
        track_border = DesignTokens.border_strong() if self.hasFocus() else DesignTokens.border_subtle()
        painter.setBrush(track_bg)
        painter.setPen(QPen(track_border, 1))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6.0, 6.0)

        # Highlighted active cue span
        sx = self._ms_to_x(self._cue_start_ms)
        ex = self._ms_to_x(self._cue_end_ms)
        span_fill = QColor(accent)
        span_fill.setAlpha(58 if dark else 44)
        painter.setPen(Qt.NoPen)
        painter.setBrush(span_fill)
        painter.drawRect(QRectF(sx, wave_top, max(2.0, ex - sx), wave_h))

        # Waveform amplitude bars
        painter.setRenderHint(QPainter.Antialiasing, False)
        if self._peaks:
            usable_w = max(1.0, float(w - 12))
            count = len(self._peaks)
            step = usable_w / count
            bar_w = max(1.0, step * 0.72)
            active_bar = QColor(accent)
            active_bar.setAlpha(220 if dark else 205)
            muted_bar = QColor(148, 163, 184, 120 if dark else 145)
            for idx, amp in enumerate(self._peaks):
                bx = 6.0 + idx * step
                bh = max(2.0, amp * (wave_h - 4.0))
                inside = sx <= bx <= ex
                painter.fillRect(
                    QRectF(bx, mid_y - bh / 2.0, bar_w, bh),
                    active_bar if inside else muted_bar,
                )
        else:
            baseline = QColor(255, 255, 255, 42) if dark else QColor(180, 190, 204)
            painter.setPen(QPen(baseline, 1, Qt.DashLine if self._decoding else Qt.SolidLine))
            painter.drawLine(6, int(mid_y), w - 6, int(mid_y))

        # Draggable start/end handles with hover/drag emphasis
        painter.setRenderHint(QPainter.Antialiasing, True)
        for name, hx in (("start", sx), ("end", ex)):
            emphasized = self._dragging == name or self._hover_handle == name or (
                self.hasFocus() and self._active_handle == name
            )
            handle_col = DesignTokens.accent_text() if emphasized else accent
            painter.setPen(QPen(handle_col, 3 if emphasized else 2))
            painter.drawLine(int(round(hx)), wave_top, int(round(hx)), h - 4)
            painter.setPen(Qt.NoPen)
            painter.setBrush(handle_col)
            grip_w = 6.0 if emphasized else 4.0
            painter.drawRoundedRect(QRectF(hx - grip_w / 2.0, wave_top - 1.0, grip_w, 5.0), 1.5, 1.5)

        # Compact timestamp header using DPI-safe metrics
        painter.setFont(self._label_font)
        painter.setPen(DesignTokens.text_secondary())
        dur_s = max(0.0, (self._cue_end_ms - self._cue_start_ms) / 1000.0)
        suffix = " · 解码波形…" if self._decoding else ""
        label = f"{_fmt_ms(self._cue_start_ms)} → {_fmt_ms(self._cue_end_ms)}（{dur_s:.2f}s）{suffix}"
        painter.drawText(QRectF(8.0, 2.0, max(1.0, w - 16.0), float(self._label_height)), Qt.AlignVCenter | Qt.AlignLeft, label)
        painter.end()

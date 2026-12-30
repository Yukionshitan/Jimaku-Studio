"""One queue's Gemini day limit. Never sleep on the scheduler or GUI thread."""
import re
import threading
import time

RESET_BUFFER = 5 * 60
RESET_GRACE = 15 * 60
PROBE_DELAYS = (3 * 60, 5 * 60)


def is_daily_quota(error, *, gemini_endpoint):
    # OpenAI-compatible Gemini endpoints can return a list of Google RPC
    # details, an error dict or just a string. Never log the provider payload.
    body = getattr(error, "body", None)
    text = f"{body or ''} {error}".lower()
    if not gemini_endpoint and "generativelanguage.googleapis.com" not in text:
        return False
    # A model without an allocation will never recover at midnight.
    if re.search(r"""\b(?:limit|quotavalue)["']?\s*[:=]\s*["']?0(?:\.0+)?(?!\w|\.\d)""", text):
        return False
    return bool(re.search(r"(?:requests?|tokens?|quota)[\w-]*?per[ _-]?day|"
                          r"(?:requests?|tokens?) per day\b|\bperday\b", text))


def next_pacific_midnight(now):
    # Windows embedded Python has no tzdata. Qt uses the OS time zone rules.
    from PyQt5.QtCore import QDateTime, QTime, QTimeZone

    pacific = QTimeZone(b"America/Los_Angeles")
    if not pacific.isValid():
        raise RuntimeError("无法确定 Gemini 日额度重置时间，请检查系统时区数据")
    date = QDateTime.fromSecsSinceEpoch(int(now), pacific).date()
    return QDateTime(date.addDays(1), QTime(0, 0), pacific).toSecsSinceEpoch()


class BatchDailyQuota:
    def __init__(self, on_pause):
        self._lock = threading.Lock()
        self._on_pause = on_pause
        self.resume_at = 0
        self._first_probe = 0
        self._probes = 0
        self.probe_in_flight = False

    def remaining(self):
        return max(0, self.resume_at - time.time())

    def try_admit(self):
        """Return None to wait, True for the single reset probe, False for normal traffic."""
        with self._lock:
            if self.probe_in_flight or self.remaining():
                return None
            self.probe_in_flight = bool(self.resume_at)
            return self.probe_in_flight

    def finish_probe(self, success):
        with self._lock:
            if success and not self.remaining():
                self.resume_at = 0
            self.probe_in_flight = False

    def pause(self):
        with self._lock:
            now = time.time()
            if now < self.resume_at:
                return
            # Derive the window from Pacific time even when a new queue starts
            # just after 00:05 or a pre-reset request returns late.
            first = next_pacific_midnight(now - RESET_BUFFER - RESET_GRACE) + RESET_BUFFER
            if self._first_probe != first:
                self._first_probe = first
                self._probes = 0
            if now < first:
                self.resume_at = first
            elif self._probes < len(PROBE_DELAYS):
                self.resume_at = now + PROBE_DELAYS[self._probes]
                self._probes += 1
            else:
                self.resume_at = next_pacific_midnight(now) + RESET_BUFFER
        self._on_pause()

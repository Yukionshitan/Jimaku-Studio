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

    def remaining(self):
        return max(0, self.resume_at - time.time())

    def pause(self):
        with self._lock:
            now = time.time()
            if now < self.resume_at:
                return
            if (self._first_probe and 0 <= now - self._first_probe < RESET_GRACE
                    and self._probes < len(PROBE_DELAYS)):
                self.resume_at = now + PROBE_DELAYS[self._probes]
                self._probes += 1
            else:
                # From 00:00 through 00:04 PT use today's buffered deadline.
                self._first_probe = next_pacific_midnight(now - RESET_BUFFER) + RESET_BUFFER
                self._probes = 0
                self.resume_at = self._first_probe
        self._on_pause()

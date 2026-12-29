import sys
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from app.core.subtitle_processor.daily_quota import BatchDailyQuota, is_daily_quota, next_pacific_midnight
from app.core.subtitle_processor.rate_limit import LLMRequestRunner, RateLimitRegistry
from app.core.utils.cancellation import CancellationToken, cancellation_scope


class DailyQuotaTests(unittest.TestCase):
    def test_midnight_before_and_after_dst_changes(self):
        def utc(month, day, hour):
            return datetime(2026, month, day, hour, tzinfo=timezone.utc).timestamp()

        for start, end in [(utc(1, 1, 7), utc(1, 1, 8)), (utc(7, 1, 8), utc(7, 2, 7)),
                           (utc(3, 8, 8), utc(3, 9, 7)), (utc(11, 1, 7), utc(11, 2, 8))]:
            self.assertEqual(next_pacific_midnight(start), end)

    def test_per_minute_and_non_gemini_quota_do_not_pause_the_queue(self):
        for detail in ("GenerateRequestsPerMinutePerProject", "RESOURCE_EXHAUSTED", "quota exceeded"):
            self.assertFalse(is_daily_quota(RuntimeError(detail), gemini_endpoint=True))
        error = RuntimeError("quota exhausted")
        error.body = {"details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}
        self.assertFalse(is_daily_quota(error, gemini_endpoint=False))
        self.assertTrue(is_daily_quota(error, gemini_endpoint=True))
        error.body = {"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests_per_day"}
        self.assertTrue(is_daily_quota(error, gemini_endpoint=False))
        for payload in ("limit: 0, model: test", "limit: 0.", {"quotaValue": "0"}, {"limit": 0.0}):
            self.assertFalse(is_daily_quota(RuntimeError(f"RequestsPerDay {payload}"), gemini_endpoint=True))
        self.assertTrue(is_daily_quota(RuntimeError("RequestsPerDay limit: 10"), gemini_endpoint=True))
        self.assertTrue(is_daily_quota(RuntimeError("RequestsPerDay limit: 0.5"), gemini_endpoint=True))

    def test_midnight_buffer_two_short_retries_then_next_day_across_dst(self):
        midnight = datetime(2026, 3, 8, 8, tzinfo=timezone.utc).timestamp()
        notify = Mock()
        gate = BatchDailyQuota(notify)
        with patch("app.core.subtitle_processor.daily_quota.time.time") as now:
            for start, end in [(-1, 300), (1, 300), (300, 480), (480, 780), (780, 23 * 3600 + 300)]:
                now.return_value = midnight + start
                gate.pause()
                gate.pause()  # Concurrent failures share the deadline and retry count.
                self.assertEqual(gate.resume_at, midnight + end)
            self.assertEqual(notify.call_count, 4)
            fresh = BatchDailyQuota(notify)
            now.return_value = midnight + 1
            fresh.pause()
            self.assertEqual(fresh.resume_at, midnight + 300)
            now.return_value = midnight + 1201
            fresh.pause()
            self.assertEqual(fresh.resume_at, midnight + 23 * 3600 + 300)

    def test_translation_captures_only_batch_gate_and_replays_without_budget_or_permit(self):
        bucket = RateLimitRegistry.get_bucket("https://generativelanguage.googleapis.com/v1beta/openai", "offline-test")
        stop = threading.Event()
        def make_runner():
            return LLMRequestRunner(bucket, stop, Mock(), stage="translate", cancel_message="取消")

        self.assertIsNone(make_runner().batch_quota)
        token = CancellationToken()
        gate = token.batch_quota = Mock()
        gate.remaining.return_value = 0
        with cancellation_scope(token):
            runner = make_runner()
        runner.on_retry = Mock()
        error = RuntimeError("GenerateRequestsPerDayPerProject")
        error.status_code = 429
        send = Mock(side_effect=[error, "ok"])
        def pause():
            gate.remaining.return_value = 0.1
        gate.pause.side_effect = pause
        def resume(delay):
            self.assertEqual(bucket.in_flight, 0)
            self.assertIn("暂停网络任务", runner.on_retry.call_args.args[0])
            gate.remaining.return_value = 0
        stop.wait = Mock(side_effect=resume)
        self.assertEqual(runner.invoke(send, max_rate_limit_retries=0), "ok")
        self.assertEqual(send.call_count, 2)
        gate.pause.assert_called_once()
        self.assertIn("正在重试", runner.on_retry.call_args.args[0])
        self.assertEqual(bucket.in_flight, 0)

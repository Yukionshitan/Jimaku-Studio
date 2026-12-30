import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
import httpx
from openai import OpenAI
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

    def test_restart_or_late_first_error_inside_reset_window_uses_short_backoff(self):
        midnight = datetime(2026, 7, 2, 7, tzinfo=timezone.utc).timestamp()
        gate = BatchDailyQuota(Mock())
        with patch("app.core.subtitle_processor.daily_quota.time.time") as now:
            for start, expected in [(301, 481), (481, 781), (781, 86400 + 300)]:
                now.return_value = midnight + start
                gate.pause()
                self.assertEqual(gate.resume_at, midnight + expected)

    def test_only_one_request_probes_recovery_and_waiters_can_be_cancelled(self):
        token = CancellationToken()
        gate = token.batch_quota = BatchDailyQuota(Mock())
        gate.resume_at = 1
        bucket = RateLimitRegistry.get_bucket("https://generativelanguage.googleapis.com", "parallel-test")
        with cancellation_scope(token):
            probe, waiter, cancelled = [
                LLMRequestRunner(bucket, threading.Event(), Mock(), stage="translate", cancel_message="取消")
                for _ in range(3)
            ]
        started = threading.Event()
        release = threading.Event()
        other_sent = threading.Event()

        def first():
            started.set()
            self.assertTrue(release.wait(4))
            return "recovered"

        with ThreadPoolExecutor(max_workers=3) as pool:
            result = pool.submit(probe.invoke, first)
            try:
                self.assertTrue(started.wait(2))
                second = pool.submit(waiter.invoke, other_sent.set)
                stopped = pool.submit(cancelled.invoke, other_sent.set)
                self.assertFalse(other_sent.wait(.25))
                self.assertEqual(bucket.in_flight, 1)
                cancelled.stop_event.set()
                with self.assertRaisesRegex(RuntimeError, "取消"):
                    stopped.result(timeout=2)
            finally:
                release.set()
            self.assertEqual(result.result(timeout=2), "recovered")
            second.result(timeout=2)
        self.assertTrue(other_sent.is_set())
        self.assertEqual((gate.resume_at, bucket.in_flight), (0, 0))

    def test_translation_captures_only_batch_gate_and_replays_without_budget_or_permit(self):
        endpoint = "https://generativelanguage.googleapis.com/v1beta/openai"
        bucket = RateLimitRegistry.get_bucket(endpoint, "offline-test")
        stop = threading.Event()

        def make_runner():
            return LLMRequestRunner(bucket, stop, Mock(), stage="translate", cancel_message="取消")

        self.assertIsNone(make_runner().batch_quota)
        token = CancellationToken()
        notify = Mock()
        gate = token.batch_quota = BatchDailyQuota(notify)
        with cancellation_scope(token):
            runner = make_runner()
        runner.on_retry = Mock()
        midnight = datetime(2026, 1, 1, 8, tzinfo=timezone.utc).timestamp()
        clock = self.enterContext(patch("app.core.subtitle_processor.daily_quota.time"))
        clock.time.return_value = midnight - 1
        attempts = []

        def respond(request):
            attempts.append((clock.time() - midnight, request.content))
            if len(attempts) <= 3:
                return httpx.Response(429, json={"error": {
                    "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                    "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                                 "quotaValue": "20"}]}],
                }})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        client = self.enterContext(OpenAI(
            base_url=endpoint, api_key="offline-test", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ))

        def resume(delay):
            self.assertEqual(bucket.in_flight, 0)
            self.assertIn("暂停网络任务", runner.on_retry.call_args.args[0])
            self.assertGreater(gate.resume_at, clock.time())
            clock.time.return_value = gate.resume_at

        stop.wait = Mock(side_effect=resume)
        result = runner.invoke(lambda: client.chat.completions.create(
            model="test", messages=[{"role": "user", "content": "test"}],
        ), max_rate_limit_retries=0)
        self.assertEqual(result.choices[0].message.content, "ok")
        self.assertEqual([offset for offset, _ in attempts], [-1, 300, 480, 780])
        self.assertEqual(len({body for _, body in attempts}), 1)
        self.assertEqual(notify.call_count, 3)
        self.assertIn("正在重试", runner.on_retry.call_args.args[0])
        self.assertEqual((bucket.in_flight, gate.resume_at), (0, 0))

    def test_parent_batch_cancellation_interrupts_the_daily_wait(self):
        token = CancellationToken()
        token.batch_quota = BatchDailyQuota(Mock())
        token.batch_quota.pause()
        stop = threading.Event()
        def cancel(_):
            self.assertFalse(token.event.is_set(), "queue cancellation must interrupt the first wait")
            token.cancel()

        stop.wait = Mock(side_effect=cancel)
        with cancellation_scope(token):
            runner = LLMRequestRunner(Mock(), stop, Mock(), stage="translate", cancel_message="取消")
        with self.assertRaisesRegex(RuntimeError, "取消"):
            runner.invoke(Mock())
        stop.wait.assert_called_once()
        runner.bucket.acquire.assert_not_called()

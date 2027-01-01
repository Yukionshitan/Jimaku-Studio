"""Unit tests for M3 stage timing telemetry and read-only log performance reporting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import tempfile
import unittest

import isolated_app_data  # noqa: F401

from app.core.utils.performance import collect_stage_timings, measure_stage
from scripts.report_pipeline_perf import parse_perf_log_text, render_perf_markdown


class TestPipelinePerformanceTelemetry(unittest.TestCase):
    def test_stage_timing_collector_captures_measure_stage_without_leaking_state(self):
        logger = logging.getLogger("test_pipeline_perf")
        with collect_stage_timings() as collector:
            with measure_stage(logger, "audio_extract") as d1:
                d1["codec"] = "pcm_s16le"
            with measure_stage(logger, "translation") as d2:
                d2["skipped_rows"] = 0
            try:
                with measure_stage(logger, "qwen_relisten"):
                    raise RuntimeError("boom")
            except RuntimeError:
                pass

        summary = collector.summary()
        self.assertEqual(summary["stage_count"], 3)
        self.assertEqual(set(summary["by_stage_seconds"]), {"audio_extract", "translation", "qwen_relisten"})
        self.assertEqual(summary["failed_stages"], ["qwen_relisten"])
        self.assertEqual(summary["stages"][0]["codec"], "pcm_s16le")
        self.assertTrue(summary["stages"][1]["success"])
        self.assertFalse(summary["stages"][2]["success"])

    def test_parent_totals_and_old_quick_listen_are_counted_once(self):
        logger = logging.getLogger("test_pipeline_perf")
        with collect_stage_timings() as collector:
            with measure_stage(logger, "outer"):
                with measure_stage(logger, "inner"):
                    pass
        self.assertEqual(collector.records()[0]["parent_stage"], "outer")
        self.assertEqual(collector.summary()["total_seconds"], collector.records()[1]["seconds"])
        text = '\n'.join([
            '阶段耗时 {"stage":"dialogue_convert_stereo","seconds":1.441}',
            '阶段耗时 {"stage":"dialogue_separation_worker","seconds":384.039}',
            '阶段耗时 {"stage":"dialogue_convert_validate_publish","seconds":0.793}',
            '阶段耗时 {"stage":"audio_extraction","seconds":389.033}',
            '阶段耗时 {"stage":"transcription","seconds":305.633}',
            '阶段耗时 {"stage":"translation","seconds":868.959}',
            '重听统计 targets=116 clips=116 qwen_inputs=116 qwen=48.10s',
        ])
        report = parse_perf_log_text(text)
        self.assertAlmostEqual(report["total_stage_seconds"], 1611.725)
        self.assertEqual(report["stages"]["dialogue_separation_worker"]["share"], 0)
        current = parse_perf_log_text('\n'.join([
            '阶段耗时 {"stage":"foo","parent_stage":"outer","seconds":3}',
            '阶段耗时 {"stage":"outer","parent_stage":null,"seconds":5}',
            '阶段耗时 {"stage":"qwen_relisten","parent_stage":null,"seconds":2}',
            '重听统计 targets=1 qwen_inputs=1 qwen=2.00s stage_recorded=1',
        ]))
        self.assertEqual(current["total_stage_seconds"], 7)

    def test_report_pipeline_perf_parses_stages_and_tristate_translation_metrics_readonly(self):
        sample_log = "\n".join([
            '2026-12-31 12:00:00 - vocal_separator - INFO - 阶段耗时 {"stage": "dialogue_separation_worker", "seconds": 389.0, "success": true, "outcome": "complete"}',
            '2026-12-31 12:05:00 - faster_whisper - INFO - 阶段耗时 {"stage": "asr_main", "seconds": 306.0, "success": true, "outcome": "complete"}',
            '2026-12-31 12:19:00 - subtitle_translator - INFO - 翻译请求指标 {"total_requests": 41, "batch_requests": 36, "l3_review_requests": 5, "bisect_splits": 1, "rate_limit_retries": 0, "transient_retries": 2, "request_timeouts": 0, "prompt_tokens": 20000, "cached_prompt_tokens": 0, "completion_tokens": 8000, "prompt_cache_reported_requests": 0, "prompt_cache_unreported_requests": 41, "prompt_cache_hit_requests": 0, "prompt_cache_miss_requests": 0, "elapsed_seconds": 210.5}',
            '2026-12-31 12:19:00 - subtitle_pipeline_runner - INFO - 阶段耗时 {"stage": "translation", "seconds": 210.5, "success": true, "outcome": "complete"}',
        ])
        report = parse_perf_log_text(sample_log)
        self.assertEqual(report["stage_event_count"], 3)
        self.assertAlmostEqual(report["total_stage_seconds"], 905.5, places=2)
        self.assertEqual(report["stages"]["dialogue_separation_worker"]["total_seconds"], 389.0)
        self.assertEqual(report["translation"]["batch_requests"], 36)
        self.assertEqual(report["translation"]["l3_review_requests"], 5)
        self.assertEqual(report["translation"]["prompt_cache_status"], "unreported")
        self.assertEqual(report["translation"]["prompt_cache_unreported_requests"], 41)

        md = render_perf_markdown(report)
        self.assertIn("dialogue_separation_worker", md)
        self.assertIn("unreported", md)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for pipeline audit fixes across CLI, review, waveform, MOSS, and workflow modes."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase

from app.common.config import cfg
from app.components.waveform_timeline import WaveformTimelineWidget
from app.core.bk_asr.moss_gpu_worker import parse_moss_output, stitch_moss_chunks
from app.core.bk_asr.row_retranscriber import RowRetranscribeResult
from app.core.entities import (
    TranscribeModelEnum,
    TranslatorServiceEnum,
    VOCAL_SEPARATION_FULL,
    VOCAL_SEPARATION_RAW,
)
from app.core.subtitle_processor.export_hallucinations import VerificationPending, pending_hallucinations
from app.core.subtitle_processor.local_cli import (
    LocalCLIQuotaError,
    LocalCLITransientError,
    LocalCLITranslationClient,
    build_local_cli_url,
    parse_local_cli_url,
)
from app.core.subtitle_processor.local_cli.drivers import AgyCLIDriver, CodexCLIDriver, classify_cli_failure
from app.core.subtitle_processor.rate_limit import extract_cached_prompt_tokens_optional
from app.core.subtitle_processor.review_assistant import _is_unconfigured_or_public_aux_llm
from app.core.subtitle_processor.review_policy import (
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    PRIORITY_HIGH,
    PRIORITY_MEDIUM,
    TIER_MUST_FIX,
    ReviewQueueItem,
    classify_review_tier,
)
from app.core.subtitle_processor.semantic_review import _recheck_batches
from app.core.subtitle_processor.translation_alignment import L3_PENDING_REVIEW_NOTE
from app.core.workflow_modes import WORKFLOW_MODE_CUSTOM, WORKFLOW_MODE_FAST, detect_active_workflow_mode
from app.core.entities import SubtitleConfig
from app.view.subtitle_review_interface import SubtitleReviewInterface
from tests.test_review_recovery import weak_rows


class PipelineAuditRegressionTests(IsolatedQtTestCase):
    def test_cli_stream_errors_not_swallowed_and_transient_rate_limit_is_retryable(self):
        # 1. Agy error result carrying response text must surface err_msg without polluting result_text.
        err_stream = json.dumps({
            "event": "result",
            "result": {
                "status": "ERROR",
                "is_error": True,
                "response": "RESOURCE_EXHAUSTED: quota resets in 2h",
            },
        })
        text, _pt, _ct, _cached, err = AgyCLIDriver._parse_output(err_stream, "")
        self.assertEqual(text, "")
        self.assertIn("RESOURCE_EXHAUSTED", err)

        # 2. Codex error following a prior agent_message still yields err_msg.
        codex_stream = "\n".join([
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": '{"partial": 1}'}}),
            json.dumps({"type": "turn.failed", "error": {"message": "too many requests"}}),
        ])
        c_text, _pt, _ct, _cached, c_err = CodexCLIDriver._parse_output(codex_stream, "") if False else CodexCLIDriver._parse_output(codex_stream)
        self.assertTrue(c_text)
        self.assertIn("too many requests", c_err)

        # 3. Transient rate limit classifies as retryable 429; hard quota stays LocalCLIQuotaError.
        transient = classify_cli_failure("codex", 1, "", "HTTP 429: too many requests")
        self.assertIsInstance(transient, LocalCLITransientError)
        self.assertEqual(transient.status_code, 429)

        quota = classify_cli_failure("agy", 1, "", "RESOURCE_EXHAUSTED: daily limit reached")
        self.assertIsInstance(quota, LocalCLIQuotaError)

    def test_local_cli_client_respects_shorter_timeout_and_external_stop_event(self):
        url = build_local_cli_url("codex")
        client = LocalCLITranslationClient(base_url=url, timeout=180.0)
        captured = {}

        def fake_complete(messages, *, model="", timeout=180.0, response_format=None, stop_event=None):
            captured["timeout"] = timeout
            captured["stop_set"] = stop_event.is_set() if stop_event is not None else False
            return NS(
                content='{"ok": true}',
                finish_reason="stop",
                prompt_tokens=1,
                completion_tokens=1,
                cached_prompt_tokens=None,
                model="codex",
                elapsed_seconds=0.1,
            )

        client._driver.complete = fake_complete
        ext_stop = threading.Event()
        client.bind_stop_event(ext_stop)
        client.chat.completions.create(messages=[{"role": "user", "content": "hi"}], timeout=25.0)
        self.assertEqual(captured["timeout"], 25.0)
        self.assertFalse(captured["stop_set"])

        ext_stop.set()
        with self.assertRaises(RuntimeError):
            client.chat.completions.create(messages=[{"role": "user", "content": "hi"}], timeout=25.0)

    def test_aux_llm_allows_implicit_model_for_local_cli_under_non_openai_translator(self):
        cli_cfg = SubtitleConfig(
            translator_service=TranslatorServiceEnum.GOOGLE,
            base_url="local-cli://codex",
            llm_model="",
        )
        self.assertFalse(_is_unconfigured_or_public_aux_llm(cli_cfg))

    def test_cached_prompt_tokens_does_not_short_circuit_on_zero_details(self):
        usage = {
            "prompt_tokens_details": {"cached_tokens": 0},
            "prompt_cache_hit_tokens": 640,
        }
        self.assertEqual(extract_cached_prompt_tokens_optional(usage), 640)

    def test_translation_only_user_edit_does_not_weaken_export_hallucination_run(self):
        rows, queue, cache = weak_rows()
        rows["2"]["edit_origin"] = "user_edited"
        rows["2"]["original_asr_text"] = rows["2"]["original_subtitle"]
        rows["2"]["translated_subtitle"] = "人工改了中文译文"
        risks = pending_hallucinations(rows, queue, load_readings=lambda: cache)
        self.assertEqual(len(risks), 3)

    def test_classify_review_tier_flags_real_delivery_blockers_as_must_fix(self):
        tr_fail = ReviewQueueItem(
            item_id="tr-fail:s1", source="translation", category=CATEGORY_TRANSLATION,
            priority=PRIORITY_HIGH, title="第 1 行 · 翻译失败", plain_reason="网络失败",
            start_ms=0, end_ms=1000,
        )
        tr_stale = ReviewQueueItem(
            item_id="tr-note:s2", source="translation", category=CATEGORY_TRANSLATION,
            priority=PRIORITY_MEDIUM, title="第 2 行 · 需复核译文",
            plain_reason="原文已修改，与生成当前译文所依据的原文不一致",
            start_ms=1000, end_ms=2000,
        )
        l3_pending = ReviewQueueItem(
            item_id="tr-note:s3", source="translation", category=CATEGORY_TRANSLATION,
            priority=PRIORITY_HIGH, title="第 3 行 · 需复核译文",
            plain_reason=L3_PENDING_REVIEW_NOTE,
            start_ms=2000, end_ms=3000,
        )
        region = ReviewQueueItem(
            item_id="verifier:region-1", source="verifier", category=CATEGORY_RECOGNITION,
            priority=PRIORITY_HIGH, title="核验未决 · 整段试听（3 行）",
            plain_reason="复转写未决", start_ms=3000, end_ms=6000,
            region_members=[("s4", 3)],
        )
        for item in (tr_fail, tr_stale, l3_pending, region):
            self.assertEqual(classify_review_tier(item), TIER_MUST_FIX, item.item_id)

    def test_semantic_recheck_batches_uses_union_budget_for_contiguous_runs(self):
        lines = [[i + 1, 1000, f"原文{i}", f"译文{i}"] for i in range(250)]
        contiguous = list(range(150))
        batches = list(_recheck_batches(lines, contiguous))
        # Union windowing should pack ~90+ contiguous rows per batch, not cap at 14.
        self.assertLessEqual(len(batches), 3)
        self.assertEqual(batches[0][0], 0)
        self.assertEqual(batches[-1][1], len(contiguous))

    def test_moss_stitch_preserves_same_chunk_substring_dialogue_and_native_eof_clamping(self):
        same_chunk = [(0.0, 20.0, [
            {"start": 1.0, "end": 1.5, "text": "はい", "speaker": "S01", "words": []},
            {"start": 1.7, "end": 3.0, "text": "はい、わかりました", "speaker": "S02", "words": []},
        ])]
        stitched = stitch_moss_chunks(same_chunk)
        self.assertEqual([s["text"] for s in stitched], ["はい", "はい、わかりました"])

        # Native trailing cue slightly past chunk duration should clamp cleanly instead of failing.
        raw = "[0.50][S01]こんにちは[1.50][2.00][S01]ありがとう[2.10]"
        parsed = parse_moss_output(raw, chunk_duration_sec=2.0, language="ja")
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["text"], "こんにちは")

    def test_row_retranscribe_result_preserves_acoustic_backend_on_multipass_conversion(self):
        row_res = RowRetranscribeResult(
            row_index=0, row_key="1", start_ms=0, end_ms=1000,
            current_text="テスト", whisper_text="テスト", qwen_text="テスト",
            decode_succeeded=True, acoustic_backend="qwen3_1.7b_gpu",
        )
        mp = row_res.to_multipass_result()
        self.assertEqual(mp.acoustic_backend, "qwen3_1.7b_gpu")

    def test_waveform_short_cue_preserves_end_on_start_drag_and_clears_on_none(self):
        widget = WaveformTimelineWidget()
        self._widgets.append(widget)
        widget.resize(300, 46)
        widget.set_cue(1000, 1050, window_start_ms=500, window_end_ms=2000, peaks=[0.2, 0.5])
        self.assertEqual((widget.cue_start_ms, widget.cue_end_ms), (1000, 1050))
        new_s, new_e = widget.drag_handle_to_x("start", widget._ms_to_x(900))
        self.assertLess(new_s, 1000)
        self.assertEqual(new_e, 1050)

        # set_cue(..., peaks=None) clears stale peaks.
        widget.set_cue(1000, 2000, peaks=None)
        self.assertEqual(widget._peaks, [])

    def test_inspector_none_hides_waveform_and_blocks_stale_drag_overwrite(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self._widgets.append(ui)
        rows, queue, _ = weak_rows()
        ui.model.update_all(rows)
        queue[0].segment_id = rows["1"]["segment_id"]
        ui.inspector.update_inspector(queue[0])
        self.assertFalse(ui.waveform_timeline.isHidden())
        ui.inspector.update_inspector(None)
        self.assertTrue(ui.waveform_timeline.isHidden())
        orig_row0 = (ui.model._data["1"]["start_time"], ui.model._data["1"]["end_time"])
        ui._on_waveform_timing_changed(123, 987)
        self.assertEqual((ui.model._data["1"]["start_time"], ui.model._data["1"]["end_time"]), orig_row0)

    def test_pending_export_hallucinations_raises_while_reverification_running(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self._widgets.append(ui)
        rows, _queue, _ = weak_rows()
        ui.model.update_all(rows)
        ui.workspace.shadow_report = NS(telemetry={})
        ui.workspace.shadow_verification_running = True
        with self.assertRaises(VerificationPending):
            ui.project_service.pending_export_hallucinations()

    def test_detect_active_workflow_mode_distinguishes_manual_moss_from_fast_preset(self):
        orig = (
            cfg.transcribe_model.value,
            cfg.moss_auto_fallback.value,
            cfg.vocal_separation_mode.value,
        )
        try:
            cfg.set(cfg.transcribe_model, TranscribeModelEnum.MOSS_ASR, save=False)
            cfg.set(cfg.moss_auto_fallback, False, save=False)
            cfg.set(cfg.vocal_separation_mode, VOCAL_SEPARATION_RAW, save=False)
            self.assertEqual(detect_active_workflow_mode(cfg), WORKFLOW_MODE_CUSTOM)

            cfg.set(cfg.moss_auto_fallback, True, save=False)
            self.assertEqual(detect_active_workflow_mode(cfg), WORKFLOW_MODE_FAST)

            cfg.set(cfg.vocal_separation_mode, VOCAL_SEPARATION_FULL, save=False)
            self.assertEqual(detect_active_workflow_mode(cfg), WORKFLOW_MODE_CUSTOM)
        finally:
            cfg.set(cfg.transcribe_model, orig[0], save=False)
            cfg.set(cfg.moss_auto_fallback, orig[1], save=False)
            cfg.set(cfg.vocal_separation_mode, orig[2], save=False)


if __name__ == "__main__":
    unittest.main()

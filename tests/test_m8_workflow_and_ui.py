"""M8 unit tests: 3-mode workflow presets, 3-tier review stratification, QPainter waveform timeline retiming, and OCR prefetch queue."""

from __future__ import annotations

from array import array
import math
from pathlib import Path
import tempfile
import unittest

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase

from app.common.config import cfg
from app.components.review_delivery_filters import tier_groups
from app.components.waveform_timeline import WaveformTimelineWidget
from app.core.bk_asr.audio_clips import (
    build_peaks_sidecar,
    compute_waveform_peaks,
    extract_window_peaks,
    write_pcm16,
)
from app.core.entities import (
    FasterWhisperModelEnum,
    LLMServiceEnum,
    TranscribeModelEnum,
    VOCAL_SEPARATION_AUTO,
    VOCAL_SEPARATION_FULL,
    VOCAL_SEPARATION_RAW,
    WHISPER_DECODE_BATCHED,
    WHISPER_DECODE_SEQUENTIAL,
)
from app.core.subtitle_processor.review_policy import (
    CATEGORY_ALIGNMENT,
    CATEGORY_MISSING,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_MEDIUM,
    TIER_INFO,
    TIER_MUST_FIX,
    TIER_SUGGEST_REVIEW,
    ReviewQueueItem,
    classify_review_tier,
    summarize_review_tiers,
)
from app.core.workflow_modes import (
    WORKFLOW_MODE_BALANCED,
    WORKFLOW_MODE_FAST,
    WORKFLOW_MODE_PRECISION,
    apply_workflow_mode,
    detect_active_workflow_mode,
)
from scripts.ocr_worker import iter_prefetched_batches


class M8WorkflowAndUITests(IsolatedQtTestCase):
    def test_three_workflow_modes_configure_asr_without_touching_gemini_http_settings(self):
        orig = {
            "llm": cfg.llm_service.value,
            "http_bs": cfg.batch_size.value,
            "http_th": cfg.thread_num.value,
            "cli_bs": cfg.cli_batch_size.value,
            "model": cfg.transcribe_model.value,
            "fw_model": cfg.faster_whisper_model.value,
            "decode": cfg.faster_whisper_decode_mode.value,
            "sep": cfg.vocal_separation_mode.value,
            "mdx": cfg.faster_whisper_ff_mdx_kim2.value,
        }
        try:
            cfg.set(cfg.llm_service, LLMServiceEnum.GEMINI, save=False)
            cfg.set(cfg.batch_size, 10, save=False)
            cfg.set(cfg.thread_num, 2, save=False)

            apply_workflow_mode(WORKFLOW_MODE_BALANCED, cfg, save=False)
            self.assertEqual(detect_active_workflow_mode(cfg), WORKFLOW_MODE_BALANCED)
            self.assertEqual(cfg.transcribe_model.value, TranscribeModelEnum.FASTER_WHISPER)
            self.assertEqual(cfg.faster_whisper_model.value, FasterWhisperModelEnum.LARGE_V3)
            self.assertEqual(cfg.faster_whisper_decode_mode.value, WHISPER_DECODE_BATCHED)
            self.assertEqual(cfg.vocal_separation_mode.value, VOCAL_SEPARATION_AUTO)
            # Gemini HTTP API settings MUST stay completely untouched.
            self.assertEqual(cfg.batch_size.value, 10)
            self.assertEqual(cfg.thread_num.value, 2)

            apply_workflow_mode(WORKFLOW_MODE_PRECISION, cfg, save=False)
            self.assertEqual(detect_active_workflow_mode(cfg), WORKFLOW_MODE_PRECISION)
            self.assertEqual(cfg.faster_whisper_decode_mode.value, WHISPER_DECODE_SEQUENTIAL)
            self.assertEqual(cfg.vocal_separation_mode.value, VOCAL_SEPARATION_FULL)
            self.assertTrue(cfg.faster_whisper_ff_mdx_kim2.value)
            self.assertEqual(cfg.batch_size.value, 10)

            # When using a local CLI service, switching to Fast adjusts ONLY cli_batch_size.
            cfg.set(cfg.llm_service, LLMServiceEnum.CODEX_CLI, save=False)
            apply_workflow_mode(WORKFLOW_MODE_FAST, cfg, save=False)
            self.assertEqual(detect_active_workflow_mode(cfg), WORKFLOW_MODE_FAST)
            self.assertEqual(cfg.vocal_separation_mode.value, VOCAL_SEPARATION_RAW)
            self.assertEqual(cfg.cli_batch_size.value, 64)
            self.assertEqual(cfg.batch_size.value, 10)
        finally:
            cfg.set(cfg.llm_service, orig["llm"], save=False)
            cfg.set(cfg.batch_size, orig["http_bs"], save=False)
            cfg.set(cfg.thread_num, orig["http_th"], save=False)
            cfg.set(cfg.cli_batch_size, orig["cli_bs"], save=False)
            cfg.set(cfg.transcribe_model, orig["model"], save=False)
            cfg.set(cfg.faster_whisper_model, orig["fw_model"], save=False)
            cfg.set(cfg.faster_whisper_decode_mode, orig["decode"], save=False)
            cfg.set(cfg.vocal_separation_mode, orig["sep"], save=False)
            cfg.set(cfg.faster_whisper_ff_mdx_kim2, orig["mdx"], save=False)

    def test_three_tier_review_stratification_classifies_must_fix_suggest_and_info(self):
        must_stale = ReviewQueueItem(
            item_id="delivery_translation:s1",
            source="manual",
            category=CATEGORY_TRANSLATION,
            priority=PRIORITY_MEDIUM,
            title="第 1 行 · 译文过期",
            plain_reason="原文已修改但译文未更新",
            start_ms=1000,
            end_ms=2000,
        )
        must_halluc = ReviewQueueItem(
            item_id="asr:s2",
            source="shadow",
            category=CATEGORY_RECOGNITION,
            priority=PRIORITY_HIGH,
            title="疑似静音 / 片尾幻觉",
            plain_reason="命中常见片尾套话",
            start_ms=3000,
            end_ms=4000,
        )
        suggest_disagree = ReviewQueueItem(
            item_id="asr:s3",
            source="shadow",
            category=CATEGORY_RECOGNITION,
            priority=PRIORITY_HIGH,
            title="双模型识别分歧",
            plain_reason="Whisper 与 Qwen 读数不同",
            start_ms=5000,
            end_ms=6000,
        )
        suggest_gap = ReviewQueueItem(
            item_id="gap:g1",
            source="gap",
            category=CATEGORY_MISSING,
            priority=PRIORITY_MEDIUM,
            title="人声空档待复听",
            plain_reason="疑似漏句",
            start_ms=7000,
            end_ms=9000,
        )
        info_align = ReviewQueueItem(
            item_id="asr:s4",
            source="shadow",
            category=CATEGORY_ALIGNMENT,
            priority=PRIORITY_LOW,
            title="词级时间微调提醒（低风险）",
            plain_reason="低风险提醒",
            start_ms=10000,
            end_ms=11000,
        )

        self.assertEqual(classify_review_tier(must_stale), TIER_MUST_FIX)
        self.assertEqual(classify_review_tier(must_halluc), TIER_MUST_FIX)
        self.assertEqual(classify_review_tier(suggest_disagree), TIER_SUGGEST_REVIEW)
        self.assertEqual(classify_review_tier(suggest_gap), TIER_SUGGEST_REVIEW)
        self.assertEqual(classify_review_tier(info_align), TIER_INFO)

        items = [must_stale, must_halluc, suggest_disagree, suggest_gap, info_align]
        counts = summarize_review_tiers(items)
        self.assertEqual(counts, {TIER_MUST_FIX: 2, TIER_SUGGEST_REVIEW: 2, TIER_INFO: 1})
        grouped = tier_groups(items)
        self.assertEqual(len(grouped[TIER_MUST_FIX]), 2)
        self.assertEqual(len(grouped[TIER_SUGGEST_REVIEW]), 2)
        self.assertEqual(len(grouped[TIER_INFO]), 1)

    def test_waveform_peaks_sidecar_and_drag_to_retime_widget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "dialogue_16k.wav"
            pcm = array("h", [int(12000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(16000 * 4)])
            write_pcm16(wav, pcm, sample_rate=16000)

            peaks = compute_waveform_peaks(pcm, buckets=64)
            self.assertEqual(len(peaks), 64)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in peaks))
            self.assertGreater(max(peaks), 0.3)

            win_peaks = extract_window_peaks(wav, 500, 2500, buckets=80)
            self.assertEqual(len(win_peaks), 80)

            sidecar = build_peaks_sidecar(wav, root / "peaks.json", bucket_ms=50)
            self.assertIsNotNone(sidecar)
            self.assertTrue(sidecar.is_file())

            # Non-WAV container media falls back to precomputed peaks.json sidecar cleanly.
            fake_mp4 = root / "episode.mp4"
            fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            sidecar_peaks = extract_window_peaks(fake_mp4, 500, 2500, cache_path=sidecar)
            self.assertGreater(len(sidecar_peaks), 10)
            self.assertGreater(max(sidecar_peaks), 0.3)

            widget = WaveformTimelineWidget()
            try:
                widget.resize(320, 46)
                widget.set_cue(
                    1000,
                    2500,
                    window_start_ms=0,
                    window_end_ms=4000,
                    min_start_ms=800,
                    max_end_ms=3000,
                    peaks=win_peaks,
                )
                emitted: list[tuple[int, int]] = []
                widget.timing_changed.connect(lambda s, e: emitted.append((s, e)))

                # Render headless to ensure QPainter code runs without error (DPI-aware).
                pixmap = widget.grab()
                self.assertEqual(round(pixmap.height() / max(1.0, pixmap.devicePixelRatio())), 46)

                # Drag start handle toward middle (~2000ms) and verify clamping & signal emission.
                new_s, new_e = widget.drag_handle_to_x("start", widget._ms_to_x(1400))
                self.assertAlmostEqual(new_s, 1400, delta=30)
                self.assertEqual(new_e, 2500)
                self.assertEqual(emitted[-1], (new_s, new_e))

                # Neighbor bounds prevent dragging start before previous cue (800ms) or end past next cue (3000ms).
                nb_s, _ = widget.drag_handle_to_x("start", widget._ms_to_x(100))
                self.assertEqual(nb_s, 800)
                _, nb_e = widget.drag_handle_to_x("end", widget._ms_to_x(3900))
                self.assertEqual(nb_e, 3000)

                # Dragging end handle past start must clamp to MIN_CUE_DURATION_MS.
                clamped_s, clamped_e = widget.drag_handle_to_x("end", widget._ms_to_x(200))
                self.assertEqual(clamped_e, clamped_s + WaveformTimelineWidget.MIN_CUE_DURATION_MS)
            finally:
                widget.close()
                widget.deleteLater()

    def test_ocr_prefetch_queue_preserves_order_runs_handshake_and_propagates_errors(self):
        events: list[str] = []

        def producer_clips():
            events.append("nvdec_opened")
            for i in range(5):
                # Each clip has 1 frame with 6 dummy rows -> batch boundary at row_limit=12
                yield (i * 1000, (i + 1) * 1000, [[f"r{i}_{j}" for j in range(6)]])

        batches = list(
            iter_prefetched_batches(
                producer_clips,
                row_limit=12,
                max_queued_batches=2,
                before_consume=lambda: events.append("manga_loaded"),
            )
        )
        self.assertEqual(events, ["nvdec_opened", "manga_loaded"])
        flattened = [clip[0] for batch in batches for clip in batch]
        self.assertEqual(flattened, [0, 1000, 2000, 3000, 4000])
        self.assertEqual([len(b) for b in batches], [2, 2, 1])

        def broken_producer():
            yield (0, 1000, [["r0"]])
            raise RuntimeError("simulated nvdec decode failure")

        with self.assertRaises(RuntimeError) as ctx:
            list(iter_prefetched_batches(broken_producer, row_limit=1, max_queued_batches=2))
        self.assertIn("simulated nvdec decode failure", str(ctx.exception))

        # Early consumer exit / before_consume exception with max_queued_batches=1 must never deadlock producer.
        def heavy_producer():
            for i in range(20):
                yield (i * 100, (i + 1) * 100, [["r"]])

        with self.assertRaises(RuntimeError):
            list(
                iter_prefetched_batches(
                    heavy_producer,
                    row_limit=1,
                    max_queued_batches=1,
                    before_consume=lambda: (_ for _ in ()).throw(RuntimeError("reader init oom")),
                )
            )


if __name__ == "__main__":
    unittest.main()

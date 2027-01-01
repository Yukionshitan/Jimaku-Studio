"""Integration regressions for the ten speed upgrade review findings."""
from array import array
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtWidgets import QTableWidget

from app.common.config import cfg
from app.components.FasterWhisperSettingWidget import FasterWhisperSettingWidget
from app.components.page_style import DesignTokens
from app.components.review_queue_table import render_queue_rows
from app.core.bk_asr.audio_clips import (
    audio_source_signature, resolve_project_audio, review_transcribe_config, write_pcm16,
)
from app.core.bk_asr.moss_asr import resolve_moss_model_dir
from app.core.bk_asr.moss_gpu_worker import parse_moss_output
from app.core.bk_asr.row_retranscriber import MultiPassRowResult, QWEN_FAST_MODE
from app.core.bk_asr.transcribe import transcribe
from app.core.bk_asr import vocal_separator as sep
from app.core.entities import (
    LOCAL_CLI_LLM_SERVICES, SubtitleTask, TranscribeConfig, TranscribeModelEnum,
    effective_vocal_separation_mode,
)
from app.core.subtitle_processor.local_cli import client as cli
from app.core.subtitle_processor.review_policy import (
    CATEGORY_RECOGNITION, CATEGORY_TRANSLATION, PRIORITY_HIGH, PRIORITY_MEDIUM, ReviewQueueItem,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.task_factory import TaskFactory
from app.core.workflow_modes import (
    WORKFLOW_MODE_BALANCED, WORKFLOW_MODE_FAST, WORKFLOW_MODE_PRECISION,
    apply_workflow_mode, detect_active_workflow_mode,
)
from app.thread.subtitle_thread import SubtitleThread
from app.view.subtitle_review_inspector import ReviewInspector
from app.view.subtitle_review_interface import SubtitleReviewInterface


class SpeedUpgradeIntegrationTests(IsolatedQtTestCase):
    delete_widgets = True

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg.set(cfg.work_dir, str(self.root / "work"), save=False)
        self.media = self.root / "clip.wav"
        self.sub = self.root / "clip.srt"
        self.sub.write_text("1\n00:00:00,100 --> 00:00:00,900\n確認\n", encoding="utf-8")
        write_pcm16(self.media, array("h", [9000, -8000] * 18000))
        self.ws = SubtitleWorkspace()
        self.ws.subtitle_path = str(self.sub)
        self.ws.audition_media_path = str(self.media)

    def test_blank_model_only_delegates_to_cli_without_caching(self):
        for provider in LOCAL_CLI_LLM_SERVICES:
            cfg.set(cfg.llm_service, provider, save=False)
            config = replace(TaskFactory.create_subtitle_config(), llm_model=" ", use_cache=True)
            result = SubtitleThread(SubtitleTask(subtitle_config=config))._setup_api_config()
            self.assertEqual(result.llm_model, "")
            self.assertFalse(result.use_cache)
            explicit = replace(config, llm_model="chosen")
            self.assertTrue(SubtitleThread(SubtitleTask(subtitle_config=explicit))._setup_api_config().use_cache)
        http = replace(config, base_url="https://example.test/v1", api_key="test")
        with self.assertRaisesRegex(ValueError, "模型"):
            SubtitleThread(SubtitleTask(subtitle_config=http))._setup_api_config()

    def test_cli_probe_checks_json_value(self):
        with patch.object(cli, "get_cli_driver") as factory:
            driver = factory.return_value
            driver.probe.return_value = SimpleNamespace(available=True, version="test")
            for body, expected in [('not JSON', False), ('{"ok":false}', False), ('{"ok":true}', True)]:
                driver.complete.return_value = SimpleNamespace(content=body, elapsed_seconds=0.3)
                self.assertEqual(cli.test_local_cli_connection("local-cli://agy")[0], expected)

    def test_manual_separation_settings_override_workflow_in_actual_tasks(self):
        widget = FasterWhisperSettingWidget()
        self._widgets.append(widget)
        cfg.set(cfg.faster_whisper_vad_filter, False, save=False)
        cfg.set(cfg.faster_whisper_ff_speechnorm, True, save=False)
        for preset, controls in [(WORKFLOW_MODE_FAST, [1, 4]), (WORKFLOW_MODE_PRECISION, [0, 3])]:
            apply_workflow_mode(preset, save=False)
            for index in controls:
                widget.vocal_separation_card.setCurrentIndex(index)
                task = TaskFactory.create_transcribe_task(str(self.media))
                self.assertEqual(effective_vocal_separation_mode(task.transcribe_config),
                                 ["raw", "full", "full", "auto", "suspect_only"][index])
        apply_workflow_mode(WORKFLOW_MODE_BALANCED, save=False)
        self.assertEqual(widget.vocal_separation_card.comboBox.currentIndex(), 3)
        self.assertTrue(cfg.faster_whisper_vad_filter.value)
        self.assertFalse(cfg.faster_whisper_ff_speechnorm.value)
        self.assertEqual(detect_active_workflow_mode(), WORKFLOW_MODE_BALANCED)

    def test_persisted_review_source_beats_old_track_and_isolates_dual_mode(self):
        folder, fingerprint = sep._project_audio(self.sub, self.media)
        folder.mkdir(parents=True, exist_ok=True)
        track = folder / "dialogue_16k.wav"
        track.write_bytes(self.media.read_bytes())
        (folder / "tracks.json").write_text(json.dumps({
            "media_fingerprint": fingerprint, "separator": sep.SEPARATOR_VERSION,
            "dialogue_stamp": sep._stamp(track),
        }), encoding="utf-8")
        signatures = []
        for mode in ("full", "raw", "suspect_only", "auto"):
            sep.save_review_audio_policy(self.sub, self.media, mode, dialogue=mode == "full")
            source = resolve_project_audio(self.sub, self.media)
            self.assertEqual(Path(source.path), track if mode == "full" else self.media)
            self.assertEqual(source.signature(), audio_source_signature(self.sub, self.media))
            config = review_transcribe_config(source, TranscribeConfig(vocal_separation_mode="full"))
            self.assertEqual(config.vocal_separation_mode, "raw" if mode == "auto" else mode)
            if mode == "suspect_only":
                self.assertEqual(review_transcribe_config(source, None).vocal_separation_mode, mode)
            signatures.append(tuple(source.signature()))
        self.assertEqual(len(set(signatures)), 3)
        self.assertTrue(track.is_file())

    def test_moss_requires_complete_snapshot_and_parses_native_stream(self):
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        self.assertIsNone(resolve_moss_model_dir(str(self.root)))
        raw = "[0.65][S01]確認。[1.62][2.88][S02]はい。[4.88]"
        rows = parse_moss_output(raw, chunk_offset_sec=10, chunk_duration_sec=4.75)
        self.assertEqual([(r["speaker"], r["start"], r["end"]) for r in rows],
                         [("S01", 10.65, 11.62), ("S02", 12.88, 14.75)])
        self.assertEqual(rows[1]["text"], "はい。")
        with self.assertRaises(ValueError):
            parse_moss_output(raw + "[5.00][S01]未完")

    def test_moss_fallback_only_for_automatic_selection(self):
        config = TranscribeConfig(transcribe_model=TranscribeModelEnum.MOSS_ASR, moss_auto_fallback=True)
        with patch("app.core.bk_asr.transcribe.MossASR") as moss, \
             patch("app.core.bk_asr.transcribe.FasterWhisperASR") as fw:
            moss.return_value.run.side_effect = RuntimeError("model unavailable")
            self.assertIs(transcribe(str(self.media), config), fw.return_value.run.return_value)
            self.assertEqual(fw.call_args.kwargs["whisper_model"], "large-v3")
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                transcribe(str(self.media), replace(config, moss_auto_fallback=False))

    def test_model_variants_survive_cache_round_trip_and_untagged_is_rejected(self):
        service = self.ws.project_service
        cpu, gpu = "qwen3_0.6b_cpu", "qwen3_1.7b_gpu"
        with patch.object(service, "relisten_cache_path", return_value=self.root / "cache.json"), \
             patch("app.core.bk_asr.qwen_runner.resolve_gpu_qwen_dir", return_value=Path("Qwen3-ASR-1.7B")):
            for backend in ("", cpu, gpu):
                item = MultiPassRowResult(0, "1", 100, 900, "確認", acoustic_backend=backend)
                self.assertEqual(service.save_relisten_results([item], mode=QWEN_FAST_MODE), 1)
                if backend != gpu:
                    self.assertFalse(service.load_relisten_cache())
            for backend in (cpu, gpu):
                result, = service.load_relisten_cache(acoustic_backend=backend).values()
                self.assertEqual(result.acoustic_backend, backend)

    def test_real_review_inspector_uses_audition_path_and_rejects_busy_edits(self):
        view = SubtitleReviewInterface(workspace=self.ws)
        self._widgets.append(view)
        view.model._data = {"1": {"start_time": 100, "end_time": 900, "original_subtitle": "確認"}}
        item = view.inspector.build_manual_row_item(0)
        view._selected_item = item
        view._update_inspector(item)
        self.assertEqual(len(view.waveform_timeline._peaks), 160)
        self.assertGreater(max(view.waveform_timeline._peaks), 0)
        self.ws.set_processing(view, True)
        view.waveform_timeline.timing_changed.emit(250, 770)
        self.assertEqual(view.model._data["1"]["start_time"], 100)
        self.ws.set_processing(view, False)
        view.waveform_timeline.timing_changed.emit(250, 770)
        self.assertEqual(view.model._data["1"]["start_time"], 250)
        self.assertTrue(self.ws.has_unsaved_changes)

    def test_review_labels_and_colors_match_action_tier(self):
        table = QTableWidget(0, 4)
        self._widgets.append(table)
        items = [ReviewQueueItem(item_id=i, source="shadow", category=category, priority=priority,
                                 title=text, plain_reason=text, start_ms=100, end_ms=900)
                 for i, category, priority, text in [
                     ("delivery_translation:x", CATEGORY_TRANSLATION, PRIORITY_MEDIUM, "译文过期"),
                     ("asr:x", CATEGORY_RECOGNITION, PRIORITY_HIGH, "双模型识别分歧")]]
        render_queue_rows(table, items, [], prev_id="", prev_visual_row=-1, prev_manual_row=-1,
                          focus_column=0, apply_colors=ReviewInspector.apply_priority_colors)
        for row, (label, tone) in enumerate([("必须处理", "danger"), ("建议复核", "warning")]):
            cell = table.item(row, 0)
            self.assertEqual(cell.text(), label)
            self.assertIn(label, cell.toolTip())
            self.assertEqual(cell.background().color(), DesignTokens.semantic(tone)["bg"])

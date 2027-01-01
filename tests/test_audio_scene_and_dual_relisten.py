"""M5 unit tests: 4-branch acoustic scene analyzer, 4-mode vocal separation routing, localized clip separation, and dual-track relisten disagreement safety."""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import wave

import isolated_app_data  # noqa: F401

from app.core.bk_asr.audio_clips import write_pcm16
from app.core.bk_asr.audio_scene_analyzer import (
    ACTION_FALLBACK_CONFIGURED,
    ACTION_FULL_SEPARATION,
    ACTION_RAW,
    ACTION_RAW_BOOST,
    SCENE_CLEAR_DIALOGUE,
    SCENE_HEAVY_MUSIC,
    SCENE_UNCERTAIN,
    SCENE_WHISPER_SOFT,
    analyze_audio_scene,
    analyze_pcm_window,
    classify_scene_from_windows,
)
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr import row_retranscriber as rr
from app.core.bk_asr import vocal_separator as sep
from app.core.entities import (
    TranscribeConfig,
    TranscribeModelEnum,
    TranscribeTask,
    VOCAL_SEPARATION_AUTO,
    VOCAL_SEPARATION_FULL,
    VOCAL_SEPARATION_RAW,
    VOCAL_SEPARATION_SUSPECT_ONLY,
    effective_vocal_separation_mode,
)
from app.core.task_scheduler import ResourceLane, classify_transcribe_lane
from app.thread.transcript_thread import TranscriptThread


def _synth_pcm(
    duration_sec: float,
    *,
    speech_amp: int,
    bg_amp: int,
    speech_duty: float = 0.55,
    sr: int = 16000,
    seed: int = 42,
) -> array:
    rng = random.Random(seed)
    n = int(duration_sec * sr)
    samples = array("h")
    block = int(sr * 0.5)
    for i in range(n):
        phase_in_block = (i % block) / block
        speaking = phase_in_block < speech_duty
        val = 0.0
        if bg_amp > 0:
            val += bg_amp * math.sin(2.0 * math.pi * 220.0 * i / sr)
            val += (bg_amp * 0.4) * rng.uniform(-1.0, 1.0)
        if speaking and speech_amp > 0:
            val += speech_amp * math.sin(2.0 * math.pi * 440.0 * i / sr)
        samples.append(max(-32768, min(32767, int(val))))
    return samples


class AudioSceneAndDualRelistenTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))

    def test_four_branch_acoustic_scene_classification(self):
        # 1. Clear dialogue: crisp bursts + silent pauses (very low floor, high dynamic range).
        clear_wav = self.root / "clear.wav"
        write_pcm16(clear_wav, _synth_pcm(30.0, speech_amp=9000, bg_amp=25, speech_duty=0.5))
        res_clear = analyze_audio_scene(clear_wav)
        self.assertEqual(res_clear.scene, SCENE_CLEAR_DIALOGUE)
        self.assertEqual(res_clear.action, ACTION_RAW)
        self.assertEqual(res_clear.resolved_strategy(legacy_separate=True), (False, False))

        # 2. Heavy background music / interference: continuous high-amplitude bed filling pauses.
        bgm_wav = self.root / "bgm.wav"
        write_pcm16(bgm_wav, _synth_pcm(30.0, speech_amp=6000, bg_amp=2600, speech_duty=0.55))
        res_bgm = analyze_audio_scene(bgm_wav)
        self.assertEqual(res_bgm.scene, SCENE_HEAVY_MUSIC)
        self.assertEqual(res_bgm.action, ACTION_FULL_SEPARATION)
        self.assertEqual(res_bgm.resolved_strategy(legacy_separate=False), (True, False))

        # 3. Whisper / soft dialogue: low peak/RMS on quiet floor -> preserve raw + gentle boost, NEVER full separation.
        whisper_wav = self.root / "whisper.wav"
        write_pcm16(whisper_wav, _synth_pcm(30.0, speech_amp=900, bg_amp=15, speech_duty=0.45))
        res_whisper = analyze_audio_scene(whisper_wav)
        self.assertEqual(res_whisper.scene, SCENE_WHISPER_SOFT)
        self.assertEqual(res_whisper.action, ACTION_RAW_BOOST)
        self.assertEqual(res_whisper.resolved_strategy(legacy_separate=True), (False, True))

        # 4. Uncertain / grey zone: moderate floor (~-38 dB) -> conservative fallback to configured legacy setting.
        grey_wav = self.root / "grey.wav"
        write_pcm16(grey_wav, _synth_pcm(30.0, speech_amp=5000, bg_amp=420, speech_duty=0.55))
        res_grey = analyze_audio_scene(grey_wav)
        self.assertEqual(res_grey.scene, SCENE_UNCERTAIN)
        self.assertEqual(res_grey.action, ACTION_FALLBACK_CONFIGURED)
        self.assertEqual(res_grey.resolved_strategy(legacy_separate=True), (True, False))
        self.assertEqual(res_grey.resolved_strategy(legacy_separate=False), (False, False))

    def test_effective_vocal_separation_mode_preserves_legacy_bool_compatibility(self):
        self.assertEqual(
            effective_vocal_separation_mode(TranscribeConfig(faster_whisper_ff_mdx_kim2=False)),
            VOCAL_SEPARATION_RAW,
        )
        self.assertEqual(
            effective_vocal_separation_mode(TranscribeConfig(faster_whisper_ff_mdx_kim2=True)),
            VOCAL_SEPARATION_FULL,
        )
        self.assertEqual(
            effective_vocal_separation_mode(
                TranscribeConfig(faster_whisper_ff_mdx_kim2=True, vocal_separation_mode=VOCAL_SEPARATION_SUSPECT_ONLY)
            ),
            VOCAL_SEPARATION_SUSPECT_ONLY,
        )
        # Task scheduler routes auto/full modes on CPU Whisper to GPU lane for BS-RoFormer.
        cfg_auto = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
            faster_whisper_device="cpu",
            vocal_separation_mode=VOCAL_SEPARATION_AUTO,
        )
        self.assertEqual(classify_transcribe_lane(cfg_auto), ResourceLane.GPU)

    def test_localized_clip_separation_trims_padding_without_timestamp_drift(self):
        media = self.root / "episode.wav"
        write_pcm16(media, _synth_pcm(10.0, speech_amp=5000, bg_amp=100))
        model_dir = self.root / "models" / "vocal-separator"
        model_dir.mkdir(parents=True)
        for name in (sep.MODEL_FILENAME, sep.MODEL_CONFIG):
            (model_dir / name).touch()

        out_clip = self.root / "out" / "clip_sep.wav"
        worker_calls = []

        def fake_extract_stereo(_src, dest, start_ms, end_ms):
            dur = (end_ms - start_ms) / 1000.0
            with wave.open(str(dest), "wb") as wav:
                wav.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x00\x10" * int(round(dur * 44100)) * 2)

        def fake_worker(cmd, **_kwargs):
            worker_calls.append(cmd)
            manifest = json.loads(Path(cmd[cmd.index("--clips-manifest") + 1]).read_text(encoding="utf-8"))
            for item in manifest:
                Path(item["output"]).write_bytes(Path(item["input"]).read_bytes())

        def fake_convert(src, dest, *_opts):
            with wave.open(str(src), "rb") as w:
                dur = w.getnframes() / w.getframerate()
            write_pcm16(dest, array("h", [500] * int(round(dur * 16000))), sample_rate=16000)

        with patch.object(sep, "MODEL_PATH", self.root / "models"), \
                patch.object(sep, "resolve_cuda_python", return_value=Path("gpu-python.exe")), \
                patch.object(sep, "_extract_stereo_clip", side_effect=fake_extract_stereo), \
                patch.object(sep, "run_process", side_effect=fake_worker), \
                patch.object(sep, "_convert_audio", side_effect=fake_convert):
            produced = sep.separate_clip(media, 2000, 4500, out_clip, pad_ms=500)

        self.assertEqual(produced, out_clip)
        self.assertEqual(len(worker_calls), 1)
        with wave.open(str(out_clip), "rb") as w:
            # Exact target duration 2500ms at 16kHz = 40,000 samples (padding trimmed cleanly).
            self.assertEqual(w.getframerate(), 16000)
            self.assertEqual(w.getnchannels(), 1)
            self.assertEqual(w.getnframes(), 40000)

    def test_dual_track_relisten_preserves_both_candidates_and_never_auto_overwrites_on_disagreement(self):
        media = self.root / "raw_audio.wav"
        write_pcm16(media, _synth_pcm(6.0, speech_amp=4000, bg_amp=800))
        qwen_dir = self.root / "qwen"
        qwen_dir.mkdir()

        def fake_separate_batch(_media, requests, **_kwargs):
            out = {}
            for clip_id, _s, _e, dst in requests:
                write_pcm16(dst, array("h", [600] * 16000), sample_rate=16000)
                out[clip_id] = dst
            return out

        def fake_qwen_clips(_runner, clips, _folder, _progress):
            # Clip 0 is raw track (agrees with current original), Clip 1 is locally separated track (different reading).
            return {
                0: {"text": "こんにちは、佐藤です。", "backend": "qwen3_1.7b_gpu"},
                1: {"text": "こんにちは、加藤です。", "backend": "qwen3_1.7b_gpu"},
            }

        cfg = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
            vocal_separation_mode=VOCAL_SEPARATION_SUSPECT_ONLY,
        )
        with patch.object(rr, "require_fast_qwen", return_value=qwen_dir), \
                patch.object(rr, "_qwen_clips", side_effect=fake_qwen_clips), \
                patch("app.core.bk_asr.vocal_separator.separate_clips_batch", side_effect=fake_separate_batch):
            results = rr.multipass_retranscribe_rows(
                str(media),
                [(1, "seg_1", 1000, 3000, "こんにちは、佐藤です。")],
                transcribe_config=cfg,
                qwen_only=True,
                include_merged=False,
            )

        self.assertEqual(len(results), 1)
        res = results[0]
        texts = {c.text for c in res.candidates}
        self.assertIn("こんにちは、佐藤です。", texts)
        self.assertIn("こんにちは、加藤です。", texts)
        self.assertTrue(res.needs_audition)
        # Because raw track still corroborates the original text while separated track disagrees,
        # recommended_text MUST remain empty so the trusted original is never auto-overwritten.
        self.assertEqual(res.recommended_text, "")
        self.assertIn("分歧", res.status_note)

    def test_transcript_thread_auto_mode_routes_whisper_scene_without_full_separation(self):
        whisper_wav = self.root / "whisper_clip.wav"
        write_pcm16(whisper_wav, _synth_pcm(20.0, speech_amp=900, bg_amp=15, speech_duty=0.45))
        out_srt = self.root / "work" / "subtitle" / "whisper_clip.raw.srt"
        out_srt.parent.mkdir(parents=True)

        cfg = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
            transcribe_language="ja",
            faster_whisper_ff_mdx_kim2=True,
            faster_whisper_ff_speechnorm=False,
            vocal_separation_mode=VOCAL_SEPARATION_AUTO,
        )
        task = TranscribeTask(
            file_path=str(whisper_wav),
            output_path=str(out_srt),
            transcribe_config=cfg,
            need_next_task=False,
        )
        thread = TranscriptThread(task)
        captured_cfg = []

        from app.core.bk_asr.asr_data import ASRData, ASRDataSeg

        def fake_transcribe(audio_path, tr_cfg, **_kw):
            captured_cfg.append(tr_cfg)
            return ASRData([ASRDataSeg("テスト", 0, 1000)])

        with patch("app.thread.transcript_thread.prepare_dialogue_track") as prep_sep, \
                patch("app.thread.transcript_thread.video2audio", return_value=True), \
                patch("app.thread.transcript_thread.transcribe", side_effect=fake_transcribe), \
                patch("app.thread.transcript_thread.remember_media"):
            thread.run()

        prep_sep.assert_not_called()
        self.assertEqual(len(captured_cfg), 1)
        self.assertFalse(captured_cfg[0].faster_whisper_ff_mdx_kim2)
        self.assertTrue(captured_cfg[0].faster_whisper_ff_speechnorm)

    def test_transcript_thread_full_mode_syncs_ff_mdx_kim2_when_legacy_flag_false(self):
        clip_wav = self.root / "full_mode_clip.wav"
        write_pcm16(clip_wav, _synth_pcm(4.0, speech_amp=4000, bg_amp=200))
        out_srt = self.root / "work_full" / "subtitle" / "full_mode_clip.raw.srt"
        out_srt.parent.mkdir(parents=True)

        cfg = TranscribeConfig(
            transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
            transcribe_language="ja",
            faster_whisper_ff_mdx_kim2=False,
            faster_whisper_preserve_source_audio=False,
            vocal_separation_mode=VOCAL_SEPARATION_FULL,
        )
        task = TranscribeTask(
            file_path=str(clip_wav),
            output_path=str(out_srt),
            transcribe_config=cfg,
            need_next_task=False,
        )
        thread = TranscriptThread(task)
        captured_cfg = []

        from app.core.bk_asr.asr_data import ASRData, ASRDataSeg

        def fake_video2audio(src, output, **_kw):
            Path(output).write_bytes(Path(src).read_bytes())
            return True

        def fake_transcribe(_audio_path, tr_cfg, **_kw):
            captured_cfg.append(tr_cfg)
            return ASRData([ASRDataSeg("テスト", 0, 1000)])

        with patch("app.thread.transcript_thread.video2audio", side_effect=fake_video2audio), \
                patch("app.thread.transcript_thread.transcribe", side_effect=fake_transcribe), \
                patch("app.thread.transcript_thread.remember_media"):
            thread.run()

        self.assertEqual(len(captured_cfg), 1)
        self.assertTrue(captured_cfg[0].faster_whisper_ff_mdx_kim2)


if __name__ == "__main__":
    unittest.main()

"""M6 unit tests: MOSS 0.9B chunking, stitching, anomaly recovery, forced alignment timing contract, warm session, and cache isolation."""

from __future__ import annotations

from array import array
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401

from app.core.bk_asr.asr_data import TIMING_ORIGIN_ESTIMATED, TIMING_ORIGIN_REAL_WORD
from app.core.bk_asr.audio_clips import write_pcm16
from app.core.bk_asr.gpu_runtime import app_temp_dir, gpu_worker_slot, register_gpu_session, worker_env
from app.core.bk_asr.moss_asr import MossASR
from app.core.bk_asr.moss_gpu_worker import (
    COMPILE_MODE_CUDA_GRAPH,
    COMPILE_MODE_EAGER,
    align_file,
    detect_moss_anomalies,
    merge_forced_alignment_words,
    parse_moss_output,
    plan_audio_chunks,
    restore_japanese_trailing_punctuation,
    select_overlong_segments_for_alignment,
    stitch_moss_chunks,
    transcribe_moss_loaded,
)
from app.core.bk_asr.moss_session import MossGpuSession
from app.core.bk_asr.transcribe import transcribe
from app.core.entities import TranscribeConfig, TranscribeModelEnum


def _write_fake_moss_worker(root: Path, pid_log: Path) -> Path:
    script = root / "fake_moss_worker.py"
    script.write_text(
        f"""
import json, os, pathlib, sys
pid_log = pathlib.Path({str(pid_log)!r})
def _emit_payload(cfg):
    mode = cfg.get("compile_mode", "eager")
    payload = {{
        "worker_version": "moss-0.9b-worker-v1",
        "compile_mode": mode,
        "requested_compile_mode": mode,
        "language": cfg.get("language", "ja"),
        "duration_seconds": 4.0,
        "elapsed_seconds": 0.1,
        "speed_x": 40.0,
        "timing_origin": "real_word_timestamp" if cfg.get("aligner_dir") else "estimated_timestamp",
        "aligned_segments": 1 if cfg.get("aligner_dir") else 0,
        "redecoded_anomalies": 0,
        "anomalies": [],
        "segments": [
            {{
                "start": 0.5,
                "end": 2.4,
                "text": "こんにちは、今日は晴れですね。",
                "speaker": "S1",
                "timing_origin": "real_word_timestamp" if cfg.get("aligner_dir") else "estimated_timestamp",
            }}
        ],
        "words": (
            [
                {{"raw_seg_index": 0, "word": "こんにちは、", "start_ms": 500, "end_ms": 1200}},
                {{"raw_seg_index": 0, "word": "今日は晴れですね。", "start_ms": 1200, "end_ms": 2400}},
            ]
            if cfg.get("aligner_dir")
            else []
        ),
    }}
    pathlib.Path(cfg["output_json"]).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

if len(sys.argv) >= 4 and sys.argv[3] == "--serve":
    with pid_log.open("a", encoding="utf-8") as fh:
        fh.write(f"BOOT:{{os.getpid()}}\\n")
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        cfg_path, marker_path, log_path = map(pathlib.Path, json.loads(line))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        with log_path.open("a", encoding="utf-8") as lfh:
            lfh.write("50% | chunk 1/1\\n100% | MOSS done\\n")
            lfh.flush()
        _emit_payload(cfg)
        marker_path.write_text(json.dumps({{"ok": True}}), encoding="utf-8")
else:
    cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    print("100% | MOSS done", flush=True)
    _emit_payload(cfg)
""",
        encoding="utf-8",
    )
    return script


class MossAsrUnitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))
        self.model_dir = self.root / "MOSS-Transcribe-Diarize"
        self.model_dir.mkdir()
        # These tests use a fake subprocess. Snapshot integrity is tested separately.
        self.enterContext(patch("app.core.bk_asr.moss_asr._complete_snapshot",
                                side_effect=lambda folder: folder == self.model_dir))
        (self.model_dir / "config.json").write_text('{"architectures": ["MossModel"]}', encoding="utf-8")
        self.aligner_dir = self.root / "Qwen3-ForcedAligner-0.6B"
        self.aligner_dir.mkdir()
        (self.aligner_dir / "config.json").write_text('{"model_type": "qwen3_aligner"}', encoding="utf-8")
        self.audio = self.root / "sample.wav"
        write_pcm16(self.audio, array("h", [100] * (16000 * 12)), sample_rate=16000)

    def test_chunk_planning_parsing_punctuation_and_overlap_stitching(self):
        chunks = plan_audio_chunks(1250.0, chunk_seconds=600.0, overlap_seconds=15.0)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0], (0.0, 600.0))
        self.assertEqual(chunks[1], (585.0, 1185.0))
        self.assertEqual(chunks[2][0], 1170.0)
        self.assertEqual(chunks[2][1], 1250.0)

        self.assertEqual(restore_japanese_trailing_punctuation("今日はいい天気ですね"), "今日はいい天気ですね。")
        self.assertEqual(restore_japanese_trailing_punctuation("これは本当ですか"), "これは本当ですか？")

        parsed1 = parse_moss_output(
            "[00:01.00 - 00:04.00] [S1] 最初のセリフです\n"
            "[09:50.00 - 09:56.00] [S2] 重複区間のセリフです",
            chunk_offset_sec=0.0,
        )
        parsed2 = parse_moss_output(
            "[00:05.00 - 00:11.00] [S2] 重複区間のセリフです。\n"
            "[00:18.00 - 00:22.00] [S1] 次のチャンクのセリフ",
            chunk_offset_sec=585.0,
        )
        stitched = stitch_moss_chunks([(0.0, 600.0, parsed1), (585.0, 1185.0, parsed2)], overlap_seconds=15.0)
        self.assertEqual(len(stitched), 3)
        self.assertEqual([s["speaker"] for s in stitched], ["S1", "S2", "S1"])
        self.assertTrue(all(stitched[i]["end"] <= stitched[i + 1]["start"] for i in range(len(stitched) - 1)))

    def test_anomaly_redecoding_and_partial_vs_full_forced_alignment_timing_contract(self):
        decode_calls = []

        def fake_decode(_bundle, _wav, *, language, prompt="", temperature=0.0, repetition_penalty=1.0):
            decode_calls.append((temperature, repetition_penalty))
            if repetition_penalty > 1.0:
                return "[00:00.00 - 00:02.00] [S1] 正常に再認識されたセリフです。"
            return (
                "[00:00.50 - 00:02.50] [S1] あいうえあいうえあいうえあいうえ\n"
                "[00:03.00 - 00:11.50] [S2] これはとても長いセリフなので強制アライメントの対象になります。"
            )

        def fake_align(_wav, segs, indices, _align_dir, _lang):
            # Only the overlong second segment (index 1) is selected for alignment.
            self.assertEqual(indices, [1])
            return {
                1: [
                    {"word": "これはとても長いセリフなので", "start_ms": 3100, "end_ms": 7000},
                    {"word": "強制アライメントの対象になります。", "start_ms": 7000, "end_ms": 11200},
                ]
            }

        out_json = self.root / "moss_out.json"
        payload = transcribe_moss_loaded(
            {"compile_mode": COMPILE_MODE_EAGER, "requested_compile_mode": COMPILE_MODE_EAGER},
            {
                "audio_path": str(self.audio),
                "output_json": str(out_json),
                "language": "ja",
                "chunk_seconds": 60.0,
                "overlap_seconds": 5.0,
            },
            decode_fn=fake_decode,
            align_fn=fake_align,
            emit=lambda _line: None,
        )

        self.assertEqual(payload["redecoded_anomalies"], 1)
        self.assertEqual(len(decode_calls), 2)
        self.assertEqual(payload["segments"][0]["text"], "正常に再認識されたセリフです。")
        # Partial alignment must NEVER claim whole-track real_word_timestamp.
        self.assertEqual(payload["timing_origin"], TIMING_ORIGIN_ESTIMATED)
        self.assertEqual(payload["segments"][1]["timing_origin"], TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(payload["segments"][1]["start"], 3.1)

        # Full alignment across all segments DOES upgrade track timing_origin to real_word_timestamp.
        all_aligned = {
            0: [{"word": "正常に再認識されたセリフです。", "start_ms": 500, "end_ms": 2500}],
            1: [{"word": "長いセリフ。", "start_ms": 3100, "end_ms": 11200}],
        }
        _segs, words, origin = merge_forced_alignment_words(payload["segments"], all_aligned)
        self.assertEqual(origin, TIMING_ORIGIN_REAL_WORD)
        self.assertEqual(len(words), 2)

    def test_moss_asr_cache_isolation_evidence_contract_and_warm_session_eviction(self):
        pid_log = self.root / "moss_pids.log"
        fake_worker = _write_fake_moss_worker(self.root, pid_log)
        session = MossGpuSession(idle_seconds=60)
        self.addCleanup(session.close)
        from app.core.bk_asr.moss_session import moss_gpu_session as real_moss_session
        register_gpu_session("moss", session)
        self.addCleanup(lambda: register_gpu_session("moss", real_moss_session))

        real_run = session.run

        def redirected_run(**kwargs):
            kwargs["worker_script"] = fake_worker
            return real_run(**kwargs)

        with patch("app.core.bk_asr.moss_asr.resolve_cuda_python", return_value=Path(sys.executable)), \
                patch("app.core.bk_asr.moss_asr.moss_gpu_session", session), \
                patch.object(session, "run", side_effect=redirected_run):
            # Cache key must isolate eager vs cuda_graph and aligner presence.
            e_eager = MossASR(str(self.audio), model_dir=str(self.model_dir), compile_mode=COMPILE_MODE_EAGER)
            e_graph = MossASR(str(self.audio), model_dir=str(self.model_dir), compile_mode=COMPILE_MODE_CUDA_GRAPH)
            e_align = MossASR(
                str(self.audio),
                model_dir=str(self.model_dir),
                compile_mode=COMPILE_MODE_EAGER,
                aligner_dir=str(self.aligner_dir),
            )
            self.assertNotEqual(e_eager._get_key(), e_graph._get_key())
            self.assertNotEqual(e_eager._get_key(), e_align._get_key())

            # Run via transcribe() facade with persistent warm worker (no aligner -> estimated_timestamp).
            cfg_est = TranscribeConfig(
                transcribe_model=TranscribeModelEnum.MOSS_ASR,
                transcribe_language="ja",
                use_asr_cache=False,
                need_word_time_stamp=False,
                moss_model_dir=str(self.model_dir),
                moss_compile_mode=COMPILE_MODE_EAGER,
                moss_persistent_worker=True,
            )
            data_est = transcribe(str(self.audio), cfg_est)
            self.assertEqual(len(data_est.segments), 1)
            self.assertEqual(data_est.segments[0].text, "こんにちは、今日は晴れですね。")
            track_est = data_est.evidence_track
            self.assertIsNotNone(track_est)
            self.assertEqual(track_est.asr_engine, "moss_0.9b")
            self.assertEqual(track_est.timing_origin, TIMING_ORIGIN_ESTIMATED)
            self.assertFalse(track_est.is_reliable_word_timing())
            self.assertTrue(
                any(d.get("kind") == "moss_speaker_diarization" for d in track_est.derived_verification.decisions)
            )

            # Second run with same model & compile_mode reuses warm worker (1 boot total).
            cfg_aligned = TranscribeConfig(
                transcribe_model=TranscribeModelEnum.MOSS_ASR,
                transcribe_language="ja",
                use_asr_cache=False,
                need_word_time_stamp=False,
                moss_model_dir=str(self.model_dir),
                moss_compile_mode=COMPILE_MODE_EAGER,
                moss_aligner_dir=str(self.aligner_dir),
                moss_persistent_worker=True,
            )
            data_aligned = transcribe(str(self.audio), cfg_aligned)
            self.assertEqual(data_aligned.evidence_track.timing_origin, TIMING_ORIGIN_REAL_WORD)
            self.assertTrue(data_aligned.evidence_track.is_reliable_word_timing())

            boots = [ln for ln in pid_log.read_text(encoding="utf-8").splitlines() if ln.startswith("BOOT:")]
            self.assertEqual(len(boots), 1)
            self.assertTrue(session.is_alive())

            # Switching to another GPU engine via gpu_worker_slot evicts the warm MOSS session.
            with gpu_worker_slot(True):
                self.assertFalse(session.is_alive())

    def test_alignment_uses_separate_worker_and_failure_is_not_cached(self):
        engine = MossASR(str(self.audio), model_dir=str(self.model_dir),
                         aligner_dir=str(self.aligner_dir), persistent_worker=True)

        def decode(**kwargs):
            cfg = json.loads(Path(kwargs["config_path"]).read_text(encoding="utf-8"))
            self.assertTrue(cfg["defer_alignment"])
            payload = transcribe_moss_loaded(
                {}, cfg, decode_fn=lambda *_args, **_kw: "[0.50][S01]長い発話です。[10.20]",
            )
            self.assertEqual(payload["pending_alignment"], [0])
            self.assertEqual(payload["timing_origin"], TIMING_ORIGIN_ESTIMATED)
            return True, 0, ""

        def align(cmd, **kwargs):
            self.assertEqual(cmd[-2], "--align-only")
            align_file(json.loads(Path(cmd[-1]).read_text(encoding="utf-8")))

        self.enterContext(patch("app.core.bk_asr.moss_asr.resolve_cuda_python", return_value=Path(sys.executable)))
        self.enterContext(patch("app.core.bk_asr.moss_asr.moss_gpu_session.run", side_effect=decode))
        words = {0: [{"word": "長い発話です", "start_ms": 800, "end_ms": 9900}]}
        with patch("app.core.bk_asr.moss_asr.run_process", side_effect=align), \
                patch("app.core.bk_asr.moss_gpu_worker._run_optional_forced_aligner", return_value=words):
            result = engine._run()
        self.assertEqual(result["timing_origin"], TIMING_ORIGIN_REAL_WORD)
        self.assertNotIn("pending_alignment", result)
        self.assertTrue(engine._can_cache_result())
        with patch("app.core.bk_asr.moss_asr.run_process", side_effect=OSError("unavailable")):
            result = engine._run()
        self.assertEqual(result["timing_origin"], TIMING_ORIGIN_ESTIMATED)
        self.assertFalse(engine._can_cache_result())

    def test_moss_speaker_index_skips_empty_cues_and_normalizes_non_pcm16_audio(self):
        engine = MossASR(str(self.audio), model_dir=str(self.model_dir))
        segs = engine._make_segments({
            "timing_origin": "estimated_timestamp",
            "segments": [
                {"start": 0.0, "end": 0.5, "text": "   ", "speaker": "S0"},
                {"start": 0.5, "end": 2.0, "text": "有効な発話です。", "speaker": "S2"},
            ],
        })
        self.assertEqual(len(segs), 1)
        self.assertEqual(len(engine.speaker_metadata), 1)
        self.assertEqual(engine.speaker_metadata[0]["cue_index"], 0)
        self.assertEqual(engine.speaker_metadata[0]["speaker"], "S2")

        fake_mp3 = self.root / "input.mp3"
        fake_mp3.write_bytes(b"ID3fake-mp3-payload")
        mp3_engine = MossASR(str(fake_mp3), model_dir=str(self.model_dir))
        seen_worker_audio: list[str] = []

        def fake_ffmpeg(cmd, **_kw):
            out_wav = Path(cmd[-1])
            write_pcm16(out_wav, array("h", [250] * 16000), sample_rate=16000)

        def fake_start(cmd, **_kw):
            import io
            from unittest.mock import Mock

            cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            seen_worker_audio.append(cfg["audio_path"])
            Path(cfg["output_json"]).write_text(
                json.dumps({"timing_origin": "estimated_timestamp", "segments": [{"start": 0.0, "end": 1.0, "text": "変換成功。"}]}),
                encoding="utf-8",
            )
            proc = Mock(stdout=io.BytesIO(b"100% | MOSS done\n"))
            proc.wait.return_value = 0
            proc.poll.return_value = 0
            return proc

        with patch("app.core.bk_asr.moss_asr.resolve_cuda_python", return_value=Path(sys.executable)), \
                patch("app.core.bk_asr.moss_asr.run_process", side_effect=fake_ffmpeg) as ff_mock, \
                patch("app.core.bk_asr.moss_asr.start_process", side_effect=fake_start):
            payload = mp3_engine._run()
        self.assertEqual(ff_mock.call_count, 1)
        self.assertEqual(len(seen_worker_audio), 1)
        self.assertTrue(seen_worker_audio[0].endswith("moss_input_16k.wav"))
        self.assertEqual(payload["segments"][0]["text"], "変換成功。")


if __name__ == "__main__":
    unittest.main()

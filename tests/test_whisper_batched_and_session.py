"""M4 unit tests: Whisper persistent warm worker session, BatchedInferencePipeline mode, OOM backoff, and cache isolation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401

from app.core.bk_asr.faster_whisper import FasterWhisperASR
from app.core.bk_asr.gpu_runtime import app_temp_dir, gpu_worker_slot, worker_env
from app.core.bk_asr.whisper_gpu_worker import (
    DECODE_MODE_BATCHED,
    DECODE_MODE_SEQUENTIAL,
    transcribe_loaded,
)
from app.core.bk_asr.whisper_session import WhisperGpuSession, whisper_gpu_session
from app.core.utils.faster_whisper_runtime import ProgramInfo


def _write_fake_warm_whisper_worker(root: Path, pid_log: Path) -> Path:
    script = root / "fake_whisper_serve.py"
    script.write_text(
        f"""
import json, os, pathlib, sys
assert sys.argv[3] == "--serve"
pid_log = pathlib.Path({str(pid_log)!r})
with pid_log.open("a", encoding="utf-8") as fh:
    fh.write(f"BOOT:{{os.getpid()}}\\n")
for raw in sys.stdin.buffer:
    line = raw.decode("utf-8").strip()
    if not line:
        continue
    cfg_path, marker_path, log_path = map(pathlib.Path, json.loads(line))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    with log_path.open("a", encoding="utf-8") as lfh:
        lfh.write("50% | 5/10 | 00:01<<00:01 | 5.00 audio seconds/s\\n")
        lfh.write("100% | 10/10 | 00:02<<00:00 | 5.00 audio seconds/s\\n")
        lfh.flush()
    if cfg.get("fail_job"):
        marker_path.write_text(json.dumps({{"ok": False, "error": "simulated error"}}), encoding="utf-8")
        continue
    text = f"warm-{{cfg.get('decode_mode')}}-{{cfg.get('batch_size')}}"
    pathlib.Path(cfg["output_srt"]).write_text(
        f"1\\n00:00:00,200 --> 00:00:01,500\\n{{text}}\\n", encoding="utf-8"
    )
    if cfg.get("output_json"):
        pathlib.Path(cfg["output_json"]).write_text(
            json.dumps({{"segments": [], "language": "ja", "decode_mode": cfg.get("decode_mode")}}),
            encoding="utf-8",
        )
    marker_path.write_text(json.dumps({{"ok": True}}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    return script


class WhisperBatchedAndSessionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))
        self.model_dir = self.root / "models" / "faster-whisper-large-v3-turbo"
        self.model_dir.mkdir(parents=True)
        (self.model_dir / "model.bin").write_bytes(b"fake-ct2-weights")
        self.audio = self.root / "sample.wav"
        self.audio.write_bytes(b"RIFFfake")
        self.xxl_dir = self.root / "xxl"
        self.xxl_dir.mkdir()
        self.executable = self.xxl_dir / "faster-whisper-xxl.exe"
        self.executable.touch()
        self.silero = (
            self.xxl_dir / "_xxl_data" / "faster_whisper" / "assets" / "silero_v4" / "files" / "silero_vad.onnx"
        )
        self.silero.parent.mkdir(parents=True)
        self.silero.write_bytes(b"onnx")
        self.info = ProgramInfo(
            str(self.executable),
            "r245.4",
            "--batched --vad_method --ff_vocal_extract --word_timestamps --output_format [{json,srt}]",
            "r245.4:123:1",
        )

    def test_whisper_gpu_session_reuses_worker_tails_progress_and_evicts_on_gpu_handoff(self):
        pid_log = self.root / "pids.log"
        worker = _write_fake_warm_whisper_worker(self.root, pid_log)
        session = WhisperGpuSession(idle_seconds=60)
        self.addCleanup(session.close)

        lines_seen: list[str] = []
        for idx in range(2):
            cfg_path = self.root / f"job_{idx}.json"
            out_srt = self.root / f"out_{idx}.srt"
            cfg_path.write_text(
                json.dumps({
                    "audio_path": str(self.audio),
                    "output_srt": str(out_srt),
                    "decode_mode": "batched",
                    "batch_size": 8,
                }),
                encoding="utf-8",
            )
            started, rc, detail = session.run(
                python=Path(sys.executable),
                worker_script=worker,
                model_dir=self.model_dir,
                compute_type="float16",
                config_path=cfg_path,
                env=worker_env(cpu_threads=2),
                on_line=lines_seen.append,
                timeout=30,
            )
            self.assertTrue(started)
            self.assertEqual(rc, 0, detail)
            self.assertIn("warm-batched-8", out_srt.read_text(encoding="utf-8"))

        boots = [line for line in pid_log.read_text(encoding="utf-8").splitlines() if line.startswith("BOOT:")]
        self.assertEqual(len(boots), 1, "Second job should reuse the warm worker process")
        self.assertTrue(any("50%" in line for line in lines_seen))
        self.assertTrue(session.is_alive())

        # gpu_worker_slot(keep_whisper=False) must evict whisper_gpu_session before another GPU engine runs.
        with patch("app.core.bk_asr.gpu_runtime.whisper_gpu_session", session):
            with gpu_worker_slot(True, keep_whisper=True):
                self.assertTrue(session.is_alive())
            with gpu_worker_slot(True, keep_whisper=False):
                self.assertFalse(session.is_alive())

    def test_transcribe_loaded_batched_mode_captures_vad_and_backs_off_on_oom(self):
        fake_word = SimpleNamespace(start=0.2, end=1.1, word="テスト。", probability=0.95)
        fake_seg = SimpleNamespace(
            start=0.2,
            end=1.1,
            text="テスト。",
            words=[fake_word],
            tokens=[1, 2],
            avg_logprob=-0.1,
            compression_ratio=1.1,
            no_speech_prob=0.01,
            temperature=0.0,
            seek=0,
        )
        fake_info = SimpleNamespace(duration=2.0, language="ja")

        batched_attempts: list[int] = []
        sequential_calls: list[dict] = []

        class FakeModel:
            def transcribe(self, _audio_path, **kwargs):
                sequential_calls.append(kwargs)
                return iter([fake_seg]), fake_info

        class FakeBatched:
            def __init__(self, model):
                self.model = model

            def transcribe(self, _audio_path, **kwargs):
                bs = int(kwargs["batch_size"])
                batched_attempts.append(bs)
                # Verify batched pipeline keeps real timestamps enabled and receives Silero v4 VAD.
                if kwargs.get("without_timestamps") is not False or not kwargs.get("word_timestamps"):
                    raise AssertionError("batched mode must keep timestamps enabled")
                # Invoke the monkeypatched VAD hook to prove Silero v4 spans are recorded.
                fw_ns.get_speech_timestamps(b"pcm", kwargs.get("vad_parameters"), sampling_rate=16000)
                if bs >= 4:
                    raise RuntimeError("CUDA out of memory")
                return iter([fake_seg]), fake_info

        fw_ns = SimpleNamespace(
            VadOptions=lambda **kw: SimpleNamespace(**kw),
            get_speech_timestamps=None,
        )

        out_srt = self.root / "batched.srt"
        out_json = self.root / "batched.json"
        emitted: list[str] = []

        with patch(
            "app.core.bk_asr.whisper_gpu_worker.build_silero_v4_speech_timestamps",
            return_value=lambda audio, vad_options=None, sampling_rate=16000, window_size_samples=1536: [
                {"start": 1600, "end": 19200}
            ],
        ):
            transcribe_loaded(
                FakeModel(),
                fw_ns,
                FakeBatched,
                {
                    "audio_path": str(self.audio),
                    "output_srt": str(out_srt),
                    "output_json": str(out_json),
                    "decode_mode": DECODE_MODE_BATCHED,
                    "batch_size": 8,
                    "language": "ja",
                    "vad_filter": True,
                    "vad_threshold": 0.4,
                    "silero_v4_onnx": str(self.silero),
                    "word_timestamps": True,
                },
                emit=emitted.append,
            )

        self.assertEqual(batched_attempts, [8, 4, 2])
        self.assertEqual(sequential_calls, [])
        self.assertIsNone(fw_ns.get_speech_timestamps)
        self.assertIn("テスト。", out_srt.read_text(encoding="utf-8"))
        meta = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(meta["decode_mode"], DECODE_MODE_BATCHED)
        self.assertEqual(meta["batch_size"], 2)
        self.assertEqual(meta["vad_speech_spans"][0]["start_ms"], 100)
        self.assertEqual(meta["vad_speech_spans"][0]["end_ms"], 1200)

        # If even batch_size=2 OOMs, fall back cleanly to sequential decoding.
        batched_attempts.clear()

        class AlwaysOomBatched(FakeBatched):
            def transcribe(self, _audio_path, **kwargs):
                batched_attempts.append(int(kwargs["batch_size"]))
                raise RuntimeError("CUDA out of memory")

        out_srt2 = self.root / "fallback.srt"
        out_json2 = self.root / "fallback.json"
        with patch(
            "app.core.bk_asr.whisper_gpu_worker.build_silero_v4_speech_timestamps",
            return_value=lambda audio, vad_options=None, sampling_rate=16000, window_size_samples=1536: [],
        ):
            transcribe_loaded(
                FakeModel(),
                fw_ns,
                AlwaysOomBatched,
                {
                    "audio_path": str(self.audio),
                    "output_srt": str(out_srt2),
                    "output_json": str(out_json2),
                    "decode_mode": DECODE_MODE_BATCHED,
                    "batch_size": 4,
                    "language": "ja",
                    "vad_filter": True,
                    "silero_v4_onnx": str(self.silero),
                    "word_timestamps": True,
                },
                emit=emitted.append,
            )

        self.assertEqual(batched_attempts, [4, 2])
        self.assertEqual(len(sequential_calls), 1)
        meta2 = json.loads(out_json2.read_text(encoding="utf-8"))
        self.assertEqual(meta2["decode_mode"], DECODE_MODE_SEQUENTIAL)
        self.assertEqual(meta2["batch_size"], 1)

    def test_faster_whisper_cache_key_isolates_batched_from_sequential(self):
        with patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=self.info), \
                patch("app.core.bk_asr.base.CacheManager"), \
                patch("app.core.bk_asr.faster_whisper.MODEL_PATH", self.root / "models"), \
                patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=Path(sys.executable)):
            base_args = dict(
                audio_path=str(self.audio),
                faster_whisper_program=str(self.executable),
                whisper_model="large-v3-turbo",
                model_dir=str(self.root / "models"),
                language="ja",
                device="cuda",
                vad_filter=True,
                vad_method="silero_v4",
                prepared_dialogue=True,
                audit_dir=self.root / "audit",
                hallucination_filter={"enabled": False},
            )
            seq_default = FasterWhisperASR(**base_args)
            seq_explicit = FasterWhisperASR(**base_args, decode_mode="sequential", batch_size=16)
            batched_8 = FasterWhisperASR(**base_args, decode_mode="batched", batch_size=8)
            batched_16 = FasterWhisperASR(**base_args, decode_mode="batched", batch_size=16)

            self.assertEqual(seq_default._get_key(), seq_explicit._get_key())
            self.assertNotEqual(seq_default._get_key(), batched_8._get_key())
            self.assertNotEqual(batched_8._get_key(), batched_16._get_key())

    def test_actual_worker_metadata_controls_telemetry_and_cache_after_oom(self):
        import app.core.bk_asr.faster_whisper as fw

        def worker(**kwargs):
            cfg = json.loads(kwargs["config_path"].read_text(encoding="utf-8"))
            Path(cfg["output_srt"]).write_text("1\n00:00:00,100 --> 00:00:01,200\nこんにちは。\n", encoding="utf-8")
            if cfg.get("output_json"):
                Path(cfg["output_json"]).write_text('{"segments":[]}', encoding="utf-8")
            Path(cfg["run_info"]).write_text(json.dumps({
                "decode_mode": actual, "batch_size": size, "fallback_reasons": reasons,
            }), encoding="utf-8")
            return True, 0, ""

        with patch.object(fw, "inspect_program", return_value=self.info), \
                patch("app.core.bk_asr.base.CacheManager"), \
                patch.object(fw, "MODEL_PATH", self.root / "models"), \
                patch.object(fw, "resolve_ct2_cuda_python", return_value=Path(sys.executable)), \
                patch.object(fw.whisper_gpu_session, "run", side_effect=worker):
            for actual, size, reasons in (("batched", 4, ["cuda_oom"]), ("sequential", 1, ["cuda_oom"]),
                                          ("sequential", 1, ["vad_disabled"]), ("batched", 8, [])):
                engine = FasterWhisperASR(
                    audio_path=str(self.audio), faster_whisper_program=str(self.executable),
                    whisper_model="large-v3-turbo", model_dir=str(self.root / "models"),
                    language="ja", device="cuda", vad_filter=True, vad_method="silero_v4",
                    prepared_dialogue=True, audit_dir=self.root / "audit",
                    hallucination_filter={"enabled": False}, decode_mode="batched",
                    batch_size=8, persistent_worker=True,
                )
                engine._run()
                self.assertEqual((engine.last_run["decode_mode"], engine.last_run["batch_size"]), (actual, size))
                self.assertEqual(engine.last_run["attempts"][0]["oom"], "cuda_oom" in reasons)
                self.assertEqual(engine._can_cache_result(), not reasons)

    def test_faster_whisper_persistent_worker_runs_end_to_end_via_session(self):
        pid_log = self.root / "fw_pids.log"
        fake_worker = _write_fake_warm_whisper_worker(self.root, pid_log)
        session = WhisperGpuSession(idle_seconds=60)
        self.addCleanup(session.close)

        real_run = session.run

        def redirected_run(**kwargs):
            kwargs["worker_script"] = fake_worker
            return real_run(**kwargs)

        with patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=self.info), \
                patch("app.core.bk_asr.base.CacheManager"), \
                patch("app.core.bk_asr.faster_whisper.MODEL_PATH", self.root / "models"), \
                patch("app.core.bk_asr.faster_whisper.resolve_ct2_cuda_python", return_value=Path(sys.executable)), \
                patch("app.core.bk_asr.faster_whisper.whisper_gpu_session", session), \
                patch("app.core.bk_asr.gpu_runtime.whisper_gpu_session", session), \
                patch.object(session, "run", side_effect=redirected_run):
            engine = FasterWhisperASR(
                audio_path=str(self.audio),
                faster_whisper_program=str(self.executable),
                whisper_model="large-v3-turbo",
                model_dir=str(self.root / "models"),
                language="ja",
                device="cuda",
                vad_filter=True,
                vad_method="silero_v4",
                prepared_dialogue=True,
                audit_dir=self.root / "audit",
                hallucination_filter={"enabled": False},
                decode_mode="batched",
                batch_size=8,
                persistent_worker=True,
            )
            srt = engine._run()
            self.assertIn("warm-batched-8", srt)
            self.assertTrue(engine.last_run["persistent_worker"])
            self.assertEqual(engine.last_run["decode_mode"], "batched")
            self.assertEqual(engine.last_run["batch_size"], 8)


if __name__ == "__main__":
    unittest.main()

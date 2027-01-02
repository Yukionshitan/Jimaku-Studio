from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import wave

import isolated_app_data  # noqa: F401
from app.core.bk_asr import qwen_gpu_worker, qwen_runner
from app.core.bk_asr.audio_clips import write_pcm16
from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.bk_asr.hallucination_filter import filter_hallucinations
from app.core.bk_asr.qwen_gpu_worker import (
    backend_id_for_model,
    decode_loaded,
    echoes_context,
    permitted_context,
    plan_duration_buckets,
    transcribe_batch,
)
from app.core.bk_asr.row_retranscriber import MultiPassRowResult, acoustic_cache_compatible
from tests.test_hallucination_filter import cue, evidence


class QwenStartupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))

    def test_native_clip_uses_signed_pcm16_scale(self):
        path = self.root / "native.wav"
        samples = array("h", [-32768, -1, 0, 1, 32767])
        write_pcm16(path, samples)
        # NumPy is installed only in runtime-gpu. Check the conversion contract
        # here without importing the GPU dependencies into desktop tests.
        numpy = MagicMock()
        with patch.dict(sys.modules, numpy=numpy):
            data, rate = qwen_gpu_worker._qwen_audio(str(path))
        numpy.asarray.assert_called_once_with(samples, dtype=numpy.float32)
        numpy.asarray.return_value.__truediv__.assert_called_once_with(32768.0)
        self.assertIs(data, numpy.asarray.return_value.__truediv__.return_value)
        self.assertEqual(rate, 16000)

    def test_non_native_and_incomplete_audio_use_original_loader(self):
        path = self.root / "other.wav"
        for channels, width, rate, size in (
            (2, 2, 16000, 80), (1, 1, 16000, 40), (1, 2, 44100, 40), (1, 2, 16000, 0),
        ):
            with self.subTest(channels=channels, width=width, rate=rate, size=size):
                with wave.open(str(path), "wb") as clip:
                    clip.setparams((channels, width, rate, 0, "NONE", ""))
                    clip.writeframes(bytes(size))
                self.assertEqual(qwen_gpu_worker._qwen_audio(str(path)), str(path))
        write_pcm16(path, array("h", [1, 2, 3]))
        path.write_bytes(path.read_bytes()[:-2])
        self.assertEqual(qwen_gpu_worker._qwen_audio(str(path)), str(path))
        path.unlink()
        self.assertEqual(qwen_gpu_worker._qwen_audio(str(path)), str(path))

    def test_prepared_audio_reused_on_oom_and_echo(self):
        clips = [{"path": "one.wav"}, {"path": "two.wav"}]
        first, second = (object(), 16000), (object(), 16000)
        model = Mock()
        model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"), [SimpleNamespace(text="東京")],
            [SimpleNamespace(text="良い")], [SimpleNamespace(text="はい")],
        ]
        with patch.object(qwen_gpu_worker, "_qwen_audio", side_effect=[first, second]) as prepare, \
                patch.object(qwen_gpu_worker, "permitted_context", side_effect=["東京", ""]):
            results = list(transcribe_batch(model, clips))
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual([r.text for r in results], ["はい", "良い"])
        self.assertEqual([call.kwargs["audio"] for call in model.transcribe.call_args_list],
                         [[first, second], [first], [second], first])
        self.assertEqual(model.transcribe.call_args_list[-1].kwargs["context"], "")

    def test_no_cuda_never_starts_warmup(self):
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, torch=torch), \
                patch.object(qwen_gpu_worker, "enable_cuda_blocking_sync"), \
                patch.object(qwen_gpu_worker, "_warm_generation_ops") as warmup:
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                qwen_gpu_worker.load_model(self.root)
        warmup.assert_not_called()

    def test_warmup_overlaps_loading_and_optional_failure_preserves_bf16(self):
        started, loading = threading.Event(), threading.Event()
        torch, qwen, pykakasi = MagicMock(), Mock(), Mock()
        model = object()

        def warmup(_torch):
            started.set()
            self.assertTrue(loading.wait(3))
            raise RuntimeError("optional kernel unavailable")

        def load(*args, **kwargs):
            self.assertTrue(started.wait(3))
            loading.set()
            return model

        qwen.Qwen3ASRModel.from_pretrained.side_effect = load
        with patch.dict(sys.modules, torch=torch, qwen_asr=qwen, pykakasi=pykakasi), \
                patch.object(qwen_gpu_worker, "enable_cuda_blocking_sync"), \
                patch.object(qwen_gpu_worker, "_warm_generation_ops", side_effect=warmup), \
                patch.object(sys, "stderr"):
            loaded, _ = qwen_gpu_worker.load_model(self.root)
        self.assertIs(loaded, model)
        kwargs = qwen.Qwen3ASRModel.from_pretrained.call_args.kwargs
        self.assertIs(kwargs["dtype"], torch.bfloat16)
        self.assertTrue(kwargs["local_files_only"])


class GpuQwenTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=app_temp_dir())))

    def models(self):
        models = self.root / "models"
        cpu = models / qwen_runner.QWEN_MODEL_FOLDER
        cpu.mkdir(parents=True)
        (cpu / "decoder.int8.onnx").touch()
        gpu = models / qwen_runner.QWEN_GPU_MODEL_FOLDER
        gpu.mkdir()
        (gpu / "config.json").write_text("{}", encoding="utf-8")
        (gpu / "model.safetensors").touch()
        self.enterContext(patch.object(qwen_runner, "MODEL_PATH", models))
        self.enterContext(patch.object(qwen_runner, "resolve_gpu_python", return_value=self.root / "python.exe"))
        return cpu, gpu

    def test_explicit_dir_is_not_replaced_by_installed_gpu_or_cpu(self):
        cpu, gpu = self.models()
        self.assertEqual(qwen_runner.QwenLocalRunner().gpu_model_dir, gpu)
        self.assertEqual(qwen_runner.QwenLocalRunner(model_dir=cpu).model_dir, cpu)
        self.assertIsNone(qwen_runner.QwenLocalRunner(model_dir=cpu).gpu_model_dir)
        self.assertFalse(qwen_runner.QwenLocalRunner(model_dir=self.root / "missing").available)

    def test_gpu_failure_retries_only_missing_indices_on_cpu(self):
        cpu, gpu = self.models()
        calls = []

        def run(command, **kwargs):
            manifest = json.loads(Path(command[-2]).read_text(encoding="utf-8"))
            calls.append((command, [item["index"] for item in manifest], kwargs.get("env", {})))
            entry = {"index": manifest[0]["index"], "text": "読めた"}
            if len(calls) == 1:
                entry["backend"] = "qwen3_1.7b_gpu"
            Path(command[-1]).write_text(json.dumps(entry) + "\n", encoding="utf-8")
            if len(calls) == 1:
                with Path(command[-1]).open("ab") as output:
                    output.write(b'{"index":8,"text":"' + "聞".encode("utf-8")[:2])
                raise subprocess.CalledProcessError(1, command, stderr=b"CUDA out of memory")

        with patch.dict(os.environ, {}, clear=False), \
                patch.object(qwen_runner, "resolve_cuda_python", return_value=self.root / "python.exe"), \
                patch.object(qwen_runner, "run_process", side_effect=run):
            os.environ.pop("OMP_NUM_THREADS", None)
            results = qwen_runner.QwenLocalRunner().run_manifest(
                [{"index": i, "path": "clip.wav"} for i in (5, 8)], self.root,
            )
        self.assertEqual([indices for _, indices, _ in calls], [[5, 8], [8]])
        self.assertIn(str(gpu), calls[0][0])
        self.assertIn(str(cpu), calls[1][0])
        self.assertEqual(calls[0][2]["KMP_BLOCKTIME"], "0")
        self.assertEqual(calls[0][2]["OMP_NUM_THREADS"], "2")
        self.assertEqual(calls[1][2]["KMP_BLOCKTIME"], "0")
        self.assertNotIn("OMP_NUM_THREADS", calls[1][2])
        self.assertEqual(results[5]["backend"], "qwen3_1.7b_gpu")
        self.assertEqual(set(results), {5, 8})

    @patch.object(qwen_gpu_worker, "_qwen_audio", new=str)
    def test_low_energy_disables_context_and_echo_runs_without_context(self):
        loud, quiet = self.root / "loud.wav", self.root / "quiet.wav"
        write_pcm16(loud, array("h", [2000, -2000]) * 8000)
        write_pcm16(quiet, array("h", [100, -100]) * 8000)
        context = "登場人物：佐々木様。作品背景：ホテルのマナー研修。"
        quiet_entry = {"path": str(quiet), "context": context}
        self.assertEqual(permitted_context(quiet_entry), "")
        self.assertEqual(permitted_context({"path": str(loud)}), "")
        model = Mock()
        model.transcribe.side_effect = [
            [SimpleNamespace(text=context), SimpleNamespace(text="")],
            [SimpleNamespace(text="承知しました。")],
        ]
        results = list(transcribe_batch(model, [{"path": str(loud), "context": context}, quiet_entry]))
        self.assertEqual([result.text for result in results], ["承知しました。", ""])
        self.assertEqual(model.transcribe.call_args_list[0].kwargs["context"], [context, ""])
        self.assertEqual(model.transcribe.call_args_list[1].kwargs["context"], "")
        self.assertTrue(echoes_context("佐々木。", "天神羽衣、佐々木、コンシェルジュ"))
        self.assertFalse(echoes_context("佐々木さんが来ました。", "天神羽衣、佐々木、コンシェルジュ"))
        self.assertEqual(model.transcribe.call_args_list[1].kwargs["audio"], str(loud))

    def test_cpu_fallback_does_not_populate_a_gpu_verified_transcript_cache(self):
        from app.core.bk_asr.faster_whisper import FasterWhisperASR

        cpu, gpu = self.models()
        engine = object.__new__(FasterWhisperASR)
        engine.model_dir = gpu.parent
        engine.audio_path = self.root / "clip.wav"
        engine.repair_model = None
        engine.last_run = {}
        write_pcm16(engine.audio_path, array("h", [2000]) * 16000)
        with patch("app.core.bk_asr.faster_whisper.resolve_cuda_python", return_value=None):
            self.assertEqual(engine._resolve_verify_qwen_dir(), cpu)
        for expected, actual, cacheable in [
            (gpu, "qwen3_0.6b_cpu", False), (cpu, "qwen3_0.6b_cpu", True),
            (gpu, "qwen3_1.7b_gpu", True),
        ]:
            with self.subTest(expected=expected, actual=actual), (
                patch.object(engine, "_resolve_verify_qwen_dir", return_value=expected)
            ), patch.object(qwen_runner.QwenLocalRunner, "run_manifest",
                            return_value={0: {"text": "確認", "backend": actual}}):
                engine._verify_phrases_many([(0, 900)], None, language="ja")
                self.assertEqual(engine._can_cache_result(), cacheable)

    def test_qwen_empty_result_preserves_the_line_for_review(self):
        item = evidence(text="次の動画でお会いしましょう。")
        seg = cue(item)
        decisions = []
        kept, removed = filter_hallucinations(
            [seg], [item], language="ja", decisions=decisions,
            verify_phrase=lambda *_: [],
            verification_sources={(round(item["start"] * 1000), round(item["end"] * 1000)): "qwen"},
        )
        self.assertEqual((kept, removed), ([seg], []))
        self.assertEqual(decisions[0]["reason"], "qwen_retry_empty_unconfirmed")

    def test_echoes_context_catches_partial_glossary_dump_without_blocking_dialogue(self):
        glossary = "佐々木、羽衣、洗脳、バイブ、ペット"
        self.assertTrue(echoes_context("あっ、佐々木、羽衣、洗脳", glossary))
        self.assertTrue(echoes_context("佐々木、洗脳", glossary))
        self.assertFalse(echoes_context("佐々木様、羽衣様がお待ちです。", glossary))

    def test_qwen_review_decisions_do_not_block_asr_cache_while_failures_do(self):
        from app.core.bk_asr.faster_whisper import FasterWhisperASR
        from app.core.bk_asr.hallucination_audit import unresolved_verification_regions
        from app.core.bk_asr.hallucination_phrases import load_phrase_catalog
        from app.core.bk_asr.hallucination_settings import HallucinationConfig

        engine = object.__new__(FasterWhisperASR)
        engine.audit_dir = self.root / "audit"
        engine.source_name = "demo.wav"
        engine.model_path = "large-v3"
        engine.crc32_hex = "deadbeef"
        engine.phrase_catalog = load_phrase_catalog("ja")
        engine.hallucination_config = HallucinationConfig()
        engine._get_key = lambda: "deadbeef-key"
        engine.last_run = {}

        review_decisions = [{
            "start_ms": 1000, "end_ms": 5000, "text": "お疲れ様でした。",
            "decision": "kept", "reason": "qwen_retry_diverged",
            "evidence": {"verification_engine": "qwen", "verification_text": "あ"},
        }]
        engine._save_filter_report("checked", review_decisions, [])
        self.assertEqual(engine.last_run["hallucination_check"]["unresolved_regions"], 1)
        self.assertEqual(engine.last_run["hallucination_check"]["cache_blocking_regions"], 0)
        self.assertTrue(engine._can_cache_result())
        self.assertFalse(engine.last_run["hallucination_check"]["report_path"].endswith("-unresolved.json"))
        self.assertEqual(len(unresolved_verification_regions(review_decisions)), 1)

        failed_decisions = [{
            "start_ms": 1000, "end_ms": 5000, "text": "お疲れ様でした。",
            "decision": "kept", "reason": "suspicious_known_phrase_retry_failed",
            "evidence": {"verification_engine": "qwen"},
        }]
        engine._save_filter_report("checked", failed_decisions, [])
        self.assertEqual(engine.last_run["hallucination_check"]["cache_blocking_regions"], 1)
        self.assertFalse(engine._can_cache_result())
        self.assertTrue(engine.last_run["hallucination_check"]["report_path"].endswith("-unresolved.json"))

    @patch.object(qwen_gpu_worker, "_qwen_audio", new=str)
    def test_duration_bucketing_expands_short_clips_to_16_and_preserves_original_indices(self):
        manifest_entries = []
        # 18 short clips (2s each) + 10 medium clips (8s each) + 1 long clip (45s)
        for i in range(18):
            p = self.root / f"short_{i}.wav"
            write_pcm16(p, array("h", [1200, -1200]) * (16000 * 1))  # 2s
            manifest_entries.append({"index": 100 + i, "path": str(p), "whisper": f"短{i}"})
        for i in range(10):
            p = self.root / f"med_{i}.wav"
            write_pcm16(p, array("h", [1200, -1200]) * (16000 * 4))  # 8s
            manifest_entries.append({"index": 200 + i, "path": str(p), "whisper": f"中{i}"})
        long_p = self.root / "long.wav"
        write_pcm16(long_p, array("h", [1200, -1200]) * (16000 * 22))  # 44s
        manifest_entries.append({"index": 9, "path": str(long_p), "whisper": "長"})
        # Reverse input order to verify sorting & index fidelity.
        manifest_entries.reverse()

        buckets = plan_duration_buckets(manifest_entries)
        # First bucket holds 16 short clips (<=6s expands to 16), remainder sorted by duration.
        self.assertEqual(len(buckets[0]), 16)
        self.assertTrue(all(len(b) <= 16 for b in buckets))
        self.assertEqual(buckets[-1][-1]["index"], 9)

        manifest_path = self.root / "manifest.json"
        output_path = self.root / "out.jsonl"
        manifest_path.write_text(json.dumps(manifest_entries, ensure_ascii=False), encoding="utf-8")

        seen = []

        class _FakeModel:
            def transcribe(self, audio, language, context):
                seen.append(len(audio))
                return [
                    SimpleNamespace(text=f"txt:{Path(f).stem}", language="Japanese")
                    for f in audio
                ]

        class _FakeKakasi:
            def convert(self, text):
                return [{"hira": text}]

        decode_loaded(_FakeModel(), _FakeKakasi(), manifest_path, output_path, backend_id="qwen3_1.7b_gpu")
        rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_index = {row["index"]: row for row in rows}
        self.assertEqual([row["index"] for row in rows], [entry["index"] for entry in manifest_entries])
        self.assertEqual(seen, [len(manifest_entries[i:i + 4]) for i in range(0, len(manifest_entries), 4)])
        self.assertEqual(len(by_index), len(manifest_entries))
        self.assertEqual(by_index[9]["text"], "txt:long")
        self.assertEqual(by_index[100]["text"], "txt:short_0")
        self.assertEqual(by_index[209]["text"], "txt:med_9")
        self.assertTrue(all(row["backend"] == "qwen3_1.7b_gpu" for row in rows))

    @patch.object(qwen_gpu_worker, "_qwen_audio", new=str)
    def test_oom_backoff_splits_batch_down_to_single_and_recovers_all_clips(self):
        entries = []
        for i in range(8):
            p = self.root / f"oom_{i}.wav"
            write_pcm16(p, array("h", [1500, -1500]) * 8000)
            entries.append({"index": i, "path": str(p), "context": ""})

        seen_sizes = []

        class _OomModel:
            def transcribe(self, audio, language, context):
                seen_sizes.append(len(audio))
                if len(audio) > 2:
                    raise RuntimeError("CUDA out of memory while decoding batch")
                return [SimpleNamespace(text=f"ok-{Path(f).stem}") for f in audio]

        out = list(transcribe_batch(_OomModel(), entries))
        self.assertEqual([r.text for r in out], [f"ok-oom_{i}" for i in range(8)])
        # Halves cleanly: 8 -> 4 -> 2, never fails.
        self.assertIn(8, seen_sizes)
        self.assertIn(4, seen_sizes)
        self.assertIn(2, seen_sizes)

    @patch.object(qwen_gpu_worker, "_qwen_audio", new=str)
    def test_multiple_context_echoes_retry_together_in_single_batch_call(self):
        context = "登場人物：佐々木様。作品背景：ホテルのマナー研修。"
        clips = []
        for i in range(3):
            p = self.root / f"echo_{i}.wav"
            write_pcm16(p, array("h", [2000, -2000]) * 8000)
            clips.append({"path": str(p), "context": context})

        model = Mock()
        model.transcribe.side_effect = [
            [
                SimpleNamespace(text=context),
                SimpleNamespace(text="普通のセリフです。"),
                SimpleNamespace(text=context),
            ],
            [
                SimpleNamespace(text="承知しました。"),
                SimpleNamespace(text="失礼します。"),
            ],
        ]
        results = list(transcribe_batch(model, clips))
        self.assertEqual([r.text for r in results], ["承知しました。", "普通のセリフです。", "失礼します。"])
        # Exactly 2 calls total: 1 initial batch + 1 consolidated batch retry for both echoed clips.
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertEqual(model.transcribe.call_args_list[1].kwargs["audio"], [clips[0]["path"], clips[2]["path"]])
        self.assertEqual(model.transcribe.call_args_list[1].kwargs["context"], ["", ""])

    def test_acoustic_backend_cache_isolation_between_qwen_models(self):
        self.assertEqual(backend_id_for_model(Path("Qwen3-ASR-1.7B")), "qwen3_1.7b_gpu")
        self.assertEqual(backend_id_for_model(Path("Qwen3-ASR-0.6B")), "qwen3_0.6b_gpu")

        entry_17b = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=0, end_ms=1000, current_text="あ",
            acoustic_backend="qwen3_1.7b_gpu",
        )
        restored = MultiPassRowResult.from_dict(entry_17b.to_dict())
        self.assertEqual(restored.acoustic_backend, "qwen3_1.7b_gpu")
        self.assertTrue(acoustic_cache_compatible(restored, "qwen3_1.7b_gpu"))
        self.assertFalse(acoustic_cache_compatible(restored, "qwen3_0.6b_gpu"))

        legacy = MultiPassRowResult(
            row_index=0, row_key="1", start_ms=0, end_ms=1000, current_text="あ",
            acoustic_backend="",
        )
        self.assertFalse(acoustic_cache_compatible(legacy, "qwen3_1.7b_gpu"))
        self.assertFalse(acoustic_cache_compatible(legacy, "qwen3_0.6b_gpu"))

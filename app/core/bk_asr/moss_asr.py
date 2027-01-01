"""MOSS 0.9B experimental ASR backend with strict ASREvidenceTrack contract compliance."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Optional
import wave

from app.config import BIN_PATH, MODEL_PATH
from app.core.entities import SEGMENTATION_BACKEND_LEGACY
from app.core.utils.cancellation import check_cancelled, run_process, start_process
from app.core.utils.logger import setup_logger
from .asr_data import ASRDataSeg, TIMING_ORIGIN_ESTIMATED, TIMING_ORIGIN_REAL_WORD
from .asr_evidence import ASREvidenceTrack, build_from_segments
from .audio_clips import is_pcm16_mono
from .base import BaseASR
from .gpu_runtime import app_temp_dir, gpu_worker_slot, resolve_cuda_python, worker_env
from .moss_gpu_worker import (
    COMPILE_MODE_EAGER,
    MOSS_WORKER_VERSION,
    normalize_compile_mode,
)
from .moss_session import moss_gpu_session

logger = setup_logger("moss_asr")

_PCT_RE = re.compile(r"\b(\d{1,3})%")
_DEFAULT_MOSS_FOLDERS = (
    "MOSS-Transcribe-Diarize",
    "moss-transcribe-diarize",
    "MOSS-0.9B",
    "moss-0.9b",
)


def _complete_snapshot(folder: Path) -> bool:
    """Validate the OpenMOSS local loading contract without importing model code."""
    def present(name):
        file = folder / name
        return file.is_file() and file.stat().st_size > 0

    try:
        meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("model_type") != "moss_transcribe_diarize":
            return False
        required = ("tokenizer.json", "tokenizer_config.json", "processor_config.json",
                    "preprocessor_config.json", "chat_template.jinja")
        if not all(map(present, required)):
            return False
        for key in ("AutoConfig", "AutoModelForCausalLM", "AutoProcessor"):
            module, _ = meta["auto_map"][key].rsplit(".", 1)
            if not module.isidentifier() or not present(module + ".py"):
                return False
        if present("model.safetensors"):
            return True
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
        return bool(shards) and all(Path(name).name == name and name.endswith(".safetensors")
                                    and present(name) for name in shards)
    except (OSError, KeyError, TypeError, AttributeError, ValueError):
        return False


def resolve_moss_model_dir(explicit_dir: str = "") -> Optional[Path]:
    """Locate a local MOSS 0.9B weights directory without triggering network downloads."""
    candidates = [Path(explicit_dir)] if explicit_dir else [
        Path(MODEL_PATH) / folder for folder in _DEFAULT_MOSS_FOLDERS
    ]
    return next((folder.resolve() for folder in candidates if _complete_snapshot(folder)), None)


def _dir_fingerprint(folder: Optional[Path]) -> str:
    if folder is None or not folder.is_dir():
        return ""
    parts: list[str] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".json", ".safetensors", ".bin", ".txt", ".model", ".jinja", ".py"):
            continue
        try:
            st = path.stat()
            parts.append(f"{path.name}:{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            continue
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


class MossASR(BaseASR):
    """Independent experimental MOSS 0.9B ASR engine with isolated cache and strict timing metadata."""

    requires_audio_bytes = False

    def __init__(
        self,
        audio_path: str,
        *,
        language: str = "ja",
        model_dir: str = "",
        compile_mode: str = COMPILE_MODE_EAGER,
        aligner_dir: str = "",
        prompt: str = "",
        use_cache: bool = False,
        need_word_time_stamp: bool = False,
        persistent_worker: bool = False,
        segmentation_backend: str = SEGMENTATION_BACKEND_LEGACY,
    ) -> None:
        self.language = str(language or "ja")
        self.explicit_model_dir = str(model_dir or "").strip()
        self.compile_mode = normalize_compile_mode(compile_mode)
        self.aligner_dir = str(aligner_dir or "").strip()
        self.prompt = str(prompt or "").strip()
        self.persistent_worker = bool(persistent_worker)
        self.need_word_time_stamp = bool(need_word_time_stamp)
        self.last_run: dict[str, Any] = {}
        self.speaker_metadata: list[dict[str, Any]] = []
        super().__init__(audio_path, use_cache=use_cache, segmentation_backend=segmentation_backend)

    def _resolved_model_dir(self) -> Optional[Path]:
        return resolve_moss_model_dir(self.explicit_model_dir)

    def _can_cache_result(self) -> bool:
        return (
            not self.last_run.get("alignment_incomplete", False)
            and bool(self.last_run.get("segment_count", 0))
        )

    def _identity_payload(self) -> str:
        model_dir = self._resolved_model_dir()
        align_dir = Path(self.aligner_dir) if self.aligner_dir else None
        payload = {
            "engine": "moss_0.9b",
            "worker_version": MOSS_WORKER_VERSION,
            "model_dir": str(model_dir or self.explicit_model_dir),
            "model_fp": _dir_fingerprint(model_dir),
            "compile_mode": self.compile_mode,
            "language": self.language,
            "prompt": self.prompt,
            "aligner_fp": _dir_fingerprint(align_dir),
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _config_hash(self) -> str:
        return hashlib.sha256(self._identity_payload().encode("utf-8")).hexdigest()

    def _get_key(self) -> str:
        digest = hashlib.md5(self._identity_payload().encode("utf-8")).hexdigest()
        return f"{self.crc32_hex}-moss-{digest}"

    def _make_segments(self, resp_data: dict) -> list[ASRDataSeg]:
        segments: list[ASRDataSeg] = []
        self.speaker_metadata = []
        if not isinstance(resp_data, dict):
            return segments
        track_origin = str(resp_data.get("timing_origin") or TIMING_ORIGIN_ESTIMATED)
        for item in resp_data.get("segments") or ():
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            start_ms = max(0, int(round(float(item.get("start", 0.0)) * 1000)))
            end_ms = max(start_ms + 50, int(round(float(item.get("end", 0.0)) * 1000)))
            seg_origin = str(item.get("timing_origin") or track_origin)
            seg = ASRDataSeg(
                text=text,
                start_time=start_ms,
                end_time=end_ms,
                timing_origin=seg_origin,
            )
            segments.append(seg)
            speaker = str(item.get("speaker") or "").strip()
            if speaker:
                self.speaker_metadata.append({
                    "cue_index": len(segments) - 1,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "speaker": speaker,
                })
        return segments

    def _build_evidence_track(self, resp_data: dict, segments: list[ASRDataSeg]) -> ASREvidenceTrack:
        raw_words = list(resp_data.get("words") or []) if isinstance(resp_data, dict) else []
        raw_origin = str(resp_data.get("timing_origin") or TIMING_ORIGIN_ESTIMATED) if isinstance(resp_data, dict) else TIMING_ORIGIN_ESTIMATED
        timing_origin = TIMING_ORIGIN_REAL_WORD if (raw_origin == TIMING_ORIGIN_REAL_WORD and raw_words) else TIMING_ORIGIN_ESTIMATED
        track = build_from_segments(
            segments=segments,
            raw_words_input=raw_words if timing_origin == TIMING_ORIGIN_REAL_WORD else None,
            timing_origin=timing_origin,
            audio_sha256=self.audio_sha256,
            audio_crc32=self.crc32_hex,
            config_hash=self._config_hash(),
            cache_key=self._get_key(),
            asr_engine="moss_0.9b",
            model_name=f"MOSS-0.9B ({self.compile_mode})",
            language=self.language,
        )
        if self.speaker_metadata:
            track.derived_verification.decisions.append({
                "kind": "moss_speaker_diarization",
                "speakers": list(self.speaker_metadata),
            })
        anomalies = list(resp_data.get("anomalies") or []) if isinstance(resp_data, dict) else []
        if anomalies:
            track.derived_verification.decisions.append({
                "kind": "moss_anomalies",
                "anomalies": anomalies,
            })
        return track

    def _run(self, callback=None, **kwargs) -> dict:
        if callback is None:
            callback = lambda _p, _m: None

        model_dir = self._resolved_model_dir()
        if model_dir is None:
            raise FileNotFoundError(
                "本地 MOSS 0.9B 快照缺失或不完整（请将权重放置于 AppData/models/MOSS-Transcribe-Diarize 或在配置中指定 moss_model_dir）"
            )
        python = resolve_cuda_python()
        if python is None:
            raise RuntimeError("MOSS 0.9B 实验后端需要可用的 CUDA GPU 运行时 (runtime-gpu)")

        worker_script = Path(__file__).with_name("moss_gpu_worker.py")
        run_started = time.perf_counter()

        def _handle_line(line: str) -> None:
            m = _PCT_RE.search(line)
            if m:
                pct = min(99, int(m.group(1)))
                callback(pct, f"MOSS 0.9B 语音识别（{self.compile_mode}）")

        with gpu_worker_slot(
            True,
            keep_sessions=("moss",) if self.persistent_worker else (),
        ), tempfile.TemporaryDirectory(prefix="bk-moss-", dir=app_temp_dir()) as tmp_dir:
            root = Path(tmp_dir)
            src_audio = Path(self.audio_path).resolve()
            worker_audio = src_audio
            is_ready_wav = False
            if src_audio.suffix.lower() == ".wav":
                try:
                    with wave.open(str(src_audio), "rb") as wav_fh:
                        is_ready_wav = is_pcm16_mono(wav_fh) and wav_fh.getframerate() == 16000
                except (OSError, EOFError, wave.Error):
                    is_ready_wav = False
            if not is_ready_wav:
                worker_audio = root / "moss_input_16k.wav"
                ffmpeg_bin = BIN_PATH / "ffmpeg.exe"
                run_process(
                    [
                        str(ffmpeg_bin if ffmpeg_bin.is_file() else "ffmpeg"),
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(src_audio),
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(worker_audio),
                    ],
                    check=True,
                    capture_output=True,
                    env=worker_env(),
                    timeout=300,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            out_json = root / "moss_output.json"
            cfg_path = root / "moss_config.json"
            cfg_payload = {
                "model_dir": str(model_dir),
                "audio_path": str(worker_audio),
                "output_json": str(out_json),
                "language": self.language,
                "prompt": self.prompt,
                "compile_mode": self.compile_mode,
                "aligner_dir": self.aligner_dir or None,
                "defer_alignment": True,
            }
            cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False), encoding="utf-8")

            callback(0, f"准备 MOSS 0.9B 识别（{self.compile_mode}）")
            used_persistent = False
            rc = -1
            detail = ""

            if self.persistent_worker:
                started, warm_rc, warm_detail = moss_gpu_session.run(
                    python=python,
                    worker_script=worker_script,
                    model_dir=model_dir,
                    compile_mode=self.compile_mode,
                    config_path=cfg_path,
                    env=worker_env(cpu_threads=2),
                    on_line=_handle_line,
                )
                if started:
                    used_persistent = True
                    rc = warm_rc
                    detail = warm_detail

            if not used_persistent:
                cmd = [str(python), "-s", str(worker_script), str(cfg_path)]
                proc = start_process(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    env=worker_env(cpu_threads=2),
                )
                tail: list[str] = []
                try:
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        check_cancelled()
                        line = raw.decode("utf-8", errors="replace").strip()
                        if line:
                            tail.append(line)
                            _handle_line(line)
                    rc = proc.wait()
                finally:
                    if proc.stdout is not None:
                        proc.stdout.close()
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
                detail = "\n".join(tail[-20:])

            if rc != 0 or not out_json.is_file():
                raise RuntimeError(f"MOSS 0.9B 识别失败（退出码 {rc}）：{detail[-800:]}")

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            pending = payload.get("pending_alignment") or []
            if pending:
                check_cancelled()
                # Release warm MOSS VRAM before launching Qwen3-ForcedAligner on CUDA.
                if used_persistent:
                    moss_gpu_session.close()
                callback(99, f"MOSS 长句对齐（{len(pending)} 条）")
                try:
                    run_process(
                        [str(python), "-s", str(worker_script), "--align-only", str(cfg_path)],
                        check=True, capture_output=True, env=worker_env(cpu_threads=2),
                        timeout=300 + 15 * len(pending),
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    payload = json.loads(out_json.read_text(encoding="utf-8"))
                except (subprocess.SubprocessError, OSError, ValueError) as exc:
                    check_cancelled()
                    detail = (getattr(exc, "stderr", None) or b"").decode("utf-8", errors="replace")
                    logger.warning("MOSS 长句对齐失败，保留估计时间戳：%s %s", exc, detail[-400:])
                if payload.get("aligned_segments", 0) < len(pending):
                    callback(99, "MOSS 部分长句未能对齐，保留估计时间戳，本次不写入缓存")
            self.last_run = {
                "alignment_incomplete": payload.get("aligned_segments", 0) < len(pending),
                "segment_count": len(payload.get("segments") or ()),
                "engine_backend": MOSS_WORKER_VERSION,
                "compile_mode": payload.get("compile_mode", self.compile_mode),
                "persistent_worker": used_persistent,
                "timing_origin": payload.get("timing_origin", TIMING_ORIGIN_ESTIMATED),
                "seconds": round(time.perf_counter() - run_started, 3),
                "success": True,
            }
            callback(100, "MOSS 0.9B 识别完成")
            return payload

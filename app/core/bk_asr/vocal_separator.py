"""Produce and validate a reusable project dialogue track."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

from app.config import BIN_PATH, CACHE_PATH, MODEL_PATH
from app.core.subtitle_processor.translation_state import (
    StateConflictError,
    atomic_write_json,
    compute_media_fingerprint,
    compute_project_identity,
    project_file_lock,
    resolve_project_source,
    resolve_project_store_dir,
)
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger
from app.core.utils.performance import measure_stage
from .gpu_runtime import app_temp_dir, gpu_worker_slot, resolve_cuda_python, worker_env
from .vocal_separator_worker import MODEL_CONFIG, MODEL_FILENAME, STATS_PREFIX

SEPARATOR_VERSION = "bs_roformer_ep_368_ov2"
COMPATIBLE_SEPARATOR_VERSIONS = frozenset({SEPARATOR_VERSION, "bs_roformer_ep_368"})
_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
logger = setup_logger("vocal_separator")


def _project_audio(subtitle_path, media_path) -> tuple[Path, str]:
    source = resolve_project_source(subtitle_path, media_path)
    project_id, _, fingerprint = compute_project_identity(source, media_path)
    folder = resolve_project_store_dir(source, media_path, subdir_name="project_audio")
    if folder == Path(CACHE_PATH) / "project_audio":
        folder /= project_id
    return folder / "audio", fingerprint


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def cached_dialogue_track(folder: Path, fingerprint: str) -> Path | None:
    if not fingerprint:
        return None
    track = folder / "dialogue_16k.wav"
    try:
        record = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))
        if (record.get("media_fingerprint") == fingerprint
                and record.get("separator") in COMPATIBLE_SEPARATOR_VERSIONS
                and record.get("dialogue_stamp") == _stamp(track)):
            return track
    except (OSError, ValueError, AttributeError):
        pass
    return None


def save_review_audio_policy(subtitle_path, media_path, policy: str, *, dialogue: bool) -> None:
    """Save the committed transcription's review source separately from reusable tracks."""
    folder, fingerprint = _project_audio(subtitle_path, media_path)
    if not fingerprint:
        return
    atomic_write_json(folder / "review_source.json", {
        "version": 1, "media_fingerprint": fingerprint, "policy": policy,
        "track": "bs_roformer" if dialogue else "original",
    }, keep_backup=False)


def review_audio_policy(subtitle_path, media_path) -> str:
    """Empty means an old project without an explicit source selection."""
    from app.core.entities import VOCAL_SEPARATION_FULL, VOCAL_SEPARATION_RAW, VOCAL_SEPARATION_SUSPECT_ONLY

    folder, fingerprint = _project_audio(subtitle_path, media_path)
    try:
        record = json.loads((folder / "review_source.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ""
    except (OSError, ValueError):
        return VOCAL_SEPARATION_RAW
    if (not isinstance(record, dict) or record.get("version") != 1 or not fingerprint
            or record.get("media_fingerprint") != fingerprint):
        return VOCAL_SEPARATION_RAW
    if record.get("track") == "bs_roformer":
        return VOCAL_SEPARATION_FULL
    return (VOCAL_SEPARATION_SUSPECT_ONLY if record.get("policy") == VOCAL_SEPARATION_SUSPECT_ONLY
            else VOCAL_SEPARATION_RAW)


def resolve_dialogue_track(subtitle_path, media_path) -> Path | None:
    if not media_path:
        return None
    return cached_dialogue_track(*_project_audio(subtitle_path, media_path))


def _convert_audio(source, destination, *options) -> None:
    run_process(
        [str(BIN_PATH / "ffmpeg.exe"), "-nostdin", "-v", "error", "-y", "-i", str(source),
         "-map", "0:a:0", *options, "-c:a", "pcm_s16le", str(destination)],
        check=True, capture_output=True, env=worker_env(), timeout=1800, creationflags=_HIDDEN,
    )


def _worker_metrics(completed):
    stderr = getattr(completed, "stderr", None)
    if not isinstance(stderr, bytes):
        return {}
    _, marker, tail = stderr.rpartition(STATS_PREFIX.encode())
    if not marker:
        return {}
    try:
        stats = json.loads(tail.partition(b"\n")[0])
    except ValueError:
        return {}
    keys = ("requested_batch_size", "effective_batch_size", "oom_backoffs", "blocks", "windows", "block_upload_fallback",
            "load_seconds", "separation_seconds")
    return {k: stats[k] for k in keys if isinstance(stats.get(k), (int, float))} if isinstance(stats, dict) else {}


def prepare_dialogue_track(subtitle_path, media_path, progress=None) -> Path | None:
    """Use a validated cached track, or atomically publish a new GPU separation."""
    check_cancelled()
    folder, fingerprint = _project_audio(subtitle_path, media_path)
    if cached := cached_dialogue_track(folder, fingerprint):
        logger.info("复用已验证的 BS-RoFormer 人声轨")
        return cached
    model_dir = Path(MODEL_PATH) / "vocal-separator"
    if not fingerprint or not all((model_dir / name).is_file() for name in (MODEL_FILENAME, MODEL_CONFIG)):
        logger.info("BS-RoFormer 媒体或本地权重不可用，使用 XXL MDX")
        return None

    try:
        source = Path(media_path)
        source_stamp = _stamp(source)
        with gpu_worker_slot():
            if cached := cached_dialogue_track(folder, fingerprint):
                return cached
            if progress:
                progress("正在准备 BS-RoFormer 人声分离…")
            python = resolve_cuda_python()
            if python is None:
                logger.info("BS-RoFormer GPU 运行时或 CUDA 不可用，使用 XXL MDX")
                return None
            with tempfile.TemporaryDirectory(prefix="caption-separation-", dir=app_temp_dir()) as directory:
                stereo = Path(directory) / "source.wav"
                vocals = Path(directory) / "vocals.wav"
                with measure_stage(logger, "dialogue_convert_stereo"):
                    _convert_audio(source, stereo, "-af", "aresample=async=1:first_pts=0", "-ac", "2", "-ar", "44100")
                with measure_stage(logger, "dialogue_separation_worker") as details:
                    completed = run_process(
                        [str(python), "-s", str(Path(__file__).with_name("vocal_separator_worker.py")),
                         str(model_dir), str(stereo), str(vocals)],
                        env=worker_env(cpu_threads=2), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        timeout=4 * 60 * 60, creationflags=_HIDDEN,
                        heartbeat=(lambda seconds: progress(f"BS-RoFormer 人声分离中（已耗时 {int(seconds)} 秒）"))
                        if progress is not None else None,
                    )
                    details.update(_worker_metrics(completed))
                with measure_stage(logger, "dialogue_convert_validate_publish"):
                    return _publish_track(folder, source, source_stamp, fingerprint, stereo, vocals)
    except (OSError, ValueError, wave.Error, EOFError, subprocess.SubprocessError, StateConflictError) as exc:
        stderr = getattr(exc, "stderr", b"") or b""
        detail = stderr[-1000:].decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr)[-1000:]
        logger.warning("BS-RoFormer 分离失败，使用 XXL MDX：%s %s", exc, detail)
        return None


def _publish_track(folder, source, source_stamp, fingerprint, stereo, vocals):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=".dialogue-", suffix=".wav", dir=folder, delete=False) as file:
        pending = Path(file.name)
    try:
        _convert_audio(vocals, pending, "-ac", "1", "-ar", "16000")
        with wave.open(str(stereo), "rb") as original, wave.open(str(pending), "rb") as result:
            expected = original.getnframes() * 16000 / original.getframerate()
            if not result.getnframes() or abs(result.getnframes() - expected) > 320:
                raise ValueError("分离音轨与原声时长不一致")
        manifest = folder / "tracks.json"
        with project_file_lock(manifest):
            check_cancelled()
            if _stamp(source) != source_stamp or compute_media_fingerprint(str(source)) != fingerprint:
                raise ValueError("媒体在分离期间已修改")
            track = folder / "dialogue_16k.wav"
            pending.replace(track)
            atomic_write_json(manifest, {
                "media_fingerprint": fingerprint,
                "separator": SEPARATOR_VERSION,
                "dialogue_stamp": _stamp(track),
            }, keep_backup=False)
            return track
    finally:
        pending.unlink(missing_ok=True)


def _extract_stereo_clip(source: Path, destination: Path, start_ms: int, end_ms: int) -> None:
    """Cut one stereo 44.1kHz PCM16 clip for localized BS-RoFormer inference."""
    duration_s = max(0.05, (int(end_ms) - int(start_ms)) / 1000.0)
    seek_ms = max(0, int(start_ms) - 1500)
    trim_offset_s = (int(start_ms) - seek_ms) / 1000.0
    run_process(
        [
            str(BIN_PATH / "ffmpeg.exe"),
            "-nostdin", "-v", "error", "-y",
            "-ss", f"{seek_ms / 1000.0:.3f}",
            "-i", str(source),
            "-ss", f"{trim_offset_s:.3f}",
            "-t", f"{duration_s:.3f}",
            "-map", "0:a:0",
            "-af", "aresample=async=1",
            "-ac", "2", "-ar", "44100",
            "-c:a", "pcm_s16le",
            str(destination),
        ],
        check=True,
        capture_output=True,
        env=worker_env(),
        timeout=120,
        creationflags=_HIDDEN,
    )


def separate_clips_batch(
    media_path: str | Path,
    clips: list[tuple[int, int, int, Path]],
    *,
    pad_ms: int = 500,
    progress=None,
) -> dict[int, Path]:
    """Locally separate a batch of suspect spans `(clip_id, start_ms, end_ms, dest_16k_wav)` in one GPU load.

    Each clip is padded by `pad_ms` on both ends during separation and trimmed back to
    the exact `[start_ms, end_ms]` span in 16kHz mono PCM16 so timestamps never drift.
    Returns a map of `clip_id -> dest_16k_wav` for successfully separated clips.
    """
    check_cancelled()
    if not clips or not media_path:
        return {}
    source = Path(media_path)
    if not source.is_file():
        return {}
    model_dir = Path(MODEL_PATH) / "vocal-separator"
    if not all((model_dir / name).is_file() for name in (MODEL_FILENAME, MODEL_CONFIG)):
        return {}

    from .audio_clips import read_pcm16, write_pcm16

    try:
        with gpu_worker_slot():
            python = resolve_cuda_python()
            if python is None:
                return {}
            with tempfile.TemporaryDirectory(prefix="caption-local-sep-", dir=app_temp_dir()) as tmp_dir:
                root = Path(tmp_dir)
                manifest_entries = []
                plan = []
                pad = max(0, int(pad_ms))
                for idx, (clip_id, start_ms, end_ms, dest_wav) in enumerate(clips):
                    check_cancelled()
                    s_ms = max(0, int(start_ms))
                    e_ms = max(s_ms + 100, int(end_ms))
                    padded_start = max(0, s_ms - pad)
                    padded_end = e_ms + pad
                    lead_trim_ms = s_ms - padded_start
                    target_dur_ms = e_ms - s_ms
                    stereo_in = root / f"clip_{idx:03d}_in.wav"
                    vocals_out = root / f"clip_{idx:03d}_vocals.wav"
                    _extract_stereo_clip(source, stereo_in, padded_start, padded_end)
                    has_frames = False
                    if stereo_in.is_file():
                        try:
                            with wave.open(str(stereo_in), "rb") as w_in:
                                has_frames = w_in.getnframes() > 0
                        except (OSError, EOFError, wave.Error):
                            has_frames = False
                    if not has_frames:
                        continue
                    manifest_entries.append({"input": str(stereo_in), "output": str(vocals_out)})
                    plan.append((clip_id, vocals_out, Path(dest_wav), lead_trim_ms, target_dur_ms))

                if not manifest_entries:
                    return {}
                manifest_path = root / "clips_manifest.json"
                manifest_path.write_text(json.dumps(manifest_entries, ensure_ascii=False), encoding="utf-8")
                if progress:
                    progress(f"正在局部分离 {len(plan)} 段疑难音频…")
                with measure_stage(logger, "local_clip_separation_worker") as stage_meta:
                    stage_meta["clip_count"] = len(plan)
                    run_process(
                        [
                            str(python),
                            "-s",
                            str(Path(__file__).with_name("vocal_separator_worker.py")),
                            str(model_dir),
                            "--clips-manifest",
                            str(manifest_path),
                        ],
                        env=worker_env(cpu_threads=2),
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=max(300, 60 * len(plan)),
                        creationflags=_HIDDEN,
                    )

                separated: dict[int, Path] = {}
                for clip_id, vocals_out, dest_wav, lead_trim_ms, target_dur_ms in plan:
                    if not vocals_out.is_file():
                        continue
                    mono_padded = root / f"clip_{clip_id}_mono16.wav"
                    _convert_audio(vocals_out, mono_padded, "-ac", "1", "-ar", "16000")
                    with wave.open(str(mono_padded), "rb") as wav:
                        pcm = read_pcm16(wav, lead_trim_ms, lead_trim_ms + target_dur_ms)
                    if not pcm:
                        continue
                    dest_wav.parent.mkdir(parents=True, exist_ok=True)
                    write_pcm16(dest_wav, pcm, sample_rate=16000)
                    separated[clip_id] = dest_wav
                return separated
    except (OSError, ValueError, wave.Error, EOFError, subprocess.SubprocessError) as exc:
        logger.warning("局部 BS-RoFormer 切片分离失败，回退仅使用原声轨：%s", exc)
        return {}


def separate_clip(
    media_path: str | Path,
    start_ms: int,
    end_ms: int,
    destination: str | Path,
    *,
    pad_ms: int = 500,
) -> Path | None:
    """Locally separate a single suspect span into a 16kHz mono PCM16 WAV without drift."""
    result = separate_clips_batch(
        media_path,
        [(0, int(start_ms), int(end_ms), Path(destination))],
        pad_ms=pad_ms,
    )
    return result.get(0)

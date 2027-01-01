"""Project audio selection and sample-aligned PCM16 clips for local review."""

from array import array
from bisect import bisect_left
from dataclasses import dataclass
import math
from operator import mul
from pathlib import Path
import sys
import wave

PCM16_MONO_FORMAT = (16000, 1, 2)
SPEECHNORM_FILTER = "speechnorm=e=6:r=0.0001:l=1"


@dataclass(frozen=True)
class AudioSource:
    path: str
    audio_track: str
    review_policy: str = ""

    def signature(self) -> list:
        stat = Path(self.path).stat()
        result = [self.audio_track, str(Path(self.path).resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino]
        if self.review_policy:
            result.append(self.review_policy)
        return result


def review_transcribe_config(source, config):
    from dataclasses import replace
    from app.core.entities import TranscribeConfig, VOCAL_SEPARATION_SUSPECT_ONLY

    policy = getattr(source, "review_policy", "")
    if config is None and policy == VOCAL_SEPARATION_SUSPECT_ONLY:
        # Subtitle-only batch jobs can have no transcription task of their own.
        return TranscribeConfig(transcribe_language="ja", vocal_separation_mode=policy)
    if policy and isinstance(config, TranscribeConfig):
        return replace(config, vocal_separation_mode=policy)
    return config


def resolve_project_audio(subtitle_path, media_path, *, prefer_dialogue=True) -> AudioSource | None:
    from .vocal_separator import resolve_dialogue_track, review_audio_policy
    from app.core.entities import VOCAL_SEPARATION_FULL, VOCAL_SEPARATION_RAW, VOCAL_SEPARATION_SUSPECT_ONLY

    if not media_path or not Path(media_path).is_file():
        return None
    policy = review_audio_policy(subtitle_path, media_path)
    if not policy:
        # Old projects have no snapshot. Honour an explicit raw/local override.
        from app.common.config import cfg
        requested = cfg.vocal_separation_mode.value
        if requested in (VOCAL_SEPARATION_RAW, VOCAL_SEPARATION_SUSPECT_ONLY):
            policy = requested
    if prefer_dialogue and policy in ("", VOCAL_SEPARATION_FULL):
        if track := resolve_dialogue_track(subtitle_path, media_path):
            return AudioSource(str(track), "bs_roformer", policy)
    return AudioSource(str(media_path), "original", policy)


def verifier_uses_audio(track, audio_track) -> bool:
    """The shadow worker also checks selected Japanese cues on the original track."""
    language = (track.language or "").lower()
    if language in ("", "auto"):
        language = (track.detected_language or "").lower()
    return audio_track == "bs_roformer" or language.startswith("ja")


def audio_source_signature(subtitle_path, media_path) -> list | None:
    source = resolve_project_audio(subtitle_path, media_path)
    try:
        return source.signature() if source else None
    except OSError:
        return None


def is_pcm16_mono(audio) -> bool:
    return (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == PCM16_MONO_FORMAT


def read_pcm16(audio, start_ms: int = 0, end_ms: int | None = None) -> array:
    if audio.getsampwidth() != 2:
        raise ValueError("需要 16-bit PCM WAV")
    rate, total = audio.getframerate(), audio.getnframes()
    start = max(0, min(total, int(start_ms * rate / 1000)))
    end = total if end_ms is None else max(start, min(total, int(end_ms * rate / 1000)))
    audio.setpos(start)
    samples = array("h")
    samples.frombytes(audio.readframes(end - start))
    if sys.byteorder != "little":
        samples.byteswap()
    channels = audio.getnchannels()
    if channels > 1:
        return array("h", (int(sum(samples[i:i + channels]) / channels)
                           for i in range(0, len(samples) - channels + 1, channels)))
    return samples


def write_pcm16(path, samples: array, *, sample_rate=16000) -> None:
    if sys.byteorder != "little":
        samples = array("h", samples)
        samples.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())


def read_mono16_clip(media, start_ms, end_ms) -> array | None:
    try:
        with wave.open(str(media), "rb") as source:
            return read_pcm16(source, start_ms, end_ms) if is_pcm16_mono(source) else None
    except (OSError, EOFError, wave.Error):
        return None


def normalize_pcm16_bounded(
    pcm: array, *, target_peak: int = 26000, max_gain: float = 6.0, min_gain_to_apply: float = 1.05,
) -> array:
    peak = max((abs(x) for x in pcm), default=0)
    gain = min(max_gain, target_peak / peak) if 0 < peak < target_peak else 1.0
    if gain > min_gain_to_apply:
        return array("h", (max(-32768, min(32767, round(x * gain))) for x in pcm))
    return pcm


def boost_pcm16_in_memory(
    pcm: array,
    *,
    target_rms_db: float = -20.0,
    max_gain: float = 10.0,
    peak_ceiling: int = 28000,
    min_gain_to_apply: float = 1.15,
) -> array:
    """Fast in-memory loudness boost for quiet PCM16 clips without spawning FFmpeg."""
    if not pcm:
        return pcm
    energy = sum(map(mul, pcm, pcm))
    if energy <= 0:
        return pcm
    rms = math.sqrt(energy / len(pcm))
    target_rms = 32768.0 * (10.0 ** (target_rms_db / 20.0))
    peak = max(map(abs, pcm))
    if peak <= 0 or rms <= 0:
        return pcm
    gain = min(max_gain, target_rms / rms, peak_ceiling / peak)
    if gain <= min_gain_to_apply:
        return pcm
    return array("h", (max(-32768, min(32767, round(x * gain))) for x in pcm))


def voiced_frame_ratio(sorted_energies, sample_rate=16000, *, floor_db=None):
    if not sorted_energies:
        return 0.0
    # Keep the historical integer cutoff for ordinary ASR measurements.
    power = 33956 if floor_db is None else 32768 ** 2 * 10 ** (floor_db / 10)
    cutoff = power * max(1, int(sample_rate * .03))
    n = len(sorted_energies)
    return round((n - bisect_left(sorted_energies, cutoff)) / n, 3)


def pcm16_metrics(pcm: array, sample_rate: int = 16000, *, voiced_floor_db: float | None = None) -> dict:
    return pcm16_metrics_with_frames(pcm, sample_rate, voiced_floor_db=voiced_floor_db)[0]


def pcm16_metrics_with_frames(pcm: array, sample_rate: int = 16000, *, voiced_floor_db=None):
    """Return the ordinary metrics and sorted integer energies for threshold rechecks."""
    def db(value):
        return 20 * math.log10(value / 32768) if value > 0 else -99.0

    frame = max(1, int(sample_rate * 0.03))
    frames = len(pcm) // frame
    boundary = frames * frame
    # Sum with integer precision. Only the global RMS includes the partial frame.
    frame_sums = []
    # Separated dialogue frequently has entire zero frames. Only skip exact digital silence.
    zero = bytes(frame * pcm.itemsize) if frames and isinstance(pcm, array) else None
    for i in range(0, boundary, frame):
        chunk = pcm[i:i + frame]
        if zero is not None and chunk.tobytes() == zero:
            frame_sums.append(0)
        else:
            frame_sums.append(sum(map(mul, chunk, chunk)))
    tail = pcm[boundary:]
    energy = sum(frame_sums) + sum(map(mul, tail, tail))
    rms = math.sqrt(energy / len(pcm)) if pcm else 0.0
    frame_sums.sort()
    dynamic_range = (
        db(math.sqrt(frame_sums[int(.9 * (frames - 1))] / frame))
        - db(math.sqrt(frame_sums[int(.1 * (frames - 1))] / frame))
        if frames >= 4 else 0.0
    )
    return {
        "raw_rms": round(rms, 2),
        "rms_db": round(db(rms), 1),
        "peak_db": round(db(max(map(abs, pcm)) if energy else 0), 1),
        "voiced_frame_ratio": voiced_frame_ratio(frame_sums, sample_rate, floor_db=voiced_floor_db),
        "dynamic_range_db": round(dynamic_range, 1),
    }, frame_sums


def _clip_batch_args(media, clips, *, boost_audio, fine_seek):
    # Each output has its own input seek and filter state, just like single extraction.
    inputs, outputs = ["-v", "error", "-nostdin", "-y"], []
    for i, (start_ms, end_ms, destination) in enumerate(clips):
        seek = max(0, start_ms - 2000) if fine_seek else start_ms
        inputs.extend(["-ss", f"{seek / 1000:.3f}", "-i", str(media)])
        if fine_seek:
            outputs.extend(["-ss", f"{(start_ms - seek) / 1000:.3f}"])
        outputs.extend(["-t", f"{(end_ms - start_ms) / 1000:.3f}", "-map", f"{i}:a:0"])
        if boost_audio:
            outputs.extend(["-af", SPEECHNORM_FILTER])
        outputs.extend(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination)])
    return inputs + outputs


def build_clip_args(media, start_ms, end_ms, destination, *, boost_audio=False, fine_seek=False) -> list[str]:
    return _clip_batch_args(media, [(start_ms, end_ms, destination)], boost_audio=boost_audio, fine_seek=fine_seek)


def extract_pcm16_batch(media, clips, *, boost_audio=False, fine_seek=False, runner=None):
    """Decode several independent ranges in one FFmpeg process."""
    import os
    import subprocess

    from app.config import BIN_PATH
    from app.core.utils.cancellation import check_cancelled, run_process
    from .gpu_runtime import worker_env

    check_cancelled()
    if not clips:
        return
    args = _clip_batch_args(media, clips, boost_audio=boost_audio, fine_seek=fine_seek)
    (runner or run_process)(
        [str(BIN_PATH / "ffmpeg.exe"), *args], check=True, capture_output=True,
        timeout=30 * len(clips), env=worker_env(), creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def extract_pcm16_clip(media, start_ms, end_ms, destination, *, boost_audio=False, fine_seek=False, runner=None):
    """Cut PCM16 directly, using FFmpeg for media decoding or the legacy enhancement mode."""
    from app.core.utils.cancellation import check_cancelled

    check_cancelled()
    if not boost_audio:
        pcm = read_mono16_clip(media, start_ms, end_ms)
        if pcm is not None:
            write_pcm16(destination, pcm)
            return
    extract_pcm16_batch(media, [(start_ms, end_ms, destination)], boost_audio=boost_audio,
                        fine_seek=fine_seek, runner=runner)


PEAKS_CACHE_VERSION = "peaks-v2"


def compute_waveform_peaks(pcm: array, *, buckets: int = 160) -> list[float]:
    """Compute normalized `[0.0, 1.0]` amplitude envelope buckets from mono PCM16 samples."""
    n = len(pcm)
    bins = max(8, int(buckets))
    if n <= 0:
        return []
    out: list[float] = []
    for i in range(bins):
        lo = (i * n) // bins
        hi = ((i + 1) * n) // bins
        if hi <= lo:
            hi = min(n, lo + 1)
        peak = max((abs(x) for x in pcm[lo:hi]), default=0)
        out.append(round(min(1.0, peak / 32768.0), 3))
    return out


_PEAKS_MEM_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}


def _load_cached_peaks_payload(cache_path: Path) -> dict | None:
    import json

    try:
        st = cache_path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        key = str(cache_path.resolve())
        hit = _PEAKS_MEM_CACHE.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        if len(_PEAKS_MEM_CACHE) >= 4:
            _PEAKS_MEM_CACHE.pop(next(iter(_PEAKS_MEM_CACHE)), None)
        _PEAKS_MEM_CACHE[key] = (stamp, payload)
        return payload
    except (OSError, ValueError, TypeError):
        return None


def extract_window_peaks(
    media_path,
    window_start_ms: int,
    window_end_ms: int,
    *,
    buckets: int = 160,
    cache_path: Path | None = None,
    media_fingerprint: str = "",
) -> list[float]:
    """Fast non-blocking waveform peaks for a subtitle context window (direct PCM16 WAV + optional peaks.json)."""
    if not media_path:
        return []
    path = Path(media_path)
    if not path.is_file():
        return []
    w_start = max(0, int(window_start_ms))
    w_end = max(w_start + 100, int(window_end_ms))

    # Fast in-memory PCM16 slice for dialogue_16k.wav / mono WAVs (no FFmpeg spawn on UI thread).
    pcm = read_mono16_clip(path, w_start, w_end)
    if pcm is not None:
        return compute_waveform_peaks(pcm, buckets=buckets)

    # Optional precomputed full-track peaks.json sidecar fallback.
    if cache_path is not None and cache_path.is_file():
        try:
            payload = _load_cached_peaks_payload(cache_path)
            if media_fingerprint and (not payload or payload.get("media_fingerprint") != media_fingerprint):
                return []
            if payload and payload.get("version") == PEAKS_CACHE_VERSION and payload.get("bucket_ms", 0) > 0:
                bms = float(payload["bucket_ms"])
                all_peaks = payload.get("peaks") or []
                lo = max(0, int(w_start / bms))
                hi = min(len(all_peaks), max(lo + 1, int(math.ceil(w_end / bms))))
                sliced = [float(v) for v in all_peaks[lo:hi]]
                if sliced:
                    return sliced
        except (OSError, ValueError, TypeError, OverflowError):
            pass
    return []


def build_peaks_sidecar(wav_path: str | Path, out_json: str | Path, *, bucket_ms: int = 50,
                        media_fingerprint: str = "") -> Path | None:
    """Stream a mono 16kHz WAV file into a compact `peaks.json` sidecar for instant UI waveform scrubbing."""
    import json
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            import audioop
    except ImportError:
        audioop = None

    src = Path(wav_path)
    dst = Path(out_json)
    if not src.is_file():
        return None
    try:
        with wave.open(str(src), "rb") as wav:
            if not is_pcm16_mono(wav):
                return None
            rate = wav.getframerate()
            step_frames = max(1, int(round(rate * max(10, int(bucket_ms)) / 1000.0)))
            peaks: list[float] = []
            while True:
                raw = wav.readframes(step_frames)
                if not raw:
                    break
                if audioop is not None and sys.byteorder == "little":
                    peak = audioop.max(raw, 2)
                else:
                    samples = array("h")
                    samples.frombytes(raw)
                    if sys.byteorder != "little":
                        samples.byteswap()
                    peak = max(abs(min(samples)), abs(max(samples))) if samples else 0
                peaks.append(round(min(1.0, peak / 32768.0), 3))
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{dst.name}.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "version": PEAKS_CACHE_VERSION,
                    "media_fingerprint": media_fingerprint,
                    "bucket_ms": int(bucket_ms),
                    "peaks": peaks,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        tmp.replace(dst)
        return dst
    except (OSError, EOFError, wave.Error):
        return None

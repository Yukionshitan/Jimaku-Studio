"""Acoustic scene analyzer for 4-way adaptive vocal separation routing.

Follows the 4-branch decision policy:
1. clear_dialogue -> raw direct transcription (skip unnecessary full BS-RoFormer)
2. heavy_music_or_interference -> full BS-RoFormer vocal separation
3. whisper_or_soft -> preserve raw audio + bounded enhancement (never force full separation)
4. uncertain -> conservative fallback to existing configured setting
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from typing import Any, Optional, Sequence
import wave

from app.config import BIN_PATH
from app.core.subtitle_processor.translation_state import atomic_write_json
from app.core.utils.cancellation import check_cancelled, run_process
from app.core.utils.logger import setup_logger
from .audio_clips import (
    extract_pcm16_batch,
    is_pcm16_mono,
    pcm16_metrics_with_frames,
    read_pcm16,
)
from .gpu_runtime import app_temp_dir, worker_env

logger = setup_logger("audio_scene_analyzer")

SCENE_ANALYZER_VERSION = "scene-analyzer-v1"

SCENE_CLEAR_DIALOGUE = "clear_dialogue"
SCENE_HEAVY_MUSIC = "heavy_music_or_interference"
SCENE_WHISPER_SOFT = "whisper_or_soft"
SCENE_UNCERTAIN = "uncertain"

ACTION_RAW = "raw"
ACTION_FULL_SEPARATION = "full"
ACTION_RAW_BOOST = "raw_boost"
ACTION_FALLBACK_CONFIGURED = "fallback_configured"

_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


@dataclass(frozen=True)
class WindowAcousticFeatures:
    start_ms: int
    end_ms: int
    rms_db: float
    peak_db: float
    noise_floor_db: float
    p90_db: float
    dynamic_range_db: float
    voiced_frame_ratio: float
    quiet_frame_ratio: float
    spectral_flatness: float
    zcr_std: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AudioSceneAnalysis:
    scene: str
    action: str
    confidence: float
    reason: str
    duration_ms: int
    sampled_windows: int
    active_windows: int
    median_rms_db: float
    median_noise_floor_db: float
    median_p90_db: float
    median_dynamic_range_db: float
    median_quiet_ratio: float
    heavy_window_ratio: float
    whisper_window_ratio: float
    windows: tuple[WindowAcousticFeatures, ...] = ()
    version: str = SCENE_ANALYZER_VERSION

    def resolved_strategy(self, *, legacy_separate: bool = False) -> tuple[bool, bool]:
        """Return `(use_full_separation, use_raw_boost)` for TranscriptThread."""
        if self.action == ACTION_FULL_SEPARATION:
            return True, False
        if self.action == ACTION_RAW:
            return False, False
        if self.action == ACTION_RAW_BOOST:
            return False, True
        return bool(legacy_separate), False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["windows"] = [w.to_dict() for w in self.windows]
        return data


def _db_from_power(power_per_sample: float) -> float:
    if power_per_sample <= 0.0:
        return -99.0
    rms = math.sqrt(power_per_sample)
    return 20.0 * math.log10(rms / 32768.0) if rms > 0.0 else -99.0


def _compute_spectral_flatness(pcm: array, sample_rate: int = 16000) -> float:
    """Estimate mean spectral flatness (0 = pure tone, 1 = white noise) across 32ms windows."""
    n = len(pcm)
    if n < 512:
        return 0.0
    try:
        import numpy as np

        arr = np.asarray(pcm, dtype=np.float32) / 32768.0
        frame_len = 512
        step = max(frame_len, len(arr) // 32)
        window = np.hanning(frame_len).astype(np.float32)
        vals: list[float] = []
        for start in range(0, len(arr) - frame_len + 1, step):
            seg = arr[start : start + frame_len] * window
            mag2 = np.abs(np.fft.rfft(seg)) ** 2
            # Focus on 150Hz..6500Hz speech/music band.
            lo = max(1, int(150 * frame_len / sample_rate))
            hi = min(len(mag2), int(6500 * frame_len / sample_rate))
            band = mag2[lo:hi]
            mean_power = float(np.mean(band))
            if mean_power < 1e-8:
                continue
            geo_mean = float(np.exp(np.mean(np.log(band + 1e-12))))
            vals.append(max(0.0, min(1.0, geo_mean / (mean_power + 1e-12))))
        return round(float(statistics.median(vals)), 4) if vals else 0.0
    except Exception:
        return 0.0


def _compute_zcr_std(pcm: array, sample_rate: int = 16000) -> float:
    frame = max(1, int(sample_rate * 0.03))
    n_frames = len(pcm) // frame
    if n_frames < 4:
        return 0.0
    zcrs: list[float] = []
    for f_idx in range(n_frames):
        base = f_idx * frame
        crossings = 0
        prev = pcm[base]
        for s_idx in range(base + 1, base + frame):
            cur = pcm[s_idx]
            if (cur >= 0) != (prev >= 0):
                crossings += 1
            prev = cur
        zcrs.append(crossings / frame)
    return round(statistics.pstdev(zcrs), 4)


def analyze_pcm_window(
    pcm: array,
    *,
    start_ms: int = 0,
    end_ms: int = 0,
    sample_rate: int = 16000,
    compute_extra_features: bool = False,
) -> WindowAcousticFeatures:
    """Compute acoustic scene metrics for one 16kHz mono PCM16 window."""
    metrics, sorted_energies = pcm16_metrics_with_frames(pcm, sample_rate=sample_rate)
    frame = max(1, int(sample_rate * 0.03))
    n = len(sorted_energies)
    if n >= 4:
        p10_power = sorted_energies[int(0.10 * (n - 1))] / frame
        p90_power = sorted_energies[int(0.90 * (n - 1))] / frame
        noise_floor_db = round(_db_from_power(p10_power), 1)
        p90_db = round(_db_from_power(p90_power), 1)
        quiet_cutoff = (32768.0 ** 2) * (10.0 ** (-45.0 / 10.0)) * frame
        quiet_count = sum(1 for e in sorted_energies if e <= quiet_cutoff)
        quiet_ratio = round(quiet_count / n, 3)
    else:
        noise_floor_db = metrics["rms_db"]
        p90_db = metrics["rms_db"]
        quiet_ratio = 1.0 if metrics["rms_db"] <= -45.0 else 0.0

    return WindowAcousticFeatures(
        start_ms=int(start_ms),
        end_ms=int(end_ms),
        rms_db=float(metrics["rms_db"]),
        peak_db=float(metrics["peak_db"]),
        noise_floor_db=float(noise_floor_db),
        p90_db=float(p90_db),
        dynamic_range_db=float(metrics["dynamic_range_db"]),
        voiced_frame_ratio=float(metrics["voiced_frame_ratio"]),
        quiet_frame_ratio=float(quiet_ratio),
        spectral_flatness=_compute_spectral_flatness(pcm, sample_rate=sample_rate) if compute_extra_features else 0.0,
        zcr_std=_compute_zcr_std(pcm, sample_rate=sample_rate) if compute_extra_features else 0.0,
    )


def _is_heavy_window(w: WindowAcousticFeatures) -> bool:
    if w.noise_floor_db >= -34.0:
        return True
    if w.rms_db >= -26.0 and w.dynamic_range_db <= 11.5 and w.quiet_frame_ratio <= 0.12:
        return True
    if w.noise_floor_db >= -37.0 and w.dynamic_range_db <= 13.0 and w.quiet_frame_ratio <= 0.10:
        return True
    # Sustained low-gain drone / heavy reverb / mechanical sound bed with almost zero pauses.
    if (
        w.voiced_frame_ratio >= 0.92
        and w.quiet_frame_ratio <= 0.04
        and w.dynamic_range_db <= 12.5
        and w.noise_floor_db >= -43.0
    ):
        return True
    return False


def _is_loud_speech_window(w: WindowAcousticFeatures) -> bool:
    return w.p90_db >= -24.0 and w.peak_db >= -14.0


def _is_whisper_window(w: WindowAcousticFeatures) -> bool:
    return (
        w.noise_floor_db <= -42.0
        and w.p90_db <= -26.0
        and w.rms_db <= -30.0
        and w.peak_db >= -50.0
        and w.voiced_frame_ratio >= 0.25
    )


def _is_clear_window(w: WindowAcousticFeatures) -> bool:
    return (
        w.noise_floor_db <= -40.0
        and w.p90_db > -26.0
        and w.dynamic_range_db >= 14.0
        and w.quiet_frame_ratio >= 0.15
    )


def classify_scene_from_windows(
    windows: Sequence[WindowAcousticFeatures],
    *,
    duration_ms: int = 0,
) -> AudioSceneAnalysis:
    """Apply the 4-branch acoustic scene policy with conservative fallback when uncertain."""
    win_tuple = tuple(windows)
    if not win_tuple:
        return AudioSceneAnalysis(
            scene=SCENE_UNCERTAIN,
            action=ACTION_FALLBACK_CONFIGURED,
            confidence=0.0,
            reason="无可采样音频片段，保守沿用现有配置",
            duration_ms=int(duration_ms),
            sampled_windows=0,
            active_windows=0,
            median_rms_db=-99.0,
            median_noise_floor_db=-99.0,
            median_p90_db=-99.0,
            median_dynamic_range_db=0.0,
            median_quiet_ratio=1.0,
            heavy_window_ratio=0.0,
            whisper_window_ratio=0.0,
            windows=(),
        )

    active = [w for w in win_tuple if w.peak_db > -58.0]
    pool = active if active else list(win_tuple)
    med_rms = round(float(statistics.median(w.rms_db for w in pool)), 1)
    med_floor = round(float(statistics.median(w.noise_floor_db for w in pool)), 1)
    med_p90 = round(float(statistics.median(w.p90_db for w in pool)), 1)
    med_dr = round(float(statistics.median(w.dynamic_range_db for w in pool)), 1)
    med_quiet = round(float(statistics.median(w.quiet_frame_ratio for w in pool)), 3)

    heavy_cnt = sum(1 for w in pool if _is_heavy_window(w))
    whisper_cnt = sum(1 for w in pool if _is_whisper_window(w))
    loud_cnt = sum(1 for w in pool if _is_loud_speech_window(w))
    clear_cnt = sum(1 for w in pool if _is_clear_window(w))
    total_active = len(pool)
    heavy_ratio = round(heavy_cnt / total_active, 3)
    whisper_ratio = round(whisper_cnt / total_active, 3)
    clear_ratio = round(clear_cnt / total_active, 3)

    common = dict(
        duration_ms=int(duration_ms),
        sampled_windows=len(win_tuple),
        active_windows=len(active),
        median_rms_db=med_rms,
        median_noise_floor_db=med_floor,
        median_p90_db=med_p90,
        median_dynamic_range_db=med_dr,
        median_quiet_ratio=med_quiet,
        heavy_window_ratio=heavy_ratio,
        whisper_window_ratio=whisper_ratio,
        windows=win_tuple,
    )

    if not active:
        return AudioSceneAnalysis(
            scene=SCENE_UNCERTAIN,
            action=ACTION_FALLBACK_CONFIGURED,
            confidence=0.2,
            reason="抽样窗口几乎全静音，无法可靠判定声学场景，保守沿用现有配置",
            **common,
        )

    # 1. Heavy background music / sustained interference / dense reverb -> Full BS-RoFormer.
    if heavy_ratio >= 0.40 or med_floor >= -34.0 or (med_rms >= -26.0 and med_dr <= 11.5 and med_quiet <= 0.12):
        conf = round(min(0.95, 0.65 + 0.30 * heavy_ratio), 2)
        return AudioSceneAnalysis(
            scene=SCENE_HEAVY_MUSIC,
            action=ACTION_FULL_SEPARATION,
            confidence=conf,
            reason=(
                f"检测到持续背景音乐或强干扰（底噪中位数 {med_floor} dB，动态范围 {med_dr} dB，"
                f"强干扰窗占比 {int(heavy_ratio * 100)}%），启用全片 BS-RoFormer 人声分离"
            ),
            **common,
        )

    # 2. Whisper / faint close-mic speech -> Preserve raw audio + gentle enhancement, NEVER force full separation.
    if (
        loud_cnt == 0
        and heavy_cnt == 0
        and (whisper_ratio >= 0.50 or (med_floor <= -42.0 and med_p90 <= -26.0 and med_rms <= -30.0))
    ):
        conf = round(min(0.90, 0.60 + 0.30 * whisper_ratio), 2)
        return AudioSceneAnalysis(
            scene=SCENE_WHISPER_SOFT,
            action=ACTION_RAW_BOOST,
            confidence=conf,
            reason=(
                f"检测到轻声/耳语为主的微弱对白（P90 {med_p90} dB，底噪 {med_floor} dB），"
                f"保留原声并适度增强，避免全片人声分离吞掉微弱语音"
            ),
            **common,
        )

    # 3. Clear dry dialogue -> Raw direct transcription (skip full BS-RoFormer).
    if (
        clear_ratio >= 0.65
        and heavy_cnt == 0
        and med_floor <= -40.0
        and med_dr >= 14.0
        and med_quiet >= 0.15
    ):
        conf = round(min(0.95, 0.65 + 0.30 * clear_ratio), 2)
        return AudioSceneAnalysis(
            scene=SCENE_CLEAR_DIALOGUE,
            action=ACTION_RAW,
            confidence=conf,
            reason=(
                f"对白清晰且底噪很低（底噪 {med_floor} dB，动态范围 {med_dr} dB，"
                f"静音间隙占比 {int(med_quiet * 100)}%），原声直接识别"
            ),
            **common,
        )

    # 4. Uncertain / mixed acoustic scene -> Conservative fallback to existing user config.
    return AudioSceneAnalysis(
        scene=SCENE_UNCERTAIN,
        action=ACTION_FALLBACK_CONFIGURED,
        confidence=0.45,
        reason=(
            f"声学特征介于清晰对白与背景干扰之间（底噪 {med_floor} dB，动态范围 {med_dr} dB，"
            f"清晰窗 {int(clear_ratio * 100)}% / 强干扰窗 {int(heavy_ratio * 100)}%），保守沿用现有配置"
        ),
        **common,
    )


def probe_media_duration_ms(media_path: str | Path) -> int:
    """Fast duration lookup via wave header (for WAV) or ffprobe (for video/audio containers)."""
    path = Path(media_path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wav:
                rate = wav.getframerate()
                if rate > 0:
                    return int(round(wav.getnframes() * 1000.0 / rate))
        except (OSError, EOFError, wave.Error):
            pass

    ffprobe = BIN_PATH / "ffprobe.exe"
    cmd = [
        str(ffprobe if ffprobe.is_file() else "ffprobe"),
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = run_process(
            cmd,
            check=True,
            capture_output=True,
            env=worker_env(),
            timeout=30,
            creationflags=_HIDDEN,
        )
        raw = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
        val = float(raw)
        if math.isfinite(val) and val > 0:
            return int(round(val * 1000.0))
    except Exception:
        check_cancelled()
    return 0


def plan_sample_spans(duration_ms: int, *, max_windows: int = 8, window_ms: int = 6000) -> list[tuple[int, int]]:
    """Choose evenly spaced representative windows across [5%, 95%] of the media."""
    dur = max(0, int(duration_ms))
    if dur <= 0:
        return []
    win = min(dur, max(1000, int(window_ms)))
    if dur <= win + 1000:
        return [(0, dur)]

    count = max(1, min(int(max_windows), max(1, dur // (win * 2))))
    if count == 1:
        start = max(0, (dur - win) // 2)
        return [(start, min(dur, start + win))]

    lo = int(dur * 0.05)
    hi = max(lo, int(dur * 0.95) - win)
    spans: list[tuple[int, int]] = []
    for i in range(count):
        frac = i / max(1, count - 1)
        s = int(round(lo + frac * (hi - lo)))
        e = min(dur, s + win)
        if e > s and (not spans or s >= spans[-1][1] - 500):
            spans.append((s, e))
    return spans


def analyze_audio_scene(
    media_path: str | Path,
    *,
    max_windows: int = 8,
    window_ms: int = 6000,
) -> AudioSceneAnalysis:
    """Sample multiple windows across a media file and classify its acoustic scene."""
    check_cancelled()
    path = Path(media_path)
    if not path.is_file():
        return classify_scene_from_windows([], duration_ms=0)

    duration_ms = probe_media_duration_ms(path)
    spans = plan_sample_spans(duration_ms, max_windows=max_windows, window_ms=window_ms)
    if not spans:
        return classify_scene_from_windows([], duration_ms=duration_ms)

    features: list[WindowAcousticFeatures] = []
    # Fast direct-read path for 16kHz mono PCM16 WAVs (no FFmpeg spawn needed).
    direct_read_ok = False
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wav:
                if is_pcm16_mono(wav):
                    for s_ms, e_ms in spans:
                        check_cancelled()
                        pcm = read_pcm16(wav, s_ms, e_ms)
                        features.append(analyze_pcm_window(pcm, start_ms=s_ms, end_ms=e_ms))
                    direct_read_ok = True
        except (OSError, EOFError, wave.Error):
            features.clear()

    if not direct_read_ok:
        try:
            with tempfile.TemporaryDirectory(prefix="scene-probe-", dir=app_temp_dir()) as tmp_dir:
                root = Path(tmp_dir)
                clip_specs = [(s_ms, e_ms, root / f"win_{idx:02d}.wav") for idx, (s_ms, e_ms) in enumerate(spans)]
                extract_pcm16_batch(str(path), clip_specs, boost_audio=False, fine_seek=False)
                for s_ms, e_ms, wav_path in clip_specs:
                    check_cancelled()
                    if not wav_path.is_file():
                        continue
                    with wave.open(str(wav_path), "rb") as wav:
                        pcm = read_pcm16(wav)
                    features.append(analyze_pcm_window(pcm, start_ms=s_ms, end_ms=e_ms))
        except Exception as exc:
            check_cancelled()
            logger.warning("声学场景抽样失败，回退至保守配置：%s", exc)
            return classify_scene_from_windows([], duration_ms=duration_ms)

    analysis = classify_scene_from_windows(features, duration_ms=duration_ms)
    logger.info(
        "声学场景判定 scene=%s action=%s confidence=%.2f windows=%d/%d floor=%.1fdB dr=%.1fdB reason=%s",
        analysis.scene,
        analysis.action,
        analysis.confidence,
        analysis.active_windows,
        analysis.sampled_windows,
        analysis.median_noise_floor_db,
        analysis.median_dynamic_range_db,
        analysis.reason,
    )
    return analysis


def write_scene_analysis_sidecar(folder: Path, fingerprint: str, analysis: AudioSceneAnalysis) -> Optional[Path]:
    """Persist non-invasive diagnostic metadata for the scene decision alongside project audio."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "scene_analysis.json"
        payload = analysis.to_dict()
        payload["media_fingerprint"] = str(fingerprint or "")
        atomic_write_json(path, payload, keep_backup=False)
        return path
    except OSError as exc:
        logger.debug("写入声学场景诊断侧车失败（不影响识别）：%s", exc)
        return None

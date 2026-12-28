"""Small deterministic audio fixtures for ASR tests."""
from array import array
import math
from pathlib import Path
import wave


def write_synthetic_speech_wav(path: Path, total_ms: int, active_spans_ms: list[tuple[int, int]]) -> None:
    """Create a 16kHz mono PCM16 WAV with multi-harmonic voiced tone inside active_spans_ms."""
    sample_rate = 16000
    total_samples = int(total_ms * sample_rate / 1000)
    samples = array("h", [0] * total_samples)
    for start_ms, end_ms in active_spans_ms:
        a = max(0, int(start_ms * sample_rate / 1000))
        b = min(total_samples, int(end_ms * sample_rate / 1000))
        for n in range(a, b):
            t = n / sample_rate
            # Speech-like fundamental + harmonics (~180Hz/360Hz/720Hz) well above -45 dBFS
            val = (
                0.45 * math.sin(2.0 * math.pi * 180.0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 360.0 * t)
                + 0.15 * math.sin(2.0 * math.pi * 720.0 * t)
            )
            samples[n] = int(max(-30000, min(30000, val * 14000)))
    with wave.open(str(path), "wb") as wf:
        wf.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wf.writeframes(samples.tobytes())

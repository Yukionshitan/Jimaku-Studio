"""Decode a manifest in the private CUDA runtime and emit compatible JSONL."""

from difflib import SequenceMatcher
import gc
import json
from pathlib import Path
import re
import sys
from typing import Sequence
import unicodedata
import wave

if __package__:
    from .audio_clips import is_pcm16_mono, pcm16_metrics, read_pcm16
    from .qwen_gap_worker import result_with_readings
    from .vocal_separator_worker import configure_worker_torch_threads, enable_cuda_blocking_sync
else:
    from audio_clips import is_pcm16_mono, pcm16_metrics, read_pcm16
    from qwen_gap_worker import result_with_readings
    from vocal_separator_worker import configure_worker_torch_threads, enable_cuda_blocking_sync

DEFAULT_BATCH_SIZE = 8
REFERENCE_BATCH_SIZE = 4
MAX_BATCH_SIZE = 16
SHORT_CLIP_EXPAND_THRESHOLD_SEC = 6.0
MAX_PADDED_BATCH_SEC = 120.0


def backend_id_for_model(model_dir: Path | str) -> str:
    """Return a stable model-scoped backend identifier for acoustic cache isolation."""
    name = Path(model_dir).name.lower()
    if "0.6b" in name:
        return "qwen3_0.6b_gpu"
    if "1.7b" in name:
        return "qwen3_1.7b_gpu"
    cleaned = re.sub(r"[^a-z0-9._-]+", "_", name).strip("_")
    return f"qwen_gpu_{cleaned}" if cleaned else "qwen3_1.7b_gpu"


def probe_wav_duration_seconds(path: str | Path) -> float:
    """Read WAV header only to obtain clip duration in seconds without loading PCM."""
    try:
        with wave.open(str(path), "rb") as clip:
            rate = clip.getframerate()
            frames = clip.getnframes()
            if rate > 0 and frames >= 0:
                return float(frames) / float(rate)
    except (OSError, EOFError, ValueError, wave.Error):
        pass
    return 0.0


def plan_duration_buckets(
    entries: Sequence[dict],
    *,
    default_batch: int = DEFAULT_BATCH_SIZE,
    max_batch: int = MAX_BATCH_SIZE,
    max_padded_sec: float = MAX_PADDED_BATCH_SEC,
    short_clip_sec: float = SHORT_CLIP_EXPAND_THRESHOLD_SEC,
) -> list[list[dict]]:
    """Sort clips by duration and group into padded-duration-bounded batches.

    Short clips (`<= short_clip_sec`) may expand up to `max_batch` (default 16);
    longer clips stay within `default_batch` (default 8) and `max_padded_sec`
    (`max_dur_in_bucket * batch_len <= max_padded_sec`). Original entry dicts
    (and their `index` fields) are preserved verbatim.
    """
    if not entries:
        return []
    default_cap = max(1, int(default_batch))
    max_cap = max(default_cap, int(max_batch))
    pad_cap = max(1.0, float(max_padded_sec))
    short_lim = max(0.0, float(short_clip_sec))

    measured = [
        (probe_wav_duration_seconds(entry.get("path", "")), pos, entry)
        for pos, entry in enumerate(entries)
    ]
    measured.sort(key=lambda item: (item[0], item[1]))

    buckets: list[list[dict]] = []
    current: list[dict] = []
    current_max_dur = 0.0

    for dur, _pos, entry in measured:
        if not current:
            current = [entry]
            current_max_dur = dur
            continue
        candidate_max = max(current_max_dur, dur)
        next_len = len(current) + 1
        target_cap = max_cap if candidate_max <= short_lim else default_cap
        if next_len <= target_cap and (candidate_max * next_len <= pad_cap or candidate_max <= 0.0):
            current.append(entry)
            current_max_dur = candidate_max
        else:
            buckets.append(current)
            current = [entry]
            current_max_dur = dur
    if current:
        buckets.append(current)
    return buckets


def _is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg or "cublas_status_alloc_failed" in msg


def _clear_cuda_cache() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


def _read_clip_pcm(path: str):
    try:
        with wave.open(path, "rb") as clip:
            if not is_pcm16_mono(clip) or not clip.getnframes():
                return None
            samples = read_pcm16(clip)
            if len(samples) != clip.getnframes():
                return None
            return samples, clip.getframerate()
    except (OSError, EOFError, ValueError, wave.Error):
        return None


def _audio_from_pcm(samples, rate: int):
    # The GPU runtime supplies NumPy. Match libsndfile's signed PCM16 scale
    # exactly, including -32768, and leave all further normalization to Qwen.
    import numpy as np
    return np.asarray(samples, dtype=np.float32) / 32768.0, rate


def _qwen_audio(path: str):
    """Skip librosa's first-use import/JIT for our native review clips."""
    loaded = _read_clip_pcm(path)
    if loaded is None:
        return path
    return _audio_from_pcm(*loaded)


_DEFAULT_QWEN_AUDIO = _qwen_audio


def _transcribe_with_oom_backoff(model, audio: list, contexts: list[str]) -> list:
    """Run batched transcription, halving batch size on CUDA OOM down to 16->8->4->2->1."""
    if not audio:
        return []
    try:
        return list(model.transcribe(audio=audio, language="Japanese", context=contexts))
    except Exception as exc:
        if not _is_cuda_oom(exc) or len(audio) <= 1:
            raise
        _clear_cuda_cache()
        mid = max(1, len(audio) // 2)
        left = _transcribe_with_oom_backoff(model, audio[:mid], contexts[:mid])
        right = _transcribe_with_oom_backoff(model, audio[mid:], contexts[mid:])
        return left + right


def permitted_context(entry: dict, *, _preloaded=None) -> str:
    context = entry.get("context", "")
    if not isinstance(context, str) or not context.strip():
        return ""
    if _preloaded is not None:
        samples, rate = _preloaded
        metrics = pcm16_metrics(samples, rate)
    else:
        try:
            with wave.open(str(entry["path"]), "rb") as clip:
                metrics = pcm16_metrics(read_pcm16(clip), clip.getframerate())
        except (OSError, EOFError, ValueError, wave.Error):
            return ""
    if metrics["rms_db"] < -38 or metrics["voiced_frame_ratio"] < 0.25:
        return ""
    return context.strip()


def _comparable(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold()
                   if char.isalnum())


def echoes_context(text: str, context: str) -> bool:
    spoken, prompt = _comparable(text), _comparable(context)
    if not spoken or not prompt:
        return False
    if spoken == prompt:
        return True
    terms = [_comparable(term) for term in re.split(r"[\r\n、,，;；:：|。]+", context)]
    terms = [term for term in terms if term]
    if any(spoken == term for term in terms):
        return True
    # Catch partial multi-term glossary dumps even with short filler prefixes/suffixes,
    # while allowing natural sentences that happen to contain one or two glossary terms.
    distinct_terms = sorted({term for term in terms if len(term) >= 2}, key=len, reverse=True)
    matched_terms = 0
    covered_chars = 0
    residual = spoken
    for term in distinct_terms:
        if term in residual:
            matched_terms += 1
            covered_chars += len(term)
            residual = residual.replace(term, "", 1)
    if matched_terms >= 2 and covered_chars >= 0.6 * len(spoken):
        return True
    # Allow individual names to be recognized inside a longer sentence.
    contiguous = SequenceMatcher(None, spoken, prompt, autojunk=False).find_longest_match().size
    return contiguous >= 8 and (
        contiguous >= .8 * len(prompt) or contiguous >= .9 * len(spoken)
    )


def transcribe_batch(model, entries: list[dict]):
    """Transcribe one bucket with OOM backoff and consolidated batch echo retries."""
    if not entries:
        return
    if _qwen_audio is _DEFAULT_QWEN_AUDIO:
        preloaded = [_read_clip_pcm(str(entry["path"])) for entry in entries]
        audio = [
            _audio_from_pcm(*pcm) if pcm is not None else str(entry["path"])
            for entry, pcm in zip(entries, preloaded)
        ]
        contexts = [permitted_context(entry, _preloaded=pcm) for entry, pcm in zip(entries, preloaded)]
    else:
        audio = [_qwen_audio(str(entry["path"])) for entry in entries]
        contexts = [permitted_context(entry) for entry in entries]
    results = _transcribe_with_oom_backoff(model, audio, contexts)

    echo_indices = [
        idx
        for idx, (response, context) in enumerate(zip(results, contexts, strict=True))
        if context and echoes_context(response.text, context)
    ]
    if len(echo_indices) == 1:
        idx = echo_indices[0]
        results[idx] = model.transcribe(audio=audio[idx], language="Japanese", context="")[0]
    elif len(echo_indices) > 1:
        retry_audio = [audio[idx] for idx in echo_indices]
        retry_contexts = [""] * len(echo_indices)
        retry_results = _transcribe_with_oom_backoff(model, retry_audio, retry_contexts)
        for idx, replacement in zip(echo_indices, retry_results, strict=True):
            results[idx] = replacement

    for response in results:
        yield response


def _warm_generation_ops(torch) -> None:
    """Initialize CUDA kernels used by token checks, positions and audio lengths."""
    # No RNG, model state, audio, or large allocations. The driver can spend
    # seconds loading these kernels on a new installation or after an update.
    ids = torch.ones(6, dtype=torch.long, device="cuda:0")
    torch.isin(ids, ids)
    positions = ids.cumsum(0) - 1
    lengths = positions % 100
    torch.div(lengths - 1, 2, rounding_mode="floor")
    torch.cuda.current_stream().synchronize()


def load_model(model_dir: Path):
    from concurrent.futures import ThreadPoolExecutor

    enable_cuda_blocking_sync()
    import torch
    configure_worker_torch_threads(torch)
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-ASR GPU worker requires CUDA")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # Keep startup inside the existing GPU slot. Only this private worker
    # performs the warm-up, and it joins before any request is decoded.
    with ThreadPoolExecutor(max_workers=1) as pool:
        warmup = pool.submit(_warm_generation_ops, torch)
        from pykakasi import kakasi
        from qwen_asr import Qwen3ASRModel

        converter = kakasi()
        model = Qwen3ASRModel.from_pretrained(
            str(model_dir), dtype=dtype, device_map="cuda:0",
            max_inference_batch_size=MAX_BATCH_SIZE, max_new_tokens=512, local_files_only=True,
        )
        try:
            warmup.result()
        except (RuntimeError, AttributeError) as exc:
            # Optional kernels may be unavailable on a different CUDA build.
            print(f"Qwen CUDA warm-up skipped: {exc}", file=sys.stderr)
    return model, converter


def decode_loaded(
    model,
    converter,
    manifest: Path,
    output: Path,
    *,
    backend_id: str = "qwen3_1.7b_gpu",
) -> None:
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    # Changing padding or neighbours changes some BF16 decodes and even
    # audition decisions. Keep the production path in original manifest order.
    with output.open("w", encoding="utf-8") as results:
        for start in range(0, len(entries), REFERENCE_BATCH_SIZE):
            batch = entries[start:start + REFERENCE_BATCH_SIZE]
            for entry, response in zip(batch, transcribe_batch(model, batch), strict=True):
                row = result_with_readings(entry["index"], response.text.strip(), response.language,
                                           entry["whisper"], converter)
                row["backend"] = backend_id
                results.write(json.dumps(row, ensure_ascii=False) + "\n")
                results.flush()


def decode(model_dir: Path, manifest: Path, output: Path) -> None:
    decode_loaded(*load_model(model_dir), manifest, output, backend_id=backend_id_for_model(model_dir))


def serve(model_dir: Path) -> None:
    loaded = load_model(model_dir)
    backend_id = backend_id_for_model(model_dir)
    for line in sys.stdin.buffer:
        manifest, output, marker = map(Path, json.loads(line))
        decode_loaded(*loaded, manifest, output, backend_id=backend_id)
        marker.touch(exist_ok=False)


if __name__ == "__main__":
    if sys.argv[2:] == ["--serve"]:
        serve(Path(sys.argv[1]))
    else:
        decode(*(Path(arg) for arg in sys.argv[1:]))

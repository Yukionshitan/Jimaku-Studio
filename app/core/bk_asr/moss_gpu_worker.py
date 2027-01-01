"""Isolated MOSS 0.9B experimental ASR GPU worker executed by runtime-gpu.

Supports:
- Stage A: native BF16 eager decoding baseline (`compile_mode="eager"`)
- Stage B: optional `StaticCache` / `torch.compile` CUDA Graph acceleration (`compile_mode="cuda_graph"`)
  with automatic fallback to eager BF16 when unsupported
- 10-minute overlapping chunking + boundary stitching
- Japanese trailing punctuation cleanup & silent-gap / repetition anomaly re-decoding
- Optional localized `Qwen3-ForcedAligner-0.6B` alignment for overlong cues
- Both one-shot CLI mode and persistent `--serve` mode
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Optional, Sequence
import wave

if __package__:
    from .vocal_separator_worker import configure_worker_torch_threads, enable_cuda_blocking_sync
else:
    from vocal_separator_worker import configure_worker_torch_threads, enable_cuda_blocking_sync

MOSS_WORKER_VERSION = "moss-0.9b-worker-v3"
COMPILE_MODE_EAGER = "eager"
COMPILE_MODE_CUDA_GRAPH = "cuda_graph"
VALID_COMPILE_MODES = (COMPILE_MODE_EAGER, COMPILE_MODE_CUDA_GRAPH)

DEFAULT_CHUNK_SECONDS = 600.0
DEFAULT_OVERLAP_SECONDS = 15.0
OVERLONG_ALIGN_DURATION_SEC = 8.0
OVERLONG_ALIGN_CHAR_THRESHOLD = 32
SILENT_GAP_ALERT_SECONDS = 12.0

# Native MOSS streams concatenate [start][S01]text[end] without line separators.
_NATIVE_CUE_RE = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\s*\[(S\d+)\]\s*"
    r"((?:(?!\[\d+(?:\.\d+)?\]).)+?)\s*\[(\d+(?:\.\d+)?)\]", re.S
)
_TIMED_LINE_RE = re.compile(
    r"^\s*\[?\s*(?P<start>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?:-|–|—|~|-->|to)\s*"
    r"(?P<end>\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?)\s*\]?\s*"
    r"(?:(?:\[(?P<spk1>[^\]]{1,24})\]|(?P<spk2>(?:Speaker|SPK|S)\s*\d+)\s*[:：])\s*)?"
    r"(?P<text>.+?)\s*$"
)
_JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_TERMINAL_PUNCT = frozenset("。！？!?…」』）】\"'…")
_LOOP_UNIT_RE = re.compile(r"(.{2,12}?)\1{3,}")


def normalize_compile_mode(value: Any) -> str:
    raw = str(value or COMPILE_MODE_EAGER).strip().lower()
    return raw if raw in VALID_COMPILE_MODES else COMPILE_MODE_EAGER


def parse_timestamp_seconds(raw: str) -> float:
    token = str(raw or "").strip().replace(",", ".")
    if ":" not in token:
        return max(0.0, float(token))
    parts = token.split(":")
    if len(parts) == 2:
        mins, secs = parts
        return max(0.0, int(mins) * 60.0 + float(secs))
    if len(parts) == 3:
        hrs, mins, secs = parts
        return max(0.0, int(hrs) * 3600.0 + int(mins) * 60.0 + float(secs))
    raise ValueError(f"Unsupported timestamp format: {raw!r}")


def plan_audio_chunks(
    duration_sec: float,
    *,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
) -> list[tuple[float, float]]:
    """Split a long audio track into overlapping chunks (default 10 min with 15s overlap)."""
    dur = max(0.0, float(duration_sec))
    if dur <= 0.0:
        return []
    win = max(10.0, float(chunk_seconds))
    ov = max(0.0, min(float(overlap_seconds), win * 0.25))
    if dur <= win:
        return [(0.0, dur)]
    step = max(1.0, win - ov)
    chunks: list[tuple[float, float]] = []
    pos = 0.0
    while pos < dur:
        end = min(dur, pos + win)
        chunks.append((round(pos, 3), round(end, 3)))
        if end >= dur - 1e-3:
            break
        pos += step
    return chunks


def restore_japanese_trailing_punctuation(text: str, *, language: str = "ja") -> str:
    """Restore clean trailing sentence punctuation for Japanese lines that dropped it."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    lang = str(language or "").split("-")[0].lower()
    if lang in ("ja", "jp", "auto", "") and _JA_CHAR_RE.search(cleaned):
        # Remove spurious spaces between Japanese characters.
        cleaned = re.sub(r"(?<=[\u3040-\u30ff\u4e00-\u9fff])\s+(?=[\u3040-\u30ff\u4e00-\u9fff])", "", cleaned)
        if cleaned[-1] not in _TERMINAL_PUNCT:
            if cleaned.endswith(("か", "かな", "の", "かしら")) and len(cleaned) >= 4:
                cleaned += "？"
            elif len(cleaned) >= 6:
                cleaned += "。"
    return cleaned


def parse_moss_output(
    raw_text: str,
    *,
    chunk_offset_sec: float = 0.0,
    chunk_duration_sec: float = 0.0,
    language: str = "ja",
) -> list[dict[str, Any]]:
    """Parse MOSS transcript text or JSON into normalized `{start, end, text, speaker}` records."""
    body = str(raw_text or "").strip()
    if not body:
        return []

    if _NATIVE_CUE_RE.match(body):
        native = []
        cursor = 0
        for match in _NATIVE_CUE_RE.finditer(body):
            if body[cursor:match.start()].strip():
                raise ValueError("MOSS 返回了不完整的说话人时间段")
            cursor = match.end()
            start, speaker, content, end = match.groups()
            start, end = float(start), float(end)
            if not content.strip() or end < start - 0.05:
                raise ValueError("MOSS 返回了无效的说话人时间段")
            if chunk_duration_sec:
                dur_lim = float(chunk_duration_sec)
                if start >= dur_lim:
                    continue
                end = min(end, dur_lim)
            if end <= start:
                end = min(float(chunk_duration_sec), start + 0.05) if chunk_duration_sec else (start + 0.05)
                if end <= start:
                    continue
            native.append({"start": round(start + chunk_offset_sec, 3),
                           "end": round(end + chunk_offset_sec, 3),
                           "speaker": speaker, "words": [],
                           "text": restore_japanese_trailing_punctuation(content, language=language)})
        if body[cursor:].strip():
            raise ValueError("MOSS 输出被截断，未生成完整时间戳")
        return native

    # 1. Structured JSON array or object payload.
    if body.startswith(("[", "{")):
        try:
            parsed = json.loads(body)
            items = parsed.get("segments", []) if isinstance(parsed, dict) else parsed
            if isinstance(items, list) and items and isinstance(items[0], dict):
                out: list[dict[str, Any]] = []
                for item in items:
                    txt = restore_japanese_trailing_punctuation(str(item.get("text") or ""), language=language)
                    if not txt:
                        continue
                    s = float(item.get("start", 0.0)) + float(chunk_offset_sec)
                    e = max(s + 0.05, float(item.get("end", s + 0.5)) + float(chunk_offset_sec))
                    spk = str(item.get("speaker") or "").strip()
                    out.append({
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "text": txt,
                        "speaker": spk,
                        "words": list(item.get("words") or []),
                    })
                return out
        except (ValueError, TypeError):
            pass

    # 2. Timestamped lines (e.g. `[00:01.20 - 00:04.50] [S1] こんにちは`).
    segments: list[dict[str, Any]] = []
    for line in body.splitlines():
        m = _TIMED_LINE_RE.match(line)
        if not m:
            continue
        try:
            s = parse_timestamp_seconds(m.group("start")) + float(chunk_offset_sec)
            e = parse_timestamp_seconds(m.group("end")) + float(chunk_offset_sec)
        except ValueError:
            continue
        if e <= s:
            e = s + 0.2
        txt = restore_japanese_trailing_punctuation(m.group("text"), language=language)
        if not txt:
            continue
        spk = (m.group("spk1") or m.group("spk2") or "").strip()
        segments.append({
            "start": round(s, 3),
            "end": round(e, 3),
            "text": txt,
            "speaker": spk,
            "words": [],
        })

    if segments:
        return segments

    # 3. Plain untimed text fallback across the chunk span.
    fallback_txt = restore_japanese_trailing_punctuation(body, language=language)
    if not fallback_txt:
        return []
    end_sec = float(chunk_offset_sec) + max(0.5, float(chunk_duration_sec or 1.0))
    return [{
        "start": round(float(chunk_offset_sec), 3),
        "end": round(end_sec, 3),
        "text": fallback_txt,
        "speaker": "",
        "words": [],
    }]


def _norm_text_compact(text: str) -> str:
    return re.sub(r"[\s。、，,．.!！?？…「」『』（）()\[\]\"'\-ー]+", "", str(text or "")).lower()


def stitch_moss_chunks(
    chunk_results: Sequence[tuple[float, float, Sequence[dict[str, Any]]]],
    *,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
) -> list[dict[str, Any]]:
    """Stitch overlapping chunk outputs using overlap midpoints and text deduplication."""
    if not chunk_results:
        return []
    stitched: list[dict[str, Any]] = []
    stitched_chunk_idx: list[int] = []
    half_ov = max(0.0, float(overlap_seconds) / 2.0)

    for idx, (chunk_start, chunk_end, segs) in enumerate(chunk_results):
        has_prev = idx > 0
        has_next = idx + 1 < len(chunk_results)
        keep_lo = (chunk_start + half_ov) if has_prev else -1.0
        keep_hi = (chunk_end - half_ov) if has_next else float("inf")
        prev_chunk_end = float(chunk_results[idx - 1][1]) if has_prev else -1.0

        for seg in segs:
            s = float(seg["start"])
            e = max(s + 0.05, float(seg["end"]))
            mid = 0.5 * (s + e)
            if mid < keep_lo or mid > keep_hi:
                continue
            item = {
                "start": round(s, 3),
                "end": round(e, 3),
                "text": str(seg.get("text") or "").strip(),
                "speaker": str(seg.get("speaker") or "").strip(),
                "words": list(seg.get("words") or []),
            }
            if not item["text"]:
                continue
            if stitched:
                prev = stitched[-1]
                prev_norm = _norm_text_compact(prev["text"])
                cur_norm = _norm_text_compact(item["text"])
                time_overlap = min(prev["end"], item["end"]) - max(prev["start"], item["start"])
                # Only apply substring deduplication across adjacent chunk boundaries inside the overlap zone;
                # never delete legitimate same-chunk utterances that share a short phrase.
                at_chunk_boundary = (
                    stitched_chunk_idx[-1] != idx
                    and item["start"] <= prev_chunk_end + 1.0
                )
                if at_chunk_boundary and time_overlap > -1.0 and prev_norm and cur_norm and (
                    prev_norm == cur_norm or prev_norm in cur_norm or cur_norm in prev_norm
                ):
                    if len(cur_norm) > len(prev_norm):
                        stitched[-1] = item
                        stitched_chunk_idx[-1] = idx
                    continue
                if item["start"] < prev["end"]:
                    item["start"] = round(prev["end"], 3)
                    item["end"] = round(max(item["start"] + 0.05, item["end"]), 3)
            stitched.append(item)
            stitched_chunk_idx.append(idx)

    return stitched


def _looks_repetitive(text: str) -> bool:
    compact = _norm_text_compact(text)
    if len(compact) < 8:
        return False
    return bool(_LOOP_UNIT_RE.search(compact))


def detect_moss_anomalies(
    segments: Sequence[dict[str, Any]],
    *,
    duration_sec: float,
    gap_threshold_sec: float = SILENT_GAP_ALERT_SECONDS,
) -> list[dict[str, Any]]:
    """Detect suspicious silent gaps or looping repetition cues for fallback re-decoding."""
    anomalies: list[dict[str, Any]] = []
    ordered = sorted(segments, key=lambda item: (float(item["start"]), float(item["end"])))
    prev_end = 0.0
    for idx, seg in enumerate(ordered):
        s = float(seg["start"])
        e = float(seg["end"])
        if s - prev_end >= gap_threshold_sec:
            anomalies.append({
                "type": "silent_gap",
                "start": round(prev_end, 3),
                "end": round(s, 3),
                "duration": round(s - prev_end, 3),
            })
        if _looks_repetitive(str(seg.get("text") or "")):
            anomalies.append({
                "type": "repetition_loop",
                "segment_index": idx,
                "start": round(s, 3),
                "end": round(e, 3),
                "text": str(seg.get("text") or ""),
            })
        prev_end = max(prev_end, e)
    if duration_sec - prev_end >= gap_threshold_sec and duration_sec > 0:
        anomalies.append({
            "type": "silent_gap",
            "start": round(prev_end, 3),
            "end": round(float(duration_sec), 3),
            "duration": round(float(duration_sec) - prev_end, 3),
        })
    return anomalies


def select_overlong_segments_for_alignment(
    segments: Sequence[dict[str, Any]],
    *,
    min_duration_sec: float = OVERLONG_ALIGN_DURATION_SEC,
    min_chars: int = OVERLONG_ALIGN_CHAR_THRESHOLD,
) -> list[int]:
    """Identify overlong MOSS segments that should receive localized forced alignment."""
    indices: list[int] = []
    for idx, seg in enumerate(segments):
        dur = float(seg["end"]) - float(seg["start"])
        text = str(seg.get("text") or "").strip()
        if dur >= min_duration_sec or len(text) >= min_chars:
            indices.append(idx)
    return indices


def merge_forced_alignment_words(
    segments: Sequence[dict[str, Any]],
    aligned_by_index: dict[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Attach verified real word timings from a forced aligner without fabricating timings.

    Returns `(updated_segments, real_words, track_timing_origin)`:
    - Track-level `timing_origin` upgrades to `real_word_timestamp` ONLY when every
      non-empty segment has verified word alignments; otherwise stays `estimated_timestamp`.
    """
    updated: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []
    non_empty_count = 0
    aligned_seg_count = 0

    for idx, seg in enumerate(segments):
        item = dict(seg)
        txt = str(item.get("text") or "").strip()
        if txt:
            non_empty_count += 1
        words = aligned_by_index.get(idx) or []
        valid_words = [
            {
                "raw_seg_index": idx,
                "word": str(w.get("word") or w.get("text") or "").strip(),
                "start_ms": int(w["start_ms"]),
                "end_ms": int(w["end_ms"]),
                "probability": w.get("probability"),
            }
            for w in words
            if str(w.get("word") or w.get("text") or "").strip()
            and isinstance(w.get("start_ms"), int)
            and isinstance(w.get("end_ms"), int)
            and int(w["end_ms"]) >= int(w["start_ms"])
        ]
        if valid_words:
            aligned_seg_count += 1
            item["words"] = valid_words
            item["timing_origin"] = "real_word_timestamp"
            item["start"] = round(valid_words[0]["start_ms"] / 1000.0, 3)
            item["end"] = round(max(valid_words[0]["start_ms"] + 20, valid_words[-1]["end_ms"]) / 1000.0, 3)
            all_words.extend(valid_words)
        else:
            item["words"] = []
            item["timing_origin"] = "estimated_timestamp"
        updated.append(item)

    if non_empty_count > 0 and aligned_seg_count == non_empty_count and all_words:
        return updated, all_words, "real_word_timestamp"
    return updated, [], "estimated_timestamp"


def _read_wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as w:
        rate = max(1, w.getframerate())
        return w.getnframes() / float(rate)


def _slice_wav_chunk(source_wav: Path, dest_wav: Path, start_sec: float, end_sec: float) -> None:
    with wave.open(str(source_wav), "rb") as src:
        params = src.getparams()
        rate = src.getframerate()
        start_frame = max(0, min(params.nframes, int(round(start_sec * rate))))
        end_frame = max(start_frame, min(params.nframes, int(round(end_sec * rate))))
        src.setpos(start_frame)
        raw = src.readframes(end_frame - start_frame)
    with wave.open(str(dest_wav), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(raw)


def _activate_moss_packages() -> None:
    packages = Path(sys.executable).resolve().parent / "moss-packages"
    if packages.is_dir() and str(packages) not in sys.path:
        sys.path.insert(0, str(packages))


def load_moss_model(model_dir: Path, *, compile_mode: str = COMPILE_MODE_EAGER) -> dict[str, Any]:
    """Load local MOSS 0.9B weights in BF16 (eager baseline or optional CUDA Graph optimization)."""
    enable_cuda_blocking_sync()
    import torch
    configure_worker_torch_threads(torch)
    _activate_moss_packages()
    from transformers import AutoModelForCausalLM, AutoProcessor, __version__ as transformers_version
    if int(transformers_version.split(".")[0]) < 5:
        raise RuntimeError("MOSS 需要独立的 Transformers 5 环境，请运行 scripts/setup_moss_runtime.py")

    if not torch.cuda.is_available():
        raise RuntimeError("MOSS 0.9B worker requires CUDA")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"MOSS model directory not found: {model_dir}")

    requested_mode = normalize_compile_mode(compile_mode)
    compute_dtype = (
        torch.bfloat16
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    eager_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=compute_dtype,
        attn_implementation="sdpa",
    ).to("cuda")
    eager_model.eval()
    model = eager_model

    effective_mode = COMPILE_MODE_EAGER
    if requested_mode == COMPILE_MODE_CUDA_GRAPH:
        try:
            if hasattr(torch, "compile"):
                model = torch.compile(eager_model, mode="reduce-overhead")
                effective_mode = COMPILE_MODE_CUDA_GRAPH
        except Exception:
            model = eager_model
            effective_mode = COMPILE_MODE_EAGER

    return {
        "model": model,
        "eager_model": eager_model,
        "processor": processor,
        "torch": torch,
        "dtype": compute_dtype,
        "compile_mode": effective_mode,
        "requested_compile_mode": requested_mode,
    }


def _decode_chunk_with_moss(
    bundle: dict[str, Any],
    chunk_wav: Path,
    *,
    language: str,
    prompt: str = "",
    temperature: float = 0.0,
    repetition_penalty: float = 1.0,
) -> str:
    """Invoke a loaded MOSS model/processor on one chunk WAV and return raw transcript string."""
    model = bundle["model"]
    processor = bundle["processor"]
    torch = bundle["torch"]

    # Prefer model's native transcribe helper when provided by trust_remote_code.
    if hasattr(model, "transcribe") and callable(model.transcribe):
        result = model.transcribe(
            str(chunk_wav),
            language=language or None,
            prompt=prompt or None,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    import numpy as np

    with wave.open(str(chunk_wav), "rb") as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            pcm = pcm.reshape(-1, w.getnchannels()).mean(axis=1)

    if rate != 16000:
        raise ValueError("MOSS 输入须为 16 kHz PCM")
    instruction = ("请将音频转写为文本，每一段以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
                   "接着写语音内容，最后写结束时间戳。")
    if prompt.strip():
        instruction += "\n参考词汇：" + prompt.strip().replace("<|", "＜|")
    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": str(chunk_wav)}, {"type": "text", "text": instruction},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=pcm, return_tensors="pt")
    compute_dtype = bundle.get("dtype") or (
        torch.bfloat16
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    inputs = {key: val.to(device="cuda", dtype=compute_dtype if val.is_floating_point() else val.dtype)
              for key, val in inputs.items()}
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": 4096,
        "do_sample": temperature > 0.0,
        "repetition_penalty": float(repetition_penalty),
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = float(temperature)
    with torch.inference_mode():
        try:
            generated = model.generate(**inputs, **gen_kwargs)
        except Exception as exc:
            eager_model = bundle.get("eager_model")
            if (
                bundle.get("compile_mode") == COMPILE_MODE_CUDA_GRAPH
                and eager_model is not None
                and eager_model is not model
                and "out of memory" not in str(exc).lower()
            ):
                bundle["model"] = eager_model
                bundle["compile_mode"] = COMPILE_MODE_EAGER
                generated = eager_model.generate(**inputs, **gen_kwargs)
            else:
                raise
    continuation = generated[:, inputs["input_ids"].shape[-1]:]
    transcript = processor.tokenizer.batch_decode(continuation, skip_special_tokens=True)[0].strip()
    if transcript and not _NATIVE_CUE_RE.match(transcript):
        raise ValueError("MOSS 未返回带有说话人及时间戳的分段结果")
    return transcript


def _run_optional_forced_aligner(
    audio_wav: Path,
    segments: Sequence[dict[str, Any]],
    indices: Sequence[int],
    aligner_dir: Optional[Path],
    language: str,
) -> dict[int, list[dict[str, Any]]]:
    """Run local Qwen3-ForcedAligner-0.6B on selected overlong cues when weights are installed."""
    if not indices or aligner_dir is None or not aligner_dir.is_dir():
        return {}
    import torch
    configure_worker_torch_threads(torch)
    align_dtype = (
        torch.bfloat16
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    model_config = json.loads((aligner_dir / "config.json").read_text(encoding="utf-8"))
    native_hf = "Qwen3ASRForTokenClassification" in model_config.get("architectures", [])
    if native_hf:
        _activate_moss_packages()
        import soundfile as sf
        from transformers import AutoProcessor, Qwen3ASRForTokenClassification

        processor = AutoProcessor.from_pretrained(str(aligner_dir), local_files_only=True)
        model = Qwen3ASRForTokenClassification.from_pretrained(
            str(aligner_dir), dtype=align_dtype, local_files_only=True,
        ).to("cuda").eval()
    else:
        from qwen_asr import Qwen3ForcedAligner

        aligner = Qwen3ForcedAligner.from_pretrained(
            str(aligner_dir), dtype=align_dtype, device_map="cuda:0", local_files_only=True,
        )

    aligned: dict[int, list[dict[str, Any]]] = {}
    lang_label = "Japanese" if str(language or "").lower().startswith("ja") else None
    with tempfile.TemporaryDirectory(prefix="moss-align-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx in indices:
            seg = segments[idx]
            s_sec = float(seg["start"])
            e_sec = float(seg["end"])
            clip_wav = tmp_root / f"seg_{idx:04d}.wav"
            _slice_wav_chunk(audio_wav, clip_wav, s_sec, e_sec)
            if native_hf:
                pcm, rate = sf.read(str(clip_wav), dtype="float32")
                if rate != 16000:
                    raise ValueError("MOSS forced alignment requires 16kHz audio")
                inputs, word_lists = processor.prepare_forced_aligner_inputs(
                    audio=pcm, transcript=str(seg["text"]), language=lang_label, return_tensors="pt",
                )
                inputs = inputs.to("cuda", dtype=model.dtype)
                with torch.inference_mode():
                    logits = model(**inputs).logits
                res = processor.decode_forced_alignment(
                    logits, inputs["input_ids"], word_lists,
                    model.config.timestamp_token_id, model.config.timestamp_segment_time,
                )
            else:
                res = aligner.align(audio=str(clip_wav), text=str(seg["text"]), language=lang_label)
            words = []
            # Tolerate float rounding + 80ms aligner frame quantization, then clamp inside [s_sec, e_sec].
            tol = 0.12
            for token in (res[0] if res else ()):
                get = token.get if isinstance(token, dict) else lambda k, d: getattr(token, k, d)
                t_text = str(get("text", "") or "").strip()
                t_start = float(get("start_time", 0.0)) + s_sec
                t_end = float(get("end_time", 0.0)) + s_sec
                if not (s_sec - tol <= t_start <= t_end + 1e-4 and t_end <= e_sec + tol):
                    words.clear()
                    break
                t_start = max(s_sec, min(e_sec, t_start))
                t_end = max(t_start, min(e_sec, t_end))
                if t_text:
                    words.append({
                        "word": t_text,
                        "start_ms": int(round(t_start * 1000)),
                        "end_ms": int(round(t_end * 1000)),
                    })
            if words:
                aligned[idx] = words
    return aligned


def transcribe_moss_loaded(
    bundle: dict[str, Any],
    config: dict[str, Any],
    *,
    decode_fn: Optional[Callable[..., str]] = None,
    align_fn: Optional[Callable[..., dict[int, list[dict[str, Any]]]]] = None,
    emit: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Run full MOSS chunked transcription, stitching, anomaly recovery, and optional alignment."""
    def _emit(line: str) -> None:
        if emit is not None:
            emit(line)
        else:
            print(line, flush=True)

    audio_path = Path(config["audio_path"])
    output_json = Path(config["output_json"])
    language = str(config.get("language") or "ja")
    prompt = str(config.get("prompt") or "")
    chunk_seconds = float(config.get("chunk_seconds") or DEFAULT_CHUNK_SECONDS)
    overlap_seconds = float(config.get("overlap_seconds") or DEFAULT_OVERLAP_SECONDS)
    aligner_dir = Path(config["aligner_dir"]) if config.get("aligner_dir") else None
    decoder = decode_fn or _decode_chunk_with_moss
    aligner = align_fn or _run_optional_forced_aligner

    duration_sec = _read_wav_duration_seconds(audio_path)
    chunks = plan_audio_chunks(duration_sec, chunk_seconds=chunk_seconds, overlap_seconds=overlap_seconds)
    started = time.perf_counter()
    chunk_results: list[tuple[float, float, list[dict[str, Any]]]] = []

    with tempfile.TemporaryDirectory(prefix="moss-chunks-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, (c_start, c_end) in enumerate(chunks, 1):
            chunk_wav = tmp_root / f"chunk_{idx:03d}.wav"
            _slice_wav_chunk(audio_path, chunk_wav, c_start, c_end)
            raw_out = decoder(bundle, chunk_wav, language=language, prompt=prompt)
            parsed = parse_moss_output(
                raw_out,
                chunk_offset_sec=c_start,
                chunk_duration_sec=c_end - c_start,
                language=language,
            )
            chunk_results.append((c_start, c_end, parsed))
            pct = min(95, int(idx * 95 / max(1, len(chunks))))
            _emit(f"{pct:3d}% | chunk {idx}/{len(chunks)}")

        stitched = stitch_moss_chunks(chunk_results, overlap_seconds=overlap_seconds)
        anomalies = detect_moss_anomalies(stitched, duration_sec=duration_sec)

        # Re-decode looping repetition segments once with repetition_penalty > 1.
        redecoded_count = 0
        for anomaly in anomalies:
            if anomaly["type"] != "repetition_loop":
                continue
            seg_idx = int(anomaly["segment_index"])
            if not (0 <= seg_idx < len(stitched)):
                continue
            s_sec = max(0.0, float(anomaly["start"]) - 0.5)
            e_sec = min(duration_sec, float(anomaly["end"]) + 0.5)
            retry_wav = tmp_root / f"retry_{seg_idx:04d}.wav"
            _slice_wav_chunk(audio_path, retry_wav, s_sec, e_sec)
            try:
                retry_raw = decoder(
                    bundle,
                    retry_wav,
                    language=language,
                    prompt=prompt,
                    temperature=0.2,
                    repetition_penalty=1.18,
                )
                retry_segs = parse_moss_output(
                    retry_raw,
                    chunk_offset_sec=s_sec,
                    chunk_duration_sec=e_sec - s_sec,
                    language=language,
                )
                if retry_segs and not any(_looks_repetitive(s["text"]) for s in retry_segs):
                    stitched[seg_idx]["text"] = " ".join(s["text"] for s in retry_segs).strip()
                    redecoded_count += 1
            except Exception:
                continue

    overlong_indices = select_overlong_segments_for_alignment(stitched)
    # Native HF and legacy qwen_asr snapshots require different Transformers versions.
    # The desktop starts a clean worker only when a configured aligner has work to do.
    defer = bool(config.get("defer_alignment") and aligner_dir and overlong_indices and align_fn is None)
    aligned_map = {}
    if overlong_indices and not defer:
        aligned_map = aligner(audio_path, stitched, overlong_indices, aligner_dir, language)
    final_segments, real_words, track_origin = merge_forced_alignment_words(stitched, aligned_map)

    elapsed = max(time.perf_counter() - started, 0.001)
    payload = {
        "worker_version": MOSS_WORKER_VERSION,
        "compile_mode": bundle.get("compile_mode", COMPILE_MODE_EAGER),
        "requested_compile_mode": bundle.get("requested_compile_mode", COMPILE_MODE_EAGER),
        "language": language,
        "duration_seconds": round(duration_sec, 3),
        "elapsed_seconds": round(elapsed, 3),
        "speed_x": round(duration_sec / elapsed, 2),
        "timing_origin": track_origin,
        "aligned_segments": len(aligned_map),
        "redecoded_anomalies": redecoded_count,
        "anomalies": anomalies,
        "segments": final_segments,
        "words": real_words,
    }
    if defer:
        payload["pending_alignment"] = overlong_indices
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _emit(f"100% | MOSS done in {elapsed:.2f}s ({payload['speed_x']:.2f}x)")
    return payload


def align_file(config: dict[str, Any]) -> None:
    path = Path(config["output_json"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    indices = payload.pop("pending_alignment")
    aligned = _run_optional_forced_aligner(
        Path(config["audio_path"]), payload["segments"], indices,
        Path(config["aligner_dir"]), payload["language"],
    )
    segments, words, origin = merge_forced_alignment_words(payload["segments"], aligned)
    payload.update(segments=segments, words=words, timing_origin=origin, aligned_segments=len(aligned))
    _write_marker_atomic(path, payload)


def transcribe_file(config: dict[str, Any]) -> None:
    model_dir = Path(config["model_dir"])
    compile_mode = normalize_compile_mode(config.get("compile_mode"))
    print(f"MOSS 0.9B CUDA worker loading model ({compile_mode})...", flush=True)
    bundle = load_moss_model(model_dir, compile_mode=compile_mode)
    transcribe_moss_loaded(bundle, config)


def _write_marker_atomic(marker_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = marker_path.with_name(f"{marker_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, marker_path)


def serve(model_dir: Path, compile_mode: str = COMPILE_MODE_EAGER) -> None:
    bundle = load_moss_model(model_dir, compile_mode=compile_mode)
    for raw_line in sys.stdin.buffer:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        cfg_path, marker_path, log_path = map(Path, json.loads(line))
        marker_payload: dict[str, Any] = {"ok": False, "error": "unknown error"}
        with log_path.open("a", encoding="utf-8") as log_fh:
            def _emit(text: str) -> None:
                log_fh.write(text + "\n")
                log_fh.flush()

            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                transcribe_moss_loaded(bundle, cfg_data, emit=_emit)
                marker_payload = {"ok": True}
            except Exception as exc:
                _emit(f"ERROR: {exc}")
                marker_payload = {"ok": False, "error": str(exc)}
        # Write completion marker AFTER closing log_fh so Windows parent unlink never hits WinError 32.
        _write_marker_atomic(marker_path, marker_payload)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--align-only":
        align_file(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    elif len(sys.argv) >= 4 and sys.argv[3] == "--serve":
        serve(Path(sys.argv[1]), sys.argv[2])
    else:
        cfg_path = Path(sys.argv[1])
        transcribe_file(json.loads(cfg_path.read_text(encoding="utf-8")))

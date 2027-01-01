"""Validated acoustic readings shared by the editor and unattended publication."""
import json
import logging

from app.core.bk_asr.row_retranscriber import (
    QWEN_FAST_MODE, MultiPassRowResult, RowRetranscribeResult, acoustic_cache_compatible, with_verification_spans,
)

logger = logging.getLogger(__name__)


def expected_acoustic_backend(acoustic_backend=None):
    if acoustic_backend is None:
        from app.core.bk_asr.qwen_gpu_worker import backend_id_for_model
        from app.core.bk_asr.qwen_runner import resolve_gpu_qwen_dir, resolve_qwen_model_dir

        gpu_qwen = resolve_gpu_qwen_dir()
        expected_backend = (backend_id_for_model(gpu_qwen) if gpu_qwen is not None
                            else "qwen3_0.6b_cpu" if resolve_qwen_model_dir() else "")
    else:
        expected_backend = str(acoustic_backend)
    return expected_backend


def valid_fast_reading(result):
    """A legacy whole-cue decode does not cover an anomalous duration."""
    return (isinstance(result, MultiPassRowResult) and result.decode_succeeded
            and (result.row_index < 0 or result.is_merged or 300 <= result.end_ms - result.start_ms < 10000
                 or bool((result.audio_metrics or {}).get("review_windows"))))


def load_relisten_entries(path, source, *, verification_spans=(), acoustic_backend=None):
    expected_backend = expected_acoustic_backend(acoustic_backend)
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("读取重听缓存失败 %s：%s", path, exc)
        return {}
    if not isinstance(payload, dict) or payload.get("version") != 1:
        return {}
    if payload.get("audio_source") != source and (
        "audio_source" in payload or (source and source[0] != "original")
    ):
        return {}
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, dict):
        return {}
    if callable(verification_spans):
        verification_spans = verification_spans()
    loaded: dict[str, MultiPassRowResult | RowRetranscribeResult] = {}
    for cache_key, entry in raw_entries.items():
        if not isinstance(cache_key, str) or not isinstance(entry, dict):
            continue
        data = entry.get("data")
        if not isinstance(data, dict):
            continue
        kind = entry.get("kind") or data.get("kind")
        try:
            if kind == "multipass":
                result = MultiPassRowResult.from_dict(data)
            elif kind == "row":
                result = RowRetranscribeResult.from_dict(data)
            else:
                continue
            mode = entry.get("mode") or cache_key.partition("|")[0]
            if mode == QWEN_FAST_MODE and not valid_fast_reading(result):
                continue
            expected = "" if mode in ("whisper_only", "whisper_only_boost") else expected_backend
            if result.decode_succeeded and acoustic_cache_compatible(result, expected):
                # Preserve the public lookup format while storing distinct model variants on disk.
                key = entry.get("lookup_key", cache_key)
                if isinstance(key, str):
                    loaded[key] = with_verification_spans(result, verification_spans)
        except (TypeError, ValueError):
            continue
    return loaded

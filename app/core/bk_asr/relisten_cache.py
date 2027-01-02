"""Validated acoustic readings shared by the editor and unattended publication."""
import json
import logging

from app.core.bk_asr.row_retranscriber import (
    QWEN_FAST_MODE, MultiPassRowResult, RowRetranscribeResult, acoustic_cache_compatible, relisten_span_key,
    with_verification_spans,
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
    if not isinstance(result, MultiPassRowResult) or not result.decode_succeeded:
        return False
    duration = result.end_ms - result.start_ms
    if result.row_index < 0 or result.is_merged or 300 <= duration < 10000:
        return True
    # A partially written or mismatched window list must not suppress a retry.
    windows = result.audio_metrics.get("review_windows") if isinstance(result.audio_metrics, dict) else None
    if not isinstance(windows, (list, tuple)) or not windows or not 0 < duration <= 120000:
        return False
    cursor = max(0, result.start_ms - 1000) if duration < 300 else result.start_ms
    for part in windows:
        if (not isinstance(part, (list, tuple)) or len(part) != 3
                or part[0] != cursor or type(part[1]) is not int
                or not 0 < part[1] - cursor <= 7000 or not isinstance(part[2], str)):
            return False
        cursor = part[1]
    return cursor == (result.end_ms + 1000 if duration < 300 else result.end_ms)


def read_relisten_records(path, source):
    """Raw records from one file revision, shared by validation and conflict detection."""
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
    return raw_entries if isinstance(raw_entries, dict) else {}


def load_relisten_entries(path, source, *, verification_spans=(), acoustic_backend=None, records=None):
    expected_backend = expected_acoustic_backend(acoustic_backend)
    raw_entries = read_relisten_records(path, source) if records is None else records
    if not raw_entries:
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
            key = entry.get("lookup_key", cache_key)
            if mode == QWEN_FAST_MODE:
                span = relisten_span_key(result.start_ms, result.end_ms, result.current_text, is_merged=result.is_merged)
                if key != f"{mode}|{span}" or not valid_fast_reading(result):
                    continue
            expected = "" if mode in ("whisper_only", "whisper_only_boost") else expected_backend
            if result.decode_succeeded and acoustic_cache_compatible(result, expected):
                # Preserve the public lookup format while storing distinct model variants on disk.
                if isinstance(key, str):
                    loaded[key] = with_verification_spans(result, verification_spans)
        except (TypeError, ValueError, AttributeError, OverflowError):
            continue
    return loaded

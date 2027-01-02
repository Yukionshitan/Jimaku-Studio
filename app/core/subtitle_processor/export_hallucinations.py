"""High-precision preflight shared by interactive exports and queued delivery."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re

from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.bk_asr.asr_verifier import DETECTOR_POLICY_VERSION, load_project_shadow_verifier
from app.core.bk_asr.audio_clips import audio_source_signature, verifier_uses_audio
from app.core.bk_asr.gap_verifier import WHISPER_OUTRO_RE
from app.core.bk_asr.hallucination_audit import unresolved_verification_regions, weak_repetition_regions
from app.core.bk_asr.hallucination_phrases import load_phrase_catalog, normalize
from app.core.subtitle_processor.review_policy import CATEGORY_RECOGNITION, PRIORITY_HIGH
from app.core.subtitle_processor.review_queue import build_review_queue, _OVERLONG_GREETING_RE
from app.core.task_factory import TaskFactory


# Long loops or repeated clauses, not short answers, stutters or elongated vowels.
_LOOP = re.compile(r"([^ー〜~\d])\1{15,}|(.{2})\2{5,}|(.{3})\3{3,}|(.{4,40}?)\4{2,}")
_OUTRO = re.compile(r"ご視聴.*ありがとう|チャンネル登録|请订阅|請訂閱")
_REPEAT_REGIONS = {
    "weak_repeated_short", "repeated_prefix_with_timing_collapse", "repetition_with_stretched_words",
}


class VerificationPending(ValueError):
    """The project has a verifier report, but publication cannot rely on it yet."""

    def __init__(self):
        super().__init__("原声核验记录需要更新，请打开字幕审校，等待核验完成后再发布。")


@dataclass(frozen=True)
class ExportRisk:
    row: int
    start: int
    end: int
    text: str
    translation: str
    reasons: tuple[str, ...]
    reading: str
    keep_key: str
    alert_keys: tuple[str, ...]
    frozen: bool
    group_rows: tuple[int, ...] = ()


def review_draft_path(source, media, stem):
    return TaskFactory.work_project_dir(media or source) / "review" / f"{stem}.review.srt"


def _long_loop(text):
    for match in _LOOP.finditer(text):
        if match[1] or len(set(match.group())) > 1:
            return True
    return False


def _keep_key(row):
    # Stable across row renumbering and translation/freeze changes, invalidated by
    # a different source or time span. Never use a UI row index as an identity.
    payload = [row.get("segment_id") or "", row["start_time"], row["end_time"],
               (row.get("original_subtitle") or "").strip()]
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
    return f"heur-export-halluc@{digest}"


def _assess_row(idx, row, direct, regions, catalog, cluster=None):
    text = (row.get("original_subtitle") or "").strip()
    if not text or row.get("review_status") == "ignored":
        return None
    original = (row.get("original_asr_text") or "").strip()
    choice = row.get("relisten_choice") or {}
    # Applying a model candidate also sets user_edited. A risky or automatically
    # selected reading still needs to pass the same export checks.
    if choice.get("text") == text:
        if choice.get("explicit") and not choice.get("high_risk"):
            return None
    elif row.get("edit_origin") == "user_edited" and original and original != text:
        return None

    start, end = int(row["start_time"]), int(row["end_time"])
    norm = normalize(text)
    known, greeting = catalog.classify(text)
    reasons, alerts = [], []
    reading = ""
    if cluster:
        reasons.append(f"连续 {len(cluster[0])} 行低置信，快听与长句明显不符")
        reading = f"Qwen · {cluster[1]}"
    if known or _OUTRO.search(norm) or ("動画" in norm and WHISPER_OUTRO_RE.search(norm)):
        reasons.append("片尾或订阅套话")
    if end - start >= 7000 and (greeting or _OVERLONG_GREETING_RE.fullmatch(text)):
        reasons.append("短问候持续至少 7 秒")
    if _long_loop(norm):
        reasons.append("长串复读")

    for item in direct:
        ev = item.raw_ref
        if item.is_dismissed:
            return None
        if getattr(ev, "decision", "") in ("shadow_confirmed_ok", "shadow_noise_suppressed"):
            continue
        codes = set(getattr(ev, "reason_codes", ()) or ())
        if getattr(ev, "suspect_type", "") == "hallucination":
            if codes & {"high_no_speech_prob", "near_silent_vocal_track"}:
                reasons.append("人声极弱或无人声概率高")
            elif "very_low_avg_logprob" in codes:
                reasons.append("整句识别把握极低，疑似静音误识")
            elif not greeting and not reasons:
                reasons.append("多项静音幻觉信号")
        alerts.append(item.dismissal_key or item.item_id)
        if item.candidate_b_text:
            reading = f"Qwen · {item.candidate_b_text}"

    for item in regions:
        region = item.raw_ref
        # A failed decode covering several cues must not implicate
        # unrelated neighbours solely because their times overlap.
        if region.reason in _REPEAT_REGIONS:
            reasons.append("跨行复读，复听或词时间异常")
        elif normalize(region.original) != norm:
            continue
        elif region.reason.startswith("repetition_") or region.reason == "collapsed_kana_alignment":
            reasons.append("复读修复未通过核验")
        elif not reasons:
            continue
        if item.is_dismissed:
            return None
        if len(item.region_members) == 1:
            alerts.append(item.dismissal_key or item.item_id)
        if region.issue == "looping_reading":
            reading = "复听也出现循环，结果不可靠"
        elif region.verification:
            engine = {"qwen": "Qwen", "whisper": "Whisper"}.get(region.engine, "核验")
            reading = f"{engine} · {region.verification}"
        elif region.reason.endswith("_empty_unconfirmed"):
            reading = "复听未识别出文字"
    if not reasons:
        return None
    return ExportRisk(
        idx, start, end, text, row.get("translated_subtitle") or "",
        tuple(dict.fromkeys(reasons)), reading, _keep_key(row), tuple(alerts),
        row.get("review_status") == "frozen", cluster[0] if cluster else (),
    )


def _weak_runs(data, queue, load_readings):
    """Corroborate contiguous weak ASR with independent, content-bound readings and timing."""
    from app.core.bk_asr.row_retranscriber import QWEN_FAST_MODE, relisten_span_key

    weak = {}
    for item in queue:
        ev = item.raw_ref
        if (item.row_index < 0 or item.is_dismissed or item.category != CATEGORY_RECOGNITION
                or getattr(ev, "suspect_type", "") != "weak_speech"
                or ev.decision != "shadow_candidate_recognition_error"
                or "low_mean_word_probability" not in ev.reason_codes):
            continue
        row = data.get(str(item.row_index + 1))
        if not row or row.get("review_status") in ("ignored", "reviewed") or row.get("edit_origin") == "agent_reviewed":
            continue
        text = (row.get("original_subtitle") or "").strip()
        original = (row.get("original_asr_text") or "").strip()
        choice = row.get("relisten_choice") or {}
        if choice.get("text") == text:
            if choice.get("explicit") and not choice.get("high_risk"):
                continue
        elif row.get("edit_origin") == "user_edited" and original and original != text:
            continue
        if (ev.start_ms, ev.end_ms, ev.primary_text.strip()) != (row["start_time"], row["end_time"], text):
            continue
        if len(normalize(text)) >= 7 and (not ev.segment_id or ev.segment_id == row.get("segment_id")):
            weak[item.row_index] = ev
    if not any(i + 1 in weak and i + 2 in weak for i in weak):
        return {}
    cache = load_readings() if load_readings else {}
    runs = []
    for i, ev in sorted(weak.items()):
        span = relisten_span_key(ev.start_ms, ev.end_ms, ev.primary_text)
        result = cache.get(f"{QWEN_FAST_MODE}|{span}")
        reading = ev.secondary_text or ""
        if (result and result.decode_succeeded and not result.is_merged and (result.qwen_text or "").strip()
                and not (result.audio_metrics or {}).get("review_windows") and
                relisten_span_key(result.start_ms, result.end_ms, result.current_text) == span):
            reading = result.qwen_text
        short = normalize(reading)
        original = normalize(ev.primary_text)
        if (not short or short == original or len(short) > 6
                or (len(short) * 2 > len(original) and not re.fullmatch(r"(.{1,2})\1{2,}", short))):
            continue
        if (not runs or runs[-1][-1][0] != i - 1
                or not 0 <= ev.start_ms - weak[i - 1].end_ms <= 16000):
            runs.append([])
        runs[-1].append((i, reading, len(original) * 1000 > 10 * (ev.end_ms - ev.start_ms)))
    clusters = {}
    for run in runs:
        if len(run) >= 3 and sum(fast for _, _, fast in run) >= 2:
            group = tuple(i for i, _, _ in run)
            clusters.update({i: (group, reading) for i, reading, _ in run})
    return clusters


def pending_hallucinations(data, queue, dismissed=(), *, load_readings=None):
    """Map only specific, live hallucination evidence to editable subtitle rows."""
    queue = list(queue)
    clusters = _weak_runs(data, queue, load_readings)
    direct, regions = defaultdict(list), defaultdict(list)
    for item in queue:
        if item.category != CATEGORY_RECOGNITION or item.priority != PRIORITY_HIGH:
            continue
        if item.is_verification_region:
            for idx in item.live_region_rows(data, include_frozen=True):
                regions[idx].append(item)
        elif item.row_index >= 0 and (
            item.item_id.startswith("heur-halluc:")
            or getattr(item.raw_ref, "suspect_type", "") in ("hallucination", "repetition")
        ):
            direct[item.row_index].append(item)

    catalog = load_phrase_catalog()
    pending = []
    for key, row in data.items():
        idx = int(key) - 1
        risk = _assess_row(idx, row, direct.get(idx, ()), regions.get(idx, ()), catalog, clusters.get(idx))
        if risk and risk.keep_key not in dismissed:
            pending.append(risk)
    return sorted(pending, key=lambda risk: (risk.start, risk.row))


def saved_hallucinations(data, source, media, dismissed, *, track=None):
    from app.core.bk_asr.relisten_cache import load_relisten_entries
    from app.core.subtitle_processor.translation_state import project_state_path

    def readings():
        path, *_ = project_state_path(source, media)
        signature = audio_source_signature(source, media)
        if not signature:
            return {}
        return load_relisten_entries(path.parent / "relisten_cache" / f"{path.stem}.json", signature)

    queue = saved_review_queue(data, source, media, dismissed, track=track)
    return pending_hallucinations(data, queue, dismissed, load_readings=readings)


def _has_record(path):
    return bool(path and (path.is_file() or Path(str(path) + ".bak").is_file()))


def require_current_report(report, *, verifying=False):
    telemetry = getattr(report, "telemetry", None) or {}
    if (verifying or telemetry.get("secondary_pending")
            or telemetry.get("detector_policy_version", DETECTOR_POLICY_VERSION) != DETECTOR_POLICY_VERSION):
        raise VerificationPending()


def validate_report_inputs(report, track, signature):
    """Called once per evidence revision in the editor, and again before disk publication."""
    require_current_report(report)
    expected = signature if signature and verifier_uses_audio(track, signature[0]) else None
    if (report.telemetry.get("audio_source") != expected
            or not (report.matches_track(track) or report.matches_track_structure(track))):
        raise VerificationPending()


def saved_review_queue(data, source, media, dismissed, *, track=None, verifying=False):
    """Use the matching local report only. Never launch an ASR model at export."""
    if track is None:
        track, evidence_path = load_project_evidence(source, media)
        if track is None and _has_record(evidence_path):
            raise VerificationPending()
    report, path = load_project_shadow_verifier(source, media)
    if track is None and (report is not None or _has_record(path)):
        raise VerificationPending()
    regions = ()
    if track is not None:
        regions = unresolved_verification_regions(track.derived_verification.decisions, track.asr_run_id)
        if report is not None:
            require_current_report(report, verifying=verifying)
            validate_report_inputs(report, track, audio_source_signature(source, media))
        elif _has_record(path) or (verifying and track.is_reliable_word_timing()):
            raise VerificationPending()
        if report:
            regions = (*regions, *weak_repetition_regions(report))
    return build_review_queue(data, shadow_report=report, verification_regions=regions,
                              dismissed_ids=dismissed, deduplicate_asr=False)

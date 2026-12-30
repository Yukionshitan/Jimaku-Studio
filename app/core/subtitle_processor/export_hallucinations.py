"""High-precision preflight shared by interactive exports and queued delivery."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import re

from app.core.bk_asr.asr_evidence import load_project_evidence
from app.core.bk_asr.asr_verifier import load_project_shadow_verifier
from app.core.bk_asr.audio_clips import audio_source_signature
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


def _assess_row(idx, row, direct, regions, catalog):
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
        row.get("review_status") == "frozen",
    )


def pending_hallucinations(data, queue, dismissed=()):
    """Map only specific, live hallucination evidence to editable subtitle rows."""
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
        risk = _assess_row(idx, row, direct.get(idx, ()), regions.get(idx, ()), catalog)
        if risk and risk.keep_key not in dismissed:
            pending.append(risk)
    return sorted(pending, key=lambda risk: (risk.start, risk.row))


def saved_review_queue(data, source, media, dismissed, *, track=None):
    """Use the matching local report only. Never launch an ASR model at export."""
    if track is None:
        track, _ = load_project_evidence(source, media)
    report = None
    regions = ()
    if track is not None:
        regions = unresolved_verification_regions(track.derived_verification.decisions, track.asr_run_id)
        report, _ = load_project_shadow_verifier(source, media)
        if report and not (report.matches_track(track) or report.matches_track_structure(track)):
            report = None
        if report:
            signature = audio_source_signature(source, media)
            dialogue = signature if signature and signature[0] == "bs_roformer" else None
            if report.telemetry.get("audio_source") != dialogue:
                report = None
        if report:
            regions = (*regions, *weak_repetition_regions(report))
    return build_review_queue(data, shadow_report=report, verification_regions=regions,
                              dismissed_ids=dismissed, deduplicate_asr=False)

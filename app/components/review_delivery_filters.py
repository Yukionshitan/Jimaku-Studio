"""Delivery filters share the editor's live queue and row inspector."""
from app.components.subtitle_edit_controls import output_review_summary
from app.core.subtitle_processor.agent_review.models import ACTION_LABELS_ZH
from app.core.subtitle_processor.review_delivery import character_warnings
from app.core.subtitle_processor.semantic_review import semantic_stamps
from app.core.subtitle_processor.review_policy import (
    CATEGORY_ALIGNMENT, CATEGORY_MISSING, CATEGORY_TRANSLATION,
    PRIORITY_HIGH, PRIORITY_LOW, PRIORITY_MEDIUM,
    REVIEW_TIER_LABELS, TIER_INFO, TIER_MUST_FIX, TIER_SUGGEST_REVIEW,
    ReviewQueueItem, classify_review_tier, summarize_review_tiers,
)

NAME_WARNING_TITLE_TOKENS = ("人名称呼", "姓名线索", "称呼不一", "关系译法不一")

DELIVERY_FILTERS = {
    "delivery_translation": "缺译与过期",
    "delivery_scan": "语义补检",
    "delivery_names": "人名与称呼",
    "delivery_gaps": "漏句",
    "delivery_timing": "时间轴",
    "delivery_risks": "其他核查",
    "delivery_history": "裁决记录",
    "delivery_sample": "漏检抽查",
}


def delivery_groups(page, selected=None, *, complete=None):
    """Include both review scopes. Never feed display-only entries back to Agent export."""
    ws = page.workspace
    data = page.model._data
    language = page._agent_target_language()
    queue = page._all_items if page._review_scope == "all" else complete
    if queue is None:
        # Direct menu actions may run outside a queue refresh.
        queue = ws.review_service.build_queue(scope="all")
    if page._review_scope != "all" and getattr(ws, "project_service", None):
        from dataclasses import replace
        from app.core.subtitle_processor.review_detection import attach_saved_gap_readings
        # Only gap annotations are mutable. Retain a private sort order without
        # cloning every non-gap item on every filter change.
        queue = [replace(item) if item.source == "verifier" and item.category == CATEGORY_MISSING
                 and item.row_index < 0 else item for item in queue]
        attach_saved_gap_readings(queue, ws.project_service)
    rows = list(data.values())
    stamps = semantic_stamps(rows) if selected in (None, "delivery_scan") else None
    summary = output_review_summary(page, queue=queue, stamps=stamps)
    groups = {name: [] for name in DELIVERY_FILTERS}

    def add_row(group, index, reason):
        row = rows[index]
        sid = row.get("segment_id") or ""
        groups[group].append(ReviewQueueItem(
            item_id=f"{group}:{sid or index}", source="manual", category=CATEGORY_TRANSLATION,
            priority=PRIORITY_MEDIUM, title=f"第 {index + 1} 行 · {reason}", plain_reason=reason,
            start_ms=row["start_time"], end_ms=row["end_time"], row_index=index, segment_id=sid,
            official_text=row.get("original_subtitle") or "", translated_text=row.get("translated_subtitle") or "",
        ))

    if selected == "delivery_sample":
        from app.core.subtitle_processor.review_detection import audit_sample
        for idx, label in audit_sample(data, queue, ws.review_audit, ws.effective_target_language(),
                                      getattr(ws.shadow_report, "evidence", ())):
            add_row("delivery_sample", idx, f"抽查 · {label}。在详情「更多」中标记发现问题或未发现问题。")
    if selected in (None, "delivery_translation"):
        stale = set(summary.stale)
        for idx in sorted(stale.union(summary.missing)):
            add_row("delivery_translation", idx, "译文过期" if idx in stale else "缺译")
    if selected in (None, "delivery_scan") and summary.covered < summary.total:
        results = {x[0]: x[1] for x in ws.semantic_report.results} if summary.covered else {}
        for idx, row in enumerate(rows):
            if row.get("review_status") == "ignored":
                continue
            if results.get(row.get("segment_id")) != stamps.get(row.get("segment_id")):
                add_row("delivery_scan", idx, "未覆盖当前文字或时间轴")
    name_ids = set()
    if selected in (None, "delivery_names", "delivery_risks", "delivery_timing", "delivery_gaps"):
        warnings = character_warnings(data, ws.active_project_context, language)
        grouped = set()
        for item in queue:
            if item.source != "semantic":
                continue
            matched = {label for label in warnings.get(item.row_index, ()) if label in item.plain_reason}
            if matched or any(label in item.title for label in NAME_WARNING_TITLE_TOKENS):
                grouped.update(matched)
                if not item.is_dismissed:
                    name_ids.add(item.item_id)
                    if selected in (None, "delivery_names", "delivery_risks"):
                        groups["delivery_names"].append(item)
        if selected in (None, "delivery_names", "delivery_risks"):
            for idx, labels in sorted(warnings.items()):
                remaining = [label for label in labels if label not in grouped]
                if remaining:
                    add_row("delivery_names", idx, " · ".join(remaining))
    missing = set(summary.missing)
    timing_rows = set()
    for item in queue:
        if item.is_dismissed or item.item_id in name_ids:
            continue
        timing = item.source == "semantic" and any(
            label in item.title for label in ("长段短句", "词跨字幕边界", "极短字幕")
        )
        if item.category == CATEGORY_ALIGNMENT and item.row_index >= 0:
            row = data.get(str(item.row_index + 1), {})
            duration = row.get("end_time", 0) - row.get("start_time", 0)
            timing = 0 < duration < 300 or duration >= 10000
        if not timing and item.priority != PRIORITY_HIGH and item.item_id not in ws.agent_advisories:
            continue
        if item.item_id.startswith("tr-empty:") and item.row_index in missing:
            continue
        adv = ws.agent_advisories.get(item.item_id, {})
        kind = adv.get("suggestion", {}).get("kind")
        if item.category == CATEGORY_MISSING or kind == "insert":
            groups["delivery_gaps"].append(item)
        elif item.category == CATEGORY_ALIGNMENT or kind in ("split", "retime") or timing:
            if item.row_index >= 0 and item.row_index in timing_rows and not kind:
                continue
            timing_rows.add(item.row_index)
            groups["delivery_timing"].append(item)
        else:
            groups["delivery_risks"].append(item)
    groups["delivery_timing"].sort(key=lambda it: it.start_ms)
    if selected in (None, "delivery_risks"):
        flagged = {it.row_index for it in groups["delivery_risks"] if it.item_id.startswith(("tr-note:", "tr-corr:"))}
        for idx in summary.unverified:
            if idx not in flagged:
                add_row("delivery_risks", idx, "原文尚未核实")
    if selected in (None, "delivery_history"):
        by_id = {row["segment_id"]: row for row in rows if row.get("segment_id")}
        for key, receipt in ws.review_receipts.items():
            row = by_id.get(str(receipt.get("segment_id", "")), {})
            status = receipt.get("status", "已应用")
            action = ACTION_LABELS_ZH.get(str(receipt.get("action")), "")
            title = receipt.get("title") or receipt.get("item_id")
            reason = receipt.get("reason") or "未附裁决说明"
            groups["delivery_history"].append(ReviewQueueItem(
                item_id=f"receipt:{key}", source="receipt", category=CATEGORY_TRANSLATION,
                priority=PRIORITY_LOW, title=f"{status} · {action} · {title}", plain_reason=reason,
                start_ms=row.get("start_time", 0), end_ms=row.get("end_time", 0),
                segment_id=row.get("segment_id", ""), translated_text=reason,
            ))
    return summary, groups


def tier_groups(items):
    """Group review items into 🔴 must_fix / 🟠 suggest_review / 🟢 info buckets."""
    grouped = {TIER_MUST_FIX: [], TIER_SUGGEST_REVIEW: [], TIER_INFO: []}
    for item in items:
        if item.is_dismissed:
            continue
        grouped[classify_review_tier(item)].append(item)
    return grouped

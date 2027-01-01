"""Render only changed cells of the review queue, preserving the active item."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QTableWidgetItem

from app.components.page_style import mono_font
from app.core.subtitle_processor.review_assistant import PRIORITY_LABELS
from app.core.subtitle_processor.review_policy import (
    REVIEW_TIER_LABELS,
    classify_review_tier,
    review_method,
)


def _fmt_ms_short(ms: int) -> str:
    ms = max(0, int(ms))
    total_s = ms // 1000
    m, s = divmod(total_s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def render_queue_rows(table, items, previous_keys, *, prev_id, prev_visual_row,
                      prev_manual_row, focus_column, apply_colors):
    m_font = mono_font(11)
    # Compare rendered values only. The live items and inspector still refresh on every change.
    render_keys = []
    table.blockSignals(True)
    table.setUpdatesEnabled(False)
    try:
        table.clearSelection()
        table.setRowCount(len(items))
        restore_row = -1
        for r, item in enumerate(items):
            if item.item_id == prev_id:
                restore_row = r
            method = review_method(item)
            has_seg = bool(item.segment_id)
            tier = classify_review_tier(item)
            key = (tier, item.priority, item.start_ms, item.end_ms, item.title, item.plain_reason,
                   item.source, has_seg, method, item.official_text, item.translated_text,
                   item.candidate_a_text, item.candidate_b_text, item.candidate_b_label,
                   item.candidate_b_is_correction)
            render_keys.append(key)
            if r < len(previous_keys) and previous_keys[r] == key:
                continue
            label = REVIEW_TIER_LABELS[tier]
            prio_cell = QTableWidgetItem("记录" if item.source == "receipt" else label.split(" ", 1)[-1])
            prio_cell.setTextAlignment(Qt.AlignCenter)
            prio_cell.setToolTip(f"{label} · {PRIORITY_LABELS.get(item.priority, item.priority)}")
            apply_colors(prio_cell, tier)
            table.setItem(r, 0, prio_cell)

            ts_cell = QTableWidgetItem("—" if item.source == "receipt" and not has_seg else _fmt_ms_short(item.start_ms))
            ts_cell.setFont(m_font)
            ts_cell.setToolTip(_fmt_ms_short(item.start_ms) + " – " + _fmt_ms_short(item.end_ms))
            ts_cell.setTextAlignment(Qt.AlignCenter)
            table.setItem(r, 1, ts_cell)

            title_cell = QTableWidgetItem(item.title)
            title_cell.setToolTip(f"{method} · {item.plain_reason}")
            table.setItem(r, 2, title_cell)

            preview = item.preview_text() or "（无文本）"
            prev_cell = QTableWidgetItem(preview)
            prev_cell.setToolTip(preview)
            table.setItem(r, 3, prev_cell)
        if restore_row >= 0:
            target = restore_row
        elif 0 <= prev_visual_row < len(items):
            target = prev_visual_row
        elif items and prev_visual_row >= len(items):
            target = len(items) - 1
        else:
            target = 0
        if items and prev_manual_row < 0:
            table.setCurrentCell(target, focus_column)
    finally:
        table.setUpdatesEnabled(True)
        table.blockSignals(False)
    return target, render_keys

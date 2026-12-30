# -*- coding: utf-8 -*-
"""Glossary and Do-Not-Translate table rendering and row editing actions for GlossaryWorkbenchWidget."""

from __future__ import annotations

import re
import sys
from typing import List

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QStandardItem
from qfluentwidgets import Action, RoundMenu

from app.components.glossary_dialogs import _match_mode_from_label
from app.components.glossary_table import (
    dnt_items,
    glossary_items,
    invoke_rule,
    render_dnt_controls,
    render_glossary_controls,
    rule_index,
)
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry,
    GlossaryEntry,
    resolve_glossary_conflicts,
)


def _host():
    """Resolve UI symbols from glossary_workbench so monkeypatches keep intercepting calls."""
    return sys.modules["app.components.glossary_workbench"]


class GlossaryRuleActionsMixin:
    """Glossary/DNT table refresh, inline edits, rule toggles, batch paste, and jump navigation."""

    # ------------------------------------------------------------------ Glossary Table Rendering & Actions

    def _update_glossary_empty(self):
        query = self.glossary_search.text().strip()
        active_filter = self._glossary_filter
        self._glossary_empty.setVisible(not self.glossary_table.rowCount())
        if query or active_filter != "all":
            self._glossary_empty.setText(
                self.tr("当前筛选条件下没有匹配的术语\n可点击上方「全部」或清空搜索框查看完整列表")
            )
        elif self._using_global_scope:
            self._glossary_empty.setText(
                self.tr("全局默认模板暂无术语\n点击「添加术语」或「批量粘贴」，新导入项目将自动继承")
            )
        else:
            self._glossary_empty.setText(
                self.tr("暂无术语\n可点击「立即提取」自动扫描当前字幕，或点击「添加术语」/「批量粘贴」手动录入")
            )

    def _render_glossary_table(self):
        self._loading_ui = True
        try:
            query = self.glossary_search.text().strip().lower()
            show_rejected = self.show_rejected_check.isChecked()
            active_filter = self._glossary_filter
            visible_indices: List[int] = []
            for idx, entry in enumerate(self._glossary_entries):
                status = entry.normalized_status()
                if active_filter == "all":
                    if status == "rejected" and not show_rejected:
                        continue
                elif active_filter == "verified":
                    if status != "user_verified":
                        continue
                elif active_filter == "web":
                    if status != "web_verified":
                        continue
                elif active_filter == "suggested":
                    if status != "model_suggested":
                        continue
                elif active_filter == "unfollowed":
                    stat = self._stats_by_index.get(idx)
                    if status == "rejected" or not entry.enabled or not (stat and stat.unfollowed_count > 0):
                        continue
                visible_indices.append(idx)

            table = self.glossary_table
            for col, width in enumerate((78, 56, 108, 46) if self._compact else (106, 90, 174, 192), 4):
                table.setColumnWidth(col, width)
            table.source.horizontalHeaderItem(4).setText(self.tr("匹配") if self._compact else self.tr("匹配方式"))
            table.source.horizontalHeaderItem(6).setText(self.tr("命中/未遵守") if self._compact else self.tr("命中 / 未遵守"))

            ws_rows = self._workspace_rows()
            has_ws_rows = bool(ws_rows)
            matches_lang = self._matches_workspace_language()
            glossary_on = self.glossary_enable_check.isChecked()

            entries = [(i, self._glossary_entries[i]) for i in visible_indices]

            def render(row, source):
                index, entry = entries[source]
                render_glossary_controls(
                    self, row, entry, index, has_ws_rows=has_ws_rows,
                    matches_lang=matches_lang, glossary_on=glossary_on,
                )

            rows = (glossary_items(entry, self._invalid_glossary_rows.get(i, ""), self.tr)
                    for i, entry in entries)
            table.replace_rows(rows, render, query)
            self._update_glossary_empty()
        finally:
            self._loading_ui = False

    def _term_actions(self, idx, button):
        entry = self._glossary_entries[idx]
        status = entry.normalized_status()
        menu = RoundMenu(parent=self)
        menu.closedSignal.connect(menu.deleteLater)

        def add(title, handler):
            action = Action(title, menu)
            def invoke():
                invoke_rule(self._glossary_entries, entry, handler)
            action.triggered.connect(invoke)
            menu.addAction(action)
        if status != "user_verified":
            add(self.tr("恢复为人工术语") if status == "rejected" or entry.superseded_by else self.tr("确认为人工术语"), self._confirm_glossary_entry)
        if status != "rejected":
            add(self.tr("移入禁翻表（原样保留）"), self._move_glossary_to_dnt)
        add(self.tr("彻底删除") if status == "rejected" else self.tr("删除（移入已忽略）"), self._delete_glossary_entry)
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def _on_glossary_item_edited(self, item: QStandardItem):
        if self._loading_ui or item is None:
            return
        real_idx = rule_index(self._glossary_entries, item.data(Qt.UserRole))
        if not isinstance(real_idx, int) or not (0 <= real_idx < len(self._glossary_entries)):
            return
        entry = self._glossary_entries[real_idx]
        col = item.column()
        val = item.text().strip()
        if col == 1:
            if entry.source != val:
                entry.aliases = ()
            entry.source = val
        elif col == 2:
            entry.target = val
        elif col == 3:
            entry.note = val
            entry.category = val
        elif col == 8:
            entry.aliases = tuple(dict.fromkeys(x.strip() for x in re.split(r"[|｜]", val) if x.strip()))
        if entry.normalized_status() in ("model_suggested", "web_verified") and not entry.superseded_by:
            entry.status = "user_verified"
        self._validate_all_regexes()
        self._update_glossary_test_preview()
        self._update_summary_caption()
        self._stats_timer.start()

    def _set_glossary_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].enabled = bool(enabled)
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _set_glossary_match_mode(self, idx: int, label: str):
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].match_mode = _match_mode_from_label(label)
            self._validate_all_regexes()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _confirm_glossary_entry(self, idx: int):
        self.commit_rule_editor()
        if 0 <= idx < len(self._glossary_entries):
            self._glossary_entries[idx].status = "user_verified"
            self._glossary_entries[idx].enabled = True
            self._glossary_entries[idx].superseded_by = ""
            resolve_glossary_conflicts(self._glossary_entries)
            self.refresh_stats_only()

    def _move_glossary_to_dnt(self, idx: int):
        self.commit_rule_editor()
        if not (0 <= idx < len(self._glossary_entries)):
            return
        host = _host()
        entry = self._glossary_entries[idx]
        moved_label = entry.source.strip()
        patterns = entry.aliases or (moved_label,)
        if not moved_label or not self.dnt_enable_check.isChecked():
            host.InfoBar.warning(self.tr("未转入禁翻表"), self.tr("请先填写原文并启用禁翻表。"),
                                 duration=3500, parent=self)
            return
        if any(not d.enabled and d.pattern in patterns and d.normalized_match_mode() == entry.normalized_match_mode()
               for d in self._dnt_entries):
            host.InfoBar.warning(self.tr("未转入禁翻表"), self.tr("已有同名禁翻规则被停用，请先核对并启用该规则。"),
                                 duration=3500, parent=self)
            return
        for pattern in patterns:
            if pattern and not any(d.pattern == pattern and d.match_mode == entry.match_mode for d in self._dnt_entries):
                self._dnt_entries.append(DoNotTranslateEntry(
                    pattern=pattern, note=entry.effective_note() or "从术语表移入",
                    match_mode=entry.normalized_match_mode(),
                ))
        entry.status = "rejected"
        entry.enabled = False
        self.refresh_stats_only()
        if moved_label:
            host.InfoBar.info(
                self.tr("已转入禁翻表"),
                self.tr(f"「{moved_label}」已加入「禁翻表」原样保留，原术语已移入已忽略（点击「保存设置」生效）。"),
                duration=3500,
                parent=self,
            )

    def _delete_glossary_entry(self, idx: int):
        self.commit_rule_editor()
        if not (0 <= idx < len(self._glossary_entries)):
            return
        entry = self._glossary_entries[idx]
        if entry.source.strip() and entry.normalized_status() != "rejected":
            # Confirmation changes status, not the user's intent when subsequently deleting it.
            term_name = entry.source.strip()
            entry.status = "rejected"
            entry.enabled = False
            self.refresh_stats_only()
            if not self.show_rejected_check.isChecked():
                _host().InfoBar.info(
                    self.tr("已移入「已忽略」"),
                    self.tr(f"「{term_name}」已停用且不会再被自动提取加回；勾选「显示已忽略」可随时恢复。"),
                    duration=3200,
                    parent=self,
                )
            return
        self._glossary_entries.pop(idx)
        self.refresh_stats_only()

    def _clear_rejected_entries(self):
        self.commit_rule_editor()
        before = len(self._glossary_entries)
        self._glossary_entries = [
            e for e in self._glossary_entries if e.normalized_status() != "rejected"
        ]
        removed = before - len(self._glossary_entries)
        if removed:
            self.refresh_stats_only()
            _host().InfoBar.info(
                self.tr("已清空忽略记录"),
                self.tr(f"已彻底清除 {removed} 条已忽略记录（下次自动提取可重新发现这些术语）。"),
                duration=3000,
                parent=self,
            )

    def _add_empty_glossary_row(self):
        self.commit_rule_editor()
        self.glossary_search.clear()
        if self._glossary_filter != "all":
            self._set_glossary_filter("all")
        self._glossary_entries.append(
            GlossaryEntry(source="", target="", note="", status="user_verified", match_mode="literal", enabled=True)
        )
        self._render_glossary_table()
        self._update_summary_caption()
        last_row = self.glossary_table.rowCount() - 1
        if last_row >= 0:
            self.glossary_table.setCurrentCell(last_row, 1)
            item = self.glossary_table.item(last_row, 1)
            if item is not None:
                self.glossary_table.editItem(item)

    def _batch_paste_glossary(self):
        self.commit_rule_editor()
        host = _host()
        dlg = host.BatchPasteRulesDialog(mode="glossary", parent=self.window())
        if dlg.exec_():
            added = dlg.parsed_glossary()
            if not added:
                return
            existing = {(e.source, e.normalized_match_mode()) for e in self._glossary_entries if e.normalized_status() != "rejected"}
            # Remove matching rejected tombstones since user explicitly pasted them
            added_sources = {e.source for e in added}
            self._glossary_entries = [
                e for e in self._glossary_entries
                if not (e.normalized_status() == "rejected" and e.source in added_sources)
            ]
            count = 0
            for e in added:
                if (e.source, e.normalized_match_mode()) not in existing:
                    self._glossary_entries.append(e)
                    existing.add((e.source, e.normalized_match_mode()))
                    count += 1
            self.refresh_stats_only()
            host.InfoBar.success(self.tr("批量添加完成"), self.tr(f"已添加 {count} 条术语（记得点击「保存设置」生效）"), duration=3000, parent=self)

    def _jump_next_unfollowed(self, real_idx: int):
        stat = self._stats_by_index.get(real_idx)
        if not stat or not stat.unfollowed_rows:
            return
        cursor = self._jump_cursor_by_term.get(real_idx, 0) % len(stat.unfollowed_rows)
        row_index = stat.unfollowed_rows[cursor]
        self._jump_cursor_by_term[real_idx] = (cursor + 1) % len(stat.unfollowed_rows)
        label = f"{stat.source} -> {stat.target}"
        self.locate_row_requested.emit(row_index, label)

    def _jump_next_hit(self, real_idx: int):
        stat = self._stats_by_index.get(real_idx)
        if not stat or not stat.hit_rows:
            return
        cursor = self._jump_hit_cursor_by_term.get(real_idx, 0) % len(stat.hit_rows)
        row_index = stat.hit_rows[cursor]
        self._jump_hit_cursor_by_term[real_idx] = (cursor + 1) % len(stat.hit_rows)
        label = self.tr(f"命中术语：{stat.source} -> {stat.target}")
        self.locate_row_requested.emit(row_index, label)

    def _jump_next_dnt_hit(self, dnt_idx: int):
        rows = self._dnt_hit_rows.get(dnt_idx) or ()
        if not rows or not (0 <= dnt_idx < len(self._dnt_entries)):
            return
        cursor = self._jump_cursor_by_dnt.get(dnt_idx, 0) % len(rows)
        row_index = rows[cursor]
        self._jump_cursor_by_dnt[dnt_idx] = (cursor + 1) % len(rows)
        label = self.tr(f"命中禁翻：{self._dnt_entries[dnt_idx].pattern}")
        self.locate_row_requested.emit(row_index, label)

    # ------------------------------------------------------------------ DNT Table Rendering & Actions

    def _render_dnt_table(self):
        self._loading_ui = True
        try:
            self._dnt_empty.setVisible(not self._dnt_entries)
            table = self.dnt_table
            for col, width in enumerate((78, 56, 72, 52) if self._compact else (106, 82, 114, 68), 3):
                table.setColumnWidth(col, width)
            table.source.horizontalHeaderItem(3).setText(self.tr("匹配") if self._compact else self.tr("匹配方式"))
            table.source.horizontalHeaderItem(4).setText(self.tr("大小写") if self._compact else self.tr("区分大小写"))
            table.source.horizontalHeaderItem(5).setText(self.tr("命中") if self._compact else self.tr("命中字幕"))

            ws_rows = self._workspace_rows()
            total_ws = len(ws_rows)
            dnt_on = self.dnt_enable_check.isChecked()
            entries = tuple(self._dnt_entries)

            def render(row, source):
                render_dnt_controls(self, row, entries[source], source, total_ws=total_ws, dnt_on=dnt_on)

            rows = (dnt_items(entry, self._invalid_dnt_rows.get(i, ""), self.tr)
                    for i, entry in enumerate(entries))
            table.replace_rows(rows, render)
        finally:
            self._loading_ui = False

    def _on_dnt_item_edited(self, item: QStandardItem):
        if self._loading_ui or item is None:
            return
        idx = rule_index(self._dnt_entries, item.data(Qt.UserRole))
        if not isinstance(idx, int) or not (0 <= idx < len(self._dnt_entries)):
            return
        if item.column() == 1:
            self._dnt_entries[idx].pattern = item.text()
        elif item.column() == 2:
            self._dnt_entries[idx].note = item.text().strip()
        self._validate_all_regexes()
        self._update_dnt_preview()
        self._update_glossary_test_preview()
        self._update_summary_caption()
        self._stats_timer.start()

    def _set_dnt_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].enabled = bool(enabled)
            self._update_dnt_preview()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _set_dnt_mode(self, idx: int, label: str):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].match_mode = _match_mode_from_label(label)
            self._validate_all_regexes()
            self._update_dnt_preview()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _set_dnt_case(self, idx: int, case_sensitive: bool):
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries[idx].case_sensitive = bool(case_sensitive)
            self._update_dnt_preview()
            self._update_glossary_test_preview()
            self._update_summary_caption()
            self._stats_timer.start()

    def _delete_dnt_entry(self, idx: int):
        self.commit_rule_editor()
        if 0 <= idx < len(self._dnt_entries):
            self._dnt_entries.pop(idx)
            self._jump_cursor_by_dnt.clear()
            self.refresh_stats_only()

    def _add_empty_dnt_row(self):
        self.commit_rule_editor()
        self._dnt_entries.append(DoNotTranslateEntry(pattern="", note="", match_mode="literal", case_sensitive=True, enabled=True))
        self._render_dnt_table()
        self._update_summary_caption()
        last_row = self.dnt_table.rowCount() - 1
        if last_row >= 0:
            self.dnt_table.setCurrentCell(last_row, 1)
            item = self.dnt_table.item(last_row, 1)
            if item is not None:
                self.dnt_table.editItem(item)

    def _batch_paste_dnt(self):
        self.commit_rule_editor()
        host = _host()
        dlg = host.BatchPasteRulesDialog(mode="dnt", parent=self.window())
        if dlg.exec_():
            added = dlg.parsed_dnt()
            existing = {(e.pattern, e.normalized_match_mode(), e.case_sensitive) for e in self._dnt_entries}
            count = 0
            for e in added:
                k = (e.pattern, e.normalized_match_mode(), e.case_sensitive)
                if k not in existing:
                    self._dnt_entries.append(e)
                    existing.add(k)
                    count += 1
            self.refresh_stats_only()
            host.InfoBar.success(self.tr("批量添加完成"), self.tr(f"已添加 {count} 条禁翻项（记得点击「保存设置」生效）"), duration=3000, parent=self)

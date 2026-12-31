# -*- coding: utf-8 -*-
"""Glossary and Do-Not-Translate table rendering and row editing actions for GlossaryWorkbenchWidget."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List

from PyQt5.QtCore import QObject, Qt
from PyQt5.QtGui import QStandardItem
from qfluentwidgets import Action, RoundMenu

from app.components.glossary_dialogs import BatchPasteRulesDialog, _match_mode_from_label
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

if TYPE_CHECKING:
    from app.components.glossary_stats_preview import GlossaryStatsPreview
    from app.components.glossary_workbench import GlossaryWorkbenchWidget


class GlossaryRuleController(QObject):
    """Glossary/DNT table refresh, inline edits, rule toggles, batch paste, and jump navigation."""

    def __init__(self, view: GlossaryWorkbenchWidget, stats: GlossaryStatsPreview):
        super().__init__(view)
        self.view = view
        self.stats = stats
        self.unfollowed_cursors: dict[int, int] = {}
        self.hit_cursors: dict[int, int] = {}
        self.dnt_cursors: dict[int, int] = {}

    # ------------------------------------------------------------------ Glossary Table Rendering & Actions

    def update_glossary_empty(self):
        query = self.view.glossary_search.text().strip()
        active_filter = self.view._glossary_filter
        self.view._glossary_empty.setVisible(not self.view.glossary_table.rowCount())
        if query or active_filter != "all":
            self.view._glossary_empty.setText(
                self.view.tr("当前筛选条件下没有匹配的术语\n可点击上方「全部」或清空搜索框查看完整列表")
            )
        elif self.view._using_global_scope:
            self.view._glossary_empty.setText(
                self.view.tr("全局默认模板暂无术语\n点击「添加术语」或「批量粘贴」，新导入项目将自动继承")
            )
        else:
            self.view._glossary_empty.setText(
                self.view.tr("暂无术语\n可点击「立即提取」自动扫描当前字幕，或点击「添加术语」/「批量粘贴」手动录入")
            )

    def render_glossary_table(self):
        self.view._loading_ui = True
        try:
            query = self.view.glossary_search.text().strip().lower()
            show_rejected = self.view.show_rejected_check.isChecked()
            active_filter = self.view._glossary_filter
            visible_indices: List[int] = []
            for idx, entry in enumerate(self.view._glossary_entries):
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
                    stat = self.stats.by_index.get(idx)
                    if status == "rejected" or not entry.enabled or not (stat and stat.unfollowed_count > 0):
                        continue
                visible_indices.append(idx)

            table = self.view.glossary_table
            for col, width in enumerate((78, 56, 108, 46) if self.view._compact else (106, 90, 174, 192), 4):
                table.setColumnWidth(col, width)
            table.source.horizontalHeaderItem(4).setText(self.view.tr("匹配") if self.view._compact else self.view.tr("匹配方式"))
            table.source.horizontalHeaderItem(6).setText(self.view.tr("命中/未遵守") if self.view._compact else self.view.tr("命中 / 未遵守"))

            ws_rows = self.view._workspace_rows()
            has_ws_rows = bool(ws_rows)
            matches_lang = self.view._matches_workspace_language()
            glossary_on = self.view.glossary_enable_check.isChecked()

            entries = [(i, self.view._glossary_entries[i]) for i in visible_indices]

            def render(row, source):
                index, entry = entries[source]
                render_glossary_controls(
                    self.view, row, entry, index, has_ws_rows=has_ws_rows,
                    matches_lang=matches_lang, glossary_on=glossary_on,
                )

            target_language = self.view._default_target_language()

            def control_key(source):
                index, _ = entries[source]
                return (
                    index, self.view._compact, self.view._using_global_scope, has_ws_rows,
                    matches_lang, glossary_on, target_language,
                    self.stats.by_index.get(index), self.stats.translated_hits.get(index, 0),
                )

            table.sync_rows(
                entries, lambda entry, error: glossary_items(entry, error, self.view.tr),
                self.stats.invalid_glossary_rows, render, control_key, query=query,
            )
            self.update_glossary_empty()
        finally:
            self.view._loading_ui = False

    def term_actions(self, idx, button):
        entry = self.view._glossary_entries[idx]
        status = entry.normalized_status()
        menu = RoundMenu(parent=self.view)
        menu.closedSignal.connect(menu.deleteLater)

        def add(title, handler):
            action = Action(title, menu)
            def invoke():
                invoke_rule(self.view._glossary_entries, entry, handler)
            action.triggered.connect(invoke)
            menu.addAction(action)
        if status != "user_verified":
            add(self.view.tr("恢复为人工术语") if status == "rejected" or entry.superseded_by else self.view.tr("确认为人工术语"), self.confirm_glossary_entry)
        if status != "rejected":
            add(self.view.tr("移入禁翻表（原样保留）"), self.move_glossary_to_dnt)
        add(self.view.tr("彻底删除") if status == "rejected" else self.view.tr("删除（移入已忽略）"), self.delete_glossary_entry)
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def on_glossary_item_edited(self, item: QStandardItem):
        if self.view._loading_ui or item is None:
            return
        real_idx = rule_index(self.view._glossary_entries, item.data(Qt.UserRole))
        if not isinstance(real_idx, int) or not (0 <= real_idx < len(self.view._glossary_entries)):
            return
        entry = self.view._glossary_entries[real_idx]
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
        self.stats.rule_changed(validate=True)

    def set_glossary_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self.view._glossary_entries):
            self.view._glossary_entries[idx].enabled = bool(enabled)
            self.stats.rule_changed()

    def set_glossary_match_mode(self, idx: int, label: str):
        if 0 <= idx < len(self.view._glossary_entries):
            self.view._glossary_entries[idx].match_mode = _match_mode_from_label(label)
            self.stats.rule_changed(validate=True)

    def confirm_glossary_entry(self, idx: int):
        self.view.commit_rule_editor()
        if 0 <= idx < len(self.view._glossary_entries):
            self.view._glossary_entries[idx].status = "user_verified"
            self.view._glossary_entries[idx].enabled = True
            self.view._glossary_entries[idx].superseded_by = ""
            resolve_glossary_conflicts(self.view._glossary_entries)
            self.view.refresh_stats_only()

    def move_glossary_to_dnt(self, idx: int):
        self.view.commit_rule_editor()
        if not (0 <= idx < len(self.view._glossary_entries)):
            return
        entry = self.view._glossary_entries[idx]
        moved_label = entry.source.strip()
        patterns = entry.aliases or (moved_label,)
        if not moved_label or not self.view.dnt_enable_check.isChecked():
            self.view.notifications.warning(self.view.tr("未转入禁翻表"), self.view.tr("请先填写原文并启用禁翻表。"),
                                 duration=3500, parent=self.view)
            return
        if any(not d.enabled and d.pattern in patterns and d.normalized_match_mode() == entry.normalized_match_mode()
               for d in self.view._dnt_entries):
            self.view.notifications.warning(self.view.tr("未转入禁翻表"), self.view.tr("已有同名禁翻规则被停用，请先核对并启用该规则。"),
                                 duration=3500, parent=self.view)
            return
        for pattern in patterns:
            if pattern and not any(d.pattern == pattern and d.match_mode == entry.match_mode for d in self.view._dnt_entries):
                self.view._dnt_entries.append(DoNotTranslateEntry(
                    pattern=pattern, note=entry.effective_note() or "从术语表移入",
                    match_mode=entry.normalized_match_mode(),
                ))
        entry.status = "rejected"
        entry.enabled = False
        self.view.refresh_stats_only()
        if moved_label:
            self.view.notifications.info(
                self.view.tr("已转入禁翻表"),
                self.view.tr(f"「{moved_label}」已加入「禁翻表」原样保留，原术语已移入已忽略（点击「保存设置」生效）。"),
                duration=3500,
                parent=self.view,
            )

    def delete_glossary_entry(self, idx: int):
        self.view.commit_rule_editor()
        if not (0 <= idx < len(self.view._glossary_entries)):
            return
        entry = self.view._glossary_entries[idx]
        if entry.source.strip() and entry.normalized_status() != "rejected":
            # Confirmation changes status, not the user's intent when subsequently deleting it.
            term_name = entry.source.strip()
            entry.status = "rejected"
            entry.enabled = False
            self.view.refresh_stats_only()
            if not self.view.show_rejected_check.isChecked():
                self.view.notifications.info(
                    self.view.tr("已移入「已忽略」"),
                    self.view.tr(f"「{term_name}」已停用且不会再被自动提取加回；勾选「显示已忽略」可随时恢复。"),
                    duration=3200,
                    parent=self.view,
                )
            return
        self.view._glossary_entries.pop(idx)
        self.view.refresh_stats_only()

    def clear_rejected_entries(self):
        self.view.commit_rule_editor()
        before = len(self.view._glossary_entries)
        self.view._glossary_entries = [
            e for e in self.view._glossary_entries if e.normalized_status() != "rejected"
        ]
        removed = before - len(self.view._glossary_entries)
        if removed:
            self.view.refresh_stats_only()
            self.view.notifications.info(
                self.view.tr("已清空忽略记录"),
                self.view.tr(f"已彻底清除 {removed} 条已忽略记录（下次自动提取可重新发现这些术语）。"),
                duration=3000,
                parent=self.view,
            )

    def add_empty_glossary_row(self):
        self.view.commit_rule_editor()
        self.view.glossary_search.clear()
        if self.view._glossary_filter != "all":
            self.view._set_glossary_filter("all")
        self.view._glossary_entries.append(
            GlossaryEntry(source="", target="", note="", status="user_verified", match_mode="literal", enabled=True)
        )
        self.render_glossary_table()
        self.stats.update_summary_caption()
        last_row = self.view.glossary_table.rowCount() - 1
        if last_row >= 0:
            self.view.glossary_table.setCurrentCell(last_row, 1)
            item = self.view.glossary_table.item(last_row, 1)
            if item is not None:
                self.view.glossary_table.editItem(item)

    def batch_paste_glossary(self):
        self.view.commit_rule_editor()
        dlg = BatchPasteRulesDialog(mode="glossary", parent=self.view.window())
        if dlg.exec_():
            added = dlg.parsed_glossary()
            if not added:
                return
            existing = {(e.source, e.normalized_match_mode()) for e in self.view._glossary_entries if e.normalized_status() != "rejected"}
            # Remove matching rejected tombstones since user explicitly pasted them
            added_sources = {e.source for e in added}
            self.view._glossary_entries = [
                e for e in self.view._glossary_entries
                if not (e.normalized_status() == "rejected" and e.source in added_sources)
            ]
            count = 0
            for e in added:
                if (e.source, e.normalized_match_mode()) not in existing:
                    self.view._glossary_entries.append(e)
                    existing.add((e.source, e.normalized_match_mode()))
                    count += 1
            self.view.refresh_stats_only()
            self.view.notifications.success(self.view.tr("批量添加完成"), self.view.tr(f"已添加 {count} 条术语（记得点击「保存设置」生效）"), duration=3000, parent=self.view)

    def jump_next_unfollowed(self, real_idx: int):
        stat = self.stats.by_index.get(real_idx)
        if not stat or not stat.unfollowed_rows:
            return
        cursor = self.unfollowed_cursors.get(real_idx, 0) % len(stat.unfollowed_rows)
        row_index = stat.unfollowed_rows[cursor]
        self.unfollowed_cursors[real_idx] = (cursor + 1) % len(stat.unfollowed_rows)
        label = f"{stat.source} -> {stat.target}"
        self.view.locate_row_requested.emit(row_index, label)

    def jump_next_hit(self, real_idx: int):
        stat = self.stats.by_index.get(real_idx)
        if not stat or not stat.hit_rows:
            return
        cursor = self.hit_cursors.get(real_idx, 0) % len(stat.hit_rows)
        row_index = stat.hit_rows[cursor]
        self.hit_cursors[real_idx] = (cursor + 1) % len(stat.hit_rows)
        label = self.view.tr(f"命中术语：{stat.source} -> {stat.target}")
        self.view.locate_row_requested.emit(row_index, label)

    def jump_next_dnt_hit(self, dnt_idx: int):
        rows = self.stats.dnt_hits.get(dnt_idx) or ()
        if not rows or not (0 <= dnt_idx < len(self.view._dnt_entries)):
            return
        cursor = self.dnt_cursors.get(dnt_idx, 0) % len(rows)
        row_index = rows[cursor]
        self.dnt_cursors[dnt_idx] = (cursor + 1) % len(rows)
        label = self.view.tr(f"命中禁翻：{self.view._dnt_entries[dnt_idx].pattern}")
        self.view.locate_row_requested.emit(row_index, label)

    # ------------------------------------------------------------------ DNT Table Rendering & Actions

    def render_dnt_table(self):
        self.view._loading_ui = True
        try:
            self.view._dnt_empty.setVisible(not self.view._dnt_entries)
            table = self.view.dnt_table
            for col, width in enumerate((78, 56, 72, 52) if self.view._compact else (106, 82, 114, 68), 3):
                table.setColumnWidth(col, width)
            table.source.horizontalHeaderItem(3).setText(self.view.tr("匹配") if self.view._compact else self.view.tr("匹配方式"))
            table.source.horizontalHeaderItem(4).setText(self.view.tr("大小写") if self.view._compact else self.view.tr("区分大小写"))
            table.source.horizontalHeaderItem(5).setText(self.view.tr("命中") if self.view._compact else self.view.tr("命中字幕"))

            ws_rows = self.view._workspace_rows()
            total_ws = len(ws_rows)
            dnt_on = self.view.dnt_enable_check.isChecked()
            entries = tuple(self.view._dnt_entries)

            def render(row, source):
                render_dnt_controls(self.view, row, entries[source], source, total_ws=total_ws, dnt_on=dnt_on)

            def control_key(source):
                return (
                    self.view._compact, self.view._using_global_scope, total_ws,
                    dnt_on, self.stats.dnt_hits.get(source, ()),
                )

            table.sync_rows(
                list(enumerate(entries)), lambda entry, error: dnt_items(entry, error, self.view.tr),
                self.stats.invalid_dnt_rows, render, control_key,
            )
        finally:
            self.view._loading_ui = False

    def on_dnt_item_edited(self, item: QStandardItem):
        if self.view._loading_ui or item is None:
            return
        idx = rule_index(self.view._dnt_entries, item.data(Qt.UserRole))
        if not isinstance(idx, int) or not (0 <= idx < len(self.view._dnt_entries)):
            return
        if item.column() == 1:
            self.view._dnt_entries[idx].pattern = item.text()
        elif item.column() == 2:
            self.view._dnt_entries[idx].note = item.text().strip()
        self.stats.rule_changed(validate=True, dnt=True)

    def set_dnt_enabled(self, idx: int, enabled: bool):
        if 0 <= idx < len(self.view._dnt_entries):
            self.view._dnt_entries[idx].enabled = bool(enabled)
            self.stats.rule_changed(dnt=True)

    def set_dnt_mode(self, idx: int, label: str):
        if 0 <= idx < len(self.view._dnt_entries):
            self.view._dnt_entries[idx].match_mode = _match_mode_from_label(label)
            self.stats.rule_changed(validate=True, dnt=True)

    def set_dnt_case(self, idx: int, case_sensitive: bool):
        if 0 <= idx < len(self.view._dnt_entries):
            self.view._dnt_entries[idx].case_sensitive = bool(case_sensitive)
            self.stats.rule_changed(dnt=True)

    def delete_dnt_entry(self, idx: int):
        self.view.commit_rule_editor()
        if 0 <= idx < len(self.view._dnt_entries):
            self.view._dnt_entries.pop(idx)
            self.dnt_cursors.clear()
            self.view.refresh_stats_only()

    def add_empty_dnt_row(self):
        self.view.commit_rule_editor()
        self.view._dnt_entries.append(DoNotTranslateEntry(pattern="", note="", match_mode="literal", case_sensitive=True, enabled=True))
        self.render_dnt_table()
        self.stats.update_summary_caption()
        last_row = self.view.dnt_table.rowCount() - 1
        if last_row >= 0:
            self.view.dnt_table.setCurrentCell(last_row, 1)
            item = self.view.dnt_table.item(last_row, 1)
            if item is not None:
                self.view.dnt_table.editItem(item)

    def batch_paste_dnt(self):
        self.view.commit_rule_editor()
        dlg = BatchPasteRulesDialog(mode="dnt", parent=self.view.window())
        if dlg.exec_():
            added = dlg.parsed_dnt()
            existing = {(e.pattern, e.normalized_match_mode(), e.case_sensitive) for e in self.view._dnt_entries}
            count = 0
            for e in added:
                k = (e.pattern, e.normalized_match_mode(), e.case_sensitive)
                if k not in existing:
                    self.view._dnt_entries.append(e)
                    existing.add(k)
                    count += 1
            self.view.refresh_stats_only()
            self.view.notifications.success(self.view.tr("批量添加完成"), self.view.tr(f"已添加 {count} 条禁翻项（记得点击「保存设置」生效）"), duration=3000, parent=self.view)

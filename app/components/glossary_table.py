"""Editable rule models and viewport-sized controls for the terminology workbench."""
from __future__ import annotations

from PyQt5.QtCore import QPersistentModelIndex, QSortFilterProxyModel, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QStandardItem, QStandardItemModel
from PyQt5.QtWidgets import QAbstractItemDelegate, QAbstractItemView, QHBoxLayout, QLineEdit, QWidget
from qfluentwidgets import (
    CaptionLabel, CheckBox, ComboBox, FluentIcon as FIF, TableView,
    TransparentPushButton, TransparentToolButton,
)

from app.components.page_style import DesignTokens, rgba_css


SEARCH_ROLE = Qt.UserRole + 1


def rule_index(entries, entry):
    # Object identity distinguishes even two identical unsaved rules. Holding the
    # object (not a list index) also makes an old editor harmless after a reload.
    return next((i for i, current in enumerate(entries) if current is entry), None)


def invoke_rule(entries, entry, callback, *args):
    index = rule_index(entries, entry)
    if index is not None:
        callback(index, *args)


class RuleModel(QStandardItemModel):
    def __init__(self, columns, editable, parent):
        super().__init__(0, columns, parent)
        self.editable = editable

    def flags(self, index):
        flags = super().flags(index)
        return flags if index.column() in self.editable else flags & ~Qt.ItemIsEditable


class RuleTable(TableView):
    """Keep the text in the model. Mount interactive controls only in the viewport."""

    searchApplied = pyqtSignal()

    def __init__(self, parent, columns, editable):
        super().__init__(parent)
        self.source = RuleModel(columns, editable, self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.source)
        self.proxy.setFilterRole(SEARCH_ROLE)
        self.proxy.setFilterKeyColumn(1)
        self.setModel(self.proxy)
        self._render = None
        self._mounted = {}
        self._viewport_timer = QTimer(self, singleShot=True)
        self._viewport_timer.timeout.connect(self._sync_viewport)
        self._search_timer = QTimer(self, singleShot=True, interval=150)
        self._search_timer.timeout.connect(self.flush_search)
        self._query = ""
        self._row_keys = []
        self._dirty_rows = set()
        self.source.itemChanged.connect(self._remember_edit)

    def _remember_edit(self, item):
        # Editing whitespace can change the displayed text without changing
        # the normalized rule. Refresh that row's tooltips and search data too.
        if self._render is not None and item.column() in self.source.editable:
            self._dirty_rows.add(item.row())

    def sync_rows(self, entries, make_items, invalid, render, control_key, *, query=None):
        """Keep model indexes stable when a stats update leaves the same rules in order."""
        self._render = None
        self._search_timer.stop()
        self._viewport_timer.stop()
        if query is not None:
            self._query = query
        dark = DesignTokens.is_dark()
        # Rule fields are scalars and tuples. The model retains each object
        # in UserRole so equal, separately edited rules stay distinguishable.
        keys = [(id(entry), tuple(vars(entry).values()), invalid.get(i, ""), dark)
                for i, entry in entries]
        rebuild = len(keys) != len(self._row_keys) or any(
            new[0] != old[0] for new, old in zip(keys, self._row_keys)
        )
        if rebuild:
            self._mounted.clear()
            self.source.setRowCount(0)
        self.proxy.setFilterFixedString(self._query)
        for row, (i, entry) in enumerate(entries):
            if not rebuild and row not in self._dirty_rows and keys[row] == self._row_keys[row]:
                continue
            items = make_items(entry, invalid.get(i, ""))
            if rebuild:
                self.source.appendRow(items)
            else:
                for col in self.source.editable:
                    self.source.setItem(row, col, items[col])
        self._dirty_rows.clear()
        self._row_keys = keys
        self._control_key = control_key
        self._render = render
        self._sync_viewport()

    def _mounted_key(self, source_row):
        return self._row_keys[source_row], self._control_key(source_row)

    def queue_search(self, text):
        self._query = text.strip().lower()
        self._search_timer.start()

    def flush_search(self):
        self._search_timer.stop()
        self.proxy.setFilterFixedString(self._query)
        self._sync_viewport()
        self.searchApplied.emit()

    def _sync_viewport(self):
        if self._render is None:
            return
        first = max(0, self.rowAt(0))
        last = self.rowAt(self.viewport().height() - 1)
        if last < 0:
            # The viewport can briefly have zero height during a tab switch.
            capacity = self.viewport().height() // max(1, self.verticalHeader().defaultSectionSize())
            last = min(first + capacity, self.rowCount() - 1)
        if not self.isVisible():
            first, last = 0, min(0, self.rowCount() - 1)
        visible = set(range(first, last + 1))
        for key, (index, previous) in list(self._mounted.items()):
            if index.isValid() and index.row() in visible:
                visible.remove(index.row())
                current = self._mounted_key(key)
                if previous != current:
                    self._mounted[key] = (index, current)
                    self._render(index.row(), key)
                continue
            if index.isValid():
                for col in range(self.proxy.columnCount()):
                    if col not in self.source.editable:
                        self.setIndexWidget(self.proxy.index(index.row(), col), None)
            del self._mounted[key]
        for row in sorted(visible):
            index = self.proxy.index(row, 1)
            source_row = self.proxy.mapToSource(index).row()
            self._mounted[source_row] = (QPersistentModelIndex(index), self._mounted_key(source_row))
            self._render(row, source_row)

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        if dy and hasattr(self, "_viewport_timer"):
            self._viewport_timer.start(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_viewport_timer"):
            self._viewport_timer.start(0)

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_viewport()

    def rowCount(self):
        return self.proxy.rowCount()

    def item(self, row, column):
        return self.source.itemFromIndex(self.proxy.mapToSource(self.proxy.index(row, column)))

    def cellWidget(self, row, column):
        return self.indexWidget(self.proxy.index(row, column))

    def setCellWidget(self, row, column, widget):
        self.setIndexWidget(self.proxy.index(row, column), widget)

    def setCurrentCell(self, row, column):
        self.setCurrentIndex(self.proxy.index(row, column))

    def editItem(self, item):
        self.edit(self.proxy.mapFromSource(item.index()))

    def commit_active_editor(self):
        if self.state() == QAbstractItemView.EditingState:
            for editor in self.viewport().findChildren(QLineEdit, options=Qt.FindDirectChildrenOnly):
                if not editor.isHidden():
                    self.commitData(editor)
                    self.closeEditor(editor, QAbstractItemDelegate.NoHint)


def glossary_items(entry, invalid_msg, tr):
    status = entry.normalized_status()
    danger_pal = DesignTokens.semantic("danger")
    src_item = QStandardItem(entry.source)
    src_item.setData(entry, Qt.UserRole)
    tgt_item = QStandardItem(entry.target)
    tgt_item.setData(entry, Qt.UserRole)
    note_item = QStandardItem(entry.effective_note())
    note_item.setData(entry, Qt.UserRole)
    if invalid_msg:
        src_item.setForeground(danger_pal["text"])
        src_item.setToolTip(tr(f"规则无效：{invalid_msg}"))
    elif status == "rejected" or not entry.enabled:
        muted_fg = DesignTokens.text_muted()
        for it in (src_item, tgt_item, note_item):
            it.setForeground(muted_fg)
        src_item.setToolTip(entry.source)
    else:
        src_item.setToolTip(tr(f"{entry.source}（双击编辑）") if entry.source else tr("双击填写原文"))
    tgt_item.setToolTip(tr(f"{entry.target}（双击编辑）") if entry.target else tr("双击填写期望译文"))
    if entry.effective_note():
        note_item.setToolTip(entry.effective_note())
    aliases = QStandardItem(" | ".join(entry.aliases))
    aliases.setData(entry, Qt.UserRole)
    aliases.setToolTip(aliases.text())
    if not entry.enabled:
        aliases.setForeground(DesignTokens.text_muted())
    src_item.setData(
        f"{entry.source} {entry.target} {entry.effective_note()} {aliases.text()}".lower(),
        SEARCH_ROLE,
    )
    return [None, src_item, tgt_item, note_item, None, None, None, None, aliases]


def dnt_items(entry, invalid_msg, tr):
    danger_pal = DesignTokens.semantic("danger")
    pat_item = QStandardItem(entry.pattern)
    pat_item.setData(entry, Qt.UserRole)
    note_item = QStandardItem(entry.note or "")
    note_item.setData(entry, Qt.UserRole)
    if invalid_msg:
        pat_item.setForeground(danger_pal["text"])
        pat_item.setToolTip(tr(f"规则无效：{invalid_msg}"))
    elif not entry.enabled:
        muted_fg = DesignTokens.text_muted()
        pat_item.setForeground(muted_fg)
        note_item.setForeground(muted_fg)
    else:
        pat_item.setToolTip(tr(f"{entry.pattern}（双击编辑）") if entry.pattern else tr("双击输入原样保留内容"))
    pat_item.setData(f"{entry.pattern} {entry.note or ''}".lower(), SEARCH_ROLE)
    return [None, pat_item, note_item]


def render_glossary_controls(owner, visual_row, entry, real_idx, *, has_ws_rows, matches_lang, glossary_on):
    table = owner.glossary_table
    status = entry.normalized_status()
    muted_css = rgba_css(DesignTokens.text_muted())
    danger_pal = DesignTokens.semantic("danger")
    warn_pal = DesignTokens.semantic("warning")
    ok_pal = DesignTokens.semantic("success")
    info_pal = DesignTokens.semantic("info")
    # Col 0: Enabled
    cb_wrap = QWidget()
    cb = CheckBox(cb_wrap)
    cb.setChecked(bool(entry.enabled) and status != "rejected")
    cb.setEnabled(status != "rejected" and not entry.superseded_by)
    cb.setToolTip(
        owner.tr("已忽略条目需先点击「恢复」才能重新启用")
        if status == "rejected"
        else owner.tr("取消勾选可暂时停用该术语而不删除")
    )
    cb.stateChanged.connect(
        lambda state: invoke_rule(owner._glossary_entries, entry, owner.rules.set_glossary_enabled, state == Qt.Checked)
    )
    cb_lay = QHBoxLayout(cb_wrap)
    cb_lay.setContentsMargins(6, 0, 0, 0)
    cb_lay.setAlignment(Qt.AlignCenter)
    cb_lay.addWidget(cb)
    table.setCellWidget(visual_row, 0, cb_wrap)

    # Col 4: Match mode
    mode_combo = ComboBox()
    mode_combo.addItems(["普通" if owner._compact else "普通文本", "正则"])
    mode_combo.setCurrentIndex(int(entry.normalized_match_mode() == "regex"))
    mode_combo.setFixedHeight(26)
    mode_combo.setToolTip(
        owner.tr("正则模式：按正则表达式匹配原文变体")
        if entry.normalized_match_mode() == "regex"
        else owner.tr("普通文本：按字面精准匹配")
    )
    mode_combo.currentTextChanged.connect(
        lambda txt: invoke_rule(owner._glossary_entries, entry, owner.rules.set_glossary_match_mode, txt)
    )
    table.setCellWidget(visual_row, 4, mode_combo)

    # Col 5: Source status pill badge (direct QLabel so cellWidget(row, 5).text() stays exact)
    label, tone, badge_tip = {
        "user_verified": (
            "人工确认",
            "success",
            owner.tr("人工确认：翻译时严格遵循，若译文未使用指定译文会在右侧标出「未遵守」红标。"),
        ),
        "web_verified": ("联网核实", "info", "按语境采用，点击查看来源"),
        "model_suggested": (
            "自动添加",
            "info",
            owner.tr("自动添加：AI 扫描发现的候选词，目前仅作软参考，不触发严格告警；双击修改或点击「确认」可升级为人工确认。"),
        ),
        "rejected": (
            "已忽略",
            "muted",
            owner.tr("已忽略：翻译时停用，且阻止「自动添加」再次把该词加回；点击「恢复」可重新启用。"),
        ),
    }[status]
    if entry.superseded_by:
        label, tone, badge_tip = "已取代", "muted", f"已被 {entry.superseded_by} 取代，点击恢复可重新确认"
    elif entry.source_urls and status == "model_suggested" and not entry.enabled:
        label, tone, badge_tip = "待确认", "muted", "核查来源后可人工确认"
    pal = DesignTokens.semantic(tone)
    badge = CaptionLabel(label if not owner._compact or status == "rejected" else label[:2])
    badge.setAlignment(Qt.AlignCenter)
    badge.setToolTip(badge_tip)
    badge.setStyleSheet(
        f"QLabel {{ color: {pal['text'].name()}; background: {rgba_css(pal['bg'])};"
        f" border: 1px solid {rgba_css(pal['border'])}; border-radius: 9px;"
        f" margin: 6px 4px; padding: 0px 4px; font-size: 11px; font-weight: 600; }}"
    )
    if entry.source_urls:
        from app.components.web_research_dialog import open_source
        badge.setTextFormat(Qt.RichText)
        link_color = pal["text"].name()
        badge.setText(
            f'<a href="source" style="color: {link_color}; text-decoration: underline;">{badge.text()}</a>'
        )
        badge.setToolTip("\n".join([badge_tip, entry.source_title, *entry.source_urls, entry.retrieved_at]))
        badge.linkActivated.connect(lambda _, url=entry.source_urls[0]: open_source(url))
    table.setCellWidget(visual_row, 5, badge)

    # Col 6: Hit / Compliance clickable widget
    stat = owner.stats.by_index.get(real_idx)
    hit_cnt = stat.hit_count if stat else 0
    miss_cnt = stat.unfollowed_count if stat else 0
    translated_hits = owner.stats.translated_hits.get(real_idx, 0)
    stat_wrap = QWidget()
    stat_lay = QHBoxLayout(stat_wrap)
    stat_lay.setContentsMargins(4, 2, 4, 2)
    stat_lay.setSpacing(4)
    stat_lay.setAlignment(Qt.AlignCenter)

    inactive_reason = None
    inactive_tip = ""
    if owner._using_global_scope:
        inactive_reason = "—" if owner._compact else owner.tr("模板不统计")
        inactive_tip = owner.tr("全局默认模板未绑定具体字幕，切换到「当前项目」后自动统计命中情况")
    elif not matches_lang:
        inactive_reason = "—" if owner._compact else owner.tr("非当前语言")
        inactive_tip = owner.tr(f"当前字幕译文语言为「{owner._default_target_language()}」，切回后显示命中统计")
    elif not has_ws_rows:
        inactive_reason = "—" if owner._compact else owner.tr("未加载字幕")
        inactive_tip = owner.tr("在主页加载字幕项目后自动统计各术语命中与遵守情况")
    elif not glossary_on:
        inactive_reason = "—" if owner._compact else owner.tr("总开关已关")
        inactive_tip = owner.tr("已关闭「启用术语表」，翻译时不会应用术语")
    elif status == "rejected":
        inactive_reason = "—" if owner._compact else owner.tr("已忽略")
        inactive_tip = owner.tr("已忽略的术语不参与匹配统计")
    elif not entry.enabled:
        inactive_reason = "—" if owner._compact else owner.tr("已停用")
        inactive_tip = owner.tr("勾选左侧「启用」后立即参与命中统计")

    if inactive_reason is not None:
        dim_lbl = CaptionLabel(inactive_reason, stat_wrap)
        dim_lbl.setAlignment(Qt.AlignCenter)
        dim_lbl.setToolTip(inactive_tip)
        dim_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
        stat_lay.addWidget(dim_lbl)
    elif hit_cnt == 0:
        zero_lbl = CaptionLabel("0" if owner._compact else owner.tr("未出现"), stat_wrap)
        zero_lbl.setAlignment(Qt.AlignCenter)
        zero_lbl.setToolTip(owner.tr("当前项目字幕原文中暂未匹配到该术语"))
        zero_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
        stat_lay.addWidget(zero_lbl)
    elif miss_cnt > 0:
        hit_btn = TransparentPushButton(str(hit_cnt) if owner._compact else owner.tr(f"命中 {hit_cnt}"), stat_wrap)
        hit_btn.setFixedHeight(24)
        hit_btn.setStyleSheet(
            f"QPushButton {{ border: none; border-radius: 5px; padding: 0 4px; color: {rgba_css(DesignTokens.text_secondary())}; }}"
            f"QPushButton:hover {{ background: {rgba_css(DesignTokens.surface_hover())}; }}"
        )
        hit_btn.setToolTip(owner.tr(f"原文共命中 {hit_cnt} 行，点击可依次跳转到命中行查看"))
        hit_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.jump_next_hit))
        stat_lay.addWidget(hit_btn)

        caption = f"/ {miss_cnt} ↗" if owner._compact else owner.tr(f"未遵守 {miss_cnt} ↗")
        jump_btn = TransparentPushButton(caption, stat_wrap)
        jump_btn.setFixedHeight(24)
        alert = danger_pal if status == "user_verified" else warn_pal
        jump_btn.setStyleSheet(
            "QPushButton { border: none; border-radius: 5px; padding: 0 5px; font-weight: 600;"
            f" color: {alert['text'].name()}; background: {rgba_css(alert['bg'])}; }}"
            f"QPushButton:hover {{ background: {rgba_css(alert['bg_hover'])}; }}"
        )
        jump_btn.setToolTip(
            owner.tr("点击直接定位到未遵守该人工术语的字幕行（重复点击依次跳转）")
            if status == "user_verified"
            else owner.tr("有译文未使用该自动建议词（自动添加仅作软参考，点「确认」后启用严格告警；点击可跳转查看）")
        )
        jump_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.jump_next_unfollowed))
        stat_lay.addWidget(jump_btn)
    elif translated_hits == 0:
        pending_text = f"{hit_cnt} 待译" if owner._compact else owner.tr(f"命中 {hit_cnt} · 待译")
        pending_btn = TransparentPushButton(pending_text, stat_wrap)
        pending_btn.setFixedHeight(24)
        pending_btn.setStyleSheet(
            "QPushButton { border: none; border-radius: 5px; padding: 0 5px;"
            f" color: {info_pal['text'].name()}; background: {rgba_css(info_pal['bg'])}; }}"
            f"QPushButton:hover {{ background: {rgba_css(info_pal['bg_hover'])}; }}"
        )
        pending_btn.setToolTip(
            owner.tr(f"原文命中 {hit_cnt} 行，尚未翻译；点击可跳转查看原文，翻译后将自动检查遵守情况")
        )
        pending_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.jump_next_hit))
        stat_lay.addWidget(pending_btn)
    else:
        ok_text = f"{hit_cnt} ✓" if owner._compact else owner.tr(f"命中 {hit_cnt} · 已遵守")
        ok_btn = TransparentPushButton(ok_text, stat_wrap)
        ok_btn.setFixedHeight(24)
        ok_btn.setStyleSheet(
            "QPushButton { border: none; border-radius: 5px; padding: 0 5px; font-weight: 600;"
            f" color: {ok_pal['text'].name()}; background: {rgba_css(ok_pal['bg'])}; }}"
            f"QPushButton:hover {{ background: {rgba_css(ok_pal['bg_hover'])}; }}"
        )
        ok_btn.setToolTip(
            owner.tr(f"原文命中 {hit_cnt} 行（已译 {translated_hits} 行全部遵守指定译文）；点击可跳转查看")
        )
        ok_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.jump_next_hit))
        stat_lay.addWidget(ok_btn)
    table.setCellWidget(visual_row, 6, stat_wrap)

    # Col 7: Actions
    if owner._compact:
        more = TransparentToolButton(FIF.MORE)
        more.setToolTip(owner.tr("术语操作（确认 / 转禁翻 / 删除）"))
        more.clicked.connect(lambda _, btn=more: invoke_rule(owner._glossary_entries, entry, owner.rules.term_actions, btn))
        table.setCellWidget(visual_row, 7, more)
        return
    act_wrap = QWidget()
    act_lay = QHBoxLayout(act_wrap)
    act_lay.setContentsMargins(4, 2, 4, 2)
    act_lay.setSpacing(4)
    if status in ("model_suggested", "web_verified"):
        confirm_btn = TransparentPushButton(owner.tr("恢复" if entry.superseded_by else "确认"), act_wrap)
        confirm_btn.setFixedHeight(24)
        confirm_btn.setStyleSheet(
            "QPushButton { border: none; border-radius: 5px; padding: 0 6px; font-weight: 600;"
            f" color: {ok_pal['text'].name()}; background: {rgba_css(ok_pal['bg'])}; }}"
            f"QPushButton:hover {{ background: {rgba_css(ok_pal['bg_hover'])}; }}"
        )
        confirm_btn.setToolTip(owner.tr("升级为「人工确认」术语（启用译后严格遵守告警）"))
        confirm_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.confirm_glossary_entry))
        act_lay.addWidget(confirm_btn)
    elif status == "rejected":
        restore_btn = TransparentPushButton(owner.tr("恢复"), act_wrap)
        restore_btn.setFixedHeight(24)
        restore_btn.setToolTip(owner.tr("恢复为已启用的「人工确认」术语"))
        restore_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.confirm_glossary_entry))
        act_lay.addWidget(restore_btn)
    if status != "rejected":
        move_btn = TransparentPushButton(owner.tr("转禁翻"), act_wrap)
        move_btn.setFixedHeight(24)
        move_btn.setToolTip(owner.tr("移入禁翻表（原文原样保留不翻译，且不再自动加入术语表）"))
        move_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.move_glossary_to_dnt))
        act_lay.addWidget(move_btn)
    del_btn = TransparentPushButton(owner.tr("彻底删除") if status == "rejected" else owner.tr("删除"), act_wrap)
    del_btn.setFixedHeight(24)
    del_btn.setToolTip(
        owner.tr("彻底移除这条已忽略记录（下次自动提取可重新发现）")
        if status == "rejected"
        else owner.tr("移入「已忽略」列表（停用并阻止自动提取再次加回）")
    )
    del_btn.clicked.connect(lambda _=False: invoke_rule(owner._glossary_entries, entry, owner.rules.delete_glossary_entry))
    act_lay.addWidget(del_btn)
    table.setCellWidget(visual_row, 7, act_wrap)


def render_dnt_controls(owner, visual_row, entry, idx, *, total_ws, dnt_on):
    table = owner.dnt_table
    muted_css = rgba_css(DesignTokens.text_muted())
    danger_pal = DesignTokens.semantic("danger")
    warn_pal = DesignTokens.semantic("warning")
    info_pal = DesignTokens.semantic("info")
    # Col 0: Enabled
    cb_wrap = QWidget()
    cb = CheckBox(cb_wrap)
    cb.setChecked(bool(entry.enabled))
    cb.setToolTip(owner.tr("取消勾选可暂时停用该禁翻规则"))
    cb.stateChanged.connect(lambda state: invoke_rule(owner._dnt_entries, entry, owner.rules.set_dnt_enabled, state == Qt.Checked))
    cb_lay = QHBoxLayout(cb_wrap)
    cb_lay.setContentsMargins(6, 0, 0, 0)
    cb_lay.setAlignment(Qt.AlignCenter)
    cb_lay.addWidget(cb)
    table.setCellWidget(visual_row, 0, cb_wrap)

    # Col 3: Match Mode
    mode_combo = ComboBox()
    mode_combo.addItems(["普通" if owner._compact else "普通文本", "正则"])
    mode_combo.setCurrentIndex(int(entry.normalized_match_mode() == "regex"))
    mode_combo.setFixedHeight(26)
    mode_combo.currentTextChanged.connect(lambda txt: invoke_rule(owner._dnt_entries, entry, owner.rules.set_dnt_mode, txt))
    table.setCellWidget(visual_row, 3, mode_combo)

    # Col 4: Case Sensitive
    cs_wrap = QWidget()
    cs_cb = CheckBox(cs_wrap)
    cs_cb.setFixedWidth(22)
    cs_cb.setChecked(bool(entry.case_sensitive))
    cs_cb.setToolTip(owner.tr("勾选后严格区分英文大小写"))
    cs_cb.stateChanged.connect(lambda state: invoke_rule(owner._dnt_entries, entry, owner.rules.set_dnt_case, state == Qt.Checked))
    cs_lay = QHBoxLayout(cs_wrap)
    cs_lay.setContentsMargins(0, 0, 0, 0)
    cs_lay.setAlignment(Qt.AlignCenter)
    cs_lay.addWidget(cs_cb)
    table.setCellWidget(visual_row, 4, cs_wrap)

    # Col 5: Subtitle Hit Count
    hit_rows = owner.stats.dnt_hits.get(idx, ())
    hit_wrap = QWidget()
    hit_lay = QHBoxLayout(hit_wrap)
    hit_lay.setContentsMargins(4, 2, 4, 2)
    hit_lay.setAlignment(Qt.AlignCenter)
    if owner._using_global_scope or not total_ws or not dnt_on or not entry.enabled:
        dim_txt = "—" if owner._compact else (
            owner.tr("模板不统计") if owner._using_global_scope
            else (owner.tr("未加载") if not total_ws else owner.tr("已停用"))
        )
        dim_lbl = CaptionLabel(dim_txt, hit_wrap)
        dim_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
        hit_lay.addWidget(dim_lbl)
    elif not hit_rows:
        z_lbl = CaptionLabel("0" if owner._compact else owner.tr("未出现"), hit_wrap)
        z_lbl.setToolTip(owner.tr("当前项目字幕原文中暂未匹配到该禁翻规则"))
        z_lbl.setStyleSheet(f"color: {muted_css}; background: transparent;")
        hit_lay.addWidget(z_lbl)
    else:
        hit_cnt = len(hit_rows)
        is_broad_regex = (
            entry.normalized_match_mode() == "regex"
            and hit_cnt >= 5
            and total_ws > 0
            and (hit_cnt / total_ws) >= 0.5
        )
        pal = warn_pal if is_broad_regex else info_pal
        btn_txt = f"{hit_cnt} ↗" if owner._compact else owner.tr(f"命中 {hit_cnt} 行 ↗")
        hit_btn = TransparentPushButton(btn_txt, hit_wrap)
        hit_btn.setFixedHeight(24)
        hit_btn.setStyleSheet(
            "QPushButton { border: none; border-radius: 5px; padding: 0 5px; font-weight: 600;"
            f" color: {pal['text'].name()}; background: {rgba_css(pal['bg'])}; }}"
            f"QPushButton:hover {{ background: {rgba_css(pal['bg_hover'])}; }}"
        )
        hit_btn.setToolTip(
            owner.tr(f"注意：该正则命中了 {hit_cnt}/{total_ws} 行字幕，请确认规则未过于宽泛！点击可依次跳转查看")
            if is_broad_regex
            else owner.tr(f"当前字幕中有 {hit_cnt} 行会触发此禁翻保护（点击可依次跳转到对应字幕行）")
        )
        hit_btn.clicked.connect(lambda _=False: invoke_rule(owner._dnt_entries, entry, owner.rules.jump_next_dnt_hit))
        hit_lay.addWidget(hit_btn)
    table.setCellWidget(visual_row, 5, hit_wrap)

    # Col 6: Delete
    del_btn = TransparentPushButton(owner.tr("删除"))
    del_btn.setFixedHeight(24)
    del_btn.setToolTip(owner.tr("移除这条禁翻规则"))
    del_btn.clicked.connect(lambda _=False: invoke_rule(owner._dnt_entries, entry, owner.rules.delete_dnt_entry))
    table.setCellWidget(visual_row, 6, del_btn)

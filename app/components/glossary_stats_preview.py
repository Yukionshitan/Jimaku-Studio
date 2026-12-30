# -*- coding: utf-8 -*-
"""Statistics, status banner, regex validation, and live test previews for GlossaryWorkbenchWidget."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from app.components.page_style import DesignTokens, rgba_css
from app.core.subtitle_processor.term_rules import (
    GlossaryTermStats,
    compile_rule_pattern,
    compute_glossary_stats,
    find_dnt_spans,
    mask_texts_for_dnt,
    match_glossary_for_texts,
    trim_subtitle_ending_protected,
    validate_match_pattern,
)

if TYPE_CHECKING:
    from app.components.glossary_workbench import GlossaryWorkbenchWidget


class GlossaryStatsPreview(QObject):
    """Hit statistics, summary/banner updates, regex validation, and live sample previews."""

    tables_ready = pyqtSignal()

    def __init__(self, view: GlossaryWorkbenchWidget):
        super().__init__(view)
        self.view = view
        self.by_index: dict[int, GlossaryTermStats] = {}
        self.translated_hits: dict[int, int] = {}
        self.dnt_hits: dict[int, tuple[int, ...]] = {}
        self.invalid_glossary_rows: dict[int, str] = {}
        self.invalid_dnt_rows: dict[int, str] = {}
        self.pending = False
        self.status_action = ""
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(220)
        self.timer.timeout.connect(view.refresh_stats_only)

    def rule_changed(self, *, validate=False, dnt=False):
        """Update the active preview now, and coalesce full subtitle scans."""
        if validate:
            self.validate_all_regexes()
        if dnt:
            self.update_dnt_preview()
        self.update_glossary_test_preview()
        self.update_summary_caption()
        self.timer.start()

    def refresh_stats_only(self):
        if self.view._editing_rule():
            self.timer.start()
            return
        self.timer.stop()
        self.pending = False
        ws_rows = self.view._workspace_rows()
        has_rows = bool(ws_rows)
        self.view.glossary_fill_sample_btn.setVisible(has_rows)
        self.view.dnt_fill_sample_btn.setVisible(has_rows)

        rows = ws_rows if self.view._matches_workspace_language() and self.view.glossary_enable_check.isChecked() else []
        dnt_active = self.view._dnt_entries if self.view.dnt_enable_check.isChecked() else ()
        stats = compute_glossary_stats(rows, self.view._glossary_entries, dnt_rules=dnt_active)
        self.by_index = {st.index: st for st in stats}
        self.translated_hits = {
            st.index: sum(
                1
                for r_idx in st.hit_rows
                if 0 <= r_idx < len(rows) and str(rows[r_idx].get("translated_subtitle") or "").strip()
            )
            for st in stats
        }

        # Compute per-rule DNT hit rows across the active project's subtitles
        self.dnt_hits.clear()
        if ws_rows and self.view.dnt_enable_check.isChecked():
            non_ignored_sources = [
                (r_idx, str(r.get("corrected_text") or r.get("original_subtitle") or "").strip())
                for r_idx, r in enumerate(ws_rows)
                if str(r.get("review_status") or "").strip() != "ignored"
            ]
            non_ignored_sources = [(r_idx, src) for r_idx, src in non_ignored_sources if src]
            for d_idx, entry in enumerate(self.view._dnt_entries):
                if not entry.enabled or not entry.pattern.strip():
                    self.dnt_hits[d_idx] = ()
                    continue
                compiled = compile_rule_pattern(
                    entry.pattern, entry.normalized_match_mode(), case_sensitive=entry.case_sensitive
                )
                if compiled is None:
                    self.dnt_hits[d_idx] = ()
                    continue
                hits = tuple(r_idx for r_idx, src in non_ignored_sources if compiled.search(src) is not None)
                self.dnt_hits[d_idx] = hits

        self.validate_all_regexes()
        self.tables_ready.emit()
        self.update_summary_caption()
        self.update_glossary_test_preview()
        self.update_dnt_preview()

    def update_context_counts(self):
        bg_len = len(self.view.background_edit.toPlainText().strip())
        st_len = len(self.view.style_edit.toPlainText().strip())
        self.view.bg_count_label.setText(self.view.tr(f"{bg_len} 字"))
        self.view.style_count_label.setText(self.view.tr(f"{st_len} 字"))

    def update_extract_prompt_indicator(self):
        has_override = bool(self.view._ctx and (self.view._ctx.auto_glossary_prompt_override or "").strip())
        if has_override:
            self.view.edit_extract_prompt_btn.setText(
                self.view.tr("提取提示词*") if self.view._compact else self.view.tr("提取提示词 · 已改")
            )
            self.view.edit_extract_prompt_btn.setToolTip(
                self.view.tr("当前已设置自定义自动提取提示词（点击查看或恢复默认）")
            )
        else:
            self.view.edit_extract_prompt_btn.setText(self.view.tr("提取提示词"))
            self.view.edit_extract_prompt_btn.setToolTip(
                self.view.tr("当前使用内置提取提示词（点击可查看或自定义）")
            )

    def update_tab_labels(self, active_g: int, active_d: int):
        g_item = self.view.pivot.widget("glossary")
        d_item = self.view.pivot.widget("dnt")
        c_item = self.view.pivot.widget("context")
        if g_item is not None:
            if not self.view.glossary_enable_check.isChecked():
                g_text = self.view.tr("术语表(停用)") if self.view._compact else self.view.tr("术语表 · 停用")
            elif active_g > 0:
                g_text = self.view.tr(f"术语表 ({active_g})")
            else:
                g_text = self.view.tr("术语表")
            if g_item.text() != g_text:
                g_item.setText(g_text)
                g_item.adjustSize()
        if d_item is not None:
            if not self.view.dnt_enable_check.isChecked():
                d_text = self.view.tr("禁翻表(停用)") if self.view._compact else self.view.tr("禁翻表 · 停用")
            elif active_d > 0:
                d_text = self.view.tr(f"禁翻表 ({active_d})")
            else:
                d_text = self.view.tr("禁翻表")
            if d_item.text() != d_text:
                d_item.setText(d_text)
                d_item.adjustSize()
        if c_item is not None:
            has_ctx_text = bool(
                self.view.background_edit.toPlainText().strip() or self.view.style_edit.toPlainText().strip()
                or self.view.web_summary.toPlainText().strip() or (self.view._ctx and self.view._ctx.cast_pairs)
            )
            if has_ctx_text:
                c_text = self.view.tr("背景与风格*") if self.view._compact else self.view.tr("背景与风格 · 已设")
            else:
                c_text = self.view.tr("背景与风格")
            if c_item.text() != c_text:
                c_item.setText(c_text)
                c_item.adjustSize()
        self.view.pivot.hBoxLayout.activate()
        self.view.pivot.adjustSize()
        if hasattr(self.view.pivot, "_adjustIndicatorPos"):
            self.view.pivot._adjustIndicatorPos()
        self.view.pivot.update()

    def update_filter_pills(self):
        web_count = sum(e.normalized_status() == "web_verified" for e in self.view._glossary_entries)
        self.view.filter_web_btn.setText(f"联网 {web_count}" if self.view._compact else f"联网核实 {web_count}")
        total_non_rejected = sum(1 for e in self.view._glossary_entries if e.normalized_status() != "rejected")
        verified_cnt = sum(1 for e in self.view._glossary_entries if e.normalized_status() == "user_verified")
        suggested_cnt = sum(1 for e in self.view._glossary_entries if e.normalized_status() == "model_suggested")
        unfollowed_terms = sum(
            1
            for idx, e in enumerate(self.view._glossary_entries)
            if e.enabled
            and e.normalized_status() != "rejected"
            and (self.by_index.get(idx) is not None and self.by_index[idx].unfollowed_count > 0)
        )
        enabled_suggested = sum(
            1 for e in self.view._glossary_entries if e.enabled and e.normalized_status() == "model_suggested"
        )
        if self.view._compact or web_count:
            self.view.filter_all_btn.setText(self.view.tr(f"全部 {total_non_rejected}"))
            self.view.filter_verified_btn.setText(self.view.tr(f"人工 {verified_cnt}"))
            self.view.filter_suggested_btn.setText(self.view.tr(f"自动 {suggested_cnt}"))
            self.view.filter_unfollowed_btn.setText(self.view.tr(f"未遵守 {unfollowed_terms}"))
        else:
            self.view.filter_all_btn.setText(self.view.tr(f"全部 ({total_non_rejected})"))
            self.view.filter_verified_btn.setText(self.view.tr(f"人工确认 ({verified_cnt})"))
            self.view.filter_suggested_btn.setText(self.view.tr(f"自动待核对 ({suggested_cnt})"))
            self.view.filter_unfollowed_btn.setText(self.view.tr(f"未遵守 ({unfollowed_terms})"))

        self.view.confirm_all_auto_btn.setVisible(enabled_suggested > 0)
        if enabled_suggested > 0:
            self.view.confirm_all_auto_btn.setText(
                self.view.tr(f"全部确认 ({enabled_suggested})") if not self.view._compact else self.view.tr(f"确认全部({enabled_suggested})")
            )
        self.view.glossary_edit_hint.setVisible(not self.view._compact and not web_count and enabled_suggested == 0)
        self.view.filter_web_btn.setVisible(bool(web_count) or self.view._glossary_filter == "web")

    def update_status_banner(self, *, auto_g: int, unfollowed_total: int):
        dirty = self.view.has_unsaved_changes()
        ws_rows = self.view._workspace_rows()
        has_translated = any(str(r.get("translated_subtitle") or "").strip() for r in ws_rows)
        sub_path, vid_path = self.view._active_paths()
        has_project = bool(sub_path or vid_path)
        current_tab = self.view.stack.currentIndex()

        if self.view._show_save_button:
            self.view.save_btn.setText(self.view.tr("保存设置 *") if dirty else self.view.tr("保存设置"))

        self.status_action = ""
        self.view.status_action_btn.hide()

        if dirty:
            self.view.scope_status_badge.setText(self.view.tr("未保存"))
            self.view.scope_status_badge.set_tone("warning")
            if not self.view._using_global_scope and self.view._matches_workspace_language() and has_translated:
                msg = self.view.tr("有未保存修改，点击「保存设置」生效（保存后会自动检测受影响的已译字幕并提示一键重译）。")
            elif self.view._using_global_scope:
                msg = self.view.tr("「全局默认模板」有未保存修改，点击「保存设置」后对未来新项目生效。")
            else:
                msg = self.view.tr("有未保存修改，请点击右上角「保存设置」后生效。")
            self.view.scope_status_label.setText(msg)
            self.status_action = "discard"
            self.view.status_action_btn.setText(self.view.tr("撤销修改"))
            self.view.status_action_btn.setToolTip(self.view.tr("放弃当前未保存编辑，恢复到上次保存的状态"))
            self.view.status_action_btn.show()
            return

        if self.view._using_global_scope:
            self.view.scope_status_badge.setText(self.view.tr("全局模板"))
            self.view.scope_status_badge.set_tone("info")
            if has_project:
                self.view.scope_status_label.setText(
                    self.view.tr("正在编辑「全局默认模板」——仅作用于新项目，不会修改当前视频；如需修改当前视频请切回项目。")
                )
                self.status_action = "switch_project"
                self.view.status_action_btn.setText(self.view.tr("切回当前项目"))
                self.view.status_action_btn.setToolTip(self.view.tr("切换到当前加载视频的专属术语与禁翻配置"))
                self.view.status_action_btn.show()
            else:
                self.view.scope_status_label.setText(
                    self.view.tr("当前未加载字幕，正在编辑「全局默认模板」——新导入的未配置项目会自动继承这里的规则。")
                )
            return

        if not self.view._matches_workspace_language():
            ws_lang = self.view._default_target_language()
            self.view.scope_status_badge.setText(self.view.tr("非当前语言"))
            self.view.scope_status_badge.set_tone("warning")
            self.view.scope_status_label.setText(
                self.view.tr(f"正在编辑「{self.view._current_language}」术语表；当前字幕译文语言为「{ws_lang}」，命中统计暂不显示。")
            )
            self.status_action = "switch_lang"
            self.view.status_action_btn.setText(self.view.tr(f"切回 {ws_lang}"))
            self.view.status_action_btn.setToolTip(self.view.tr("切回与当前字幕一致的目标语言，以查看命中统计并触发重译检测"))
            self.view.status_action_btn.show()
            return

        if current_tab == 0 and not self.view.glossary_enable_check.isChecked():
            self.view.scope_status_badge.setText(self.view.tr("术语表停用"))
            self.view.scope_status_badge.set_tone("neutral")
            self.view.scope_status_label.setText(
                self.view.tr("当前项目的术语表总开关已关闭，翻译时不会应用下方术语，也不会执行自动提取。")
            )
            return

        if current_tab == 1 and not self.view.dnt_enable_check.isChecked():
            self.view.scope_status_badge.setText(self.view.tr("禁翻表停用"))
            self.view.scope_status_badge.set_tone("neutral")
            self.view.scope_status_label.setText(
                self.view.tr("当前项目的禁翻表总开关已关闭，翻译与去句末标点时不会锁定下方内容。")
            )
            return

        if self.view._ctx is not None and not self.view._ctx.exists_on_disk and self.view._ctx.inherited_default:
            self.view.scope_status_badge.setText(self.view.tr("继承全局模板"))
            self.view.scope_status_badge.set_tone("info")
            self.view.scope_status_label.setText(
                self.view.tr("当前项目尚未单独保存，正沿用全局默认模板；编辑并保存后将成为本项目的独立配置。")
            )
            return

        if unfollowed_total > 0:
            self.view.scope_status_badge.setText(self.view.tr(f"未遵守 {unfollowed_total} 处"))
            self.view.scope_status_badge.set_tone("danger")
            if current_tab == 0:
                self.view.scope_status_label.setText(
                    self.view.tr("部分已译字幕未按「人工确认」术语翻译；可点击下方红色「未遵守 ↗」按钮逐行跳转核对。")
                )
            else:
                self.view.scope_status_label.setText(
                    self.view.tr(f"术语表中有 {unfollowed_total} 处已译字幕未按「人工确认」术语翻译，建议切回术语表核对。")
                )
                self.status_action = "switch_glossary_unfollowed"
                self.view.status_action_btn.setText(self.view.tr("查看未遵守"))
                self.view.status_action_btn.setToolTip(self.view.tr("切回术语表并筛选出未遵守的术语"))
                self.view.status_action_btn.show()
            return

        if auto_g > 0:
            self.view.scope_status_badge.setText(self.view.tr(f"待核对 {auto_g} 条"))
            self.view.scope_status_badge.set_tone("info")
            if current_tab == 0:
                self.view.scope_status_label.setText(
                    self.view.tr("「自动添加」术语目前仅作软参考；核对无误后点击「确认」或「全部确认」可升级为严格遵守告警。")
                )
            else:
                self.view.scope_status_label.setText(
                    self.view.tr(f"术语表中有 {auto_g} 条「自动添加」候选词待核对，确认后可升级为严格遵守告警。")
                )
                self.status_action = "switch_glossary_suggested"
                self.view.status_action_btn.setText(self.view.tr("前往核对"))
                self.view.status_action_btn.setToolTip(self.view.tr("切回术语表查看待核对的自动添加术语"))
                self.view.status_action_btn.show()
            return

        if ws_rows:
            self.view.scope_status_badge.setText(self.view.tr("项目专属"))
            self.view.scope_status_badge.set_tone("success")
            if has_translated:
                self.view.scope_status_label.setText(
                    self.view.tr(f"已关联当前项目 {len(ws_rows)} 条字幕，当前人工术语全部遵守；修改后点击「保存设置」可重译受影响行。")
                )
            else:
                self.view.scope_status_label.setText(
                    self.view.tr(f"已关联当前项目 {len(ws_rows)} 条字幕（尚未翻译）；可点「立即提取」先预筛高频专有名词。")
                )
        else:
            self.view.scope_status_badge.setText(self.view.tr("项目专属"))
            self.view.scope_status_badge.set_tone("success")
            self.view.scope_status_label.setText(
                self.view.tr("当前编辑的是本项目独立配置（不影响其他项目）；修改后点击「保存设置」生效。")
            )

    def on_status_action_clicked(self):
        if self.status_action == "discard":
            self.discard_unsaved_changes()
        elif self.status_action == "switch_lang":
            ws_lang = self.view._default_target_language()
            if self.view.lang_combo.findText(ws_lang) >= 0:
                self.view.lang_combo.setCurrentText(ws_lang)
        elif self.status_action == "switch_project":
            if self.view.scope_combo.count() > 0 and self.view.scope_combo.itemData(0) == "project":
                self.view.scope_combo.setCurrentIndex(0)
        elif self.status_action == "switch_glossary_unfollowed":
            self.view.pivot.setCurrentItem("glossary")
            self.view._on_tab_changed("glossary")
            self.view._set_glossary_filter("unfollowed")
        elif self.status_action == "switch_glossary_suggested":
            self.view.pivot.setCurrentItem("glossary")
            self.view._on_tab_changed("glossary")
            self.view._set_glossary_filter("suggested")

    def discard_unsaved_changes(self):
        keep_lang = self.view._current_language
        self.view.reload_context()
        if keep_lang and self.view.lang_combo.findText(keep_lang) >= 0:
            self.view.lang_combo.setCurrentText(keep_lang)
        self.view.notifications.info(
            self.view.tr("已撤销未保存修改"),
            self.view.tr("已恢复到上次保存的配置状态。"),
            duration=2500,
            parent=self.view,
        )

    def update_summary_caption(self):
        active_g = sum(
            1 for e in self.view._glossary_entries if e.enabled and e.normalized_status() != "rejected"
        )
        verified_g = sum(
            1 for e in self.view._glossary_entries if e.enabled and e.normalized_status() == "user_verified"
        )
        auto_g = sum(
            1 for e in self.view._glossary_entries if e.enabled and e.normalized_status() == "model_suggested"
        )
        rejected_cnt = sum(1 for e in self.view._glossary_entries if e.normalized_status() == "rejected")
        active_d = sum(1 for e in self.view._dnt_entries if e.enabled) if self.view.dnt_enable_check.isChecked() else 0
        unfollowed_total = sum(
            st.unfollowed_count
            for idx, st in self.by_index.items()
            if idx < len(self.view._glossary_entries)
            and self.view._glossary_entries[idx].normalized_status() == "user_verified"
            and self.view._glossary_entries[idx].enabled
        )
        suffix = f" · 未遵守 {unfollowed_total} 处" if unfollowed_total else ""
        web_g = sum(e.enabled and e.status == "web_verified" for e in self.view._glossary_entries)
        web_label = f" / 联网 {web_g}" if web_g else ""
        detail = f"术语 {active_g}（人工 {verified_g}{web_label} / 自动 {auto_g}） · 禁翻 {active_d}{suffix}"
        brief = f"术语 {active_g} · 禁翻 {active_d}{suffix}"
        if not self.view.glossary_enable_check.isChecked():
            brief = detail = f"术语表已停用 · 禁翻 {active_d}"
        if not self.view._using_global_scope and not self.view._matches_workspace_language():
            brief = detail = f"当前译文为{self.view._default_target_language()}，仅编辑术语"
        self.view.summary_caption.setText(brief if self.view._compact else detail)
        self.view.summary_caption.setToolTip(detail)
        self.view.clear_rejected_btn.setVisible(rejected_cnt > 0)
        if rejected_cnt > 0:
            self.view.clear_rejected_btn.setToolTip(
                self.view.tr(f"清空 {rejected_cnt} 条已忽略记录，允许下次提取时重新发现这些术语")
            )
        self.update_tab_labels(active_g, active_d)
        self.update_filter_pills()
        self.update_status_banner(auto_g=auto_g, unfollowed_total=unfollowed_total)

    # ------------------------------------------------------------------ Regex Validation & Live Previews

    def validate_all_regexes(self, *, all_languages=False) -> Tuple[bool, str]:
        self.invalid_glossary_rows.clear()
        g_err = ""
        for idx, e in enumerate(self.view._glossary_entries):
            if not e.enabled or e.normalized_status() == "rejected" or not e.source.strip():
                continue
            ok, msg = validate_match_pattern(e.source, e.normalized_match_mode())
            if not ok:
                self.invalid_glossary_rows[idx] = msg
                if not g_err:
                    g_err = f"术语第 {idx + 1} 行「{e.source}」无效：{msg}"
        if all_languages and not g_err and self.view._ctx:
            for lang, entries in self.view._ctx.glossary_by_language.items():
                if lang == self.view._current_language:
                    continue
                for idx, entry in enumerate(entries, 1):
                    if entry.enabled and entry.normalized_status() != "rejected" and entry.source.strip():
                        ok, msg = validate_match_pattern(entry.source, entry.normalized_match_mode())
                        if not ok:
                            g_err = f"{lang}术语第 {idx} 行无效，{msg}"
                            break
                if g_err:
                    break
        self.view.glossary_validation_label.setText(g_err)
        self.view.glossary_validation_label.setVisible(bool(g_err))

        self.invalid_dnt_rows.clear()
        d_err = ""
        for idx, e in enumerate(self.view._dnt_entries):
            if not e.enabled or not e.pattern.strip():
                continue
            ok, msg = validate_match_pattern(e.pattern, e.normalized_match_mode(), case_sensitive=e.case_sensitive)
            if not ok:
                self.invalid_dnt_rows[idx] = msg
                if not d_err:
                    d_err = f"禁翻第 {idx + 1} 行「{e.pattern}」无效：{msg}"
        self.view.dnt_validation_label.setText(d_err)
        self.view.dnt_validation_label.setVisible(bool(d_err))

        if g_err:
            return False, g_err
        if d_err:
            return False, d_err
        return True, ""

    def fill_glossary_test_sample(self):
        ws_rows = self.view._workspace_rows()
        if not ws_rows:
            return
        # Prefer a subtitle row that actually hits an enabled glossary entry
        for st in self.by_index.values():
            if st.hit_rows and 0 <= st.hit_rows[0] < len(ws_rows):
                row = ws_rows[st.hit_rows[0]]
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.view.glossary_test_input.setText(txt)
                    return
        for row in ws_rows:
            if str(row.get("review_status") or "").strip() != "ignored":
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.view.glossary_test_input.setText(txt)
                    return

    def fill_dnt_preview_sample(self):
        ws_rows = self.view._workspace_rows()
        if not ws_rows:
            return
        for hit_rows in self.dnt_hits.values():
            if hit_rows and 0 <= hit_rows[0] < len(ws_rows):
                row = ws_rows[hit_rows[0]]
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.view.dnt_preview_input.setText(txt)
                    return
        for row in ws_rows:
            if str(row.get("review_status") or "").strip() != "ignored":
                txt = str(row.get("corrected_text") or row.get("original_subtitle") or "").strip()
                if txt:
                    self.view.dnt_preview_input.setText(txt)
                    return

    def update_glossary_test_preview(self):
        sample = self.view.glossary_test_input.text().strip()
        secondary = rgba_css(DesignTokens.text_secondary())
        ok_txt = DesignTokens.semantic("success")["text"].name()
        warn_txt = DesignTokens.semantic("warning")["text"].name()
        self.view.glossary_test_result.show()
        if not sample:
            self.view.glossary_test_result.setStyleSheet(f"color: {secondary};")
            self.view.glossary_test_result.setText(
                self.view.tr("提示：输入一句字幕即可实时验证命中的术语；若句子同时命中禁翻表，会提示禁翻优先锁定的片段。")
            )
            return
        if not self.view.glossary_enable_check.isChecked():
            self.view.glossary_test_result.setStyleSheet(f"color: {warn_txt};")
            self.view.glossary_test_result.setText(self.view.tr("术语表总开关已关闭，翻译时不会应用任何术语。"))
            return
        dnt_rules = self.view._dnt_entries if self.view.dnt_enable_check.isChecked() else ()
        dnt_spans = find_dnt_spans(sample, dnt_rules) if dnt_rules else []
        matched = match_glossary_for_texts([sample], self.view._glossary_entries, dnt_rules=dnt_rules, include_suggested=True)
        raw_matched = (
            match_glossary_for_texts([sample], self.view._glossary_entries, dnt_rules=(), include_suggested=True)
            if dnt_spans
            else matched
        )
        matched_keys = {(m.source, m.target) for m in matched}
        shadowed = [m for m in raw_matched if (m.source, m.target) not in matched_keys]

        lines: List[str] = []
        if matched:
            parts = []
            for m in matched[:5]:
                tag = self.view.tr("人工") if m.status == "user_verified" else self.view.tr("自动")
                parts.append(f"{m.source} → {m.target}（{tag}）")
            summary = "；".join(parts)
            if len(matched) > 5:
                summary += self.view.tr(f" 等共 {len(matched)} 条")
            lines.append(self.view.tr(f"命中术语：{summary}"))
        else:
            lines.append(self.view.tr("未命中任何启用术语"))

        if dnt_spans:
            locked = "、".join(f"「{sp.text}」" for sp in dnt_spans[:5])
            if shadowed:
                sh_str = "、".join(m.source for m in shadowed[:4])
                lines.append(self.view.tr(f"禁翻优先锁定：{locked}（已跳过被锁定的术语：{sh_str}）"))
            else:
                lines.append(self.view.tr(f"同时触发禁翻原样保留：{locked}"))

        self.view.glossary_test_result.setStyleSheet(f"color: {ok_txt if matched else secondary};")
        self.view.glossary_test_result.setText("\n".join(lines))

    def update_dnt_preview(self):
        sample = self.view.dnt_preview_input.text()
        secondary = rgba_css(DesignTokens.text_secondary())
        ok_txt = DesignTokens.semantic("success")["text"].name()
        warn_txt = DesignTokens.semantic("warning")["text"].name()
        if not sample.strip():
            self.view.dnt_preview_output.setStyleSheet(f"color: {secondary};")
            self.view.dnt_preview_output.setText(
                self.view.tr("提示：禁翻表优先级高于术语表；使用正则表达式时建议先在此测试，确认只锁住目标片段而非整句。")
            )
            return
        if not self.view.dnt_enable_check.isChecked():
            self.view.dnt_preview_output.setStyleSheet(f"color: {warn_txt};")
            self.view.dnt_preview_output.setText(self.view.tr("禁翻表总开关已关闭，翻译时不会锁定任何片段。"))
            return
        mask = mask_texts_for_dnt({"0": sample}, self.view._dnt_entries)
        if not mask.has_protections:
            self.view.dnt_preview_output.setStyleSheet(f"color: {secondary};")
            self.view.dnt_preview_output.setText(self.view.tr("未命中任何启用中的禁翻规则"))
            return
        bindings = mask.bindings_by_row.get("0", ())
        raw_spans = "、".join(f"「{b.raw_text}」" for b in bindings[:6])
        if len(bindings) > 6:
            raw_spans += self.view.tr(f" 等 {len(bindings)} 处")
        trimmed = trim_subtitle_ending_protected(sample, self.view._dnt_entries)
        self.view.dnt_preview_output.setStyleSheet(f"color: {ok_txt};")
        self.view.dnt_preview_output.setText(
            self.view.tr(
                f"已锁定原样保留：{raw_spans}\n"
                f"翻译时发给 AI 的临时占位符：{mask.masked_texts['0']}（译后自动还原，不会残留占位符）\n"
                f"开启「去除句末标点」后：{trimmed}"
            )
        )

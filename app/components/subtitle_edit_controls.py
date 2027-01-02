"""Shared find, timeline and export controls for the subtitle editors."""

import re
from pathlib import Path
from dataclasses import dataclass

from PyQt5.QtCore import QObject, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QDialog, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog, QMessageBox, QShortcut
from qfluentwidgets import CaptionLabel, CheckBox, ComboBox, LineEdit, InfoBar, PrimaryPushButton, PushButton

from app.common.config import cfg
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    DesignTokens,
    apply_fluent_dialog_chrome,
    rgba_css,
)
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.task_factory import clean_subtitle_stem
from app.core.subtitle_processor.semantic_review import semantic_coverage
from app.core.subtitle_processor.translation_alignment import is_high_risk_correction_note
from app.core.bk_asr.gap_verifier import WHISPER_OUTRO_RE
from app.core.subtitle_processor.review_assistant import _OVERLONG_GREETING_RE, verification_region_items
from app.components.export_hallucination_dialog import ExportHallucinationDialog


class SubtitleFindDialog(QDialog):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.setWindowTitle(self.tr("查找、替换和定位字幕"))
        layout = QFormLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        self.find_text = LineEdit(self)
        self.find_text.setPlaceholderText(self.tr("输入要查找的原文或译文"))
        self.find_text.setClearButtonEnabled(True)
        self.replace_text = LineEdit(self)
        self.replace_text.setPlaceholderText(self.tr("替换内容（可留空以删除匹配文本）"))
        self.replace_text.setClearButtonEnabled(True)

        self.scope = ComboBox(self)
        self.scope.addItem(self.tr("原文和译文"), userData=(2, 3))
        self.scope.addItem(self.tr("仅原文"), userData=(2,))
        self.scope.addItem(self.tr("仅译文"), userData=(3,))

        options_row = QHBoxLayout()
        options_row.setSpacing(12)
        self.case_sensitive_checkbox = CheckBox(self.tr("区分大小写"), self)
        self.regex_checkbox = CheckBox(self.tr("正则表达式"), self)
        options_row.addWidget(self.case_sensitive_checkbox)
        options_row.addWidget(self.regex_checkbox)
        options_row.addStretch(1)

        self.jump_text = LineEdit(self)
        self.jump_text.setPlaceholderText(self.tr("行号或时间，例如 120 或 01:02:30.500"))
        self.jump_text.setClearButtonEnabled(True)
        self.feedback = CaptionLabel("", self)
        self.feedback.setWordWrap(True)

        layout.addRow(self.tr("查找"), self.find_text)
        layout.addRow(self.tr("替换为"), self.replace_text)
        layout.addRow(self.tr("范围"), self.scope)
        layout.addRow(self.tr("选项"), options_row)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.find_prev_button = PushButton(self.tr("找上一处"), self)
        self.find_prev_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.find_prev_button.clicked.connect(self.find_prev)
        self.find_next_button = PrimaryPushButton(self.tr("找下一处"), self)
        self.find_next_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.find_next_button.clicked.connect(self.find_next)
        self.replace_one_button = PushButton(self.tr("替换当前"), self)
        self.replace_one_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.replace_one_button.clicked.connect(self.replace_current)
        self.replace_all_button = PushButton(self.tr("全部替换"), self)
        self.replace_all_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.replace_all_button.clicked.connect(self.replace_all)
        actions.addWidget(self.find_prev_button)
        actions.addWidget(self.find_next_button)
        actions.addWidget(self.replace_one_button)
        actions.addWidget(self.replace_all_button)
        layout.addRow(actions)

        jump_row = QHBoxLayout()
        jump_row.setSpacing(6)
        self.locate_button = PushButton(self.tr("跳转"), self)
        self.locate_button.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.locate_button.clicked.connect(self.jump_to)
        jump_row.addWidget(self.jump_text, 1)
        jump_row.addWidget(self.locate_button)
        layout.addRow(self.tr("定位"), jump_row)
        layout.addRow(self.feedback)

        self.find_text.returnPressed.connect(self.find_next)
        self.jump_text.returnPressed.connect(self.jump_to)
        QShortcut(QKeySequence("F3"), self).activated.connect(self.find_next)
        QShortcut(QKeySequence("Shift+F3"), self).activated.connect(self.find_prev)

        apply_fluent_dialog_chrome(
            self,
            persist_key="subtitle_find_dialog",
            default_size=(460, 260),
            min_size=(420, 240),
            extra_qss_fn=lambda: f"QLabel {{ color: {rgba_css(DesignTokens.text_secondary())}; }}",
        )

    def _compile_pattern(self):
        text = self.find_text.text()
        if not text:
            return None, ""
        flags = 0 if self.case_sensitive_checkbox.isChecked() else re.IGNORECASE
        raw = text if self.regex_checkbox.isChecked() else re.escape(text)
        try:
            return re.compile(raw, flags), ""
        except (re.error, OverflowError, RecursionError) as exc:
            return None, self.tr("正则表达式无效：{0}").format(exc)

    def _matches(self):
        pattern, err = self._compile_pattern()
        if err:
            self.feedback.setText(err)
            return None, []
        if pattern is None:
            return None, []
        keys = {2: "original_subtitle", 3: "translated_subtitle"}
        matches = [(row, column) for row, values in enumerate(self.view.model._data.values())
                   for column in self.scope.currentData() if pattern.search(values.get(keys[column]) or "")]
        return pattern, matches

    def _select(self, row, column):
        table = self.view.subtitle_table
        if getattr(self.view, "_review_filter", "all") != "all":
            self.view._set_review_filter("all")
        if table.isHidden() and hasattr(self.view, "_toggle_subtitle_table_visible"):
            self.view._toggle_subtitle_table_visible()
        index = self.view.model.index(row, column)
        table.setCurrentIndex(index)
        table.scrollTo(index)

    def find_next(self):
        pattern, matches = self._matches()
        if pattern is None:
            return
        if not matches:
            self.feedback.setText(self.tr("找不到匹配的字幕"))
            return
        index = self.view.subtitle_table.currentIndex()
        row, column = next((item for item in matches if item > (index.row(), index.column())), matches[0])
        self._select(row, column)
        pos = matches.index((row, column)) + 1
        self.feedback.setText(self.tr("第 {0} 行 · 第 {1}/{2} 处命中").format(row + 1, pos, len(matches)))

    def find_prev(self):
        pattern, matches = self._matches()
        if pattern is None:
            return
        if not matches:
            self.feedback.setText(self.tr("找不到匹配的字幕"))
            return
        index = self.view.subtitle_table.currentIndex()
        prev_items = [item for item in matches if item < (index.row(), index.column())]
        row, column = prev_items[-1] if prev_items else matches[-1]
        self._select(row, column)
        pos = matches.index((row, column)) + 1
        self.feedback.setText(self.tr("第 {0} 行 · 第 {1}/{2} 处命中").format(row + 1, pos, len(matches)))

    def replace_current(self):
        if self.view.workspace.is_processing:
            return
        pattern, matches = self._matches()
        if pattern is None:
            return
        if not matches:
            self.feedback.setText(self.tr("找不到匹配的字幕"))
            return
        index = self.view.subtitle_table.currentIndex()
        cur = (index.row(), index.column())
        if cur not in matches:
            cur = next((item for item in matches if item >= cur), matches[0])
            self._select(cur[0], cur[1])
        row, column = cur
        field = "original_subtitle" if column == 2 else "translated_subtitle"
        seg = self.view.model._data.get(str(row + 1))
        if not seg:
            return
        old_val = seg.get(field) or ""
        repl = self.replace_text.text()
        try:
            new_val = pattern.sub(repl, old_val) if self.regex_checkbox.isChecked() else pattern.sub(lambda _m: repl, old_val)
        except (re.error, IndexError, OverflowError) as exc:
            self.feedback.setText(self.tr("替换模板无效：{0}").format(exc))
            return
        if new_val != old_val:
            with self.view.edit_service.record_edit():
                self.view.model.setData(self.view.model.index(row, column), new_val)
            self.feedback.setText(self.tr("已替换第 {0} 行 · Ctrl+Z 可撤销").format(row + 1))
        self.find_next()

    def replace_all(self):
        pattern, matches = self._matches()
        if pattern is None or self.view.workspace.is_processing:
            return
        if not matches:
            self.feedback.setText(self.tr("找不到匹配的字幕"))
            return
        generation = self.view.workspace.project_generation
        ok = QMessageBox.question(
            self, self.tr("全部替换"), self.tr("替换 {0} 个匹配的字幕单元格？").format(len(matches)),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if ok == QMessageBox.Yes and generation == self.view.workspace.project_generation:
            try:
                count = self.view.edit_service.replace_subtitle_text(
                    pattern, self.replace_text.text(), self.scope.currentData(), regex=self.regex_checkbox.isChecked()
                )
            except (re.error, IndexError, OverflowError) as exc:
                self.feedback.setText(self.tr("替换模板无效：{0}").format(exc))
                return
            self.feedback.setText(self.tr("已替换 {0} 处 · Ctrl+Z 可撤销").format(count))

    def jump_to(self):
        value = self.jump_text.text().strip()
        rows = list(self.view.model._data.values())
        row = -1
        if value.isdecimal() and len(value) <= 9:
            row = int(value) - 1
        else:
            match = re.fullmatch(r"(?:(\d{1,9}):)?([0-5]?\d):([0-5]\d)(?:[.,](\d{1,3}))?", value)
            if match and rows:
                hours, minutes, seconds, fraction = match.groups()
                time_ms = ((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000
                time_ms += int((fraction or "").ljust(3, "0"))
                ordered = sorted(enumerate(rows), key=lambda entry: entry[1]["start_time"])
                row = next(
                    (i for i, item in ordered if item["start_time"] <= time_ms < item["end_time"]),
                    -1,
                )
                if row < 0:
                    row = next((i for i, item in ordered if item["start_time"] > time_ms), ordered[-1][0])
        if 0 <= row < len(rows):
            self._select(row, 2)
            self.feedback.setText(self.tr("已跳到第 {0} 行").format(row + 1))
        else:
            self.feedback.setText(self.tr("请输入有效行号或时间"))


def bind_subtitle_edit_shortcuts(view):
    def show_find():
        view._commit_subtitle_editor()
        dialog = getattr(view, "_find_dialog", None)
        if dialog is None:
            dialog = view._find_dialog = SubtitleFindDialog(view)
            view.workspace.project_about_to_change.connect(dialog.close)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.find_text.setFocus()
        dialog.find_text.selectAll()

    def undo_edit():
        if view.workspace.is_processing:
            return
        view._commit_subtitle_editor()
        if not view.edit_service.undo_last_edit():
            InfoBar.info(view.tr("没有可撤销的字幕修改"), "", duration=1800, parent=view)

    def redo_edit():
        if view.workspace.is_processing:
            return
        view._commit_subtitle_editor()
        if not view.edit_service.redo_last_edit():
            InfoBar.info(view.tr("没有可重做的字幕修改"), "", duration=1800, parent=view)

    view.find_subtitle_shortcut = QShortcut(QKeySequence.Find, view)
    view.find_subtitle_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    view.find_subtitle_shortcut.activated.connect(show_find)
    view.undo_subtitle_shortcut = QShortcut(QKeySequence.Undo, view)
    view.undo_subtitle_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    view.undo_subtitle_shortcut.activated.connect(undo_edit)
    view.redo_subtitle_shortcut = QShortcut(QKeySequence.Redo, view)
    view.redo_subtitle_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    view.redo_subtitle_shortcut.activated.connect(redo_edit)
    view.redo_alt_shortcut = QShortcut(QKeySequence("Ctrl+Shift+Z"), view)
    view.redo_alt_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    view.redo_alt_shortcut.activated.connect(redo_edit)


def prompt_shift_subtitle_rows(view, rows):
    if view.workspace.is_processing or not rows:
        return
    view._commit_subtitle_editor()
    seconds, accepted = QInputDialog.getDouble(
        view, view.tr("平移字幕时间轴"), view.tr("平移秒数（正数推后，负数提前）"),
        0, -86400, 86400, 3,
    )
    if accepted and seconds:
        try:
            shifted = view.edit_service.shift_rows(rows, round(seconds * 1000))
        except ValueError as error:
            InfoBar.warning(view.tr("时间未修改"), str(error), duration=3500, parent=view)
        else:
            InfoBar.success(view.tr("时间轴已平移"), view.tr("{0} 行 · Ctrl+Z 可撤销").format(shifted),
                            duration=2300, parent=view)


def confirm_batch_subtitle_delete(view, rows):
    count = len(set(rows))
    return count <= 1 or QMessageBox.question(
        view, view.tr("删除多行字幕"),
        view.tr("删除 {0} 行？删除后可按 Ctrl+Z 撤销。").format(count),
        QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
    ) == QMessageBox.Yes


def _unresolved_high_risk_rows(view) -> list[int]:
    """Return active row indices with unresolved verification divergence or residual hallucination."""
    data = getattr(getattr(view, "model", None), "_data", None) or {}
    if not data:
        return []
    workspace = getattr(view, "workspace", None)
    regions = ()
    if workspace is not None and hasattr(workspace, "project_service"):
        try:
            regions = workspace.project_service.verification_regions() or ()
        except Exception:
            regions = ()
    dismissed = getattr(workspace, "dismissed_review_ids", set()) if workspace is not None else set()

    risky: set[int] = set()
    for item in verification_region_items(regions, data, dismissed):
        if item.is_dismissed:
            continue
        for row_idx in item.live_region_rows(data, include_frozen=True):
            if data[str(row_idx + 1)].get("edit_origin") != "user_edited":
                risky.add(row_idx)

    for key, seg in data.items():
        if not key.isdigit():
            continue
        status = seg.get("review_status")
        if status == "ignored" or seg.get("edit_origin") == "user_edited":
            continue
        orig = (seg.get("original_subtitle") or "").strip()
        if not orig:
            continue
        start = int(seg.get("start_time", 0))
        end = int(seg.get("end_time", start))
        dur_ms = max(0, end - start)
        if WHISPER_OUTRO_RE.search(orig) or (dur_ms >= 7000 and _OVERLONG_GREETING_RE.match(orig)):
            risky.add(int(key) - 1)

    return sorted(risky)


@dataclass(frozen=True)
class OutputReviewSummary:
    missing: tuple
    stale: tuple
    unverified: tuple
    risks: tuple
    covered: int
    total: int

    def describe(self):
        status = "翻译完成" if not (self.missing or self.stale) else "翻译未完成"
        suffix = "（未完成，可继续体检）" if self.covered < self.total else ""
        return (
            f"{status} · 缺译 {len(self.missing)} 行，过期 {len(self.stale)} 行\n"
            f"原文未核实 · {len(self.unverified)} 行\n"
            f"其他高优先提示 · {len(self.risks)} 项\n"
            f"语义体检覆盖 · {self.covered}/{self.total} 行{suffix}"
        )


def output_review_summary(view, *, queue=None, stamps=None):
    data, ws = view.model._data, view.workspace
    missing, stale, unverified = [], [], []
    for key, row in data.items():
        if row.get("review_status") == "ignored":
            continue
        i = int(key) - 1
        src, tr = row.get("original_subtitle") or "", row.get("translated_subtitle") or ""
        if src.strip() and not tr.strip():
            missing.append(i)
        seg = ASRDataSeg(src, row["start_time"], row["end_time"], tr,
                         **{k: row.get(k) or "" for k in (
                             "translation_basis", "basis_text", "basis_text_hash", "basis_status", "corrected_text")})
        if seg.has_stale_translation:
            stale.append(i)
        if ((seg.translation_basis == "proposed_correction" and row.get("correction_decision") != "accepted")
                or is_high_risk_correction_note(row.get("translation_note"))):
            unverified.append(i)

    service = getattr(ws, "review_service", None)
    # Include both review tabs, not just the current visible/filter-selected rows.
    risks = []
    if queue is not None or service is not None:
        items = queue if queue is not None else service.build_queue(scope="all")
        if queue is None and getattr(ws, "project_service", None):
            from app.core.subtitle_processor.review_detection import attach_saved_gap_readings
            attach_saved_gap_readings(items, ws.project_service)
        starts = None
        for item in items:
            if item.is_dismissed or item.priority != "high":
                continue
            if item.is_verification_region:
                members = item.live_region_rows(data, include_frozen=True)
                if not members:
                    continue
                index = members[0]
            else:
                index = item.row_index
            if index < 0:
                # The source queue may be hidden in the translation-only editor.
                if starts is None:
                    starts = [(r["start_time"], int(k) - 1) for k, r in data.items()
                              if r.get("review_status") != "ignored"]
                index = min(starts, default=(0, -1), key=lambda pair: abs(pair[0] - item.start_ms))[1]
            risks.append((index, item.item_id))
    else:
        risks = [(i, "") for i in _unresolved_high_risk_rows(view)]
    lang = ws.effective_target_language() if hasattr(ws, "effective_target_language") else ""
    covered, total = semantic_coverage(getattr(ws, "semantic_report", None), data.values(),
                                       lang or "简体中文", getattr(ws, "active_project_context", None), stamps=stamps)
    return OutputReviewSummary(tuple(missing), tuple(stale), tuple(unverified), tuple(risks), covered, total)


def reveal_review_item(page, item_id):
    """Find a risk by identity after switching tabs and rebuilding the queue."""
    if hasattr(page, "_set_queue_filter"):
        if page._review_scope != "all":
            page._review_scope = "all"
        page.fold_secondary_asr_action.setChecked(False)
        page.fold_acoustic_gaps_action.setChecked(False)
        page._refresh_queue()
        page._set_queue_filter("all")
        items = page._visible_items
        item = next((it for it in page._all_items if it.item_id == item_id), None)
        if item:
            for primary, duplicates in page._merged_repetition_dismissals.items():
                keys = (duplicates,) if isinstance(duplicates, str) else duplicates
                if (item.dismissal_key or item_id) in keys:
                    item_id = primary
                    break
    else:
        page._refresh_queue()
        items = page._items
    for i, item in enumerate(items):
        if item.item_id == item_id:
            table = page.queue_table
            col = getattr(page, "_queue_focus_column", 0)
            table.setCurrentCell(i, col)
            table.selectRow(i)
            table.scrollTo(table.model().index(i, col))
            return True
    return False


def _jump_to_risk(view, summary):
    rows = summary.stale or summary.missing or summary.unverified
    if not rows and summary.risks:
        row, item_id = summary.risks[0]
        if item_id and hasattr(view, "focus_review_item"):
            if view.focus_review_item(item_id):
                return
        elif item_id and hasattr(view, "_set_queue_filter") and reveal_review_item(view, item_id):
            return
        rows = [row] if row >= 0 else []
    if not rows:
        return
    table = getattr(view, "subtitle_table", None)
    if table is not None:
        if getattr(view, "_review_filter", "all") != "all":
            view._set_review_filter("all")
        if table.isHidden() and hasattr(view, "_toggle_subtitle_table_visible"):
            view._toggle_subtitle_table_visible()
        index = view.model.index(rows[0], 2)
        table.setCurrentIndex(index)
        table.scrollTo(index)


def add_reopen_action(view, menu, rows):
    from qfluentwidgets import Action, FluentIcon

    locked = [i for i in rows if view.model._data[str(i + 1)].get("review_status") in ("ignored", "frozen")]
    if locked:
        action = Action(FluentIcon.EDIT, view.tr(f"解冻或取消免译 ({len(locked)})"))
        generation = view.workspace.project_generation
        ids = [view.workspace.segment_id_for_row(i) for i in locked]

        def reopen():
            if view.workspace.project_generation == generation:
                view.edit_service.reopen_rows([view.workspace.row_index_for_segment(sid) for sid in ids])

        action.triggered.connect(reopen)
        menu.addAction(action)


def retranslation_targets(view, rows):
    requested = sorted(set(r for r in rows if 0 <= r < view.model.rowCount()))
    targets = [r for r in requested if view.model._data[str(r + 1)].get("review_status")
               not in ("ignored", "frozen")]
    skipped = len(requested) - len(targets)
    if skipped:
        InfoBar.warning(view.tr("跳过受保护字幕"),
                        view.tr(f"{skipped} 行已冻结或免译，未发送重译请求。请在字幕表右键解冻或取消免译。"),
                        duration=4000, parent=view)
    return targets


class SubtitleExportController(QObject):
    """Keep save-as, layout selection and export checks identical on both pages."""

    def __init__(self, view):
        super().__init__(view)
        self.view = view

    def _export_defaults(self):
        task = self.view.workspace.task
        source = self.view.workspace.subtitle_path
        output = getattr(task, "output_path", None) or source
        folder = Path(output).parent if output else Path.cwd()
        return folder, clean_subtitle_stem(source or "subtitle.srt", getattr(task, "video_path", None))

    def save_as(self, fmt: str) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        if not self.view.workspace.subtitle_path:
            InfoBar.warning(self.view.tr("警告"), self.view.tr("请先加载字幕文件"), duration=3000, parent=self.view)
            return
        folder, stem = self._export_defaults()
        file_path, _ = QFileDialog.getSaveFileName(
            self.view, self.view.tr("保存字幕文件"), str(folder / f"{stem}.{fmt}"), f"{self.view.tr('字幕文件')} (*.{fmt})",
        )
        if not file_path or self.view.is_processing:
            return
        try:
            if not confirm_export_path(self.view, file_path, fmt):
                return
            self.view.project_service.export_subtitle_to_path(file_path)
        except Exception as exc:
            InfoBar.error(self.view.tr("保存失败"), str(exc), duration=5000, parent=self.view)
        else:
            InfoBar.success(self.view.tr("保存成功"), self.view.tr("字幕已保存至 ") + file_path, duration=3000, parent=self.view)
        finally:
            self.view._refresh_after_export()

    def export_all_layouts(self) -> None:
        if self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        if not self.view.model._data:
            InfoBar.warning(self.view.tr("警告"), self.view.tr("请先加载字幕文件"), duration=3000, parent=self.view)
            return
        default_dir, stem = self._export_defaults()
        folder = QFileDialog.getExistingDirectory(self.view, self.view.tr("选择导出文件夹"), str(default_dir))
        if not folder or self.view.is_processing or not confirm_subtitle_output(self.view, all_layouts=True):
            return
        try:
            data = ASRData.from_json(self.view.model._data)
            written = self.view.project_service.export_all_layouts_to_dir(data, Path(folder), stem)
            InfoBar.success(
                self.view.tr("导出成功"), self.view.tr("已导出 {0} 种排布字幕至 {1}").format(len(written), folder),
                duration=3500, parent=self.view,
            )
        except Exception as exc:
            InfoBar.error(self.view.tr("导出失败"), str(exc), duration=5000, parent=self.view)


def confirm_export_path(view, file_path, fmt):
    main_target = view.project_service.resolve_save_target()
    is_main = bool(main_target and Path(file_path).resolve() == Path(main_target).resolve())
    if fmt == "json" and not (is_main and cfg.export_all_layouts.value
                              and getattr(getattr(view.workspace.task, "subtitle_config", None), "need_translate", False)):
        return True
    return confirm_subtitle_output(view, main_output=is_main)


def confirm_export_hallucinations(view):
    from app.core.subtitle_processor.export_hallucinations import VerificationPending
    try:
        return _confirm_export_hallucinations(view)
    except VerificationPending as error:
        from app.thread.review_threads import ShadowVerifierJobs
        ShadowVerifierJobs.for_workspace(view.workspace).request(force=True)
        InfoBar.warning(view.tr("等待原声核验"), str(error), duration=5000, parent=view)
        return False


def _confirm_export_hallucinations(view):
    ws = view.workspace
    service = getattr(ws, "project_service", None)
    if service is None:
        return True
    risks = service.pending_export_hallucinations()
    if not risks:
        return True
    generation = ws.project_generation
    dialog = ExportHallucinationDialog(view, risks)
    try:
        if not dialog.exec_():
            return False
        actions = list(dialog.actions)
    finally:
        dialog.deleteLater()
    if len(actions) != len(risks):
        return False
    plans = list(zip(risks, actions))
    deletes = [risk.row for risk, action in plans if action == "删除"]
    retries = [risk for risk, action in plans if action == "重新识别"]
    if not retries and any(action not in ("保留", "删除") for action in actions):
        return False
    if any(risk.frozen for risk in retries):
        if QMessageBox.question(
            view, "重新识别已冻结字幕", "仅在采纳新结果时解冻对应行。继续重新识别？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return False
    if ws.is_processing or ws.project_generation != generation or risks != service.pending_export_hallucinations():
        InfoBar.warning("字幕或核验结果已变化", "本次选择未应用，请重新导出。", parent=view)
        return False
    keys = {key for risk, action in plans if action == "保留" for key in (risk.keep_key, *risk.alert_keys)}
    retry_ids = [ws.segment_id_for_row(risk.row) for risk in retries]
    frozen_ids = frozenset(sid for sid, risk in zip(retry_ids, retries) if risk.frozen)
    with ws.edit_service.record_edit(structural=bool(deletes), dismissals=keys):
        if deletes and ws.edit_service.delete_rows(deletes) != len(deletes):
            return False
        if keys:
            ws.review_service.dismiss_review_items(keys)
    if retries:
        rows = [ws.row_index_for_segment(sid) for sid in retry_ids]
        if any(row < 0 for row in rows):
            return False
        outcome = view.dialog_coordinator.open_row_retranscribe_dialog(
            rows, multipass_mode=True, deep_whisper=True, force_fresh=True, approved_frozen_ids=frozen_ids,
        )
        targets = outcome.rows_to_retranslate or outcome.applied_rows
        if outcome.should_retranslate and targets:
            view.retranslate_selected_rows(targets)
        return False
    # Deleting a line can expose another cross-row loop. Never silently waive it.
    if deletes and service.pending_export_hallucinations():
        InfoBar.warning("还有疑似幻觉", "字幕变化后出现新的待确认行，请重新导出。", parent=view)
        return False
    return True


def confirm_subtitle_output(view, *, all_layouts=False, main_output=False, finalizing=False):
    if not confirm_export_hallucinations(view):
        return False
    layout = getattr(view.workspace, "batch_review_layout", None) or cfg.subtitle_layout.value
    batch = getattr(view.workspace, "batch_review_file_path", None)
    if batch:
        task_config = view.workspace.batch_review_config
        need_translate = getattr(task_config, "need_translate", cfg.need_translate.value)
        extra = getattr(task_config, "export_all_layouts", cfg.export_all_layouts.value)
    else:
        task_config = getattr(view.workspace.task, "subtitle_config", None)
        need_translate = getattr(task_config, "need_translate", False) or getattr(view.workspace, "auto_review_pending", False)
        extra = cfg.export_all_layouts.value
    if main_output and extra and need_translate:
        all_layouts = True
    if not all_layouts and layout == "仅原文":
        if not finalizing or not any(seg.has_stale_translation and seg.review_status != "ignored"
                                     for seg in ASRData.from_json(view.model._data).segments):
            return True
    has_translation = any((seg.get("translated_subtitle") or "").strip() for seg in view.model._data.values())
    if not (all_layouts or layout == "仅译文" or has_translation or need_translate):
        return True
    summary = output_review_summary(view)
    if not (summary.missing or summary.stale or summary.unverified or summary.risks):
        if 0 < summary.covered < summary.total:
            InfoBar.warning(view.tr("导出核查"), view.tr(summary.describe()), duration=6000, parent=view)
        return True

    prompt = QMessageBox(view)
    prompt.setWindowTitle(view.tr("导出前核查"))
    prompt.setText(view.tr(summary.describe()))
    notes = []
    translate = retranslate = ignore = proceed = None
    vocal_rows = []
    if summary.missing:
        translate = prompt.addButton(view.tr("补翻待译行"), QMessageBox.ActionRole)
        vocal_rows = view._vocal_loop_rows() if hasattr(view, "_vocal_loop_rows") else []
        if vocal_rows:
            ignore = prompt.addButton(view.tr("将 {0} 行重复拟声标为免译").format(len(vocal_rows)), QMessageBox.ActionRole)
        notes.append("仅译文文件将跳过缺译行，双语文件将保留原文。")
    if summary.stale:
        editable = [i for i in summary.stale
                    if view.model._data[str(i + 1)].get("review_status") not in ("frozen", "ignored")]
        if editable:
            retranslate = prompt.addButton(view.tr("重译过期行"), QMessageBox.ActionRole)
        if len(editable) < len(summary.stale):
            notes.append("已冻结的过期行需要先解冻，再重译。")
        notes.append("请先更新过期译文，再导出。")
    else:
        proceed = prompt.addButton(view.tr("继续导出"), QMessageBox.AcceptRole)
    if summary.unverified or summary.risks:
        notes.append("冻结只锁定编辑状态。其他提示可按需查看，无需逐条试听。")
    prompt.setInformativeText(view.tr("\n".join(notes)))
    jump = prompt.addButton(view.tr("跳转核查"), QMessageBox.ActionRole)
    cancel = prompt.addButton(view.tr("取消"), QMessageBox.RejectRole)
    prompt.setDefaultButton(jump)
    prompt.setEscapeButton(cancel)
    prompt.exec_()
    choice = prompt.clickedButton()
    if choice is None:
        return False
    if choice is translate:
        rows = list(summary.missing)
        resume = view.model.translation_resume_keys(rows)
        view.retranslate_selected_rows(rows, resume_keys=resume)
    elif choice is retranslate:
        view.retranslate_selected_rows(editable)
    elif choice is ignore:
        view.mark_rows_ignored(vocal_rows)
    elif choice is jump:
        _jump_to_risk(view, summary)
    return choice is proceed

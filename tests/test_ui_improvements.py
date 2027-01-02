# -*- coding: utf-8 -*-
"""Regression tests covering desktop UI/UX improvements across views, dialogs, and controls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeyEvent, QPixmap
from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QLineEdit, QMessageBox, QSplitter, QVBoxLayout, QWidget
from qfluentwidgets import FlowLayout, Theme, setTheme

from app.common.config import cfg
from app.components.page_style import (
    FONT_STYLE,
    apply_fluent_dialog_chrome,
    build_native_dialog_qss,
)
from app.components.subtitle_table_model import SubtitleTableModel
from app.components.ui_state import (
    clamp_size_to_screen,
    load_bool_pref,
    restore_splitter_sizes,
    restore_widget_geometry,
    save_bool_pref,
    save_splitter_sizes,
    save_widget_geometry,
)
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_workspace import SubtitleWorkspace


def _sample_asr() -> ASRData:
    return ASRData([
        ASRDataSeg("こんにちは世界", 0, 1500, translated_text="你好世界"),
        ASRDataSeg("東京駅で会いましょう", 1600, 3200, translated_text="在东京站见面吧"),
        ASRDataSeg("ありがとう", 3300, 4500, translated_text="谢谢"),
    ])


class TestUIImprovements(IsolatedQtTestCase):
    delete_widgets = True

    def _track(self, widget):
        widget.setAttribute(Qt.WA_DontShowOnScreen, True)
        self._widgets.append(widget)
        return widget

    def test_subtitle_edit_service_symmetric_undo_and_redo(self):
        model = SubtitleTableModel(_sample_asr().to_json())
        ws = SubtitleWorkspace(model=model)
        svc = ws.edit_service

        self.assertFalse(svc.can_undo)
        self.assertFalse(svc.can_redo)

        with svc.record_edit():
            model.setData(model.index(0, 3), "你好，新世界")
        self.assertEqual(model._data["1"]["translated_subtitle"], "你好，新世界")
        self.assertTrue(svc.can_undo)
        self.assertFalse(svc.can_redo)

        self.assertTrue(svc.undo_last_edit())
        self.assertEqual(model._data["1"]["translated_subtitle"], "你好世界")
        self.assertFalse(svc.can_undo)
        self.assertTrue(svc.can_redo)

        self.assertTrue(svc.redo_last_edit())
        self.assertEqual(model._data["1"]["translated_subtitle"], "你好，新世界")
        self.assertTrue(svc.can_undo)
        self.assertFalse(svc.can_redo)

        # Undoing then recording a new edit clears the redo stack
        self.assertTrue(svc.undo_last_edit())
        self.assertTrue(svc.can_redo)
        with svc.record_edit():
            model.setData(model.index(1, 3), "我们在东京站见面")
        self.assertFalse(svc.can_redo)
        self.assertEqual(model._data["2"]["translated_subtitle"], "我们在东京站见面")

    def test_ui_state_geometry_splitter_and_headless_guard(self):
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "ui_layout.json"

            w = self._track(QWidget())
            w.resize(640, 420)
            # Headless widget (WA_DontShowOnScreen) is skipped unless force=True
            self.assertFalse(save_widget_geometry("demo_win", w, path=state_file))
            self.assertTrue(save_widget_geometry("demo_win", w, path=state_file, force=True))

            w2 = self._track(QWidget())
            w2.resize(300, 220)
            self.assertTrue(restore_widget_geometry("demo_win", w2, path=state_file, force=True))
            self.assertEqual(w2.width(), 640)
            self.assertEqual(w2.height(), 420)

            sp = self._track(QSplitter(Qt.Vertical))
            sp.addWidget(QLabel("top"))
            sp.addWidget(QLabel("bottom"))
            sp.resize(400, 300)
            sp.setSizes([180, 120])
            self.assertTrue(save_splitter_sizes("demo_split", sp, path=state_file, force=True))

            sp2 = self._track(QSplitter(Qt.Vertical))
            sp2.addWidget(QLabel("top"))
            sp2.addWidget(QLabel("bottom"))
            sp2.resize(400, 300)
            sp2.setSizes([50, 250])
            self.assertTrue(restore_splitter_sizes("demo_split", sp2, path=state_file, force=True))
            self.assertGreater(sp2.sizes()[0], sp2.sizes()[1])

            self.assertTrue(load_bool_pref("missing_pref", True, path=state_file))
            self.assertTrue(save_bool_pref("missing_pref", False, path=state_file, force=True))
            self.assertFalse(load_bool_pref("missing_pref", True, path=state_file))

            cw, ch = clamp_size_to_screen(99999, 99999, w)
            self.assertLess(cw, 99999)
            self.assertLess(ch, 99999)

            for raw in ('"12"', '[1e999, 200]', '[999999999999999, 45]'):
                state_file.write_text('{"geo:demo_win":{"w":1e999,"h":200},"split:demo_split":' + raw + '}',
                                      encoding="utf-8")
                self.assertFalse(restore_widget_geometry("demo_win", w2, path=state_file, force=True))
                self.assertFalse(restore_splitter_sizes("demo_split", sp2, path=state_file, force=True))

    def test_fluent_dialog_chrome_and_native_dialog_qss_track_theme(self):
        dlg = self._track(QDialog())
        apply_fluent_dialog_chrome(dlg, default_size=(500, 320), min_size=(360, 240))
        self.assertIn("Segoe UI", dlg.styleSheet())

        orig_theme = cfg.themeMode.value
        try:
            setTheme(Theme.DARK)
            dark_qss = dlg.styleSheet()
            native_dark = build_native_dialog_qss()
            setTheme(Theme.LIGHT)
            light_qss = dlg.styleSheet()
            native_light = build_native_dialog_qss()
            self.assertNotEqual(dark_qss, light_qss)
            self.assertIn("QMessageBox", native_dark)
            self.assertIn("QInputDialog", native_light)
            self.assertNotEqual(native_dark, native_light)
            self.assertIn(FONT_STYLE.strip().splitlines()[0], light_qss)
        finally:
            setTheme(orig_theme)

    def test_waveform_timeline_paint_and_keyboard_retiming(self):
        from app.components.waveform_timeline import WaveformTimelineWidget

        wf = self._track(WaveformTimelineWidget())
        wf.resize(360, 64)
        wf._peaks = [0.2, 0.8, 0.5, 0.9, 0.3, 0.4]
        wf._window_start_ms = 0
        wf._window_end_ms = 4000
        wf._cue_start_ms = 1000
        wf._cue_end_ms = 2500
        wf._min_start_ms = 0
        wf._max_end_ms = 4000

        orig_theme = cfg.themeMode.value
        try:
            for theme in (Theme.LIGHT, Theme.DARK):
                setTheme(theme)
                pix = QPixmap(wf.size())
                wf.render(pix)
                self.assertFalse(pix.isNull())
        finally:
            setTheme(orig_theme)

        emitted = []
        wf.timing_changed.connect(lambda s, e: emitted.append((s, e)))

        # Default active handle is "start"; Right nudges +50ms
        wf.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
        self.assertEqual(emitted[-1], (1050, 2500))

        # Tab switches active handle to "end"; Shift+Left nudges -200ms
        host = self._track(QWidget())
        layout = QVBoxLayout(host)
        layout.addWidget(wf)
        layout.addWidget(QLineEdit())
        host.show()
        wf.setFocus()
        QApplication.processEvents()
        QApplication.sendEvent(wf, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier))
        self.assertEqual(wf._active_handle, "end")
        wf.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Left, Qt.ShiftModifier))
        self.assertEqual(emitted[-1], (1050, 2300))

    def test_subtitle_find_dialog_prev_replace_case_and_regex(self):
        from app.components.subtitle_edit_controls import SubtitleFindDialog
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        page = self._track(SubtitleReviewInterface())
        page.model.update_all(_sample_asr().to_json())
        page.model.setData(page.model.index(0, 3), "Hello world")
        page.model.setData(page.model.index(1, 3), "hello Tokyo")
        page.model.setData(page.model.index(2, 3), "HELLO thanks")

        dlg = self._track(SubtitleFindDialog(page))
        dlg.scope.setCurrentIndex(2)  # 仅译文
        dlg.find_text.setText("hello")
        dlg.find_next()
        self.assertEqual(page.subtitle_table.currentIndex().row(), 0)
        dlg.find_next()
        self.assertEqual(page.subtitle_table.currentIndex().row(), 1)
        dlg.find_prev()
        self.assertEqual(page.subtitle_table.currentIndex().row(), 0)

        # Case-sensitive search skips row 0 ("Hello") and hits row 1 ("hello")
        dlg.case_sensitive_checkbox.setChecked(True)
        dlg.find_next()
        self.assertEqual(page.subtitle_table.currentIndex().row(), 1)

        # Replace current modifies only row 1
        dlg.replace_text.setText("hi")
        dlg.replace_current()
        self.assertEqual(page.model._data["2"]["translated_subtitle"], "hi Tokyo")
        self.assertEqual(page.model._data["1"]["translated_subtitle"], "Hello world")

        # Invalid regex shows clean feedback without raising
        dlg.regex_checkbox.setChecked(True)
        dlg.find_text.setText("[unclosed")
        dlg.find_next()
        self.assertIn("正则表达式无效", dlg.feedback.text())

        dlg.case_sensitive_checkbox.setChecked(False)
        dlg.find_text.setText(r"hello (\w+)")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            dlg.replace_text.setText(r"\g<unknown>")
            dlg.replace_current()
            self.assertIn("替换模板无效", dlg.feedback.text())
            dlg.replace_all()
            self.assertIn("替换模板无效", dlg.feedback.text())
            self.assertEqual(page.model._data["1"]["translated_subtitle"], "Hello world")
            dlg.replace_text.setText(r"你好 \1")
            dlg.replace_all()
            self.assertEqual(page.model._data["1"]["translated_subtitle"], "你好 world")
            self.assertEqual(page.model._data["3"]["translated_subtitle"], "你好 thanks")
            self.assertTrue(page.edit_service.undo_last_edit())
            self.assertEqual(page.model._data["3"]["translated_subtitle"], "HELLO thanks")
            self.assertTrue(page.edit_service.redo_last_edit())
            dlg.regex_checkbox.setChecked(False)
            dlg.find_text.setText("你好")
            dlg.replace_text.setText(r"C:\test")
            dlg.replace_all()
            self.assertEqual(page.model._data["3"]["translated_subtitle"], r"C:\test thanks")

    def test_gap_review_dialog_apply_gating_and_bulk_selection(self):
        from app.components.gap_review_dialog import GapReviewDialog
        from app.core.bk_asr.gap_verifier import TIER_AGREED, TIER_DISPUTED

        with patch("app.components.gap_review_dialog.GapReviewThread.start"):
            dlg = self._track(GapReviewDialog("dummy.wav", _sample_asr(), MagicMock(), None))
            self.assertEqual(dlg.close_button.text(), "取消扫描")
            self.assertFalse(dlg.apply.isEnabled())
            self.assertFalse(dlg.apply_and_translate.isEnabled())

            seg1 = ASRDataSeg("なるほど", 500, 1100)
            seg1.whisper_text = "なるほど"
            seg1.qwen_text = "なるほど"
            seg1.review_reason = "两模型读音相符"
            seg1.tier = TIER_AGREED
            seg1.signals = {}
            seg2 = ASRDataSeg("そうですか", 1200, 1550)
            seg2.whisper_text = "そうですか"
            seg2.qwen_text = "そうかな"
            seg2.review_reason = "两模型存在差异"
            seg2.tier = TIER_DISPUTED
            seg2.signals = {}
            dlg._show_rows([seg1, seg2])
            self.assertEqual(dlg.close_button.text(), "关闭")
            # Initially unchecked or agreed-checked; toggle all checks both then unchecks both
            dlg._toggle_all_visible()
            if dlg._checked_valid_count() == 0:
                dlg._toggle_all_visible()
            self.assertEqual(dlg._checked_valid_count(), 2)
            self.assertTrue(dlg.apply.isEnabled())
            self.assertTrue(dlg.apply_and_translate.isEnabled())

            dlg._toggle_all_visible()
            self.assertEqual(dlg._checked_valid_count(), 0)
            self.assertFalse(dlg.apply.isEnabled())
            self.assertFalse(dlg.apply_and_translate.isEnabled())

            # Select agreed selects only the agreed row
            dlg._select_agreed_rows()
            self.assertEqual(dlg._checked_valid_count(), 1)
            self.assertTrue(dlg.apply.isEnabled())

    def test_log_interface_placeholder_copy_guard_error_nav_and_wrap(self):
        from app.view.log_interface import LogInterface

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            page = self._track(LogInterface(log_dir=log_dir))
            self.assertTrue(page._showing_placeholder)
            self.assertFalse(page.copy_view_btn.isEnabled())

            mock_cb = MagicMock()
            with patch("app.view.log_interface.QApplication.clipboard", return_value=mock_cb):
                page.copy_current_view()
                mock_cb.setText.assert_not_called()

            log_file = log_dir / "app.log"
            log_file.write_text(
                "2026-01-01 10:00:00 - mod - INFO - started\n"
                "2026-01-01 10:00:01 - mod - ERROR - first failure\n"
                "2026-01-01 10:00:02 - mod - INFO - middle\n"
                "2026-01-01 10:00:03 - mod - ERROR - second failure\n",
                encoding="utf-8",
            )
            page._refresh_file_list()
            page.update_log(force_reload=True)
            self.assertFalse(page._showing_placeholder)
            self.assertTrue(page.copy_view_btn.isEnabled())
            self.assertEqual(len(page._error_block_numbers), 2)

            page.jump_next_error()
            self.assertIn("1/2", page.jump_error_btn.text())
            page.jump_next_error()
            self.assertIn("2/2", page.jump_error_btn.text())
            page.jump_prev_error()
            self.assertIn("1/2", page.jump_error_btn.text())

            page.wrap_btn.setChecked(False)
            self.assertEqual(page.log_text.lineWrapMode(), page.log_text.NoWrap)
            page.wrap_btn.setChecked(True)
            self.assertEqual(page.log_text.lineWrapMode(), page.log_text.WidgetWidth)

    def test_setting_interface_search_filter_and_dependencies(self):
        from app.view.setting_interface import SettingInterface

        page = self._track(SettingInterface())
        self.assertFalse(page.subtitleOptimizeAdvancedCard.isExpand)

        # Searching for a nested card expands its CollapsibleGroupCard
        page.search_input.setText("拟声词免译")
        self.assertTrue(page.subtitleOptimizeAdvancedCard.isExpand)
        self.assertFalse(page.subtitleOptimizeAdvancedCard.isHidden())
        self.assertFalse(page.translateGroup.isHidden())
        self.assertTrue(page.aboutGroup.isHidden())

        # Clearing restores previous collapsed state and group visibility
        page.search_input.setText("")
        self.assertFalse(page.subtitleOptimizeAdvancedCard.isExpand)
        self.assertFalse(page.aboutGroup.isHidden())

        # Soft subtitle disables needVideoCard with clear hint
        cfg.set(cfg.soft_subtitle, True, save=False)
        page._sync_synthesis_dependencies()
        self.assertFalse(page.needVideoCard.isEnabled())
        cfg.set(cfg.soft_subtitle, False, save=False)
        page._sync_synthesis_dependencies()
        self.assertTrue(page.needVideoCard.isEnabled())

        # Web research summary updates dynamically
        cfg.set(cfg.web_research_enabled, True, save=False)
        cfg.set(cfg.web_search_provider, "tavily", save=False)
        page._refresh_web_research_summary()
        self.assertIn("自动调查开", page.webResearchCard.contentLabel.text())
        self.assertIn("Tavily", page.webResearchCard.contentLabel.text())

    def test_subtitle_style_interface_layout_dimming_font_filter_and_name_dialog(self):
        from app.view.subtitle_style_interface import StyleNameDialog, SubtitleStyleInterface

        with patch("app.view.subtitle_style_interface.PreviewThread.start"):
            page = self._track(SubtitleStyleInterface())

            page.layoutCard.comboBox.setCurrentText("仅译文")
            page._sync_layout_dependencies()
            self.assertFalse(page.subGroup.isEnabled())
            self.assertFalse(page.verticalSpacingCard.isEnabled())

            page.layoutCard.comboBox.setCurrentText("译文在上")
            page._sync_layout_dependencies()
            self.assertTrue(page.subGroup.isEnabled())
            self.assertTrue(page.verticalSpacingCard.isEnabled())

            total_fonts = len(page._all_font_families)
            if total_fonts > 2:
                sample_font = page._all_font_families[0]
                page.fontFilterInput.setText(sample_font[:4])
                self.assertLessEqual(page.mainFontCard.comboBox.count(), total_fonts)
                self.assertGreaterEqual(page.mainFontCard.comboBox.count(), 1)
                page.fontFilterInput.setText("")
                self.assertEqual(page.mainFontCard.comboBox.count(), total_fonts)

            name_dlg = self._track(StyleNameDialog(page))
            self.assertFalse(name_dlg.yesButton.isEnabled())
            name_dlg.nameLineEdit.setText("default")
            self.assertFalse(name_dlg.yesButton.isEnabled())
            self.assertFalse(name_dlg.validationLabel.isHidden())
            name_dlg.nameLineEdit.setText("bad/name")
            self.assertFalse(name_dlg.yesButton.isEnabled())
            name_dlg.nameLineEdit.setText("custom_clean_style_xyz")
            self.assertTrue(name_dlg.yesButton.isEnabled())
            self.assertTrue(name_dlg.validationLabel.isHidden())

    def test_batch_process_interface_empty_state_summary_and_quota_parity(self):
        from app.view.batch_process_interface import BatchProcessInterface

        self.enterContext(patch.object(BatchProcessInterface, "_load_queue"))
        self.enterContext(patch.object(BatchProcessInterface, "_save_queue"))
        page = self._track(BatchProcessInterface())
        self.assertFalse(page.empty_state.isHidden())
        self.assertTrue(page.queue_summary_label.isHidden())
        self.assertFalse(page.start_all_btn.isEnabled())
        self.assertFalse(page.retry_failed_btn.isEnabled())
        self.assertFalse(page.clear_btn.isEnabled())
        self.assertTrue(page.quota_notice.isHidden())
        self.assertTrue(page.quota_banner.isHidden())

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "ep01.mp4"
            f.write_bytes(b"fake")
            page.add_files([str(f)])
            self.assertTrue(page.empty_state.isHidden())
            self.assertFalse(page.queue_summary_label.isHidden())
            self.assertIn("共 1 项", page.queue_summary_label.text())
            self.assertTrue(page.start_all_btn.isEnabled())
            self.assertTrue(page.clear_btn.isEnabled())
            table = page.task_table
            table.setCurrentCell(0, 0)
            table.clearSelection()
            with patch.object(page, "cancel_task") as cancel:
                key = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier)
                page.eventFilter(table, key)
                table.selectRow(0)
                page.eventFilter(table, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Delete, Qt.NoModifier, "", True))
                cancel.assert_not_called()
                page.eventFilter(table, key)
                cancel.assert_called_once_with(str(f))

    def test_flow_layout_tight_and_review_error_bar_and_compact_priority_col(self):
        from app.view.asr_review_interface import ASRReviewInterface
        from app.view.subtitle_interface import SubtitleInterface
        from app.view.subtitle_review_interface import SubtitleReviewInterface

        rev = self._track(SubtitleReviewInterface())
        for container in (
            rev.command_bar,
            rev.filter_bar,
            rev.batch_actions_widget,
            rev.detail_actions_widget,
        ):
            lay = container.layout()
            self.assertIsInstance(lay, FlowLayout)
            self.assertTrue(lay.isTight)

        self.assertTrue(rev.bottom_error_bar.isHidden())
        rev._set_persistent_error("示例错误", "detail")
        self.assertFalse(rev.bottom_error_bar.isHidden())
        rev._clear_persistent_error()
        self.assertTrue(rev.bottom_error_bar.isHidden())

        rev.resize(680, 640)
        rev.sync_compact_layout()
        self.assertTrue(rev._compact_review)
        self.assertFalse(rev.queue_table.isColumnHidden(0))
        self.assertEqual(rev.queue_table.columnWidth(0), 56)

        asr = self._track(ASRReviewInterface())
        self.assertIsInstance(asr.action_bar.layout(), FlowLayout)
        self.assertTrue(asr.action_bar.layout().isTight)
        asr.suggested_review_tile.clicked.emit()
        self.assertEqual(asr._tile_filter, "suggested")
        asr.suggested_review_tile.clicked.emit()
        self.assertEqual(asr._tile_filter, "all")

        sub = self._track(SubtitleInterface())
        self.assertIsInstance(sub.review_bar.layout(), FlowLayout)
        self.assertTrue(sub.review_bar.layout().isTight)

    def test_task_creation_return_pressed_and_prompt_badge(self):
        from app.view.task_creation_interface import TaskCreationInterface

        page = self._track(TaskCreationInterface())
        with patch.object(page, "on_start_clicked") as mock_start:
            page.search_input.setText("   ")
            page.search_input.returnPressed.emit()
            mock_start.assert_not_called()

            page.search_input.setText("https://example.com/video")
            page.search_input.returnPressed.emit()
            mock_start.assert_called_once()

        cfg.set(cfg.custom_prompt_text, "人名统一用简体", save=False)
        page._refresh_preset_bar()
        self.assertIn("提示词", page.translate_quick_button.text())

    def test_batch_relisten_scope_search_and_row_retranscribe_gloss_col_visibility(self):
        from app.components.row_retranscribe_dialog import (
            BatchRelistenScopeDialog,
            RELISTEN_BUCKET_ASR,
            RelistenCandidateRow,
            RowRetranscribeDialog,
        )
        from app.core.bk_asr.row_retranscriber import RowRetranscribeResult

        candidates = [
            RelistenCandidateRow(
                row_index=0, row_key="1", start_ms=0, end_ms=1200,
                original_text="こんにちは",
                category_priorities={RELISTEN_BUCKET_ASR: "high"},
                category_details={RELISTEN_BUCKET_ASR: ("ASR 疑似错字", "识别差异")},
            ),
            RelistenCandidateRow(
                row_index=1, row_key="2", start_ms=1300, end_ms=2500,
                original_text="さようなら",
                category_priorities={RELISTEN_BUCKET_ASR: "high"},
                category_details={RELISTEN_BUCKET_ASR: ("ASR 疑似错字", "识别差异")},
            ),
        ]
        scope_dlg = self._track(BatchRelistenScopeDialog(candidates))
        self.assertEqual(scope_dlg.table.rowCount(), 2)
        scope_dlg.search_input.setText("さようなら")
        self.assertEqual(scope_dlg.table.rowCount(), 1)
        self.assertTrue(scope_dlg.empty_label.isHidden())
        scope_dlg.search_input.setText("不存在的关键词")
        self.assertEqual(scope_dlg.table.rowCount(), 0)
        self.assertFalse(scope_dlg.empty_label.isHidden())

        with patch.object(RowRetranscribeDialog, "_start_worker"):
            dlg = self._track(
                RowRetranscribeDialog(
                    "dummy.wav",
                    [(0, "1", 0, 1200, "こんにちは")],
                    None,
                    auto_chinese_gloss=False,
                )
            )
            dlg._render_results([
                RowRetranscribeResult(
                    row_index=0, row_key="1", start_ms=0, end_ms=1200,
                    current_text="こんにちは", qwen_text="こんにちは",
                )
            ])
            self.assertTrue(dlg.table.isColumnHidden(6))


if __name__ == "__main__":
    unittest.main()

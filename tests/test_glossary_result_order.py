"""Exercise real Qt delivery with an offline response and a temporary project."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtGui import QKeyEvent
from PyQt5.QtWidgets import QLineEdit
from app.components.glossary_workbench import AutoGlossaryExtractThread, GlossaryEntry, GlossaryWorkbenchWidget
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
from app.core.subtitle_workspace import SubtitleWorkspace


class GlossaryResultOrderTests(IsolatedQtTestCase):
    delete_widgets = True

    def setUp(self):
        super().setUp()
        self.enterContext(patch("app.components.glossary_workbench.InfoBar"))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.srt"
        self.path.write_text("1\n00:00:00,000 --> 00:00:01,000\n東京へ\n", encoding="utf-8")
        workspace = SubtitleWorkspace(model=SubtitleTableModel(""))
        page = self.page = GlossaryWorkbenchWidget(workspace=workspace)
        self._widgets.append(page)
        page.setAttribute(Qt.WA_DontShowOnScreen)
        workspace.project_service.load_subtitle_project(str(self.path), restore_reviewed=False)
        page.resize(1100, 720)
        page.show()
        self.app.processEvents()
        page._glossary_entries = [GlossaryEntry("横浜", "OLD", status="user_verified")]
        page.refresh_stats_only()

    def run_case(self, *, cancel=False, finish_before_cancel=False, commit_first=False):
        page = self.page
        release = threading.Event()
        emitted = threading.Event()
        finish = threading.Event()

        def run(worker):
            if release.wait(5):
                worker.extracted.emit([("東京", "东京", "地名")], "ok", "fp")
                emitted.set()
                finish.wait(5)

        with patch.object(AutoGlossaryExtractThread, "run", run):
            page.extract_terms_now()
            worker = page._extract_thread
            try:
                if not cancel:
                    table = page.glossary_table
                    table.setCurrentCell(0, 2)
                    table.editItem(table.item(0, 2))
                    editor = next(e for e in table.viewport().findChildren(
                        QLineEdit, options=Qt.FindDirectChildrenOnly
                    ) if not e.isHidden())
                    editor.setText("MANUAL")
                    if commit_first:
                        page.commit_rule_editor()
                release.set()
                self.assertTrue(emitted.wait(5))
                if cancel:
                    # The worker has emitted. The GUI event loop has not processed the result yet.
                    if finish_before_cancel:
                        finish.set()
                        self.assertTrue(worker.wait(5000))
                        self.assertFalse(worker.isRunning())
                    else:
                        self.assertTrue(worker.isRunning())
                    page._cancel_extraction()
                    self.assertTrue(worker.cancel_token.event.is_set())
                self.app.processEvents()
                if not cancel and page._editing_rule():
                    for event_type in (QEvent.KeyPress, QEvent.KeyRelease):
                        self.app.sendEvent(editor, QKeyEvent(event_type, Qt.Key_Return, Qt.NoModifier))
                    self.app.processEvents()
            finally:
                release.set()
                finish.set()
                self.assertTrue(worker.wait(5000))
                self.app.processEvents()

        self.assertIsNone(page._extract_thread)
        self.assertTrue(page.save_changes(prompt_retranslate=False))
        saved, _ = ProjectTranslationContext.load(str(self.path))
        return {entry.source: entry.target for entry in saved.glossary_for_language(page._current_language)}

    def test_already_committed_edit_is_retained(self):
        self.assertEqual(self.run_case(commit_first=True), {"横浜": "MANUAL", "東京": "东京"})

    def test_active_editor_survives_extraction_result(self):
        self.assertEqual(self.run_case(), {"横浜": "MANUAL", "東京": "东京"})

    def test_cancel_after_emit_before_gui_delivery_drops_result(self):
        self.assertEqual(self.run_case(cancel=True), {"横浜": "OLD"})

    def test_cancel_after_thread_exit_still_drops_undelivered_result(self):
        self.assertEqual(self.run_case(cancel=True, finish_before_cancel=True), {"横浜": "OLD"})


if __name__ == "__main__":
    unittest.main()

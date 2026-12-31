"""Offline checks for asynchronous glossary updates and table refresh."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLineEdit

from app.components.glossary_workbench import (
    AutoGlossaryExtractThread, DoNotTranslateEntry, GlossaryEntry, GlossaryWorkbenchWidget,
)
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.subtitle_processor.translation_context import ProjectTranslationContext
from app.core.subtitle_workspace import SubtitleWorkspace


class GlossaryRefreshTests(IsolatedQtTestCase):
    delete_widgets = True

    def show_page(self, page):
        self._widgets.append(page)
        page.setAttribute(Qt.WA_DontShowOnScreen)
        page.resize(1100, 720)
        page.show()
        self.app.processEvents()

    def glossary(self):
        self.enterContext(patch("app.components.glossary_workbench.InfoBar"))
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "demo.srt"
        self.path.write_text("1\n00:00:00,000 --> 00:00:02,000\n東京の横浜へ\n", encoding="utf-8")
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        page = GlossaryWorkbenchWidget(workspace=ws)
        ws.project_service.load_subtitle_project(str(self.path), restore_reviewed=False)
        self.show_page(page)
        page.glossary_enable_check.setChecked(True)
        page.auto_glossary_check.setChecked(True)
        page._glossary_entries = [GlossaryEntry("横浜", "OLD", status="user_verified")]
        page.refresh_stats_only()
        self.assertTrue(page.save_changes(prompt_retranslate=False))
        self.app.processEvents()
        return page

    def type_target(self, page, row=0):
        table = page.glossary_table
        table.setCurrentCell(row, 2)
        table.scrollTo(table.currentIndex())
        table.editItem(table.item(row, 2))
        self.app.processEvents()
        editor = next(e for e in table.viewport().findChildren(
            QLineEdit, options=Qt.FindDirectChildrenOnly) if not e.isHidden())
        editor.setText("MANUAL")
        self.assertTrue(page._editing_rule())

    def save_and_read(self, page):
        self.assertTrue(page.save_changes(prompt_retranslate=False))
        ctx, _ = ProjectTranslationContext.load(str(self.path))
        return {e.source: e.target for e in ctx.glossary_for_language(page._current_language)}

    def test_external_auto_update_preserves_open_editor(self):
        page = self.glossary()
        self.type_target(page)
        ctx, added = ProjectTranslationContext.merge_auto_glossary_on_disk(
            str(self.path), None, page._current_language, [("東京", "东京", "地名")])
        self.assertEqual(added, 1)
        page.workspace.active_project_context = ctx
        page.workspace.project_context_updated.emit(ctx)
        self.app.processEvents()
        self.assertEqual(self.save_and_read(page), {"横浜": "MANUAL", "東京": "东京"})

    def test_control_manual_extraction_preserves_open_editor(self):
        page = self.glossary()
        with patch.object(AutoGlossaryExtractThread, "start", lambda worker: None):
            page.extract_terms_now()
            worker = page._extract_thread
            self.type_target(page)
            worker.extracted.emit([("東京", "东京", "地名")], "ok", "fp")
            worker.finished.emit()
        self.assertEqual(self.save_and_read(page), {"横浜": "MANUAL", "東京": "东京"})

    def test_obsolete_extraction_does_not_add_removed_term(self):
        page = self.glossary()
        with patch.object(AutoGlossaryExtractThread, "start", lambda worker: None):
            page.extract_terms_now()
            worker = page._extract_thread
            model = page.workspace.model
            self.assertTrue(model.setData(model.index(0, 2), "新宿で会いましょう", Qt.EditRole))
            self.assertNotEqual(worker.texts, page._research_texts())
            worker.extracted.emit([("東京", "东京", "地名")], "ok", "fp")
            worker.finished.emit()
        self.assertNotIn("東京", self.save_and_read(page))

    def test_translation_only_edit_keeps_extraction_valid(self):
        page = self.glossary()
        with patch.object(AutoGlossaryExtractThread, "start", lambda worker: None):
            page.extract_terms_now()
            worker = page._extract_thread
            model = page.workspace.model
            self.assertTrue(model.setData(model.index(0, 3), "仅修改译文", Qt.EditRole))
            worker.extracted.emit([("東京", "东京", "地名")], "ok", "fp")
            worker.finished.emit()
        self.assertIn("東京", self.save_and_read(page))

    def test_dnt_refresh_preserves_query_and_updates_only_changed_controls(self):
        page = self.glossary()
        page.pivot.setCurrentItem("dnt")
        page._dnt_entries = [DoNotTranslateEntry(pattern=text) for text in ("A1", "A2", "B3")]
        page.refresh_stats_only()
        self.app.processEvents()
        table = page.dnt_table
        table.queue_search("A")
        table.flush_search()
        table.setCurrentCell(1, 1)
        first = table.cellWidget(0, 0)
        table.item(1, 1).setText("A4")
        page.refresh_stats_only()
        self.assertEqual(table.rowCount(), 2)
        self.assertEqual(table.currentIndex().row(), 1)
        self.assertIs(table.cellWidget(0, 0), first)
        self.assertEqual(page._dnt_entries[1].pattern, "A4")
        table.item(1, 1).setText("B4")
        page.refresh_stats_only()
        self.assertEqual(table.rowCount(), 1)
        self.assertEqual(table.item(0, 1).text(), "A1")

    def test_stats_refresh_keeps_current_cell(self):
        page = self.glossary()
        page._glossary_entries = [GlossaryEntry(f"用語{i}", f"译名{i}") for i in range(1000)]
        page.refresh_stats_only()
        self.app.processEvents()
        table = page.glossary_table
        self.type_target(page, 769)
        page.commit_rule_editor()
        inserts = []
        table.source.rowsInserted.connect(lambda _, a, b: inserts.append(b - a + 1))
        page.refresh_stats_only()
        self.assertEqual(page._glossary_entries[769].target, "MANUAL")
        self.assertEqual(inserts, [])
        self.assertEqual((table.currentIndex().row(), table.currentIndex().column()), (769, 2))
        table.queue_search("MANUAL")
        table.flush_search()
        self.assertEqual(table.rowCount(), 1)
        self.assertEqual(table.item(0, 1).text(), "用語769")

from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase, application
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLineEdit
from qfluentwidgets import CheckBox

from app.components.glossary_workbench import DoNotTranslateEntry, GlossaryEntry, GlossaryWorkbenchWidget


class GlossaryTableTests(IsolatedQtTestCase):
    def setUp(self):
        super().setUp()
        self.page = page = GlossaryWorkbenchWidget()
        self._widgets.append(page)
        page.setAttribute(Qt.WA_DontShowOnScreen)
        page.resize(1100, 720)
        page.show()
        application.processEvents()
        self.table = page.glossary_table
        page._glossary_entries = [GlossaryEntry(f"ABC{i:04d}", f"译名{i}") for i in range(1000)]

    def test_controls_are_bounded_by_viewport_and_search_reuses_matching_rows(self):
        page, table = self.page, self.table
        with patch.object(table, "setCellWidget", wraps=table.setCellWidget) as create:
            page.refresh_stats_only()
            application.processEvents()
            self.assertEqual(table.rowCount(), 1000)
            visible = table.viewport().height() // table.rowHeight(0) + 2
            self.assertGreater(create.call_count, 0)
            self.assertLessEqual(create.call_count, visible * 5)
            create.reset_mock()
            for query in ("A", "AB", "ABC"):
                page.glossary_search.setText(query)
            self.assertTrue(table._search_timer.isActive())
            table.flush_search()
            create.assert_not_called()
            page.glossary_search.setText("ABC0999")
            table.flush_search()
            self.assertEqual(table.rowCount(), 1)
            self.assertEqual(table.item(0, 1).text(), "ABC0999")
            self.assertIsNotNone(table.cellWidget(0, 5))
            self.assertLessEqual(create.call_count, 5)
            page.glossary_search.clear()
            table.flush_search()
            table.scrollToBottom()
            application.processEvents()
            self.assertIsNotNone(table.cellWidget(999, 5))
            self.assertIsNone(table.cellWidget(0, 5))

    def test_filtered_edits_and_stale_controls_follow_identity(self):
        page, table = self.page, self.table
        page.glossary_search.setText("ABC0001")
        page.refresh_stats_only()
        entries = page._glossary_entries
        target = entries[1]
        checkbox = table.cellWidget(0, 0).findChild(CheckBox)
        entries.pop(0)
        checkbox.setChecked(False)
        self.assertFalse(target.enabled)
        self.assertTrue(entries[1].enabled)
        table.item(0, 2).setText("新译名")
        self.assertEqual(target.target, "新译名")
        entries[0] = GlossaryEntry(target.source, target.target, enabled=False)
        checkbox.setChecked(True)
        self.assertFalse(entries[0].enabled)

    def test_reordered_duplicate_dnt_rules_keep_distinct_bindings(self):
        page, table = self.page, self.page.dnt_table
        page._dnt_entries = [DoNotTranslateEntry(pattern="ABC") for _ in range(2)]
        page._render_dnt_table()
        page._dnt_entries.reverse()
        table.item(0, 1).setText("edited")
        self.assertEqual([rule.pattern for rule in page._dnt_entries], ["ABC", "edited"])

    def test_inline_editor_commits_before_save_filter_switch_and_dnt_search(self):
        page = self.page
        page._glossary_entries = []
        page.refresh_stats_only()
        page._add_empty_glossary_row()
        application.processEvents()
        editors = [e for e in page.glossary_table.viewport().findChildren(QLineEdit) if not e.isHidden()]
        self.assertEqual(len(editors), 1)
        editors[0].setText("桐谷和人")
        with (
            patch("app.components.glossary_workbench.InfoBar"),
            patch("app.components.glossary_workbench.save_default_context") as persist,
        ):
            self.assertTrue(page.save_changes(prompt_retranslate=False))
        persist.assert_called_once()
        saved = persist.call_args.args[0].glossary_for_language(page._current_language)
        self.assertEqual([e.source for e in saved], ["桐谷和人"])
        self.assertEqual([e.source for e in page._glossary_entries], ["桐谷和人"])

        # Editing target inline then clicking a filter pill must also preserve the edit
        page.glossary_table.editItem(page.glossary_table.item(0, 2))
        application.processEvents()
        editors = [e for e in page.glossary_table.viewport().findChildren(QLineEdit) if not e.isHidden()]
        self.assertEqual(len(editors), 1)
        editors[0].setText("桐人")
        page._set_glossary_filter("verified")
        self.assertEqual(page._glossary_entries[0].target, "桐人")

        # DNT table search role filters pattern and note cleanly
        page._dnt_entries = [
            DoNotTranslateEntry(pattern="Project SEKAI", note="音游"),
            DoNotTranslateEntry(pattern="U.S.A.", note="缩写"),
        ]
        page._render_dnt_table()
        page.dnt_table.queue_search("音游")
        page.dnt_table.flush_search()
        self.assertEqual(page.dnt_table.rowCount(), 1)
        self.assertEqual(page.dnt_table.item(0, 1).text(), "Project SEKAI")

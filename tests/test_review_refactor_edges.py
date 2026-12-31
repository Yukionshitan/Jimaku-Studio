"""Queue reuse across delivery filters and interrupted Agent exports."""
from dataclasses import replace
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import Qt

from app.components.review_delivery_filters import DELIVERY_FILTERS
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.view.subtitle_review_interface import SubtitleReviewInterface


class ReviewSnapshotTests(IsolatedQtTestCase):
    delete_widgets = True

    def show_page(self, page):
        self._widgets.append(page)
        page.setAttribute(Qt.WA_DontShowOnScreen)
        page.resize(1100, 720)
        page.show()
        self.app.processEvents()

    def review_page(self):
        page = SubtitleReviewInterface()
        page.set_tab_active(True)
        self.show_page(page)
        page.model.update_all(ASRData([
            ASRDataSeg(f"テスト第{i}行です", i * 500, i * 500 + 550,
                       "测试字幕" if i % 2 else "", segment_id=f"id{i}") for i in range(20)
        ]).to_json())
        page.model._data["1"]["translation_note"] = "已拦截高风险校正"
        page._refresh_queue()
        return page

    def test_editable_rows_reject_stale_ids_and_unbound_text(self):
        page = self.review_page()
        service = page.review_service
        item = next(i for i in page._all_items if i.item_id == "tr-note:id0")
        unbound = replace(item, segment_id="")
        stale_id = replace(item, segment_id="other")
        stale_text = replace(unbound, official_text="旧字幕")
        self.assertEqual(service.editable_rows_from_items([item, unbound, item]), [0])
        self.assertIsNotNone(service.editable_item_row(unbound))
        self.assertEqual(service.editable_rows_from_items([stale_id, stale_text]), [])

    def export_build_counts(self, scopes):
        page = self.review_page()
        counts = {}
        for scope in scopes:
            page._review_scope = scope
            for mode in ("all", *DELIVERY_FILTERS):
                page._set_queue_filter(mode)
                page._queue_refresh_pending = True
                with (patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=object()),
                      patch.object(page.review_service, "build_queue", wraps=page.review_service.build_queue) as build):
                    options = page._prepare_agent_export(semantic_only=True)
                    self.assertIn("tr-note:id0", options["selected_item_ids"])
                    self.assertFalse(any(i.source == "manual" for i in options["all_items"]))
                    self.assertFalse(any(i.review_with_audio for i in page._all_items))
                    counts[scope, mode] = build.call_count
        return counts

    def test_control_all_scope_single_build(self):
        self.assertEqual(set(self.export_build_counts(["all"]).values()), {1})

    def test_scoped_delivery_filters_use_one_snapshot(self):
        counts = self.export_build_counts(["source", "translation"])
        self.assertEqual(set(counts.values()), {1}, str(counts))

    def test_scoped_delivery_edit_reuses_snapshot_without_export_audio_flags(self):
        page = self.review_page()
        page._review_scope = "translation"
        page._set_queue_filter("delivery_translation")
        with patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=object()):
            options = page._prepare_agent_export(semantic_only=True)
        self.assertTrue(any(it.review_with_audio for it in options["all_items"]))
        page._queue_index.shadow = False
        with patch.object(page.review_service, "build_queue", wraps=page.review_service.build_queue) as build:
            self.assertTrue(page.model.setData(page.model.index(10, 3), "已补翻", Qt.EditRole))
            build.assert_not_called()
        self.assertFalse(any(it.review_with_audio for it in page._all_items))
        self.assertFalse(any(it.row_index == 10 for it in page._visible_items))
        self.assertEqual(page._all_items, page.review_service.build_queue(scope="translation"))

    def test_snapshot_cannot_enable_incremental_edits_with_cross_row_evidence(self):
        page = self.review_page()
        page.model._data["1"]["corrected_text"] = "訂正"
        with patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=object()):
            page._prepare_agent_export(semantic_only=True)
        with patch.object(page.review_service, "build_queue", wraps=page.review_service.build_queue) as build:
            self.assertTrue(page.model.setData(page.model.index(10, 3), "新译文", Qt.EditRole))
            build.assert_called_once_with(scope="all")
        self.assertEqual(page._all_items, page.review_service.build_queue(scope="all"))

    def test_failed_export_keeps_incremental_index(self):
        page = self.review_page()
        with (patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=None),
              patch("app.view.subtitle_review_interface.InfoBar")):
            page.export_agent_review_pack(semantic_only=True)
        page._queue_index.shadow = False
        with patch.object(page.review_service, "build_queue", wraps=page.review_service.build_queue) as build:
            self.assertTrue(page.model.setData(page.model.index(10, 3), "新译文", Qt.EditRole))
            build.assert_not_called()
        self.assertEqual(page._all_items, page.review_service.build_queue(scope="all"))

from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import Qt

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor import review_queue
from app.view.subtitle_review_interface import SubtitleReviewInterface


class ReviewQueueIndexTests(IsolatedQtTestCase):
    def setUp(self):
        super().setUp()
        self.page = page = SubtitleReviewInterface()
        self._widgets.append(page)
        page.set_tab_active(True)
        page.model.update_all(ASRData([
            ASRDataSeg(f"テスト第{i}行です", i * 500, i * 500 + 550,
                       "测试字幕" if i % 2 else "", segment_id=f"id{i}")
            for i in range(10)
        ]).to_json())

    def test_neighbor_updates_and_track_transitions_match_full_rebuild(self):
        page = self.page
        index = page._queue_index
        index.shadow = True
        with patch("app.application.review_queue_index.build_review_queue",
                   wraps=review_queue.build_review_queue) as partial:
            for scope in ("all", "source", "translation"):
                index.refresh(scope)
                for i, row in enumerate(page.model._data.values()):
                    row.update(original_subtitle="そうだそうだそうだそうだそうだ", translated_subtitle="",
                               start_time=100 * i, end_time=100 * i + 150)
                    actual, _ = index.refresh(scope, (i, i))
                    self.assertEqual(actual, page.review_service.build_queue(scope=scope))
            self.assertGreater(partial.call_count, 20)
            self.assertTrue(all(len(call.args[0]) <= 3 for call in partial.call_args_list))
            partial.reset_mock()
            page.model._data["2"]["corrected_text"] = "テスト"
            index.refresh("all")
            index.refresh("all", (1, 1))
            partial.assert_not_called()

    def test_one_full_build_for_advisories_and_only_one_count_per_edit(self):
        page = self.page
        service = page.review_service
        with patch.object(page.model, "review_counts", wraps=page.model.review_counts) as count:
            page.model.setData(page.model.index(1, 3), "修改", Qt.EditRole)
            count.assert_called_once()
        page.workspace.agent_advisories["other"] = {}
        with patch.object(service, "build_queue", wraps=service.build_queue) as build:
            scoped, complete = page._queue_index.refresh("translation")
            build.assert_called_once_with(scope="all")
            self.assertEqual(scoped, service.items_for_scope(complete, "translation"))
        page.workspace.agent_advisories.clear()

    def test_batch_flush_is_synchronous_and_editor_commit_can_force_it(self):
        page = self.page
        with patch.object(page._queue_index, "refresh", wraps=page._queue_index.refresh) as refresh:
            with page._batch_queue_refresh():
                page._refresh_queue()
                page._refresh_queue()
                refresh.assert_not_called()
                page._commit_subtitle_editor()
                refresh.assert_called_once()
            with page._batch_queue_refresh():
                page._refresh_queue()
                page._refresh_queue()
            self.assertEqual(refresh.call_count, 2)
            self.assertFalse(page._queue_refresh_pending)

    def test_workflow_guide_materializes_only_possible_vocal_loops(self):
        page = self.page
        rows = page.model._data
        with patch.object(ASRData, "from_json", wraps=ASRData.from_json) as build:
            self.assertEqual(page.review_service.vocal_loop_rows(), [])
            build.assert_not_called()
            for key in ("1", "2", "3", "5", "7", "9"):
                rows[key]["original_subtitle"] = "あああああああ"
            rows["3"]["edit_origin"] = "user_edited"
            rows["5"]["review_status"] = "frozen"
            rows["7"]["corrected_text"] = "こんにちは"
            rows["9"]["start_time"] = -100
            self.assertEqual(page.review_service.vocal_loop_rows(), [8, 0])
            self.assertEqual(set(build.call_args.args[0]), {"1", "3", "5", "7", "9"})

    def test_sequential_text_scan_does_not_thrash_at_4097(self):
        for check in (review_queue._has_language_anomaly, review_queue._has_inline_loop):
            check.cache_clear()
            self.addCleanup(check.cache_clear)
            for _ in range(2):
                for i in range(4097):
                    check(f"テストの字幕第{i}行です")
            self.assertEqual(check.cache_info().hits, 4097)

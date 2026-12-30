from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import Qt

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.row_retranscriber import MultiPassCandidate, MultiPassRowResult, QWEN_FAST_MODE, relisten_span_key
from app.core.subtitle_processor import review_queue
from app.core.subtitle_processor.review_assistant import CATEGORY_MISSING, PRIORITY_HIGH, PRIORITY_LOW, ReviewQueueItem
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

    def test_semantic_export_uses_one_full_snapshot_and_keeps_audio_flags_off_view(self):
        page = self.page
        for scope in ("translation", "source", "all"):
            with self.subTest(scope=scope):
                page._review_scope = scope
                page._queue_refresh_pending = True
                page.model._data["1"]["translation_note"] = "已拦截高风险校正"
                with (
                    patch.object(page.review_service, "build_queue", wraps=page.review_service.build_queue) as build,
                    patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=object()),
                ):
                    options = page._prepare_agent_export(semantic_only=True)
                build.assert_called_once_with(scope="all")
                self.assertFalse(page._queue_refresh_pending)
                self.assertIn("tr-note:id0", options["selected_item_ids"])
                self.assertTrue(all(item.review_with_audio for item in options["all_items"]))
                self.assertFalse(any(item.review_with_audio for item in page._all_items))
                self.assertEqual(page._all_items, page.review_service.build_queue(scope=scope))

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

    def test_gap_reading_upgrade_resorts_items_and_vocal_loop_assigns_missing_segment_id(self):
        page = self.page
        page.model._data["1"].pop("segment_id", None)
        page.model._data["1"]["original_subtitle"] = "あああああああ"
        page.model._data["1"]["translated_subtitle"] = ""
        self.assertEqual(page.review_service.vocal_loop_rows(), [0])
        self.assertTrue(page.model._data["1"].get("segment_id"))

        low_other = ReviewQueueItem(
            item_id="verifier:ev-1", source="verifier", category=CATEGORY_MISSING,
            priority=PRIORITY_LOW, title="前段低优空档", plain_reason="低风险", start_ms=100, end_ms=500,
        )
        upgradable = ReviewQueueItem(
            item_id="verifier:ev-2", source="verifier", category=CATEGORY_MISSING,
            priority=PRIORITY_LOW, title="后段空档", plain_reason="待核", start_ms=1000, end_ms=1800,
        )
        span_key = f"{QWEN_FAST_MODE}|{relisten_span_key(1000, 1800, '')}"
        mp = MultiPassRowResult(
            row_index=-1, row_key="", start_ms=1000, end_ms=1800, current_text="",
            candidates=[MultiPassCandidate(text="聞こえる", sources=["Qwen"])],
            decode_succeeded=True,
        )
        with patch.object(page.project_service, "relisten_audio_signature", return_value="sig1"):
            page._auto_gap_cache[span_key] = ("sig1", mp)
            items = [low_other, upgradable]
            page._attach_gap_readings(items)
        self.assertEqual([it.item_id for it in items], ["verifier:ev-2", "verifier:ev-1"])
        self.assertEqual(items[0].priority, PRIORITY_HIGH)

        # Queue table diff key refreshes tooltip when review_method changes on the same visual row
        first = ReviewQueueItem(
            item_id="semantic:1", source="semantic", category=CATEGORY_MISSING,
            priority=PRIORITY_HIGH, title="同标题", plain_reason="同原因",
            start_ms=0, end_ms=500, row_index=0, segment_id="id0", text_only_issue=True,
        )
        second = ReviewQueueItem(
            item_id="semantic:1", source="semantic", category=CATEGORY_MISSING,
            priority=PRIORITY_HIGH, title="同标题", plain_reason="同原因",
            start_ms=0, end_ms=500, row_index=0, segment_id="id0", text_only_issue=False,
        )
        page._visible_items = [first]
        _, keys1 = review_queue_render(page, [first], [])
        tip1 = page.queue_table.item(0, 2).toolTip()
        _, keys2 = review_queue_render(page, [second], keys1)
        tip2 = page.queue_table.item(0, 2).toolTip()
        self.assertNotEqual(keys1, keys2)
        self.assertNotEqual(tip1, tip2)


def review_queue_render(page, items, prev_keys):
    from app.components.review_queue_table import render_queue_rows
    return render_queue_rows(
        page.queue_table, items, prev_keys, prev_id="", prev_visual_row=0,
        prev_manual_row=-1, focus_column=0, apply_colors=page._apply_priority_colors,
    )

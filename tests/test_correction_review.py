"""Offline regression tests for correction collisions and the review queue."""
import json
import sys
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application  # noqa: F401

from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor import translation_alignment as ta
from app.core.subtitle_processor.review_detection import local_signals
from app.core.subtitle_processor.review_policy import CATEGORY_RECOGNITION, deduplicate_row_alerts
from app.core.subtitle_processor.review_queue import build_review_queue
from app.core.subtitle_processor.translate import OpenAITranslator
from app.core.subtitle_processor.translation_context import GlossaryEntry
from app.view.subtitle_review_interface import SubtitleReviewInterface


def row(index, original, proposal="", note="", **overrides):
    tr = ta.make_translation_row(original, proposal, "译文")
    data = dict(
        start_time=index * 1500, end_time=index * 1500 + 1200, segment_id=f"s{index}",
        original_subtitle=original, corrected_text=proposal, translated_subtitle=tr.translation,
        translation_note=note, translation_basis=tr.translation_basis, basis_text=tr.basis_text,
        basis_text_hash=tr.basis_text_hash, review_status="pending", edit_origin="llm",
    )
    data.update(overrides)
    return data


class CorrectionRiskTests(unittest.TestCase):
    def test_stray_voicing_marks_and_unheard_names_lock_source_on_new_and_cached_translations(self):
        for src, proposal in (
            ("あいし゛き", "あいしてる"), ("あいし゜き", "あいしてる"),
            ("奥野宮これは", "奥野宮メアリーこれは"), ("奥野宮腰は", "奥野宮メアリーは"),
            ("奥野宮どこにお手洗い", "奥野宮メアリー どこにお手洗い"),
        ):
            for cached in (False, True):
                with self.subTest(src=src, cached=cached):
                    with patch.object(OpenAITranslator, "_init_client"):
                        tr = OpenAITranslator(
                            thread_num=1, batch_num=5, target_language="简体中文", source_language="ja",
                            model="unit", use_cache=cached, enable_l3_review=True,
                            base_url="https://unit.invalid/v1", api_key="offline",
                        )
                    self.addCleanup(tr.stop)
                    calls = []

                    def reply(prompt, content, *args, **kwargs):
                        target, = json.loads(content)["targets"]
                        locked = bool(target.get("lock_source"))
                        calls.append(locked)
                        return json.dumps({"items": [dict(
                            id=target["id"], corrected_text=None if locked else proposal,
                            translation="按原文复核" if locked else "初稿",
                        )]}), "stop"

                    hit = dict(source_text=src, corrected_text=proposal, translated_text="初稿")
                    with patch.object(tr, "_invoke_api", side_effect=reply), patch.object(
                        tr.cache_manager, "get_segment_translation", return_value=hit if cached else None
                    ):
                        result = tr.translate_subtitle(ASRData([ASRDataSeg(src, 0, 1200)]))
                    seg, = result.segments
                    self.assertEqual(calls, [True] if cached else [False, True])
                    self.assertEqual((seg.text, seg.corrected_text, seg.translation_basis), (src, "", "source"))
                    self.assertEqual(seg.translated_text, "按原文复核")
                    self.assertIn(ta.SOURCE_LOCKED_REVIEW_PREFIX, seg.translation_note)

    def test_alias_warning_does_not_turn_suggested_names_into_verified_terms(self):
        entry = GlossaryEntry("山田 / 山田太郎", "山田太郎", category="人名",
                              aliases=("山田", "山田太郎"), status="model_suggested")
        source = "山田さん、こちらへ"
        flags = ta.assess_content_risks(
            [source], {0: ta.make_translation_row(source, "山田太郎さん、こちらへ", "山田，请过来")},
            "简体中文", glossary_entries=[entry],
        )
        self.assertEqual([(f.severity, f.message) for f in flags[0]], [("high", ta.NAME_EXPANSION_MSG)])
        for src, corr in (("山田たろうさん", "山田太郎さん"), ("奥野宮めありーは", "奥野宮メアリーは"),
                          ("か\u3099んは\u3099れ", "がんばれ"), ("佐藤", "佐藤さん")):
            with self.subTest(src=src):
                flags = ta.assess_content_risks(
                    [src], {0: ta.make_translation_row(src, corr, "译文")},
                    "简体中文", source_language="ja", glossary_entries=[entry],
                )
                self.assertNotIn(ta.NAME_EXPANSION_MSG, [f.message for f in flags.get(0, ())])
                self.assertFalse(ta.high_confidence_l3_candidates(flags))

    def test_collapse_is_detected_across_batches_and_does_not_change_text(self):
        segments = [
            ASRDataSeg("あいし゛き", 100, 1300, corrected_text="あいしてる。"),
            ASRDataSeg("あいし゜き", 1350, 2400, corrected_text="あいしてる"),
        ]
        self.assertEqual(ta.apply_sequence_risk_notes(segments), 2)
        self.assertEqual(ta.apply_sequence_risk_notes(segments), 0)
        self.assertEqual([s.text for s in segments], ["あいし゛き", "あいし゜き"])
        self.assertEqual([s.corrected_text for s in segments], ["あいしてる。", "あいしてる"])
        self.assertTrue(all(ta.is_high_risk_correction_note(s.translation_note) for s in segments))

    def test_repetition_guard_respects_timing_original_repeats_and_manual_state(self):
        def collisions(rows):
            return {i for i, flags in ta.assess_sequence_risks(rows).items()
                    if any(f.code == "repeated_correction" for f in flags)}

        first = row(0, "今日は雨です", "今日も晴れです")
        second = row(1, "今日は曇りです", "今日も晴れです。")
        self.assertEqual(collisions([first, second]), {0, 1})
        self.assertEqual(collisions([first, row(1, "今日も晴れです")]), {0})
        for other in (
            dict(second, review_status="frozen"), dict(second, review_status="ignored"),
            dict(second, correction_decision="rejected"), dict(second, start_time=9000, end_time=9800),
            dict(first, start_time=1500, end_time=2300, original_subtitle="今日は雨です！"),
        ):
            self.assertFalse(collisions([first, other]))
        self.assertFalse(collisions([
            row(0, "ひとりで行こう", "一人で行こう"), row(1, "一人で行こう")
        ]))

    def test_partial_retry_only_marks_the_target_and_a_later_edit_invalidates_the_warning(self):
        pair = [ASRDataSeg("今日は雨です", 0, 1200, corrected_text="今日も晴れです"),
                ASRDataSeg("今日は曇りです", 1500, 2700, corrected_text="今日も晴れです")]
        self.assertEqual(ta.apply_sequence_risk_notes(pair, selected_keys={"2"}), 1)
        self.assertFalse(pair[0].translation_note)
        self.assertEqual(pair[1].translation_note, ta.REPEATED_CORRECTION_MSG)
        model = SubtitleTableModel(ASRData(pair).to_json())
        self.assertEqual(model.count_bulk_adopt_skipped([1]), 1)
        model.reject_corrected_text([0])
        self.assertEqual(model.count_bulk_adopt_skipped([1]), 0)
        self.assertFalse(any(ta.REPEATED_CORRECTION_MSG in it.plain_reason
                             for it in build_review_queue(model._data) if it.row_index == 1))
        self.assertEqual(model.adopt_corrected_text([1], skip_high_risk=True), 1)
        self.assertNotIn(ta.REPEATED_CORRECTION_MSG, model._data["2"].get("translation_note", ""))

    def test_reject_removes_only_the_obsolete_collision_warning(self):
        data = {"1": row(0, "今日は雪です", "今日は雨です", "独立提示\n" + ta.REPEATED_CORRECTION_MSG),
                "2": row(1, "今日は晴れです", "今日は雨です")}
        model = SubtitleTableModel(data)
        self.assertEqual(model.reject_corrected_text([0]), (1, 1))
        note = data["1"]["translation_note"]
        self.assertNotIn(ta.REPEATED_CORRECTION_MSG, note)
        self.assertIn("独立提示", note)
        self.assertIn("已拒绝校正建议", note)
        self.assertEqual(data["1"]["basis_status"], "mismatch")

    def test_bulk_guard_uses_subtitle_order_not_dict_insertion_order(self):
        data = {"2": row(1, "今日は晴れです", "今日は雨です"),
                "1": row(0, "今日は雪です", "今日は雨です")}
        model = SubtitleTableModel(data)
        self.assertEqual(model.count_bulk_adopt_skipped([0, 1]), 2)
        self.assertEqual(model.adopt_corrected_text([0, 1], skip_high_risk=True), 0)
        self.assertEqual(sum(ta.REPEATED_CORRECTION_MSG in it.plain_reason
                             for it in build_review_queue(data)), 2)

    def test_duplicate_warning_appears_when_neighbour_changes_after_dismissal(self):
        data = {"1": row(0, "今日は雨です", "今日も晴れです", "原有提示"),
                "2": row(1, "今日は曇りです")}
        old = next(it for it in build_review_queue(data) if it.row_index == 0)
        data["2"]["corrected_text"] = "今日も晴れです"
        current = next(it for it in build_review_queue(data, dismissed_ids={old.dismissal_key})
                       if it.row_index == 0)
        self.assertFalse(current.is_dismissed)
        self.assertIn(ta.REPEATED_CORRECTION_MSG, current.plain_reason)
        self.assertEqual(data["1"]["translation_note"], "原有提示")

    def test_legacy_draft_count_matches_bulk_action_and_one_row_manual_override(self):
        repeat = "连续重复 3 次，疑似语音识别幻觉/循环"
        data = {
            "1": row(0, "一行目", "別の文", ta.MEDIUM_RISK_PHONETIC_MSG + "\n" + repeat),
            "2": row(1, "奥野宮腰は", "奥野宮メアリーは", ta.MEDIUM_RISK_PHONETIC_MSG),
            "3": row(2, "今日は雨です", "今日も晴れです"),
            "4": row(3, "今日は曇りです", "今日も晴れです"),
            "5": row(4, "永久出勤", "永久出禁", repeat),
            "6": row(5, "小声", "こごえ", ta.MEDIUM_RISK_PHONETIC_MSG),
        }
        snapshot = deepcopy(data)
        model = SubtitleTableModel(data)
        self.assertEqual(model.count_bulk_adopt_skipped(range(6)), 4)
        self.assertEqual(model.adopt_corrected_text(range(6), skip_high_risk=True), 2)
        for k in ("1", "2", "3", "4"):
            self.assertEqual(data[k], snapshot[k])
        self.assertEqual(model.adopt_corrected_text([2]), 1)
        self.assertEqual(data["3"]["correction_decision"], "accepted")
        self.assertEqual(data["4"], snapshot["4"])


class CorrectionQueueTests(unittest.TestCase):
    def setUp(self):
        self.ui = SubtitleReviewInterface()
        self.addCleanup(self.ui.deleteLater)

    def test_filter_merges_the_same_row_without_losing_reasons_or_dismissals(self):
        ui = self.ui
        data = {"1": row(0, "永久出勤", "永久出禁"), "2": row(1, "ありがとう", note="原声存疑")}
        ui.model.update_all(data)
        by_row = {it.row_index: it for it in build_review_queue(data)}
        correction = by_row[0]
        semantic = replace(by_row[1], item_id="semantic:s0", source="semantic", title="疑似误译",
                           segment_id="s0", row_index=0, official_text="永久出勤", plain_reason="语义风险",
                           dismissal_key="semantic-key", start_ms=0, end_ms=1200)
        ui._all_items = [semantic, correction, by_row[1]]
        ui._set_queue_filter("translation")
        self.assertEqual(ui.queue_table.rowCount(), 2)
        self.assertIn("(2)", ui.filter_translation_btn.text())
        merged = next(it for it in ui._visible_items if it.row_index == 0)
        self.assertIn("语义风险", merged.plain_reason)
        self.assertIn(correction.plain_reason, merged.plain_reason)
        self.assertIn("校正：永久出勤 → 永久出禁", merged.preview_text())
        self.assertEqual(ui._merged_repetition_dismissals[merged.item_id], (correction.dismissal_key,))
        ui._all_items[0] = replace(semantic, is_dismissed=True)
        ui._set_queue_filter("translation")
        self.assertIn(correction.item_id, {it.item_id for it in ui._visible_items})

    def test_merged_relisten_is_not_a_correction_and_reasons_are_unique(self):
        data = {"1": row(0, "原文", note="重听")}
        tr, = build_review_queue(data)
        verifier = replace(tr, item_id="ver:1", source="verifier", category=CATEGORY_RECOGNITION,
                           priority="medium", candidate_b_label="Qwen 独立复听参考",
                           candidate_b_text="复听结果", plain_reason="低置信度")
        alerts = [tr, verifier, replace(verifier, item_id="ver:2")]
        merged, = deduplicate_row_alerts(alerts, data)[0]
        self.assertEqual(merged.plain_reason.count("低置信度"), 1)
        self.ui.model.update_all(data)
        self.ui._all_items = alerts
        self.ui._set_queue_filter("all")
        self.assertEqual(self.ui.queue_table.rowCount(), 1)
        preview = self.ui.queue_table.item(0, 3).text()
        self.assertIn("Qwen 独立复听参考：复听结果", preview)
        self.assertNotIn("校正：", preview)
        self.assertFalse(self.ui.detail_adopt_btn.isEnabled() and not self.ui.detail_adopt_btn.isHidden())

    def test_merged_card_shows_the_text_that_adopt_will_write_and_keeps_relisten(self):
        for priority in ("high", "low"):
            with self.subTest(priority=priority):
                data = {"1": row(0, "原文", "校正稿")}
                correction, = build_review_queue(data)
                verifier = replace(correction, item_id="ver:1", source="verifier",
                                   category=CATEGORY_RECOGNITION, priority=priority,
                                   candidate_b_label="Qwen 独立复听参考", candidate_b_text="复听结果",
                                   candidate_b_is_correction=False, plain_reason="低置信度",
                                   dismissal_key="ver-key")
                merged, = deduplicate_row_alerts([verifier, correction], data)[0]
                primary = verifier if priority == "high" else correction
                self.assertEqual(merged.item_id, primary.item_id)
                self.assertEqual(merged.dismissal_key, primary.dismissal_key)
                self.assertIn("校正：原文 → 校正稿", merged.preview_text())
                self.assertIn("Qwen 独立复听参考：复听结果", merged.plain_reason)
                self.assertEqual(SubtitleTableModel(data).adopt_corrected_text([0]), 1)
                self.assertEqual(data["1"]["original_subtitle"], merged.candidate_b_text)

    def test_multiselect_one_risky_proposal_and_one_note_still_requires_confirmation(self):
        ui = self.ui
        ui.model.update_all({"1": row(0, "原文", "候选", ta.HIGH_RISK_PHONETIC_MSG),
                             "2": row(1, "別の文", note="需复核")})
        ui._set_queue_filter("translation")
        with patch.object(ui, "_selected_queue_items", return_value=ui._visible_items), \
                patch("app.view.subtitle_review_interface.InfoBar.warning"):
            self.assertEqual(ui.adopt_selected_queue_corrections(), 0)
        self.assertEqual(ui.model._data["1"]["corrected_text"], "候选")
        with patch("app.view.subtitle_review_interface.InfoBar.success"):
            self.assertEqual(ui.adopt_corrected_rows([0]), 1)

    def test_long_related_list_has_one_unit(self):
        rows = [row(i, "原文") for i in range(8)]
        with patch("app.core.subtitle_processor.review_detection.character_warnings",
                   return_value={i: ["同名异写"] for i in range(8)}):
            reasons = [reason for _, title, reason, *_ in local_signals(rows, None, "简体中文") if title == "姓名线索"]
        self.assertEqual(len(reasons), 1)
        self.assertIn("等 8 行，", reasons[0])
        self.assertNotIn("行 行", reasons[0])


if __name__ == "__main__":
    unittest.main()

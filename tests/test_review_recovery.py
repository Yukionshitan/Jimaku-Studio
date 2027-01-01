"""Offline regressions for review, confirmation and rechecking after adoption."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from tests.test_review_detection import LANG, data, fake, response, row
from tests.test_weak_speech_recovery import _track
from app.components.export_hallucination_dialog import ExportHallucinationDialog
from app.components.review_delivery_filters import delivery_groups
from app.core.bk_asr import row_retranscriber as rt
from app.core.bk_asr.asr_verifier import AnomalyDetector, _secondary_targets
from app.core.bk_asr.japanese_segment_refiner import _is_midword_chop
from app.core.subtitle_processor.export_hallucinations import pending_hallucinations
from app.core.subtitle_processor.review_detection import attach_gap_readings, plan_audio_checks
from app.core.subtitle_processor.review_policy import (
    CATEGORY_MISSING, CATEGORY_RECOGNITION, PRIORITY_HIGH, PRIORITY_LOW, PRIORITY_MEDIUM, ReviewQueueItem,
)
from app.core.subtitle_processor.review_queue import build_review_queue
from app.core.subtitle_processor.semantic_review import changed_review_ids, scan_subtitles, semantic_coverage
from app.view.subtitle_review_interface import SubtitleReviewInterface


def weak_rows():
    rows = data([row(i, text) for i, text in enumerate(
        ("これは本当に大丈夫なんですか", "どうしても帰りたいんですけど", "いつでも声をかけてくださいね"))])
    queue, cache = [], {}
    for i, r in enumerate(rows.values()):
        start, end, text = r["start_time"], r["end_time"], r["original_subtitle"]
        ev = NS(suspect_type="weak_speech", decision="shadow_candidate_recognition_error",
                primary_text=text, secondary_text="", start_ms=start, end_ms=end, segment_id=r["segment_id"],
                reason_codes=["low_mean_word_probability"])
        queue.append(ReviewQueueItem(item_id=str(i), source="verifier", category=CATEGORY_RECOGNITION,
                                     priority=PRIORITY_MEDIUM, title="", plain_reason="", row_index=i,
                                     start_ms=start, end_ms=end, raw_ref=ev))
        key = f"{rt.QWEN_FAST_MODE}|{rt.relisten_span_key(start, end, text)}"
        cache[key] = rt.MultiPassRowResult(i, str(i+1), start, end, text, qwen_text="うんうん")
    return rows, queue, cache


class RecoveryTests(unittest.TestCase):
    def test_group_requires_independent_matching_readings_and_live_contiguous_rows(self):
        rows, queue, cache = weak_rows()
        check = lambda: pending_hallucinations(rows, queue, load_readings=lambda: cache)
        self.assertFalse(pending_hallucinations(rows, queue))
        self.assertEqual([item.group_rows for item in check()], [(0, 1, 2)] * 3)
        mid = rows["2"]
        mid["review_status"] = "ignored"
        self.assertFalse(check())
        mid["review_status"] = "frozen"
        mid["relisten_choice"] = dict(text=mid["original_subtitle"], explicit=True, high_risk=True)
        self.assertEqual(len(check()), 3)
        mid["relisten_choice"]["high_risk"] = False
        self.assertFalse(check())
        mid.pop("relisten_choice")
        hit = next(iter(cache.values()))
        hit.end_ms += 1
        self.assertFalse(check())
        hit.end_ms -= 1
        hit.qwen_text = hit.current_text
        self.assertFalse(check())

    def test_timing_checks_in_one_batch_no_whole_line_replacement_even_after_reload(self):
        rows = data([dict(row(0), end_time=15500), dict(row(11), end_time=16520)])
        queue = build_review_queue(rows)
        targets = plan_audio_checks(queue, rows, {}, {})
        self.assertEqual([t[0] for t in targets], [0, 1])
        with patch.object(rt, "require_fast_qwen", return_value="local"), \
                patch.object(rt, "read_mono16_clip", return_value=b""), \
                patch.object(rt, "_extract_fast_qwen_clip"), \
                patch.object(rt, "_qwen_clips", return_value={i: {"text": f"発言{i}"} for i in range(4)}) as decode:
            long, tiny = rt.multipass_retranscribe_rows(
                __file__, targets, include_merged=False, include_separated_track=False)
            decode.assert_called_once()
            self.assertEqual(len(decode.call_args.args[1]), 4)
        parts = long.audio_metrics["review_windows"]
        self.assertEqual((parts[0][0], parts[-1][1]), (0, 15500))
        self.assertEqual(sum(b-a for a, b, _ in parts), 15500)
        self.assertTrue(all(b-a <= 7000 for a, b, _ in parts))
        self.assertEqual(tiny.audio_metrics["review_windows"][0][:2], (15500, 17520))
        for result in (long, tiny):
            saved = rt.MultiPassRowResult.from_dict(result.to_dict())
            self.assertTrue(saved.needs_audition)
            self.assertFalse(saved.recommended_text or saved.candidates)
            self.assertIn("発言", saved.status_note)

    def test_gap_filler_not_promoted_and_stale_reading_not_used(self):
        def assess(text, start=500):
            item = ReviewQueueItem(item_id="gap", source="verifier", category=CATEGORY_MISSING,
                                   priority=PRIORITY_MEDIUM, title="", plain_reason="", start_ms=500, end_ms=1450)
            result = rt.MultiPassRowResult(-1, "", start, 1450, "", candidates=[rt.MultiPassCandidate(text)])
            attach_gap_readings([item], lambda *_: result)
            return item.priority
        self.assertEqual(assess("ああ"), PRIORITY_LOW)
        self.assertEqual(assess("もう帰ろう"), PRIORITY_HIGH)
        self.assertEqual(assess("もう帰ろう", 501), PRIORITY_MEDIUM)

    def test_filtered_spoken_span_gets_decode_without_reusing_rejected_text(self):
        track = _track()
        track.derived_verification.decisions.append(dict(
            decision="filtered", start_ms=6000, end_ms=7000, text="ご視聴ありがとうございました"))
        detector = AnomalyDetector()
        items, _ = detector.detect(track, vad_speech_spans=[])
        self.assertFalse(any("filtered_speech_review" in c.reason_codes for c in items))
        items, _ = detector.detect(track, vad_speech_spans=[dict(start_ms=6000, end_ms=7000)])
        top = _secondary_targets(items, 1)[0]
        self.assertIn("filtered_speech_review", top.reason_codes)
        self.assertFalse(top.primary_text)

    def test_chopped_verbs_and_collapse_to_filler(self):
        for left, right in [("言ってく", "ださい"), ("気にな", "っている"), ("読", "み取る")]:
            self.assertTrue(_is_midword_chop(left, right))
        candidate = rt.MultiPassCandidate("うんうん", ["Qwen"])
        result = rt.MultiPassRowResult(0, "1", 0, 900, "一緒に行きましょうか", candidates=[candidate])
        self.assertTrue(rt.apply_multipass_context_ranking(result).needs_audition)

    def test_only_changed_previously_scanned_ids_are_rechecked(self):
        rows = [row(0), row(1)]
        first = scan_subtitles(rows, language=LANG, client=fake(), cache_scope="clip")
        rows[0]["original_subtitle"] = "また明日"
        rows.append(row(2))
        self.assertFalse(changed_review_ids(first, rows, LANG, None, None, "other"))
        ids = changed_review_ids(first, rows, LANG, None, None, "clip")
        self.assertEqual(ids, {"s0"})
        sent = []
        def create(**kwargs):
            sent.extend(r[0] for r in json.loads(kwargs["messages"][1]["content"])["rows"])
            return response()
        final = scan_subtitles(rows, language=LANG, client=fake(create), previous=first, cache_scope="clip",
                               recheck_only=ids)
        self.assertEqual(sent, [1])
        self.assertEqual(semantic_coverage(final, rows, LANG), (2, 3))

    def test_disjoint_changes_have_separate_neighbours_and_isolated_attribution_retry(self):
        rows = [row(i, f"原文その{i}", f"译文第{i}句") for i in range(11)]
        previous = scan_subtitles(rows, language=LANG, client=fake())
        rows[1]["original_subtitle"] = "答えた"
        rows[9]["original_subtitle"] = "おはよう"
        calls = []

        def create(**kwargs):
            request = json.loads(kwargs["messages"][1]["content"])
            calls.append(request)
            if len(calls) == 1:
                return response(dict(id=10, quote="原文その8", kind="context", reason="问题出在上一行"))
            return response()

        result = scan_subtitles(rows, language=LANG, client=fake(create), previous=previous,
                                recheck_only={"s1", "s9"})
        self.assertEqual(result.scanned, 11)
        self.assertEqual(result.cache_hits, 9)
        self.assertEqual([[r[0] for r in call["rows"]] for call in calls], [[2, 10], [10]])
        self.assertEqual([w["ids"] for w in calls[0]["windows"]], [[2], [10]])
        self.assertEqual(calls[0]["windows"][1]["before"][-1][0], "原文その8")
        self.assertNotIn("windows", calls[1])
        self.assertFalse(calls[1]["before"] or calls[1]["after"])


class RecoveryUiTests(unittest.TestCase):
    def setUp(self):
        self.ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(self.ui.deleteLater)
        self.addCleanup(self.ui.close)
        self.ui.workspace.target_language = LANG
        self.ui.workspace.subtitle_path = "clip.srt"

    def test_confirmation_group_does_not_change_subtitles(self):
        rows, queue, cache = weak_rows()
        self.ui.model.update_all(rows)
        risks = pending_hallucinations(rows, queue, load_readings=lambda: cache)
        dialog = ExportHallucinationDialog(self.ui, risks)
        self.addCleanup(dialog.deleteLater)
        dialog.table.setCurrentCell(1, 0)
        dialog.select_group.click()
        self.assertEqual(len(dialog.table.selectionModel().selectedRows()), 3)
        dialog.keep.click()
        self.assertEqual(dialog.actions, ["保留"] * 3)
        self.assertEqual(self.ui.model.rowCount(), 3)

    def test_bulk_preserves_name_and_confirmed_audio_and_starts_scoped_recheck(self):
        ui = self.ui
        rows = [row(0, "ミクさん", corrected_text="ミキさん"), row(1, "行きます", corrected_text="来ます"),
                row(2, "行きました", corrected_text="行きましたね")]
        ui.model.update_all(data(rows))
        ws = ui.workspace
        ws.semantic_report = scan_subtitles(list(ui.model._data.values()), language=LANG, client=fake(
            lambda **kw: response(dict(id=1, kind="name", quote="ミク", reason="人名存疑"))),
            cache_scope=ws.subtitle_path)
        ui._refresh_queue()
        self.assertTrue(delivery_groups(ui)[1]["delivery_names"])
        key = f"{rt.QWEN_FAST_MODE}|{rt.relisten_span_key(1500, 2600, '行きます')}"
        hit = rt.MultiPassRowResult(1, "2", 1500, 2600, "行きます", qwen_text="行きます")
        ws.batch_review_config = NS(llm_model="", base_url="")
        with patch.object(ws.project_service, "load_relisten_cache", return_value={key: hit}) as load, \
                patch("app.view.subtitle_review_agent.cfg", auto_review_after_translation=NS(value=True)), \
                patch.object(ui.agent, "start_semantic_scan") as scan:
            self.assertEqual(ui.review_service.adopt_with_counts([0, 1, 2], skip_high_risk=True), (1, 2))
            load.assert_called_once()
            self.assertEqual(scan.call_args.kwargs["recheck_only"], {"s2"})
            self.assertEqual(ui.review_service.adopt_corrected_rows([0]), 1)

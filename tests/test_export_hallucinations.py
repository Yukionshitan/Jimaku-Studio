"""Offline checks for selective hallucination review and publication."""
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtWidgets import QMessageBox

from app.common.config import cfg
from app.components.export_hallucination_dialog import ExportHallucinationDialog
from app.components.review_dialog_coordinator import RetranscribeDialogOutcome
from app.components.subtitle_edit_controls import (
    confirm_subtitle_output, confirm_export_hallucinations,
)
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.hallucination_audit import VerificationRegion
from app.core.bk_asr.row_retranscriber import MultiPassRowResult, QWEN_FAST_MODE, relisten_span_key
from app.core.entities import BatchTaskStatus, BatchTaskType, SubtitleConfig, SubtitleTask
from app.core.subtitle_processor.export_hallucinations import pending_hallucinations
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.review_queue import build_review_queue
from app.thread.batch_process_thread import BatchTask, BatchProcessThread
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface


OUTRO = "ご視聴ありがとうございました"
CONTROLS = "app.components.subtitle_edit_controls."


def subtitles(*texts):
    return ASRData([ASRDataSeg(text, i * 2000, i * 2000 + 1500, "译文" + str(i), segment_id=f"s{i}")
                    for i, text in enumerate(texts)])


class ExportHallucinationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "clip.mp4"
        self.video.write_bytes(tmp.name.encode())
        self.raw = self.root / "source" / "clip.raw.srt"
        self.out = self.root / "clip.srt"
        for item, value in ((cfg.subtitle_layout, "原文在上"), (cfg.work_dir, str(self.root / "work")),
                            (cfg.export_all_layouts, False), (cfg.soft_subtitle, True)):
            self.addCleanup(cfg.set, item, item.value, save=False)
            cfg.set(item, value, save=False)

    def ui(self, *lines, editor=SubtitleReviewInterface):
        view = editor()
        self.addCleanup(application.processEvents)
        self.addCleanup(view.deleteLater)
        self.addCleanup(view.close)
        if lines:
            view.model.update_all(subtitles(*lines).to_json())
        return view

    def test_precise_subset_frozen_ignored_manual_and_overlaps(self):
        data = subtitles(OUTRO, "おやすみなさい", "あ" * 9, "そうそうそう", "普通の会話",
                         "はい" * 7, OUTRO, OUTRO, "请订阅", "Thanks for watching!").to_json()
        data["1"]["review_status"] = "frozen"
        data["7"]["review_status"] = "ignored"
        data["8"].update(edit_origin="user_edited", original_asr_text="以前")
        regions = [VerificationRegion(0, 9900, OUTRO, None, "別の声", "qwen", "qwen_retry_diverged", "", (), "r")]
        queue = build_review_queue(data, verification_regions=regions)
        hits = pending_hallucinations(data, queue)
        self.assertEqual([h.row for h in hits], [0, 5, 8, 9])
        self.assertTrue(hits[0].frozen)
        self.assertIn("別の声", hits[0].reading)
        self.assertEqual(len(hits[0].alert_keys), 1)
        self.assertNotIn(0, [h.row for h in pending_hallucinations(
            data, build_review_queue(data, dismissed_ids={hits[0].alert_keys[0]}))])

    def test_risky_relisten_is_not_mistaken_for_a_manual_correction(self):
        data = subtitles(OUTRO, OUTRO, OUTRO).to_json()
        for key, row in data.items():
            row.update(original_asr_text="以前", edit_origin="user_edited",
                       relisten_choice={"text": OUTRO, "explicit": key != "2", "high_risk": key == "1"})
        self.assertEqual([hit.row for hit in pending_hallucinations(data, build_review_queue(data))], [0, 1])

    def test_strong_silence_evidence_survives_merged_card_without_dismissing_other_alerts(self):
        ui = self.ui("本当に来ましたか")
        report = NS(asr_run_id="r", audio_hash="a", evidence=[])
        for name, kind, code, reading in (
            ("z", "hallucination", "high_no_speech_prob", ""),
            ("a", "disagreement", "dual_model_disagreement", "違う"),
        ):
            report.evidence.append(ASRVerificationEvidence(
                name, segment_id="s0", primary_text="本当に来ましたか", start_ms=0, end_ms=1500,
                suspect_type=kind, secondary_text=reading, reason_codes=[code],
                error_category="recognition_error", decision="shadow_candidate_recognition_error",
            ))
        ui.workspace.set_shadow_report(report)
        primary, = ui.review_service.build_queue(scope="source")
        self.assertEqual(primary.item_id, "verifier:a")
        risk, = ui.project_service.pending_export_hallucinations()
        self.assertIn("人声极弱或无人声概率高", risk.reasons)
        self.assertNotIn(primary.dismissal_key, risk.alert_keys)

    def test_preview_shows_existing_reading_and_context_without_auto_accept(self):
        ui = self.ui("上句", OUTRO, "下句")
        hit = ui.project_service.pending_export_hallucinations()[0]
        key = relisten_span_key(hit.start, hit.end, hit.text, is_merged=False)
        result = MultiPassRowResult(hit.row, "2", hit.start, hit.end, hit.text,
                                    qwen_text="別の読み", needs_audition=True)
        with patch.object(ui.project_service, "load_relisten_cache", return_value={f"{QWEN_FAST_MODE}|{key}": result}):
            d = ExportHallucinationDialog(ui, [hit])
        self.addCleanup(d.deleteLater)
        self.assertIn("別の読み", d.detail.toPlainText())
        self.assertIn("译文0", d.detail.toPlainText())
        self.assertFalse(d.confirm.isEnabled())
        with patch.object(ui, "audition_row") as listen:
            d.listen.click()
            listen.assert_called_once_with(1)
        d.remove.click()
        self.assertTrue(d.confirm.isEnabled())
        d.cancel.click()
        self.assertEqual(ui.model.rowCount(), 3)

    def test_noisy_queue_does_not_require_listening_to_ordinary_weak_or_disputed_speech(self):
        data = subtitles("おやすみなさい", "こっちこっちこっち", "普通の会話", "どうしたの", "お疲れ様でした").to_json()
        report = NS(asr_run_id="r", audio_hash="a", evidence=[])
        for i, (kind, codes) in enumerate((
            ("hallucination", ["known_hallucination_phrase"]),
            ("repetition", ["phrase_repetition_loop"]),
            ("weak_speech", ["low_mean_word_probability"]),
            ("disagreement", ["dual_model_disagreement"]),
            ("hallucination", ["known_hallucination_phrase", "high_no_speech_prob"]),
        )):
            row = data[str(i + 1)]
            report.evidence.append(ASRVerificationEvidence(
                f"ev{i}", segment_id=row["segment_id"], primary_text=row["original_subtitle"],
                start_ms=row["start_time"], end_ms=row["end_time"], suspect_type=kind,
                secondary_text="違う" if i == 3 else "", reason_codes=codes, error_category="recognition_error",
                decision="shadow_candidate_recognition_error",
            ))
        queue = build_review_queue(data, shadow_report=report)
        self.assertEqual([h.row for h in pending_hallucinations(data, queue)], [4])

    def test_no_automatic_deletion_or_thaw_when_retry_declined(self):
        ui = self.ui(OUTRO, OUTRO)
        ui.model._data["2"]["review_status"] = "frozen"
        def choose(d):
            d.remove.click()
            d.table.selectRow(1)
            d.retry.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", choose), patch.object(
            QMessageBox, "question", return_value=QMessageBox.No,
        ), patch.object(ui.dialog_coordinator, "open_row_retranscribe_dialog") as retry:
            self.assertFalse(confirm_export_hallucinations(ui))
            retry.assert_not_called()
        self.assertEqual(ui.model.rowCount(), 2)
        self.assertEqual(ui.model._data["2"]["review_status"], "frozen")

    def test_draft_can_save_but_explicit_srt_and_layout_exports_require_confirmation(self):
        subtitles(OUTRO, "本当だ").save(str(self.raw), layout="原文在上")
        ui = self.ui()
        cfg.set(cfg.export_all_layouts, True, save=False)
        task = SubtitleTask(subtitle_path=str(self.raw), video_path=str(self.video),
                            output_path=str(self.root / "draft.srt"), stage_for_review=True,
                            subtitle_config=SubtitleConfig(need_translate=True))
        ui.project_service.load_subtitle_project(str(self.raw), task=task, video_path=str(self.video),
                                                 publish_output_path=str(self.out))
        ui.save_current_subtitle(notify=False)
        self.assertTrue((self.root / "draft.srt").is_file())
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob("clip-*.srt")), [])
        with self.assertRaisesRegex(ValueError, "幻觉"):
            ui.project_service.export_subtitle_to_path(str(self.out))
        with self.assertRaisesRegex(ValueError, "幻觉"):
            ui.project_service.export_all_layouts_to_dir(ASRData.from_json(ui.model._data), self.root, "clip")
        with patch.object(ExportHallucinationDialog, "exec_", return_value=0), patch(
            CONTROLS + "QFileDialog.getSaveFileName", return_value=(str(self.out), "srt"),
        ):
            ui.on_save_format_clicked("srt")
        self.assertFalse(self.out.exists())

    def test_plain_save_of_raw_project_does_not_publish_and_keep_only_can_be_undone(self):
        source = self.root / "clip.raw.srt"
        subtitles(OUTRO, "普通の会話").save(str(source), layout="原文在上")
        ui = self.ui()
        service = ui.project_service
        service.load_subtitle_project(str(source), video_path=str(self.video))
        target = Path(service.resolve_save_target(publish=True))
        # Start without a separate work target or a task, as when reopening raw SRT.
        self.assertEqual(service.resolve_save_target(), str(self.out))
        self.assertEqual(target, self.out)
        draft = Path(ui.save_current_subtitle(notify=False))
        self.assertFalse(target.exists())
        self.assertTrue(draft.is_file())
        self.assertEqual(ui.workspace.output_status, "draft")
        self.assertEqual(ui.save_current_subtitle(notify=False), str(draft))
        self.assertEqual(service.resolve_save_target(publish=True), str(target))
        def keep(d):
            d.rest.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", keep):
            self.assertTrue(confirm_export_hallucinations(ui))
            self.assertTrue(ui.edit_service.undo_last_edit())
            self.assertEqual(len(service.pending_export_hallucinations()), 1)
            self.assertTrue(confirm_export_hallucinations(ui))
        self.assertEqual(ui.save_current_subtitle(notify=False, freeze_all=True, publish=True), str(target))
        self.assertIn(OUTRO, target.read_text(encoding="utf-8-sig"))

    def test_standalone_batch_uses_associated_media_across_review_and_resume(self):
        from app.view.home_interface import HomeInterface
        from app.thread.review_threads import ShadowVerifierJobs

        path = str(self.root / "clip.srt")
        subtitles("普通の会話", OUTRO).save(path, layout="原文在上")
        worker = BatchProcessThread()
        batch = BatchTask(path, BatchTaskType.SUBTITLE)
        worker.current_tasks[path] = batch
        with patch.object(worker, "_start_worker") as start:
            worker._handle_subtitle_task(batch)
        thread = start.call_args.args[1]
        self.assertEqual(thread.project_media_path, str(self.video))
        task = thread.task
        batch.subtitle_config = task.subtitle_config = SubtitleConfig(
            need_split=False, need_translate=False, need_optimize=False, subtitle_layout="原文在上",
        )
        runner = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False))
        result = runner.run(task, project_media_path=thread.project_media_path)
        batch.current_thread = thread
        worker._on_finished_wrapper(batch, None, result.output_path)
        self.assertEqual(batch.status, BatchTaskStatus.NEEDS_REVIEW)
        home = HomeInterface()
        self.addCleanup(application.processEvents)
        self.addCleanup(home.deleteLater)
        self.addCleanup(home.close)
        home.batchProcessInterface = NS(batch_thread=worker)
        last = {"subtitle_path": path, "review_position": {"batch_file": path}}
        def keep(d):
            d.rest.click()
            return 1
        with patch.object(ShadowVerifierJobs, "request"), patch("app.view.home_interface._load_last_session", return_value=last), \
                patch.object(ExportHallucinationDialog, "exec_", keep):
            self.assertTrue(home.resume_last_session(path, str(self.video)))
            self.assertEqual(home.subtitle_workspace.state_snapshot, result.saved_state_snapshot)
            self.assertEqual(home.subtitle_workspace.batch_review_file_path, path)
            home.subtitle_review_interface.confirm_and_proceed_to_synthesis()
        with patch.object(worker, "_enqueue"):
            self.assertTrue(worker.resume_synthesis(path))
        worker._handle_synthesis_only_task(batch)
        self.assertEqual(batch.status, BatchTaskStatus.COMPLETED)
        self.assertEqual(batch.subtitle_output_path, str(self.root / "clip-字幕.srt"))
        self.assertIn(OUTRO, Path(batch.subtitle_output_path).read_text(encoding="utf-8-sig"))

    def test_reopening_standalone_draft_restores_target_and_reserves_new_file_on_collision(self):
        subtitles("普通の会話", OUTRO).save(str(self.raw), layout="原文在上")
        target = self.raw.with_name("clip.srt")
        task = SubtitleTask(subtitle_path=str(self.raw), output_path=str(target),
                            subtitle_config=SubtitleConfig(need_split=False, need_translate=False, need_optimize=False))
        result = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False)).run(task)
        target.write_text("unrelated file", encoding="utf-8")
        def keep(d):
            d.rest.click()
            return 1
        for _ in range(2):
            ui = self.ui()
            ui.project_service.load_subtitle_project(str(self.raw))
            self.assertEqual(ui.project_service.resolve_save_target(publish=True), str(target))
            self.assertEqual(ui.save_current_subtitle(notify=False), result.output_path)
        with patch.object(ExportHallucinationDialog, "exec_", keep):
            self.assertTrue(confirm_export_hallucinations(ui))
        output = ui.save_current_subtitle(notify=False, freeze_all=True, publish=True)
        self.assertEqual(output, str(target.with_name("clip (2).srt")))
        self.assertEqual(target.read_text(encoding="utf-8"), "unrelated file")
        self.assertIn(OUTRO, Path(output).read_text(encoding="utf-8-sig"))

    def test_automatic_save_reserves_sibling_in_requested_directory(self):
        subtitles("普通の会話").save(str(self.raw), layout="原文在上")
        self.out.write_text("existing", encoding="utf-8")
        other = self.raw.with_name("other.srt")
        other.write_text("external", encoding="utf-8")
        task = SubtitleTask(subtitle_path=str(self.raw), output_path=str(self.out),
                            subtitle_config=SubtitleConfig(need_split=False, need_translate=False, need_optimize=False))
        # Simulate a linked SRT without requiring symlink creation privileges on Windows.
        original_resolve = Path.resolve
        def resolve(path, *args, **kwargs):
            return other if path == self.out else original_resolve(path, *args, **kwargs)
        with patch.object(Path, "resolve", resolve):
            result = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False)).run(task)
        self.assertEqual(Path(result.output_path), self.root / "clip (2).srt")
        self.assertEqual(other.read_text(encoding="utf-8"), "external")
        self.assertEqual(self.out.read_text(encoding="utf-8"), "existing")

    def test_subtitle_only_batch_waits_and_then_publishes_reviewed_translation(self):
        subtitles("普通の会話", OUTRO).save(str(self.raw), layout="原文在上")
        task = SubtitleTask(
            subtitle_path=str(self.raw), output_path=str(self.raw.with_name("clip.srt")), need_next_task=False,
            subtitle_config=SubtitleConfig(need_split=False, need_translate=False, need_optimize=False,
                                           subtitle_layout="原文在上"),
        )
        result = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False)).run(task)
        batch = BatchTask(str(self.raw), BatchTaskType.SUBTITLE)
        batch.subtitle_config = task.subtitle_config
        batch.current_thread = NS(task=task, untranslated_rows=[])
        worker = BatchProcessThread()
        worker.current_tasks[batch.file_path] = batch
        worker._on_finished_wrapper(batch, None, result.output_path)
        self.assertEqual(batch.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertFalse(Path(task.hallucination_review_target).exists())
        ui = self.ui()
        ui.project_service.load_subtitle_project(str(self.raw), work_output_path=result.output_path)
        ui.workspace.batch_review_file_path = batch.file_path
        ui.workspace.batch_review_config = task.subtitle_config
        def remove(d):
            d.remove.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", remove):
            ui.confirm_and_proceed_to_synthesis()
        with patch.object(worker, "_enqueue"):
            self.assertTrue(worker.resume_synthesis(batch.file_path))
        worker._handle_synthesis_only_task(batch)
        self.assertEqual(batch.status, BatchTaskStatus.COMPLETED)
        self.assertEqual(batch.subtitle_output_path, task.hallucination_review_target)
        self.assertNotIn(OUTRO, Path(batch.subtitle_output_path).read_text(encoding="utf-8-sig"))
        self.assertIn(OUTRO, self.raw.read_text(encoding="utf-8-sig"))

    def test_both_editors_cancel_blocks_original_only_even_when_filtered(self):
        cfg.set(cfg.subtitle_layout, "仅原文", save=False)
        for kind in (SubtitleInterface, SubtitleReviewInterface):
            ui = self.ui(OUTRO, editor=kind)
            with patch.object(ExportHallucinationDialog, "exec_", return_value=0) as ask:
                self.assertFalse(confirm_subtitle_output(ui, main_output=True))
                self.assertFalse(confirm_subtitle_output(ui, all_layouts=True))
                self.assertEqual(ask.call_count, 2)
            self.assertFalse(ui.workspace.dismissed_review_ids)

    def test_one_grouped_decision_reversible_and_rechecked(self):
        ui = self.ui(OUTRO, "普通の会話", OUTRO)
        def choose(d):
            d.remove.click()
            d.rest.click()
            self.assertEqual(d.actions, ["删除", "保留"])
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", choose):
            self.assertTrue(confirm_subtitle_output(ui, all_layouts=True))
        self.assertEqual(ui.model.rowCount(), 2)
        self.assertFalse(ui.project_service.pending_export_hallucinations())
        self.assertTrue(ui.edit_service.undo_last_edit())
        self.assertEqual([r.row for r in ui.project_service.pending_export_hallucinations()], [0, 2])

    def test_kept_source_survives_reload_but_changed_timing_reopens(self):
        subtitles(OUTRO, "本当だ").save(str(self.raw), layout="原文在上")
        ui = self.ui()
        ui.project_service.load_subtitle_project(str(self.raw), video_path=str(self.video))
        def keep(d):
            d.rest.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", keep):
            self.assertTrue(confirm_export_hallucinations(ui))
        ui.project_service.save_project_subtitle(str(self.out), freeze_all=True)
        fresh = self.ui()
        fresh.project_service.load_subtitle_project(str(self.raw), video_path=str(self.video))
        self.assertFalse(fresh.project_service.pending_export_hallucinations())
        fresh.model._data["1"]["end_time"] += 500
        self.assertEqual([r.row for r in fresh.project_service.pending_export_hallucinations()], [0])

    def test_retry_runs_fresh_for_correct_identity_after_delete_and_stops_export(self):
        ui = self.ui(OUTRO, "普通の会話", OUTRO)
        def choose(d):
            d.remove.click()
            d.table.selectRow(1)
            d.retry.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", choose), patch.object(
            ui.dialog_coordinator, "open_row_retranscribe_dialog", return_value=RetranscribeDialogOutcome(),
        ) as retry, patch.object(ui, "save_current_subtitle") as save:
            ui.confirm_and_proceed_to_synthesis()
            save.assert_not_called()
            retry.assert_called_once_with([1], multipass_mode=True, deep_whisper=True,
                                          force_fresh=True, approved_frozen_ids=frozenset())
        self.assertEqual([r.row for r in ui.project_service.pending_export_hallucinations()], [1])

    def test_changed_project_or_row_cannot_delete(self):
        for change in ("project", "row"):
            ui = self.ui(OUTRO)
            def choose(d):
                d.remove.click()
                if change == "project":
                    ui.workspace.project_generation += 1
                else:
                    ui.model._data["1"]["original_subtitle"] = "別の会話"
                return 1
            with patch.object(ExportHallucinationDialog, "exec_", choose), patch(CONTROLS + "InfoBar"):
                self.assertFalse(confirm_export_hallucinations(ui))
            self.assertEqual(ui.model.rowCount(), 1)

    def test_frozen_retry_cancel_preserves_freeze_and_only_applied_row_reopens(self):
        subtitles(OUTRO, OUTRO).save(str(self.raw), layout="原文在上")
        ui = self.ui()
        ui.project_service.load_subtitle_project(str(self.raw), video_path=str(self.video))
        for row in ui.model._data.values():
            row["review_status"] = "frozen"
        def retry(d):
            d.table.selectAll()
            d.retry.click()
            return 1
        def statuses():
            return [row["review_status"] for row in ui.model._data.values()]
        with patch.object(ExportHallucinationDialog, "exec_", retry), patch.object(
            QMessageBox, "question", return_value=QMessageBox.Yes,
        ), patch("app.components.row_retranscribe_dialog.RowRetranscribeDialog") as recognize:
            recognize.return_value.exec_.return_value = 0
            self.assertFalse(confirm_export_hallucinations(ui))
            self.assertEqual(statuses(), ["frozen", "frozen"])
            recognize.return_value.exec_.return_value = 1
            recognize.return_value.retranslate_after_accept = False
            recognize.return_value.selected_replacements.return_value = [{"row_index": 1, "text": "こんばんは"}]
            self.assertFalse(confirm_export_hallucinations(ui))
            self.assertEqual(statuses(), ["frozen", "pending"])
            self.assertEqual(ui.model._data["2"]["original_subtitle"], "こんばんは")
            self.assertTrue(ui.edit_service.undo_last_edit())
            self.assertEqual(statuses(), ["frozen", "frozen"])

    def test_keep_does_not_waive_stale_translation(self):
        ui = self.ui(OUTRO, "普通の会話")
        ui.model._data["2"]["basis_status"] = "mismatch"
        def keep(d):
            d.rest.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", keep), patch(CONTROLS + "QMessageBox") as msg:
            msg.return_value.clickedButton.return_value = None
            self.assertFalse(confirm_subtitle_output(ui, all_layouts=True))
            self.assertNotIn("继续导出", [c.args[0] for c in msg.return_value.addButton.call_args_list])

    def test_direct_pipeline_stages_and_batch_force_cannot_skip_decision(self):
        subtitles("普通の会話", OUTRO).save(str(self.raw), layout="原文在上")
        task = SubtitleTask(
            subtitle_path=str(self.raw), video_path=str(self.video), output_path=str(self.out),
            need_next_task=True, review_before_synthesis=False,
            subtitle_config=SubtitleConfig(need_split=False, need_translate=False, need_optimize=False,
                                           subtitle_layout="原文在上"),
        )
        runner = SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False))
        result = runner.run(task)
        self.assertFalse(self.out.exists())
        self.assertTrue(Path(result.output_path).is_file())
        self.assertEqual(task.hallucination_review_target, str(self.out))
        self.assertEqual(task.hallucination_rows, ["2"])
        batch = BatchTask(str(self.video), BatchTaskType.FULL_PROCESS, review_before_synthesis=False)
        batch.source_subtitle_path = str(self.raw)
        batch.subtitle_output_path = result.output_path
        batch.subtitle_config = task.subtitle_config
        batch.status = BatchTaskStatus.NEEDS_REVIEW
        worker = BatchProcessThread()
        worker.current_tasks[batch.file_path] = batch
        self.assertFalse(worker.resume_synthesis(batch.file_path, force=True))
        self.assertEqual(batch.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(batch.untranslated_rows, [])
        self.assertEqual(batch.hallucination_rows, ["2"])
        ui = self.ui()
        ui.project_service.load_subtitle_project(str(self.raw), video_path=str(self.video))
        def keep(d):
            d.rest.click()
            return 1
        with patch.object(ExportHallucinationDialog, "exec_", keep):
            self.assertTrue(confirm_export_hallucinations(ui))
        ui.project_service.save_project_subtitle(result.output_path, freeze_all=True)
        with patch.object(worker, "_enqueue"):
            self.assertTrue(worker.resume_synthesis(batch.file_path))
        self.assertFalse(batch.hallucination_rows)
        published = worker._publish_staged_soft_subtitle(batch, str(self.video), result.output_path,
                                                         subtitle_config=batch.subtitle_config)
        self.assertIn(OUTRO, Path(published).read_text(encoding="utf-8-sig"))

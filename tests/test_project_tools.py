import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import QEvent, QPoint
from PyQt5.QtWidgets import QMessageBox
from qfluentwidgets import RoundMenu

from app.application.project_tools import (
    apply_series_template, delivered_track, load_series_template, review_sources, save_series_template,
    scan_delivered_tracks,
)
from app.components.dialogue_cleanup import DialogueCleanupDialog
from app.config import PROJECT_URL, VERSION
from app.common.config import cfg
from app.core.bk_asr.vocal_separator import SEPARATOR_VERSION, _stamp
from app.core.subtitle_processor.translation_context import GlossaryEntry, ProjectTranslationContext
from app.core.subtitle_processor.translation_state import ProjectTranslationState, StateConflictError, saved_input_identity
from app.core.bk_asr.asr_data import ASRData
from app.core.entities import SubtitleConfig
from app.core.task_factory import TaskFactory
from app.view.home_interface import HomeInterface
from app.view.setting_interface import SettingInterface
from app.view.task_creation_interface import RecentTaskRow


class ProjectToolsTests(IsolatedQtTestCase):
    delete_widgets = True

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cfg.set(cfg.work_dir, str(self.root / "work"), save=False)
        self.media = self.root / "example.mp4"
        self.media.write_bytes(b"sample")
        self.source = TaskFactory.work_project_dir(str(self.media)) / "subtitle" / "example.raw.srt"
        self.source.parent.mkdir(parents=True)
        self.source.write_text("1\n00:00:00,000 --> 00:00:01,600\nおはよう\n", encoding="utf-8")
        self.lang = cfg.target_language.value.value

    def home(self):
        home = HomeInterface()
        self._widgets.append(home)
        return home

    def test_series_preserves_manual_rules_and_does_not_transfer_unconfirmed_names(self):
        initial, path = ProjectTranslationContext.load(str(self.source), str(self.media))
        initial.set_glossary_for_language(self.lang, [
            GlossaryEntry("A", "保留"), GlossaryEntry("B", "驳回", status="rejected")])
        initial.save(path)
        template = self.root / "series.json"
        initial.set_glossary_for_language(self.lang, [
            GlossaryEntry("A", "覆盖"), GlossaryEntry("B", "不恢复"), GlossaryEntry("C", "新词"),
            GlossaryEntry("D", "未确认", status="model_suggested"), GlossaryEntry("E", "已停用", enabled=False)])
        self.assertEqual(save_series_template(initial, self.lang, template), 3)
        with self.assertRaises(ValueError):
            load_series_template(template, "different")
        data = load_series_template(template, self.lang)
        self.assertEqual(apply_series_template(data, self.source, self.media, self.lang), 1)
        self.assertEqual(apply_series_template(data, self.source, self.media, self.lang), 0)
        ctx, _ = ProjectTranslationContext.load(str(self.source), str(self.media))
        self.assertEqual({e.source: e.target for e in ctx.verified_glossary(self.lang)}, {"A": "保留", "C": "新词"})

    def test_template_is_bound_to_one_task_before_start_and_applied_before_review(self):
        home = self.home()
        creation = home.task_creation_interface
        page = home.transcription_interface
        creation.series_template = {"target_language": self.lang, "glossary": [GlossaryEntry("花", "花儿").to_dict()]}
        with patch.object(page, "set_task") as assign, patch.object(page, "process"):
            home.switch_to_transcription(str(self.media))
            page.task = assign.call_args.args[0]
        self.assertIsNone(creation.series_template)
        with patch.object(home.asr_review_interface, "enter_from_transcription") as enter:
            home.switch_to_asr_review(str(self.source), str(self.media))
            enter.assert_called_once()
        ctx, _ = ProjectTranslationContext.load(str(self.source), str(self.media))
        self.assertEqual(ctx.verified_glossary(self.lang)[0].source, "花")
        self.assertIsNone(page.task.series_template)

    def test_open_media_offline_and_relink_only_matching_video(self):
        ocr = self.source.with_name("example.ocr.srt")
        self.source.rename(ocr)
        state, path = ProjectTranslationState.load(str(ocr), str(self.media))
        data = ASRData.from_subtitle_file(str(ocr))
        data.segments[0].translated_text = "早安"
        state.sync_from_segments(data.segments, freeze_all=True, action="confirm_freeze")
        target = ocr.with_name("example.reviewed.srt")
        data.save(str(target), layout="原文在上")
        state.record_reviewed_subtitle(ocr, target, [data.segments[0].segment_id])
        state.save(path)
        renamed = self.media.with_name("renamed.mp4")
        self.media.rename(renamed)
        home = self.home()
        with (patch("app.view.task_creation_interface.QFileDialog.getOpenFileName", return_value=(str(ocr), "")),
              patch("app.core.subtitle_media.find_media", return_value=None)):
            home.task_creation_interface.open_project_button.click()
        ws = home.subtitle_workspace
        self.assertEqual(ws.state_snapshot[0], path)
        self.assertEqual(ws.model._data["1"]["translated_subtitle"], "早安")
        self.assertEqual(ws.active_project_context.project_id, state.project_id)
        self.assertFalse(ws.audition_media_path)
        wrong = self.root / "wrong.mp4"
        wrong.write_bytes(b"other video")
        with self.assertRaises(StateConflictError):
            ws.project_service.link_media(str(wrong))
        self.assertFalse(ws.audition_media_path)
        ws.project_service.link_media(str(renamed))
        self.assertEqual(ws.state_snapshot[0], path)
        self.assertEqual(ws.audition_media_path, str(renamed))
        ocr.write_bytes(b"modified")
        self.assertIsNone(saved_input_identity(ocr))

    def test_reopen_ocr_from_recent_and_burn_only_after_confirmation(self):
        cfg.set(cfg.soft_subtitle, True, save=False)
        cfg.set(cfg.need_video, False, save=False)
        ocr = self.source.with_name("example.ocr (2).srt")
        self.source.rename(ocr)
        ocr.with_name("example.reviewed.srt").write_bytes(b"other")
        self.assertEqual(review_sources(self.media), [ocr])
        home = self.home()
        home.subtitle_optimization_interface.task = SimpleNamespace(
            video_path="previous.mp4", subtitle_config=SubtitleConfig(
                need_translate=True, target_language="上个工程", subtitle_layout="仅译文"))
        creation = home.task_creation_interface
        creation.record_recent_task(str(self.media))
        first = creation.recent_list_layout.itemAt(0).widget()
        self.assertIsInstance(first, RecentTaskRow)
        page = home.subtitle_review_interface
        synth = home.video_synthesis_interface
        with (patch("app.view.subtitle_review_interface.is_audio_only_media", return_value=False),
              patch("app.view.home_interface.is_audio_only_media", return_value=False),
              patch("app.core.task_factory.is_audio_only_media", return_value=False),
              patch.object(synth, "process") as render, patch.object(synth, "set_task") as assign):
            first.project_btn.click()
            self.assertEqual(Path(page.workspace.subtitle_path), ocr)
            self.assertFalse(page.burn_in_btn.isHidden())
            with patch.object(page, "_confirm_untranslated_rows", return_value=False):
                page.burn_in_btn.click()
            render.assert_not_called()
            original = ocr.read_bytes()
            self.media.with_suffix(".srt").write_bytes(b"existing")
            cfg.set(cfg.subtitle_layout, "仅原文", save=False)
            with patch.object(page, "save_current_subtitle", wraps=page.save_current_subtitle) as save:
                page.burn_in_btn.click()
            save.assert_called_once_with(notify=False, freeze_all=True, publish=True)
            render.assert_called_once()
            self.assertTrue(assign.call_args.args[0].synthesis_config.should_render_video)
            self.assertEqual(Path(assign.call_args.args[0].output_path).stem, "example字幕")
            self.assertEqual(ocr.read_bytes(), original)
            self.assertEqual(self.media.with_suffix(".srt").read_bytes(), b"existing")
            target = Path(assign.call_args.args[0].subtitle_path)
            self.assertTrue(target.is_file())
            self.assertNotEqual(target, ocr)
            self.assertTrue(cfg.soft_subtitle.value)
            self.assertFalse(cfg.need_video.value)

    def test_voice_project_can_burn_from_export_menu_using_current_language(self):
        cfg.set(cfg.soft_subtitle, True, save=False)
        home = self.home()
        page = home.subtitle_review_interface
        synth = home.video_synthesis_interface
        with (patch("app.view.subtitle_review_interface.is_audio_only_media", return_value=False),
              patch("app.view.home_interface.is_audio_only_media", return_value=False),
              patch("app.core.task_factory.is_audio_only_media", return_value=False),
              patch.object(synth, "process") as render, patch.object(synth, "set_task") as assign):
            self.assertTrue(home.resume_last_session(str(self.source), str(self.media)))
            self.assertTrue(page.burn_in_btn.isHidden())
            self.assertTrue(page.burn_in_action.isEnabled())
            cfg.set(cfg.subtitle_layout, "原文在上", save=False)
            page.workspace.target_language = "简体中文"
            page.model._data["1"]["translated_subtitle"] = "早安"
            with patch.object(page, "save_current_subtitle", return_value=str(self.source)):
                page.burn_in_action.trigger()
            render.assert_called_once()
            self.assertEqual(Path(assign.call_args.args[0].output_path).stem, "example中文字幕")
            self.assertTrue(cfg.soft_subtitle.value)

    def _delivered_project(self):
        state, path = ProjectTranslationState.load(str(self.source), str(self.media))
        output = self.root / "delivery.srt"
        output.write_bytes(b"output")
        track = self.source.parent.parent / "audio" / "dialogue_16k.wav"
        track.parent.mkdir()
        track.write_bytes(b"audio")
        track.with_name("tracks.json").write_text(json.dumps(dict(
            media_fingerprint=state.media_fingerprint, separator=SEPARATOR_VERSION, dialogue_stamp=_stamp(track))))
        state.record_reviewed_subtitle(self.source, output, ["s1"], draft=True)
        state.save(path)
        with self.assertRaises(ValueError):
            delivered_track(str(self.media))
        state.record_reviewed_subtitle(self.source, output, ["s1"])
        state.save(path)
        return track, output

    def test_cleanup_requires_verified_publication_and_unchanged_audio_after_confirmation(self):
        track, output = self._delivered_project()
        approved = delivered_track(str(self.media))
        ui = self.home().task_creation_interface
        ui.record_recent_task(str(self.media))
        row = ui.recent_list_layout.itemAt(0).widget()
        with patch("app.application.project_tools.QFile") as file:
            row.customContextMenuRequested.emit(QPoint(0, 0))
            self.app.sendPostedEvents(None, QEvent.DeferredDelete)
            menu = row.findChild(RoundMenu)
            self.assertTrue(menu.isVisible())
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as question:
                next(a for a in menu.actions() if "清理" in a.text()).trigger()
            menu.close()
            question.assert_called_once()
            file.assert_not_called()
            approved.recycle()
            file.assert_called_once_with(str(track))
            file.return_value.moveToTrash.assert_called_once()
            output.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                approved.recycle()
            output.write_bytes(b"output")
            track.write_bytes(b"replacement audio")
            with self.assertRaises(ValueError):
                approved.recycle()
            file.return_value.moveToTrash.assert_called_once()

    def test_scan_offline_excludes_unconfirmed_files_and_revalidates_each_choice(self):
        track, output = self._delivered_project()
        self.media.rename(self.root / "moved.mp4")
        unknown = Path(cfg.work_dir.value) / "orphan" / "audio" / track.name
        unknown.parent.mkdir(parents=True)
        unknown.write_bytes(b"other")
        tracks, found = scan_delivered_tracks()
        self.assertEqual((found, [t.track for t in tracks]), (2, [track]))
        self.assertEqual(tracks[0].size, track.stat().st_size)
        drafts = track.parent.parent / "review_drafts"
        drafts.mkdir()
        (drafts / "open.json").write_text("{}")
        self.assertEqual(scan_delivered_tracks()[0], [])
        with patch("app.application.project_tools.QFile") as file:
            with self.assertRaises(ValueError):
                tracks[0].recycle()
            (drafts / "open.json").unlink()
            file.return_value.moveToTrash.return_value = False
            with self.assertRaises(OSError):
                tracks[0].recycle()
            output.write_bytes(b"changed")
            self.assertEqual(scan_delivered_tracks()[0], [])
            file.return_value.moveToTrash.assert_called_once()
        self.assertTrue(track.exists() and unknown.exists())

    def test_settings_link_and_cleanup_dialog_cancel_selection_and_recycle(self):
        track, _ = self._delivered_project()
        self.media.rename(self.root / "moved.mp4")
        settings = SettingInterface()
        self._widgets.append(settings)
        self.assertEqual(VERSION, "1.0")
        self.assertIn(VERSION, settings.aboutCard.contentLabel.text())
        self.assertEqual(settings.projectCard.linkButton.getUrl().toString(), PROJECT_URL)
        def inspect(dialog):
            self.assertEqual([item.track for item in dialog.selected()], [track])
            box = dialog.choices[0][0]
            box.click()
            self.assertFalse(dialog.yesButton.isEnabled())
            self.assertFalse(dialog.selected())
            box.click()
            self.assertTrue(dialog.yesButton.isEnabled())
            return 1

        with patch("app.application.project_tools.QFile") as file:
            with patch.object(DialogueCleanupDialog, "exec_", return_value=0):
                settings.cleanupTracksCard.clicked.emit()
            file.assert_not_called()
            with patch.object(DialogueCleanupDialog, "exec_", inspect):
                settings.cleanupTracksCard.clicked.emit()
            file.assert_called_once_with(str(track))
            file.return_value.moveToTrash.assert_called_once()

    def test_scan_handles_legacy_published_records_and_moved_delivery_opt_in(self):
        track, output = self._delivered_project()
        state, path = ProjectTranslationState.load(str(self.source), str(self.media))
        # Simulate a pre-status legacy published record (output outside work-dir, no "status" key).
        state.reviewed_subtitle.pop("status", None)
        state.save(path)
        tracks, found = scan_delivered_tracks()
        self.assertEqual((found, len(tracks)), (1, 1))
        self.assertTrue(tracks[0].delivery_present)

        # A legacy record pointing inside the project work directory is not treated as published.
        internal = self.source.with_name("example.srt")
        internal.write_bytes(b"draft")
        state.record_reviewed_subtitle(self.source, internal, ["s1"])
        state.reviewed_subtitle.pop("status", None)
        state.save(path)
        self.assertEqual(scan_delivered_tracks()[0], [])

        # Restore published record, then move both video and exported SRT away.
        state.record_reviewed_subtitle(self.source, output, ["s1"])
        state.save(path)
        self.media.rename(self.root / "archived.mp4")
        output.unlink()
        tracks, found = scan_delivered_tracks()
        self.assertEqual((found, len(tracks)), (1, 1))
        self.assertFalse(tracks[0].delivery_present)
        # Single-media right-click cleanup still requires the delivery on disk.
        with self.assertRaises(ValueError):
            delivered_track(str(self.root / "archived.mp4"))

        # Moved-delivery tracks are unchecked by default in the dialog and require explicit opt-in.
        settings = SettingInterface()
        self._widgets.append(settings)

        def opt_in(dialog):
            self.assertEqual(dialog.selected(), [])
            self.assertFalse(dialog.yesButton.isEnabled())
            dialog.choices[0][0].click()
            self.assertEqual([item.track for item in dialog.selected()], [track])
            return 1

        with patch("app.application.project_tools.QFile") as file:
            with patch.object(DialogueCleanupDialog, "exec_", opt_in):
                settings.cleanupTracksCard.clicked.emit()
            file.assert_called_once_with(str(track))
            file.return_value.moveToTrash.assert_called_once()
            # If the exported SRT reappears with unexpected contents, recycle still refuses.
            output.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                tracks[0].recycle()

    def test_transcription_retry_and_manual_ocr_preserve_series_template(self):
        home = self.home()
        creation = home.task_creation_interface
        page = home.transcription_interface
        card = page.video_info_card
        template = {"target_language": self.lang, "glossary": [GlossaryEntry("杜氏", "杜氏").to_dict()]}
        creation.series_template = template
        with patch.object(page, "process"):
            home.switch_to_transcription(str(self.media))
        self.assertEqual(page.task.series_template, template)
        card.video_info = type("Info", (), {"file_path": str(self.media)})()
        with patch("app.view.transcription_interface.TranscriptThread") as worker:
            card.start_transcription(need_create_task=True)
            worker.return_value.start.assert_called_once()
        self.assertEqual(page.task.series_template, template)
        card.is_processing = False
        page.is_processing = False
        with patch("scripts.ocr_app.OcrJob") as ocr_job, patch.object(card, "launch_ocr"):
            card.start_ocr(manual=True, trial=False)
            ocr_job.assert_called_once()
        self.assertEqual(page.task.series_template, template)
        other = self.root / "other.mp4"
        other.write_bytes(b"other")
        card.video_info = type("Info", (), {"file_path": str(other)})()
        with patch("app.view.transcription_interface.TranscriptThread"):
            card.start_transcription(need_create_task=True)
        self.assertIsNone(page.task.series_template)

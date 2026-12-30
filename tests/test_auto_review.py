"""Exercise the real translation, review, persistence and batch hand-offs offline."""
import json
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from threading import Thread
from unittest.mock import Mock, call, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon, QWidget

from app.common.config import cfg
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.bk_asr.row_retranscriber import MultiPassCandidate, MultiPassRowResult
from app.core.entities import (
    BatchTaskStatus, BatchTaskType, LLMServiceEnum, TargetLanguageEnum, TranscribeLanguageEnum, TranslatorServiceEnum,
)
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.subtitle_processor.translation_context import GlossaryEntry, ProjectTranslationContext
from app.core.task_factory import TaskFactory
from app.core.task_scheduler import ResourceLane
from app.thread.batch_process_thread import BatchTask
from app.view.batch_activity import BatchActivity
from app.view.batch_process_interface import BatchProcessInterface
from app.view.home_interface import HomeInterface
from app.view.setting_interface import SettingInterface
from app.view.main_window import MainWindow
from app.view.task_creation_interface import _load_last_session
from app.view.subtitle_review_interface import _semantic_agent_ids


def write_source(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ASRData([ASRDataSeg("明日会いましょう", 0, 1800), ASRDataSeg("駅にいます", 2000, 3500)]).save(
        str(path), layout="仅原文",
    )


class Transcript(QThread):
    finished = pyqtSignal(object)
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)

    def __init__(self, task):
        super().__init__()
        self.task = task

    def run(self):
        write_source(self.task.output_path)
        self.finished.emit(self.task)

    def stop(self):
        self.requestInterruption()


class Translator:
    skipped_rows = ()

    def translate_subtitle(self, data):
        for seg, text in zip(data.segments, ("明天见吧", "在车站")):
            seg.translated_text = text
            seg.translation_language = "简体中文"
        return data

    def stop(self):
        pass


def semantic_reply(**kwargs):
    text = json.dumps({"issues": [
        {"id": 1, "quote": "明日", "kind": "homophone", "reason": "疑似近音错听"},
        {"id": 2, "quote": "车站", "kind": "translation", "reason": "译文用词存疑"},
    ]})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])


def listen(media, targets, *args, **kwargs):
    return [MultiPassRowResult(*target, candidates=[MultiPassCandidate("明後日会いましょう", ["千问快听"])],
                               qwen_text="明後日会いましょう") for target in targets]


class BatchTrayTests(IsolatedQtTestCase):
    delete_widgets = True

    def test_tray_click_restores_window_and_timer_hides_icon(self):
        window = QWidget()
        self._widgets.append(window)
        activity = BatchActivity(window)
        with (patch.object(QApplication, "platformName", return_value="windows"),
              patch.object(QSystemTrayIcon, "isSystemTrayAvailable", return_value=True),
              patch.object(QSystemTrayIcon, "supportsMessages", return_value=True),
              patch.object(QSystemTrayIcon, "show"), patch.object(QSystemTrayIcon, "hide") as hide,
              patch.object(QSystemTrayIcon, "showMessage") as message,
              patch.object(window, "isMinimized", return_value=True),
              patch.object(window, "showNormal") as restore,
              patch.object(window, "raise_"), patch.object(window, "activateWindow") as activate):
            activity.notify("1 部已完成")
            self.assertEqual(message.call_args.args[1], "1 部已完成")
            self.assertTrue(activity._hide_timer.isActive())
            activity.tray.messageClicked.emit()
            self.assertFalse(activity._hide_timer.isActive())
            activity.notify("2 部已完成")
            activity.tray.activated.emit(QSystemTrayIcon.Trigger)
            self.assertEqual((restore.call_count, activate.call_count), (2, 2))
            activity.notify("3 部已完成")
            activity._hide_timer.timeout.emit()
            self.assertEqual(hide.call_count, 3)
            activity.stop()


class AutoReviewTests(IsolatedQtTestCase):
    delete_widgets = True

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for item, value in (
            (cfg.work_dir, str(self.root / "work")), (cfg.review_before_synthesis, False),
            (cfg.auto_review_after_translation, True), (cfg.soft_subtitle, True),
            (cfg.transcribe_language, TranscribeLanguageEnum.JAPANESE),
            (cfg.need_translate, True), (cfg.need_split, False), (cfg.need_optimize, False),
            (cfg.translator_service, TranslatorServiceEnum.GOOGLE),
            (cfg.llm_service, LLMServiceEnum.OPENAI), (cfg.openai_api_base, "https://example.invalid/v1"),
            (cfg.openai_api_key, "test-key-never-save"), (cfg.openai_model, "test-model"),
            (cfg.subtitle_layout, "原文在上"), (cfg.export_all_layouts, True),
        ):
            cfg.set(item, value, save=False)
        self.enterContext(patch("app.view.batch_process_interface.APPDATA_PATH", self.root))
        self.power = self.enterContext(patch("app.view.batch_activity.set_keep_awake", return_value=True))
        self.flash = self.enterContext(patch("app.view.batch_activity.QApplication.alert"))
        self.notify = self.enterContext(patch("app.view.batch_activity.BatchActivity.notify"))
        self.enterContext(patch("app.thread.batch_process_thread.TranscriptThread", Transcript))
        self.enterContext(patch("app.thread.subtitle_thread.TranslatorFactory.create_translator", return_value=Translator()))
        self.client = self.enterContext(patch("app.core.subtitle_processor.semantic_review.OpenAI"))
        self.request = self.client.return_value.chat.completions.create
        self.request.side_effect = semantic_reply
        self.batch_listen = self.enterContext(patch("app.thread.batch_review_thread.multipass_retranscribe_rows",
                                                    side_effect=listen))
        self.home_listen = self.enterContext(patch("app.core.bk_asr.row_retranscriber.multipass_retranscribe_rows",
                                                   side_effect=listen))

    def media(self, name):
        path = self.root / (name + ".wav")
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes(16000 * 2 * 4))
        return str(path)

    def widget(self, cls):
        ui = cls()
        self._widgets.append(ui)
        if isinstance(ui, BatchProcessInterface):
            self.addCleanup(self.stop_batch, ui.batch_thread)
        return ui

    def stop_batch(self, batch):
        batch.stop_all()
        self.assertTrue(batch.wait(3000))

    def wait_until(self, predicate):
        end = time.monotonic() + 6
        while time.monotonic() < end:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        self.fail("timed out waiting for workflow")

    def enqueue(self, ui, name, kind=BatchTaskType.FULL_PROCESS):
        path = self.media(name) if kind != BatchTaskType.SUBTITLE else str(self.root / (name + ".srt"))
        if kind == BatchTaskType.SUBTITLE:
            write_source(path)
        ui.add_task_to_table(path, kind)
        self.assertTrue(ui.start_task(path, notify=False))
        return ui.batch_thread.current_tasks[path]

    def wait_review(self, *tasks):
        self.wait_until(lambda: all(t.status in (BatchTaskStatus.NEEDS_REVIEW, BatchTaskStatus.FAILED,
                                                  BatchTaskStatus.COMPLETED) for t in tasks))
        for task in tasks:
            self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW, task.error_message)
        self.app.processEvents()

    def test_setting_and_single_media_auto_run_once_even_with_ordinary_review_disabled(self):
        cfg.set(cfg.auto_review_after_translation, False, save=False)
        settings = self.widget(SettingInterface)
        media = self.media("single")
        src = TaskFactory.create_transcribe_task(media).output_path
        write_source(src)
        self.assertFalse(TaskFactory.create_subtitle_task(src, media, True).stage_for_review)
        settings.autoReviewCard.switchButton.setChecked(True)
        self.assertTrue(cfg.auto_review_after_translation.value)
        home = self.widget(HomeInterface)
        cfg.set(cfg.asr_review_mode, "smart", save=False)
        home.switch_to_asr_review(src, media)
        ws = home.subtitle_workspace
        cfg.set(cfg.auto_review_after_translation, False, save=False)
        self.wait_until(lambda: not ws.is_processing and ws.semantic_report is not None)
        self.assertIs(home.stackedWidget.currentWidget(), home.subtitle_review_interface)
        self.assertEqual(ws.semantic_report.scanned, 2)
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "明日会いましょう")
        self.assertEqual(len(ws.project_service.load_relisten_cache(media_path=media)), 1)
        self.assertFalse(list(self.root.glob("*.srt")))
        home.open_subtitle_review()
        self.assertEqual((self.request.call_count, self.home_listen.call_count), (1, 1))

    def test_single_wait_for_evidence_can_be_cancelled_and_only_starts_once(self):
        home = self.widget(HomeInterface)
        ui = home.subtitle_review_interface
        media = self.media("waiting")
        src = TaskFactory.create_transcribe_task(media).output_path
        write_source(src)
        task = TaskFactory.create_subtitle_task(src, media, True)
        ui.workspace.task = task
        with patch.object(ui._shadow_jobs, "worker", object()), patch.object(ui, "start_semantic_scan") as start:
            ui.start_post_translation_review(task)
            self.assertTrue(ui.is_processing)
            ui.cancel_active_operation()
            ui._on_shadow_result(None, "")
            start.assert_not_called()
            self.assertFalse(ui.is_processing)
            ui.start_post_translation_review(task)
            ui.workspace.project_generation += 1
            ui._on_shadow_result(None, "")
            start.assert_not_called()
            self.assertFalse(ui.is_processing)
            self.assertFalse(ui.task_progress.timer.isActive())
            self.assertIn("已取消", ui.task_progress.status_label.text())
            ui.start_post_translation_review(task)
            start.assert_not_called()
            ui._on_shadow_result(None, "")
            ui._on_shadow_result(None, "")
            start.assert_called_once_with(auto_listen=True, config=task.subtitle_config)
            self.assertFalse(ui.is_processing)

    def test_config_only_never_builds_draft_but_standalone_translation_still_does(self):
        source = str(self.root / "standalone.srt")
        write_source(source)
        with patch.object(TaskFactory, "work_project_dir", wraps=TaskFactory.work_project_dir) as project:
            config = TaskFactory.create_subtitle_config()
            self.assertEqual(config.llm_model, "test-model")
            project.assert_not_called()
            task = TaskFactory.create_subtitle_task(source)
            project.assert_called_once_with(source)
        self.assertEqual(task.subtitle_config, config)
        self.assertTrue(task.stage_for_review)
        self.assertEqual(Path(task.output_path).parent.name, "review")
        self.assertEqual(Path(task.deferred_output), self.root / "standalone-字幕.srt")

    def test_trans_sub_progress_matches_translation_and_review_settings(self):
        batch = self.widget(BatchProcessInterface).batch_thread
        values = []
        batch.task_progress.connect(lambda path, value, text: values.append(value))
        for auto, translate, expected in ((True, False, 50), (False, True, 50), (True, True, 33)):
            cfg.set(cfg.need_translate, translate, save=False)
            task = BatchTask("movie.wav", BatchTaskType.TRANS_SUB, auto_review_after_translation=auto)
            batch._on_trans_sub_progress_wrapper(task, 100, "")
            task.subtitle_config = TaskFactory.create_subtitle_config()
            cfg.set(cfg.need_translate, not translate, save=False)
            batch._on_trans_sub_subtitle_progress_wrapper(task, 0, "")
            self.assertEqual(values[-2:], [expected, expected])

    def test_manual_srt_save_and_reopen_defer_all_layouts_until_confirmation(self):
        home = self.widget(HomeInterface)
        source = self.root / "simple.srt"
        write_source(source)
        original = source.read_bytes()
        existing = self.root / "simple-字幕.srt"
        existing.write_bytes(b"hand edited")
        self.assertTrue(home.open_subtitle_file_from_home(str(source)))
        ws = home.subtitle_workspace
        home.subtitle_optimization_interface.start_subtitle_optimization()
        self.wait_until(lambda: not ws.is_processing and ws.semantic_report is not None)
        self.assertTrue(home.subtitle_review_interface.save_current_subtitle(notify=False))
        self.assertEqual(set(self.root.rglob("*.srt")), {source, existing, Path(ws.work_output_path)})
        self.assertEqual(Path(ws.publish_output_path), existing)
        restored = self.widget(HomeInterface)
        self.assertTrue(restored.resume_last_session(str(source)))
        self.assertTrue(restored.subtitle_workspace.auto_review_pending)
        self.assertEqual(restored.subtitle_workspace.semantic_report.scanned, 2)
        self.assertEqual(self.request.call_count, 1)

        def confirm(box):
            next(btn for btn in box.buttons() if btn.text() == "继续导出").click()

        with patch.object(QMessageBox, "exec_", confirm):
            restored.subtitle_review_interface.confirm_and_proceed_to_synthesis()
        self.assertFalse(restored.subtitle_workspace.auto_review_pending)
        self.assertEqual(existing.read_bytes(), b"hand edited")
        self.assertEqual(source.read_bytes(), original)
        self.assertTrue((self.root / "simple-字幕 (2).srt").is_file())
        for layout in ("原文在上", "译文在上", "仅原文", "仅译文"):
            self.assertTrue((self.root / f"simple-{layout}.srt").is_file())

    def test_skipped_translation_with_existing_text_is_visible_after_batch_review(self):
        ui = self.widget(BatchProcessInterface)
        skipped = ({"row_key": "2", "stage": "translate", "reason": "保留旧译"},)
        with patch.object(Translator, "skipped_rows", skipped):
            task = self.enqueue(ui, "skipped")
            self.wait_review(task)
        self.assertFalse(task.untranslated_rows)
        self.assertIn("跳过翻译 1 行", ui.task_table.item(0, 3).text())
        self.assertIn("保留旧译", ui.task_table.item(0, 3).toolTip())

    def test_batch_invalid_reply_recovers_only_failed_rows_before_listening(self):
        cfg.set(cfg.thread_num, 1, save=False)
        sent = []

        def partial(**kwargs):
            ids = [r[0] for r in json.loads(kwargs["messages"][1]["content"])["rows"]]
            sent.append(ids)
            if ids == [1]:
                text = '{"issues":[{"id":1,"quote":"明日","kind":"homophone","reason":"近音疑点"}]}'
            elif ids == [2] and sent.count([2]) == 2:
                text = '{"issues":[]}'
            else:
                text = '{"issues":'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])

        self.request.side_effect = partial
        ui = self.widget(BatchProcessInterface)
        task = self.enqueue(ui, "repair")
        self.wait_review(task)
        self.assertEqual(sent, [[1, 2], [1], [2], [2]])
        self.assertFalse(task.review_incomplete, task.review_summary)
        self.assertIn("2/2", task.review_summary)
        self.batch_listen.assert_called_once()
        self.assertEqual(len(self.batch_listen.call_args.args[1]), 1)
        self.assertFalse(list(self.root.glob("*.srt")))

    def test_series_queue_restores_confirmed_terms_and_applies_before_translation(self):
        ui = self.widget(BatchProcessInterface)
        template = self.root / "season.json"
        language = cfg.target_language.value.value
        template.write_text(json.dumps({
            "format": "series-glossary-v1", "target_language": language,
            "glossary": [GlossaryEntry("花子", "小花").to_dict()],
        }), encoding="utf-8")
        first = self.media("episode1")
        ui.add_task_to_table(first, BatchTaskType.TRANS_SUB)
        with patch("app.view.batch_process_interface.QFileDialog.getOpenFileName", return_value=(str(template), "")):
            ui.series_btn.click()
        self.assertEqual(ui.series_name, "season")
        template.unlink()
        reopened = self.widget(BatchProcessInterface)
        self.assertEqual(reopened.series_template, ui.series_template)
        self.assertNotIn("test-key-never-save", reopened._queue_path.read_text(encoding="utf-8"))
        cfg.set(cfg.target_language, TargetLanguageEnum.ENGLISH, save=False)
        with patch.object(reopened, "_warn_series_language") as warning:
            self.assertEqual(reopened.start_all_tasks(), 0)
            warning.assert_called_once()
        self.assertFalse(reopened.start_task(first, notify=False))
        cfg.set(cfg.target_language, TargetLanguageEnum(language), save=False)
        self.assertEqual(reopened.start_all_tasks(), 1)
        tasks = [reopened.batch_thread.current_tasks[first], self.enqueue(reopened, "episode2"),
                 self.enqueue(reopened, "standalone", BatchTaskType.SUBTITLE)]
        self.wait_review(*tasks)
        for task in tasks:
            media = task.file_path if task.task_type != BatchTaskType.SUBTITLE else None
            ctx, _ = ProjectTranslationContext.load(task.source_subtitle_path, media)
            self.assertEqual([(e.source, e.target) for e in ctx.verified_glossary(language)], [("花子", "小花")])
        reopened._clear_series()
        last = self.enqueue(reopened, "another")
        self.wait_review(last)
        ctx, _ = ProjectTranslationContext.load(last.source_subtitle_path, last.file_path)
        self.assertFalse(ctx.verified_glossary(language))

    def test_batch_resumes_after_review_only_and_reopens_report_and_qwen(self):
        ui = self.widget(BatchProcessInterface)
        batch = ui.batch_thread
        lanes = []

        def record(media, targets, *args, **kwargs):
            lanes.append(batch.scheduler.active_lane_of(media))
            return listen(media, targets, *args, **kwargs)

        self.batch_listen.side_effect = record
        first = self.enqueue(ui, "first")
        second = self.enqueue(ui, "second", BatchTaskType.TRANS_SUB)
        cfg.set(cfg.auto_review_after_translation, False, save=False)
        self.wait_review(first, second)
        self.assertEqual(lanes, [ResourceLane.GPU, ResourceLane.GPU])
        self.assertEqual(batch.scheduler.active_count(), 0)
        self.assertFalse(list(self.root.glob("*.srt")))
        for task in (first, second):
            self.assertFalse(task.review_incomplete, task.review_summary)
            self.assertIn("2/2", task.review_summary)
            self.assertIn("1/1", task.review_summary)
            self.assertFalse(batch.resume_synthesis(task.file_path, force=True))
        ui._save_queue()
        self.assertNotIn("test-key-never-save", ui._queue_path.read_text("utf-8"))
        reopened = self.widget(BatchProcessInterface)
        self.assertIn("已体检", reopened.task_table.item(0, 3).text())
        self.assertIn("2/2", reopened.task_table.item(0, 3).toolTip())
        task = reopened.batch_thread.current_tasks[second.file_path]
        self.assertFalse(task.synthesis_config.should_render_video)
        home = self.widget(HomeInterface)
        opened = []
        reopened.open_review_requested.connect(lambda sub, media: opened.append(
            home.resume_last_session(sub, media, work_output_path=task.subtitle_output_path,
                                     batch_review=True, batch_config=task.subtitle_config)))
        reopened.on_table_double_clicked(reopened.task_table.model().index(1, 0))
        self.assertEqual(opened, [True])
        ws = home.subtitle_workspace
        self.assertEqual(ws.semantic_report.scanned, 2)
        self.assertEqual(len(ws.semantic_report.findings), 2)
        self.assertEqual(ws.model._data["1"]["original_subtitle"], "明日会いましょう")
        self.assertTrue(home.subtitle_review_interface._has_multipass_cache(0))
        self.assertFalse(home.subtitle_review_interface._has_multipass_cache(1))
        home.subtitle_review_interface.start_semantic_scan(auto_listen=True)
        self.wait_until(lambda: not ws.is_processing)
        self.home_listen.assert_not_called()
        self.assertEqual(ws.semantic_report.cache_hits, 2)
        home.subtitle_review_interface.batch_review_confirmed.connect(
            lambda path: reopened.resume_synthesis_task(path, notify=False, from_review=True))
        def confirm(box):
            next(btn for btn in box.buttons() if btn.text() == "继续导出").click()

        with patch.object(QMessageBox, "exec_", confirm):
            home.subtitle_review_interface.confirm_and_proceed_to_synthesis()
        self.wait_until(lambda: task.status == BatchTaskStatus.COMPLETED)
        self.assertTrue((self.root / "second.srt").is_file())
        self.assertFalse((self.root / "first.srt").exists())
        self.assertEqual((self.request.call_count, self.batch_listen.call_count), (2, 2))

    def test_missing_audio_and_failed_qwen_preserve_reports_and_release_lanes(self):
        ui = self.widget(BatchProcessInterface)
        self.batch_listen.side_effect = RuntimeError("模型不可用")
        a = self.enqueue(ui, "missing", BatchTaskType.SUBTITLE)
        b = self.enqueue(ui, "failed")
        self.wait_review(a, b)
        self.assertIn("未关联原声", a.review_summary)
        self.assertIn("快听失败", b.review_summary)
        self.assertEqual(ui.batch_thread.scheduler.active_count(), 0)
        self.assertEqual(len(list(self.root.glob("*.srt"))), 1)
        for task in (a, b):
            self.assertTrue(task.review_incomplete)
            ws = SubtitleWorkspace(SubtitleTableModel({}))
            ws.project_service.load_subtitle_project(task.source_subtitle_path,
                                                      video_path=None if task is a else task.file_path)
            self.assertEqual(ws.semantic_report.scanned, 2)
            self.assertFalse(ws.project_service.load_relisten_cache())

    def test_queue_power_and_notifications_span_two_jobs_and_silent_restore(self):
        cfg.set(cfg.batch_keep_awake, True, save=False)
        ui = self.widget(BatchProcessInterface)
        self.batch_listen.side_effect = RuntimeError("模型不可用")
        first, second = self.enqueue(ui, "part1"), self.enqueue(ui, "part2")
        cfg.set(cfg.batch_keep_awake, False, save=False)
        cfg.set(cfg.batch_keep_awake, True, save=False)
        self.wait_review(first, second)
        self.assertEqual(self.power.call_args_list, [call(True), call(False), call(True), call(False)])
        self.assertEqual(self.flash.call_count, 2)
        self.notify.assert_called_once_with("2 部待审校 · 2 部体检未完成")
        self.widget(BatchProcessInterface)
        self.assertEqual(self.flash.call_count, 2)
        self.assertEqual(self.notify.call_count, 1)

    def test_batch_summary_is_silent_in_foreground_and_omits_zeroes(self):
        ui = self.widget(BatchProcessInterface)
        activity = ui.activity
        ui.batch_thread.current_tasks["done"] = SimpleNamespace(status=BatchTaskStatus.COMPLETED)
        try:
            with patch.object(ui, "isActiveWindow", return_value=True):
                activity.started("done")
                activity.finished("done")
                self.notify.assert_not_called()
            with patch.object(ui, "isActiveWindow", return_value=False):
                activity.started("done")
                activity.finished("done")
                self.notify.assert_called_once_with("1 部已完成")
        finally:
            ui.batch_thread.current_tasks.clear()

    def test_save_and_continue_opens_next_review_without_confirming_it(self):
        ui = self.widget(BatchProcessInterface)
        first, second = self.enqueue(ui, "first"), self.enqueue(ui, "second")
        self.wait_review(first, second)
        home = self.widget(HomeInterface)
        win = SimpleNamespace(homeInterface=home, batchProcessInterface=ui, switchTo=Mock())
        ui.open_review_requested.connect(lambda sub, path: MainWindow._open_batch_item_in_review(win, sub, path))
        home.subtitle_review_interface.batch_review_confirmed.connect(
            lambda path: MainWindow._on_batch_review_confirmed(win, path))
        ui._open_task_in_review(first.file_path)
        self.assertEqual(home.subtitle_workspace.batch_review_file_path, first.file_path)
        with patch.object(QMessageBox, "exec_", lambda box: next(
                btn for btn in box.buttons() if btn.text() == "继续导出").click()):
            home.subtitle_review_interface.confirm_and_proceed_to_synthesis()
        self.wait_until(lambda: first.status == BatchTaskStatus.COMPLETED)
        self.assertEqual(home.subtitle_workspace.batch_review_file_path, second.file_path)
        self.assertEqual(second.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertFalse((self.root / "second.srt").exists())
        self.assertFalse(ui.open_next_review(second.file_path))
        self.assertEqual(self.notify.call_count, 1)

    def test_daily_limit_keeps_gpu_moving_and_retries_the_same_request(self):
        ui = self.widget(BatchProcessInterface)
        error = RuntimeError("generativelanguage.googleapis.com GenerateRequestsPerDayPerProjectPerModel")
        error.status_code = 429
        self.request.side_effect = [error, semantic_reply(), semantic_reply()]
        task = self.enqueue(ui, "limited")
        quota = ui.batch_thread.daily_quota
        self.wait_until(lambda: quota.remaining() and not ui.quota_notice.isHidden())
        self.wait_until(lambda: "暂停网络任务" in ui.task_table.item(ui._find_row(task.file_path), 3).text())
        next_task = self.enqueue(ui, "later")
        self.wait_until(lambda: ui.batch_thread.scheduler.pending_lane_of(next_task.file_path) == ResourceLane.NETWORK)
        self.assertTrue(Path(next_task.source_subtitle_path).is_file())
        self.assertEqual(self.request.call_count, 1)
        quota.resume_at = time.time() - 1
        self.wait_review(task, next_task)
        self.assertEqual(self.request.call_count, 3)
        calls = self.request.call_args_list
        self.assertEqual(calls[0].kwargs["messages"], calls[1].kwargs["messages"])
        self.assertFalse(task.review_incomplete or next_task.review_incomplete)

    def test_failed_next_review_returns_to_queue(self):
        ui = self.widget(BatchProcessInterface)
        first, second = self.enqueue(ui, "one"), self.enqueue(ui, "two")
        self.wait_review(first, second)
        home = self.widget(HomeInterface)
        win = SimpleNamespace(homeInterface=home, batchProcessInterface=ui, switchTo=Mock())
        ui.open_review_requested.connect(lambda sub, path: MainWindow._open_batch_item_in_review(win, sub, path))
        ui._open_task_in_review(first.file_path)
        with (patch.object(ui, "resume_synthesis_task", return_value=True),
              patch.object(home, "resume_last_session", return_value=False) as resume):
            MainWindow._on_batch_review_confirmed(win, first.file_path)
        self.assertEqual(resume.call_args.args[1], second.file_path)
        self.assertIsNone(home.subtitle_workspace.batch_review_file_path)
        self.assertEqual(win.switchTo.call_args.args, (ui,))
        self.assertEqual(second.status, BatchTaskStatus.NEEDS_REVIEW)

    def test_next_review_skips_missing_original_even_when_translated_draft_exists(self):
        ui = self.widget(BatchProcessInterface)
        first, missing, moved, last = [self.enqueue(ui, name) for name in ("first", "missing", "moved", "last")]
        self.wait_review(first, missing, moved, last)
        Path(missing.source_subtitle_path).unlink()
        Path(moved.file_path).unlink()
        self.assertTrue(Path(missing.subtitle_output_path).is_file())
        opened = []
        ui.open_review_requested.connect(lambda source, path: opened.append((source, path)))
        self.assertEqual(ui.open_next_review(first.file_path), last.file_path)
        self.assertEqual(opened, [(last.source_subtitle_path, last.file_path)])
        self.assertEqual(missing.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertEqual(moved.status, BatchTaskStatus.NEEDS_REVIEW)

    def test_changed_review_draft_is_not_published_after_leaving_for_next_video(self):
        ui = self.widget(BatchProcessInterface)
        task = self.enqueue(ui, "queued")
        self.wait_review(task)
        batch = ui.batch_thread
        with patch.object(batch, "_enqueue") as enqueue:
            self.assertTrue(batch.resume_synthesis(task.file_path, from_review=True))
            enqueue.assert_called_once()
        draft = Path(task.subtitle_output_path)
        draft.write_bytes(draft.read_bytes().replace("明天见吧".encode(), "未经审校".encode()))
        batch._process_task(task)
        self.assertFalse((self.root / "queued.srt").exists())
        self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertFalse(batch.resume_synthesis(task.file_path, force=True))
        self.assertFalse(batch.resume_synthesis(task.file_path, from_review=True))

    def test_restored_confirmed_delivery_keeps_explicit_missing_row_approval(self):
        ui = self.widget(BatchProcessInterface)
        task = self.enqueue(ui, "approved", BatchTaskType.TRANS_SUB)
        self.wait_review(task)
        home = self.widget(HomeInterface)
        win = SimpleNamespace(homeInterface=home, batchProcessInterface=ui, switchTo=Mock())
        review = home.subtitle_review_interface
        review.batch_review_confirmed.connect(lambda path: MainWindow._on_batch_review_confirmed(win, path))
        MainWindow._open_batch_item_in_review(win, task.source_subtitle_path, task.file_path)
        home.subtitle_workspace.edit_service.update_translation(1, "")
        with (patch.object(ui.batch_thread, "_enqueue"),
              patch.object(QMessageBox, "exec_", lambda box: next(
                  btn for btn in box.buttons() if btn.text() == "继续导出").click())):
            review.confirm_and_proceed_to_synthesis()
        self.assertTrue(task.force_synthesis)
        reopened = self.widget(BatchProcessInterface)
        self.assertTrue(reopened._paused_tasks[task.file_path].force_synthesis)
        self.assertEqual(reopened.start_all_tasks(), 1)
        restored = reopened.batch_thread.current_tasks[task.file_path]
        self.wait_until(lambda: restored.status not in (BatchTaskStatus.WAITING, BatchTaskStatus.RUNNING))
        self.assertEqual(restored.status, BatchTaskStatus.COMPLETED, restored.error_message)
        self.assertTrue((self.root / "approved.srt").is_file())

    def test_changed_layout_during_publication_rolls_back_every_new_output(self):
        ui = self.widget(BatchProcessInterface)
        task = self.enqueue(ui, "layouts", BatchTaskType.TRANS_SUB)
        self.wait_review(task)
        batch = ui.batch_thread
        with patch.object(batch, "_enqueue"):
            self.assertTrue(batch.resume_synthesis(task.file_path, from_review=True))
        existing = self.root / "layouts.srt"
        existing.write_bytes(b"previous export")
        layout = Path(str(task.subtitle_output_path) + ".layout.json")
        saved = []
        save = ASRData.save

        def save_and_change_layout(data, **kwargs):
            save(data, **kwargs)
            saved.append(Path(kwargs["save_path"]))
            if len(saved) == 1:
                layout.write_text("{}", encoding="utf-8")

        with patch.object(ASRData, "save", save_and_change_layout):
            batch._process_task(task)
        self.assertGreater(len(saved), 1)
        self.assertEqual(task.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertFalse(any(p.exists() for f in saved for p in ASRData.output_files(f)))
        self.assertEqual(existing.read_bytes(), b"previous export")
        self.assertEqual(layout.read_text("utf-8"), "{}")

    def test_restored_confirmation_cannot_render_a_replaced_video(self):
        cfg.set(cfg.soft_subtitle, False, save=False)
        cfg.set(cfg.need_video, True, save=False)
        media = self.root / "render.mp4"
        media.write_bytes(b"original video")
        path = str(media)
        ui = self.widget(BatchProcessInterface)
        with (patch("app.core.task_factory.is_audio_only_media", return_value=False),
              patch("app.thread.batch_process_thread.VideoSynthesisThread") as render):
            ui.add_task_to_table(path, BatchTaskType.FULL_PROCESS)
            self.assertTrue(ui.start_task(path, notify=False))
            task = ui.batch_thread.current_tasks[path]
            self.wait_review(task)
            self.assertEqual(Path(task.subtitle_output_path).suffix, ".ass")
            with patch.object(ui.batch_thread, "_enqueue"):
                self.assertTrue(ui.resume_synthesis_task(path, from_review=True, notify=False))
            reopened = self.widget(BatchProcessInterface)
            self.assertTrue(task.confirmed_delivery)
            self.assertEqual(reopened._paused_tasks[path].confirmed_delivery, task.confirmed_delivery)
            media.write_bytes(b"different clip")
            self.assertTrue(reopened.start_task(path, notify=False))
            restored = reopened.batch_thread.current_tasks[path]
            self.wait_review(restored)
            self.assertIn("重新核对", restored.error_message)
            self.assertFalse(restored.confirmed_delivery)
            render.assert_not_called()

    def test_removing_open_batch_review_preserves_editor_without_a_dead_continue_action(self):
        ui = self.widget(BatchProcessInterface)
        first, second = self.enqueue(ui, "removed"), self.enqueue(ui, "cleared")
        self.wait_review(first, second)
        home = self.widget(HomeInterface)
        win = SimpleNamespace(homeInterface=home, batchProcessInterface=ui, switchTo=Mock())
        ui.open_review_requested.connect(lambda sub, path: MainWindow._open_batch_item_in_review(win, sub, path))
        ui.review_removed.connect(home.detach_batch_review)
        ws = home.subtitle_workspace
        for task in (first, second):
            ui._open_task_in_review(task.file_path)
            self.assertEqual(ws.batch_review_file_path, task.file_path)
            rows = deepcopy(ws.model._data)
            if task is first:
                ui.cancel_task(first.file_path)
            else:
                with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                    ui.clear_tasks()
            self.assertIsNone(ws.batch_review_file_path)
            self.assertIsNone(ws.batch_review_config)
            self.assertIsNone(ws.batch_review_layout)
            self.assertNotIn("批量", home.subtitle_review_interface.confirm_synthesis_btn.text())
            self.assertFalse(_load_last_session()["review_position"]["batch_file"])
            self.assertEqual(ws.model._data, rows)
            self.assertTrue(Path(task.subtitle_output_path).is_file())
        self.assertFalse(list(self.root.glob("*.srt")))

    def test_queued_progress_and_errors_cannot_overwrite_paused_or_restarted_job(self):
        ui = self.widget(BatchProcessInterface)
        batch = ui.batch_thread
        path = self.media("late")
        ui.add_task_to_table(path, BatchTaskType.TRANS_SUB)
        with patch.object(batch, "_enqueue"):
            self.assertTrue(ui.start_task(path, notify=False))
            signal = Thread(target=batch.task_progress.emit, args=(path, 40, "翻译中"))
            signal.start()
            signal.join()
            ui.stop_all_tasks()
            self.app.processEvents()
            self.assertEqual(ui.task_table.item(0, 3).text(), str(BatchTaskStatus.WAITING))
            signal = Thread(target=batch.task_error.emit, args=(path, "上一轮的报错"))
            signal.start()
            signal.join()
            self.assertEqual(ui.start_all_tasks(), 1)
            self.app.processEvents()
            self.assertIn(path, ui.activity.active)
            self.assertEqual(ui.task_table.item(0, 3).text(), str(BatchTaskStatus.WAITING))
            ui.stop_all_tasks()

    def test_stopping_during_quota_wait_releases_power_without_completion_alert(self):
        ui = self.widget(BatchProcessInterface)
        error = RuntimeError("generativelanguage.googleapis.com GenerateRequestsPerDayPerProjectPerModel")
        error.status_code = 429
        self.request.side_effect = error
        task = self.enqueue(ui, "stopped")
        self.wait_until(lambda: ui.batch_thread.daily_quota.remaining())
        worker = task.current_thread
        retired = ui.batch_thread.daily_quota
        ui.stop_all_tasks()
        self.assertIsNot(retired, ui.batch_thread.daily_quota)
        self.assertEqual(ui.batch_thread.daily_quota.remaining(), 0)
        self.assertTrue(worker.wait(2000))
        self.assertFalse(ui.activity.held)
        self.assertTrue(ui.quota_notice.isHidden())
        self.assertEqual(self.request.call_count, 1)
        self.notify.assert_not_called()
        self.flash.assert_not_called()
        cfg.set(cfg.llm_service, LLMServiceEnum.DEEPSEEK, save=False)
        cfg.set(cfg.deepseek_api_key, "replacement-key", save=False)
        cfg.set(cfg.deepseek_api_base, "https://replacement.invalid/v1", save=False)
        cfg.set(cfg.deepseek_model, "replacement-model", save=False)
        self.request.side_effect = [semantic_reply()]
        fresh = self.enqueue(ui, "fresh")
        self.wait_review(fresh)
        self.assertEqual(fresh.subtitle_config.api_key, "replacement-key")
        self.assertEqual(fresh.subtitle_config.base_url, "https://replacement.invalid/v1")
        self.assertNotIn("replacement-key", ui._queue_path.read_text(encoding="utf-8"))
        ui.batch_thread.daily_quota.pause()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            ui.clear_tasks()
        self.assertEqual(ui.batch_thread.daily_quota.resume_at, 0)

    def test_interrupted_review_restores_as_unfinished_and_discards_late_readings(self):
        ui = self.widget(BatchProcessInterface)
        entered, release = threading.Event(), threading.Event()

        def slow(*args, **kwargs):
            entered.set()
            release.wait(5)
            return listen(*args, **kwargs)

        self.batch_listen.side_effect = slow
        task = self.enqueue(ui, "stop")
        try:
            self.wait_until(entered.is_set)
            worker = task.current_thread
            ui.begin_shutdown()
        finally:
            release.set()
        self.assertTrue(worker.wait(3000))
        self.app.processEvents()
        restored = self.widget(BatchProcessInterface)
        pending = restored.batch_thread.current_tasks[task.file_path]
        self.assertEqual(pending.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertTrue(pending.review_incomplete)
        self.assertFalse(restored.batch_thread.resume_synthesis(task.file_path, force=True))
        self.assertFalse(list(self.root.rglob("relisten_cache/*.json")))

    def test_stop_all_keeps_finished_translation_available_without_resubmitting(self):
        ui = self.widget(BatchProcessInterface)
        entered, release = threading.Event(), threading.Event()

        def slow(**kwargs):
            entered.set()
            release.wait(5)
            return semantic_reply(**kwargs)

        self.request.side_effect = slow
        task = self.enqueue(ui, "translated")
        try:
            self.wait_until(entered.is_set)
            worker = task.current_thread
            ui.stop_all_tasks()
        finally:
            release.set()
        self.assertTrue(worker.wait(3000))
        self.app.processEvents()
        pending = ui.batch_thread.current_tasks[task.file_path]
        self.assertIsNot(task, pending)
        self.assertTrue(pending.review_incomplete)
        self.assertEqual(pending.status, BatchTaskStatus.NEEDS_REVIEW)
        self.assertTrue(Path(pending.subtitle_output_path).is_file())
        self.assertNotIn(task.file_path, ui._paused_tasks)
        self.assertFalse(ui.start_task(task.file_path, notify=False))
        self.batch_listen.assert_not_called()

    def test_batch_does_not_listen_to_a_claim_with_another_rows_quote(self):
        def wrong_row(**kwargs):
            text = '{"issues":[{"id":1,"quote":"车站","kind":"homophone","reason":"近音疑点"}]}'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")])

        self.request.side_effect = wrong_row
        ui = self.widget(BatchProcessInterface)
        task = self.enqueue(ui, "misattributed")
        self.wait_review(task)
        self.assertEqual(self.request.call_count, 2)
        self.assertFalse(task.review_incomplete, task.review_summary)
        self.assertIn("2/2", task.review_summary)
        self.assertIn("疑点归属未确认", task.review_summary)
        self.assertIn("疑点 0 行", task.review_summary)
        ws = SubtitleWorkspace(SubtitleTableModel({}))
        ws.project_service.load_subtitle_project(task.source_subtitle_path, video_path=task.file_path)
        weak = [item for item in ws.review_service.build_queue(scope="all") if item.source == "semantic"]
        self.assertTrue(weak)
        self.assertFalse(_semantic_agent_ids(weak, False))
        self.batch_listen.assert_not_called()

    def test_partial_semantic_scan_on_local_gpu_keeps_draft_without_rendering(self):
        cfg.set(cfg.soft_subtitle, False, save=False)
        cfg.set(cfg.need_video, True, save=False)
        cfg.set(cfg.openai_api_base, "http://localhost:1234/v1", save=False)
        ui = self.widget(BatchProcessInterface)
        media = self.root / "hard.mp4"
        media.write_bytes(b"test")
        lanes = []

        def broken(**kwargs):
            lanes.append(ui.batch_thread.scheduler.active_lane_of(str(media)))
            return SimpleNamespace(choices=[])

        self.request.side_effect = broken
        with (patch("app.core.task_factory.is_audio_only_media", return_value=False),
              patch("app.thread.batch_process_thread.VideoSynthesisThread") as render):
            ui.add_task_to_table(str(media), BatchTaskType.FULL_PROCESS)
            ui.start_task(str(media), notify=False)
            task = ui.batch_thread.current_tasks[str(media)]
            self.wait_review(task)
            render.assert_not_called()
        self.assertTrue(lanes)
        self.assertEqual(set(lanes), {ResourceLane.GPU})
        self.assertTrue(task.review_incomplete)
        self.assertIn("0/2", task.review_summary)
        self.assertIn("回复格式无效", task.review_summary)
        self.assertEqual(Path(task.subtitle_output_path).suffix, ".ass")
        self.assertFalse(list(self.root.glob("*.srt")))
        self.batch_listen.assert_not_called()

    def test_replaced_media_during_qwen_cannot_receive_candidates(self):
        ui = self.widget(BatchProcessInterface)

        def swap(media, *args, **kwargs):
            Path(media).write_bytes(b"replacement")
            return listen(media, *args, **kwargs)

        self.batch_listen.side_effect = swap
        task = self.enqueue(ui, "changed")
        self.wait_review(task)
        self.assertEqual(self.batch_listen.call_count, 1)
        self.assertTrue(task.review_incomplete)
        self.assertFalse(list(self.root.rglob("relisten_cache/*.json")))
        self.assertFalse(list(self.root.glob("*.srt")))

    def test_disabled_for_non_translation(self):
        cfg.set(cfg.need_translate, False, save=False)
        ui = self.widget(BatchProcessInterface)
        task = self.enqueue(ui, "source", BatchTaskType.TRANS_SUB)
        self.wait_until(lambda: task.status == BatchTaskStatus.COMPLETED)
        self.client.assert_not_called()
        self.batch_listen.assert_not_called()

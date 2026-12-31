"""State and Qt ownership across review pages and project switches."""

from unittest.mock import Mock, patch

import isolated_app_data  # noqa: F401
from qt_test_support import IsolatedQtTestCase

from app.components.glossary_workbench import GlossaryWorkbenchWidget
from app.view.subtitle_interface import SubtitleInterface
from app.view.subtitle_review_interface import SubtitleReviewInterface


class ReviewCompositionTests(IsolatedQtTestCase):
    delete_widgets = True

    def test_projects_have_independent_caches_and_render_state(self):
        first, second = SubtitleReviewInterface(), SubtitleReviewInterface()
        self._widgets.extend((first, second))
        for part in (first.inspector, first.agent, first.relisten, first.row_actions):
            self.assertIs(part.parent(), first)
        first.relisten.auto_gap_cache["gap"] = ("audio", object())
        second.relisten.auto_gap_cache["gap"] = ("other", object())
        first.relisten.split_target_item_id = "stale"
        first.inspector.queue_render_keys.append("stale")
        self.assertIs(first.agent.relisten, first.relisten)
        first.workspace.reset_review_ephemera()
        first._on_workspace_project_loaded("")
        self.assertFalse(first.relisten.auto_gap_cache)
        self.assertFalse(first.relisten.split_target_item_id)
        self.assertNotIn("stale", first.inspector.queue_render_keys)
        self.assertEqual(second.relisten.auto_gap_cache["gap"][0], "other")

    def test_cancel_before_shadow_finishes_does_not_start_semantic_scan(self):
        page = SubtitleReviewInterface()
        self._widgets.append(page)
        task = Mock()
        with (patch.object(page._shadow_jobs, "worker", object()),
              patch.object(page, "start_semantic_scan") as scan):
            page.workspace.task = task
            page.start_post_translation_review(task)
            self.assertTrue(page.is_processing)
            page.cancel_active_operation()
            page._shadow_jobs.completed.emit(None, "")
            self.assertFalse(page.is_processing)
            scan.assert_not_called()

    def test_shadow_completion_resumes_the_waiting_task_only_once(self):
        page = SubtitleReviewInterface()
        self._widgets.append(page)
        task = Mock()
        page.workspace.task = task
        with (patch.object(page._shadow_jobs, "worker", object()),
              patch.object(page, "start_semantic_scan") as scan):
            page.start_post_translation_review(task)
            page._shadow_jobs.completed.emit(None, "")
            page._shadow_jobs.completed.emit(None, "")
            scan.assert_called_once_with(auto_listen=True, config=task.subtitle_config)
            self.assertFalse(page.is_processing)

    def test_shared_workspace_commits_only_the_exporting_page_editor(self):
        editor = SubtitleInterface()
        review = SubtitleReviewInterface(workspace=editor.workspace)
        self._widgets.extend((editor, review))
        with (patch.object(editor, "_commit_subtitle_editor") as commit_editor,
              patch.object(review, "_commit_subtitle_editor") as commit_review,
              patch("app.components.subtitle_edit_controls.InfoBar.warning")):
            review.on_save_format_clicked("srt")
            commit_review.assert_called_once_with()
            commit_editor.assert_not_called()
            editor.on_export_all_layouts_clicked()
            commit_editor.assert_called_once_with()
            commit_review.assert_called_once_with()

    def test_glossary_stats_timer_belongs_to_its_own_workbench(self):
        page = GlossaryWorkbenchWidget()
        self._widgets.append(page)
        self.assertIs(page.rules.parent(), page)
        self.assertIs(page.stats.parent(), page)
        self.assertIs(page.rules.stats, page.stats)
        self.assertIs(page.stats.timer.parent(), page.stats)

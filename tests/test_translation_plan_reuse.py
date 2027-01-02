"""Offline checks for full-track CLI layout hints and their invalidation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from app.core.subtitle_processor import translate
from app.core.subtitle_processor.translation_chunker import (
    ChunkingConfig, chunk_subtitle_rows, estimate_row_tokens,
)


class TranslationPlanTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = ChunkingConfig(min_items=3, max_items=6, max_input_tokens=800, request_cost=2.0)
        self.cache = (self.root, "project")
        self.rows = {
            str(i): dict(src=f"確認{i}。", gap=(0.2, 0.9, 3.0)[int(gap)], start=i * 2, dur=1)
            for i, gap in enumerate("2022210220220001101002021220012220")
        }

    def test_reuse_keeps_live_neighbours_and_does_not_rewrite_unchanged_hint(self):
        self.cfg.neighbor_cutoff_gap_sec = 6.5
        first = chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        self.assertEqual(first, chunk_subtitle_rows(self.rows, self.cfg))
        del self.rows["1"]
        self.rows["5"]["src"] = "新たな文脈。"
        cold = chunk_subtitle_rows(self.rows, self.cfg)
        warm = chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        self.assertNotEqual(cold[0].keys, warm[0].keys)
        self.assertEqual([c.keys[-1] for c in warm], [c.keys[-1] for c in first])
        self.assertEqual([key for c in warm for key in c.keys], list(self.rows))
        self.assertEqual(warm[0].after, [self.rows["4"], self.rows["5"]])
        self.assertEqual(warm[1].before, [self.rows["2"], self.rows["3"]])
        self.assertEqual(chunk_subtitle_rows(self.rows, self.cfg, plan_cache=(self.root, "other")), cold)
        with patch("app.core.utils.atomic_io.atomic_write_json") as write:
            self.assertEqual(chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache), warm)
            write.assert_not_called()

    def test_reuse_never_absorbs_a_new_context_break_even_when_cut_scores_tie(self):
        self.rows["7"]["gap"] = 2.9
        first = chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        del self.rows["1"]
        self.rows["7"]["gap"] = 3.9
        cold = chunk_subtitle_rows(self.rows, self.cfg)
        self.assertNotEqual(first[1].keys[0], cold[1].keys[0])
        self.assertEqual(cold[1].keys[0], "7")
        self.assertGreater(self.rows["7"]["gap"], self.cfg.neighbor_cutoff_gap_sec)
        self.assertEqual(chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache), cold)

    def test_same_minimum_cut_does_not_excuse_worse_total_dialogue_boundaries(self):
        self.cfg.neighbor_cutoff_gap_sec = 6.5
        for item, code in zip(self.rows.values(), "0010210211121120221011011120021021", strict=True):
            item["gap"] = (0.2, 0.9, 3.0)[int(code)]
        first = chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        del self.rows["1"]
        cold = chunk_subtitle_rows(self.rows, self.cfg)
        self.assertEqual((first[1].keys[0], cold[1].keys[0]), ("5", "7"))
        self.assertEqual(chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache), cold)

    def test_store_reads_and_writes_one_window_without_reordering_or_caching_risk(self):
        from app.core.storage.cache_manager import CacheManager
        from app.core.subtitle_processor.segment_cache import (
            BatchContextSnapshot, build_translation_request, make_translation_row, persist_healthy_segment_cache,
        )
        manager = CacheManager(str(self.root))
        self.addCleanup(manager.db_manager.close)
        snap = BatchContextSnapshot.build(
            batch_rows=list(self.rows.values()), before=[], after=[], source_language="ja",
            target_language="zh", base_url="local", model_name="offline", temperature=0.0,
            is_reflect=False, prompt_hash="test", glossary_version="1")

        def load(enabled=True):
            return build_translation_request(subtitle_chunk=self.rows, snapshot=snap, cache_manager=manager,
                                             use_cache=enabled, readonly_keys={"1"})

        db = manager.db_manager
        with patch.object(db, "get_session", wraps=db.get_session) as session:
            disabled = load(False)
            self.assertFalse(disabled.segment_keys)
            session.assert_not_called()
            request = load()
            self.assertEqual(session.call_count, 1)
            rows = {k: make_translation_row(v["src"], None, f"确认{k}") for k, v in reversed(self.rows.items())}
            written = persist_healthy_segment_cache(request=request, subtitle_chunk=self.rows, rows=rows,
                                                    cache_manager=manager, excluded_keys={"3", "4"})
            self.assertEqual(written, len(self.rows) - 3)
            self.assertEqual(session.call_count, 2)
            result = load()
            self.assertEqual(session.call_count, 3)
        self.assertEqual(result.missing_keys, ["3", "4"])
        self.assertEqual([r.translation for r in result.cached_rows.values()],
                         [f"确认{k}" for k in self.rows if k not in {"1", "3", "4"}])
        rows["0"] = make_translation_row(self.rows["0"]["src"], None, "原文锁定复核")
        self.assertEqual(persist_healthy_segment_cache(request=result, subtitle_chunk=self.rows, rows=rows,
                                                      cache_manager=manager, excluded_keys={"4"}), 1)
        self.assertEqual(load().cached_rows["0"].translation, "确认0")
        self.assertEqual(load().missing_keys, ["4"])

    def test_cli_snapshot_distinguishes_edited_long_pauses_and_neighbour_durations(self):
        from app.core.subtitle_processor.segment_cache import BatchContextSnapshot
        from app.core.subtitle_processor.local_cli import build_local_cli_url

        def signature(gap=3.2, duration=1.0):
            return BatchContextSnapshot.build(
                batch_rows=[dict(src="はい", gap=gap)], before=[], after=[dict(src="待って", dur=duration)],
                source_language="ja", target_language="zh", base_url=build_local_cli_url("agy"),
                model_name="offline", temperature=0.0, is_reflect=False, prompt_hash="test",
                glossary_version="1").window_context_hash

        self.assertNotEqual(signature(), signature(gap=3.9))
        self.assertNotEqual(signature(), signature(duration=5.0))

    def test_changed_boundary_or_oversize_cue_replans_from_current_input(self):
        chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        del self.rows["1"]
        self.rows["3"]["src"] = "話すけど"
        self.rows["4"]["gap"] = -0.2
        self.assertEqual(chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache),
                         chunk_subtitle_rows(self.rows, self.cfg))
        self.rows["8"]["src"] = "長い" * 1000
        chunks = chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        self.assertIn(["8"], [c.keys for c in chunks])
        for c in chunks:
            self.assertLessEqual(len(c.items), self.cfg.max_items)
            if len(c.items) > 1:
                self.assertLessEqual(sum(map(estimate_row_tokens, c.items.values())), self.cfg.max_input_tokens)

    def test_bad_hint_and_write_failure_leave_normal_planner_available(self):
        chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache)
        path, = self.root.rglob("*.json")
        self.assertNotIn("確認", path.read_text(encoding="utf-8"))
        del self.rows["1"]
        cold = chunk_subtitle_rows(self.rows, self.cfg)
        with patch("app.core.utils.atomic_io.atomic_write_json", side_effect=OSError("disk full")):
            for raw in ("{", "null", '{"boundaries":[[[],{}]],"batches":[1,2]}'):
                path.write_text(raw, encoding="utf-8")
                self.assertEqual(chunk_subtitle_rows(self.rows, self.cfg, plan_cache=self.cache), cold)

    def test_selected_rows_http_and_disabled_cache_leave_full_plan_untouched(self):
        tr = translate.OpenAITranslator.__new__(translate.OpenAITranslator)
        tr.chunking_config = None
        tr.batch_num = 24
        tr.project_hint, tr.source_language, tr.target_language = "clip", "ja", "zh"
        tr._base_url, tr.model = "local", "model"
        with patch.object(translate, "CACHE_PATH", self.root):
            for tr._is_local_cli, tr.use_cache in [(False, True), (True, False)]:
                tr._split_chunks(self.rows)
                self.assertFalse(list(self.root.rglob("*.json")))
            tr._is_local_cli = tr.use_cache = True
            tr._split_chunks(self.rows)
            path, = self.root.rglob("*.json")
            original = path.read_bytes()
            selected = set(self.rows) - {"0", "12"}
            chunks = tr._split_selected_chunks(self.rows, selected)
            self.assertEqual([k for c in chunks for k in c.keys], [k for k in self.rows if k in selected])
            self.assertTrue(all(len(c.keys) <= 20 for c in chunks))
            self.assertEqual(list(self.root.rglob("*.json")), [path])
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(tr.batch_num, 24)

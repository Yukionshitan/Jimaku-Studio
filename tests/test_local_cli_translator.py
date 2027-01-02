"""Integration tests for local CLI translation, cache isolation, tri-state metrics, and Gemini non-regression."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import isolated_app_data  # noqa: F401  # must import before app modules
from qt_test_support import IsolatedQtTestCase

from app.common.config import cfg
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.entities import LLMServiceEnum, TranslatorServiceEnum
from app.core.subtitle_processor.local_cli import build_local_cli_url
from app.core.subtitle_processor.rate_limit import FatalAPIError, TranslationMetrics
from app.core.subtitle_processor.translate import OpenAITranslator, TranslatorFactory, TranslatorType
from app.core.task_factory import TaskFactory
from app.core.task_scheduler import ResourceLane, classify_subtitle_lane


def _write_fake_translator_cli(directory: Path, driver: str, *, mode: str = "ok") -> Path:
    script = directory / f"fake_tr_{driver}_{mode}.py"
    code = f"""
import json, pathlib, re, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("{driver} 1.9.0")
    sys.exit(0)
if "{driver}" == "agy":
    raw = args[args.index("--print") + 1]
    if "request_input.txt" in raw and pathlib.Path("request_input.txt").is_file():
        raw = pathlib.Path("request_input.txt").read_text(encoding="utf-8")
else:
    raw = sys.stdin.read()

m = re.search(r'\\{{"before".*\\}}', raw, re.S)
payload = json.loads(m.group(0)) if m else {{"targets": []}}
targets = payload.get("targets", [])
mode = "{mode}"

if mode == "truncate_large" and len(targets) > 15:
    out = '{{"items": [{{"id": "1", "corrected_text": null, "translation": "截断'
elif mode == "quota":
    sys.stderr.write("usage limit exceeded, resets in 1h\\n")
    sys.exit(1)
else:
    items = [
        {{"id": str(t["id"]), "corrected_text": None, "translation": f"第{{t['id']}}条中文译文"}}
        for t in targets
    ]
    out = json.dumps({{"items": items}}, ensure_ascii=False)

if "{driver}" == "codex":
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": out}}}}))
    print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 50}}}}))
elif "{driver}" == "claude":
    print(json.dumps({{"type": "result", "result": out, "usage": {{"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 0}}}}))
else:
    print(json.dumps({{"type": "result", "result": out, "usage": {{"input_tokens": 100, "output_tokens": 50}}}}))
"""
    script.write_text(code, encoding="utf-8")
    if os.name == "nt":
        cmd = directory / f"fake_tr_{driver}_{mode}.cmd"
        cmd.write_text(f'@echo off\r\n"{sys.executable}" -B -X utf8 "{script}" %*\r\n', encoding="utf-8")
        return cmd
    sh = directory / f"fake_tr_{driver}_{mode}.sh"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B -X utf8 "{script}" "$@"\n', encoding="utf-8")
    sh.chmod(0o755)
    return sh


def _sample_asr(count: int) -> ASRData:
    segs = [
        ASRDataSeg(
            text=f"こんにちは{i}番です。",
            start_time=i * 2000,
            end_time=i * 2000 + 1500,
        )
        for i in range(1, count + 1)
    ]
    return ASRData(segs)


class TestLocalCLITranslatorAndGeminiIsolation(IsolatedQtTestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix="jimaku-cli-tr-")
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        try:
            self._tmp.cleanup()
        finally:
            super().tearDown()

    def test_request_cost_avoids_extra_process_without_crossing_row_or_token_limits(self):
        from app.core.subtitle_processor.translation_chunker import ChunkingConfig, chunk_subtitle_rows
        rows = {str(i): {"src": "はい", "gap": 2.5 if i == 12 else 1.0} for i in range(60)}
        cfg = ChunkingConfig(min_items=12, max_items=30, max_input_tokens=1800)
        self.assertEqual(len(chunk_subtitle_rows(rows, cfg)), 3)
        cfg.request_cost = 2.0
        planned = chunk_subtitle_rows(rows, cfg)
        self.assertEqual([len(chunk.items) for chunk in planned], [30, 30])
        self.assertEqual(planned[1].before, list(rows.values())[28:30])
        self.assertEqual(planned[0].after, list(rows.values())[30:32])
        cfg.max_input_tokens = 100
        rows["6"]["src"] = "字幕" * 150
        planned = chunk_subtitle_rows(rows, cfg)
        self.assertEqual([k for chunk in planned for k in chunk.keys], list(rows))
        self.assertTrue(all(len(chunk.keys) <= 4 for chunk in planned))
        self.assertIn(["6"], [chunk.keys for chunk in planned])

    def test_all_three_cli_drivers_translate_end_to_end_and_report_tristate_cache(self):
        for driver, expected_status, expected_ratio in (
            ("codex", "reported", 0.4),
            ("claude", "reported", 0.0),
            ("agy", "unreported", None),
        ):
            with self.subTest(driver=driver):
                fake = _write_fake_translator_cli(self.tmp_dir, driver, mode="ok")
                url = build_local_cli_url(driver, executable=str(fake))
                translator = TranslatorFactory.create_translator(
                    TranslatorType.OPENAI,
                    thread_num=1,
                    batch_num=40,
                    target_language="简体中文",
                    model=f"{driver}-test-model",
                    base_url=url,
                    api_key="local-cli",
                    use_cache=False,
                    timeout=60.0,
                )
                try:
                    self.assertTrue(translator._is_local_cli)
                    out = translator.translate_subtitle(_sample_asr(25))
                    self.assertEqual(len(out.segments), 25)
                    self.assertEqual(out.segments[0].translated_text, "第seg_0001条中文译文")
                    self.assertEqual(out.segments[-1].translated_text, "第seg_0025条中文译文")
                    snap = translator.metrics.to_dict()
                    self.assertEqual(snap["prompt_cache_status"], expected_status)
                    self.assertEqual(snap["reported_prompt_cache_hit_ratio"], expected_ratio)
                    # Large CLI batch should fit all 25 rows in a single batch call.
                    self.assertEqual(snap["batch_requests"], 1)
                finally:
                    translator.stop()

    def test_cli_truncation_bisects_and_shrinks_subsequent_windows_preserving_parent_cache(self):
        fake = _write_fake_translator_cli(self.tmp_dir, "codex", mode="truncate_large")
        url = build_local_cli_url("codex", executable=str(fake))
        asr = _sample_asr(48)
        translator = OpenAITranslator(
            thread_num=1,
            batch_num=24,
            target_language="简体中文",
            model="codex-shrink-test",
            base_url=url,
            api_key="local-cli",
            use_cache=True,
            timeout=60.0,
        )
        try:
            res = translator.translate_subtitle(asr)
            self.assertEqual(len(res.segments), 48)
            self.assertTrue(all(seg.translated_text.endswith("条中文译文") for seg in res.segments))
            # Parent chunk #1 truncated at 24 -> shrunk runtime subsplit cap to 12,
            # so parent chunk #2 ran directly as 12+12 subsplits without truncating again.
            self.assertEqual(translator._current_cli_subsplit_cap(), 12)
            self.assertEqual(translator.metrics.bisect_splits, 1)
        finally:
            translator.stop()

        # Restarting with the exact same parent 24-row chunking must achieve 100% cache hit.
        translator2 = OpenAITranslator(
            thread_num=1,
            batch_num=24,
            target_language="简体中文",
            model="codex-shrink-test",
            base_url=url,
            api_key="local-cli",
            use_cache=True,
            timeout=60.0,
        )
        try:
            res2 = translator2.translate_subtitle(_sample_asr(48))
            self.assertEqual(len(res2.segments), 48)
            self.assertEqual(translator2.metrics.batch_requests, 0)
            self.assertEqual(translator2.metrics.cache_hits, 48)
        finally:
            translator2.stop()

    def test_ambiguous_reading_sees_parent_context_and_obeys_cache_policy_on_every_split(self):
        from tests.test_translation_core_v2 import _resp

        def run(driver, *, enabled=True, model="same-split-model", shrink=True):
            seq = [f"これは第{i + 1}節の例文です。" for i in range(48)]
            seq[24], seq[39] = "川に新しい橋がかかった。", "あのはしは長かったね。"
            data = ASRData([ASRDataSeg(src, i * 2000, i * 2000 + 1500, segment_id=f"seg_{i+1:04d}")
                            for i, src in enumerate(seq)])

            def reply(**kwargs):
                raw = kwargs["messages"][-1]["content"]
                targets = json.loads(raw)["targets"]
                if shrink and len(targets) > 12:
                    return _resp('{"items":[', finish_reason="length")
                answer = "那座桥真长啊。" if "川に新しい橋" in raw else "那双筷子真长啊。"
                return _resp({"items": [dict(id=t["id"], corrected_text=None,
                    translation=answer if t["src"].startswith("あのはし") else f"这是第{int(t['start']/2+1)}节的例句。")
                    for t in targets]})

            with patch.object(OpenAITranslator, "_init_client"), patch(
                "app.core.subtitle_processor.translate.CACHE_PATH", self.tmp_dir
            ):
                tr = OpenAITranslator(thread_num=1, batch_num=24, source_language="ja", target_language="简体中文",
                                      model=model, base_url=build_local_cli_url(driver), api_key="fake",
                                      use_cache=enabled, project_hint="split-disambiguation")
                tr.client = Mock()
                tr.client.chat.completions.create.side_effect = reply
                try:
                    with patch.object(tr.cache_manager, "set_llm_result") as write:
                        result = tr.translate_subtitle(data)
                    self.assertEqual(result.segments[39].translated_text, "那座桥真长啊。")
                    if not enabled:
                        write.assert_not_called()
                    return tr.metrics.cache_hits
                finally:
                    tr.stop()

        self.assertEqual(run("agy", enabled=False), 0)
        self.assertEqual(run("agy", enabled=False, model=""), 0)
        self.assertEqual(run("agy"), 0)
        self.assertEqual(run("agy", shrink=False), 48)
        self.assertEqual(run("codex"), 0)

    def test_cli_quota_error_aborts_immediately_as_fatal_error(self):
        fake = _write_fake_translator_cli(self.tmp_dir, "agy", mode="quota")
        url = build_local_cli_url("agy", executable=str(fake))
        translator = OpenAITranslator(
            thread_num=1,
            batch_num=20,
            target_language="简体中文",
            model="agy-quota-test",
            base_url=url,
            api_key="local-cli",
            use_cache=False,
            timeout=60.0,
        )
        try:
            with self.assertRaises(FatalAPIError) as ctx:
                translator.translate_subtitle(_sample_asr(5))
            self.assertIn("额度已用完", str(ctx.exception))
            self.assertEqual(translator.metrics.total_requests, 1)
        finally:
            translator.stop()

    def test_gemini_api_strategy_remains_completely_unchanged(self):
        orig_service = cfg.llm_service.value
        orig_batch = cfg.batch_size.value
        orig_threads = cfg.thread_num.value
        orig_cli_batch = cfg.cli_batch_size.value
        try:
            cfg.set(cfg.batch_size, 10, save=False)
            cfg.set(cfg.thread_num, 2, save=False)
            cfg.set(cfg.cli_batch_size, 40, save=False)
            cfg.set(cfg.llm_service, LLMServiceEnum.GEMINI, save=False)

            gemini_cfg = TaskFactory.create_subtitle_config()
            self.assertEqual(gemini_cfg.batch_size, 10)
            self.assertEqual(gemini_cfg.thread_num, 2)
            self.assertIsNone(gemini_cfg.request_timeout)
            self.assertTrue((gemini_cfg.base_url or "").startswith("https://"))

            translator = OpenAITranslator(
                thread_num=gemini_cfg.thread_num,
                batch_num=gemini_cfg.batch_size,
                target_language="简体中文",
                model="gemini-3.5-flash-lite",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key="dummy-key",
                use_cache=False,
            )
            try:
                self.assertFalse(translator._is_local_cli)
                self.assertEqual(translator._format_level, 0)
                self.assertFalse(translator._format_ready)
                self.assertEqual(translator._effective_timeout(["1"] * 40), 30.0)
            finally:
                translator.stop()

            # Switching to a local CLI picks up CLI-only batch/timeout/thread settings
            # and schedules onto the NETWORK lane (never blocking local GPU ASR).
            cfg.set(cfg.llm_service, LLMServiceEnum.CODEX_CLI, save=False)
            cli_cfg = TaskFactory.create_subtitle_config()
            cli_cfg.need_translate = True
            self.assertEqual(cli_cfg.batch_size, 40)
            self.assertEqual(cli_cfg.thread_num, cfg.cli_thread_num.value)
            self.assertEqual(cli_cfg.request_timeout, float(cfg.cli_timeout_seconds.value))
            self.assertTrue((cli_cfg.base_url or "").startswith("local-cli://codex"))
            self.assertEqual(
                classify_subtitle_lane(cli_cfg, llm_service=LLMServiceEnum.CODEX_CLI),
                ResourceLane.NETWORK,
            )
        finally:
            cfg.set(cfg.llm_service, orig_service, save=False)
            cfg.set(cfg.batch_size, orig_batch, save=False)
            cfg.set(cfg.thread_num, orig_threads, save=False)
            cfg.set(cfg.cli_batch_size, orig_cli_batch, save=False)

    def test_tristate_prompt_cache_metrics_mixed_and_unreported(self):
        m = TranslationMetrics()
        m.record_usage(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=200, completion_tokens=50)))
        snap1 = m.to_dict()
        self.assertEqual(snap1["prompt_cache_status"], "unreported")
        self.assertEqual(snap1["prompt_cache_unreported_requests"], 1)
        self.assertIsNone(snap1["reported_prompt_cache_hit_ratio"])

        m.record_usage(
            SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=200,
                    completion_tokens=50,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                )
            )
        )
        m.record_usage(
            SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=200,
                    completion_tokens=50,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=160),
                )
            )
        )
        snap2 = m.to_dict()
        self.assertEqual(snap2["prompt_cache_status"], "reported")
        self.assertEqual(snap2["prompt_cache_reported_requests"], 2)
        self.assertEqual(snap2["prompt_cache_hit_requests"], 1)
        self.assertEqual(snap2["prompt_cache_miss_requests"], 1)
        self.assertAlmostEqual(snap2["reported_prompt_cache_hit_ratio"], 0.4, places=4)

    def test_settings_ui_switches_local_cli_services_cleanly(self):
        from app.view.setting_interface import SettingInterface

        widget = SettingInterface()
        try:
            for service in (
                LLMServiceEnum.ANTIGRAVITY_CLI,
                LLMServiceEnum.CODEX_CLI,
                LLMServiceEnum.CLAUDE_CLI,
            ):
                widget.llmServiceCard.comboBox.setCurrentText(service.value)
                selected, api_base, api_key, _model = widget._connection_inputs()
                self.assertEqual(selected, service)
                self.assertTrue(api_base.startswith("local-cli://"))
                self.assertEqual(api_key, "local-cli")
                self.assertFalse(widget.cliBatchSizeCard.isHidden())

            widget.llmServiceCard.comboBox.setCurrentText(LLMServiceEnum.GEMINI.value)
            self.assertTrue(widget.cliBatchSizeCard.isHidden())
        finally:
            widget.close()
            widget.deleteLater()


if __name__ == "__main__":
    unittest.main()

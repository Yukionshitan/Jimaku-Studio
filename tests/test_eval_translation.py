import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401

from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry, GlossaryEntry, ProjectTranslationContext,
)
from app.core.subtitle_processor.cast_validator import CastPair
from scripts import eval_translation as benchmark


class TranslationBenchmarkTests(unittest.TestCase):
    def test_run_and_compare_use_the_same_context_without_touching_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            src = out / "show.srt"
            src.write_text("1\n00:00:00,000 --> 00:00:01,000\n春葉です。\n\n"
                           "2\n00:00:01,000 --> 00:00:03,000\n新住家役の美奈とみやですよろしくお願いします\n",
                           encoding="utf8")
            ctx = ProjectTranslationContext(
                "test", target_language="简体中文", source_language="ja", web_background="酒厂外景",
                cast_pairs=[CastPair("紫雲清夏", "湊みや", "紫云清夏", "凑美弥", "しうんすみか", "みなとみや")],
                glossary=[
                    GlossaryEntry("春陽", "春阳", aliases=("春葉",), status="web_verified", trust_level="high"),
                    GlossaryEntry("无关术语", "不应发送"),
                ],
                do_not_translate=[DoNotTranslateEntry("保留词")],
            )
            path = out / "context.json"
            snapshot = json.dumps(ctx.to_dict(), ensure_ascii=False)
            path.write_text(snapshot, encoding="utf8")
            extra = out / "prompt.txt"
            extra.write_text("使用口语", encoding="utf8")
            credentials = dict(provider="gemini", base_url="https://models.example/v1", api_key="fake", model="mock")
            prompts = []

            def send(**kwargs):
                prompt = kwargs["messages"][0]["content"]
                prompts.append(prompt)
                payload = json.loads(kwargs["messages"][-1]["content"])
                items = []
                for item in payload["targets"]:
                    tr = "大家好"
                    if "春葉" in item["src"]:
                        tr = "这是春叶"
                        if "春阳" in prompt:
                            # Force a real L2 kana alert and a targeted L3 request.
                            tr = "这是春阳" if "risks" in payload else "これは春陽です"
                    items.append(dict(id=item["id"], corrected_text=None, translation=tr))
                return SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason="stop", message=SimpleNamespace(content=json.dumps({"items": items})))],
                    usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10))

            with patch.object(benchmark, "load_provider_config", return_value=credentials), \
                    patch("app.core.subtitle_processor.translate.OpenAI") as factory, patch("builtins.print"):
                factory.return_value.chat.completions.create.side_effect = send
                for tag, opts in [("a", []), ("b", ["--context-json", str(path)])]:
                    with patch.object(sys, "argv", ["eval_translation.py", "run", "--input", str(src),
                                                  "--output-dir", tmp, "--no-cache", "--prompt-file", str(extra),
                                                  "--tag", tag, *opts]):
                        benchmark.main()
                with patch.object(sys, "argv", ["eval_translation.py", "compare", "--a", str(out / "a.report.json"),
                                              "--b", str(out / "b.report.json"), "--out", tmp,
                                              "--context-json", str(path)]):
                    benchmark.main()
            report = json.loads((out / "b.report.json").read_text("utf8"))
            self.assertEqual(report["status"], "ok", report["error"])
            self.assertEqual(report["context_version"], ctx.glossary_version())
            self.assertTrue(report["l3_review_enabled"])
            self.assertEqual(report["core_metrics"]["l3_review_requests"], 1)
            self.assertEqual(report["api_spy"]["total_tokens"], 60)
            self.assertIn("紫雲清夏役の湊みや", report["rows"][1]["corrected_text"])
            self.assertNotIn("春阳", prompts[0])
            for content in ("酒厂外景", "使用口语", "本批原文出现：春葉"):
                self.assertIn(content, prompts[-1])
            self.assertNotIn("不应发送", prompts[-1])
            comparison = (out / "comparison.md").read_text("utf8")
            self.assertIn("| Verified term hits | 0 | 1 | +1 |", comparison)
            self.assertIn("| L3 review requests | 0 | 1 | +1 |", comparison)
            self.assertEqual(path.read_text("utf8"), snapshot)

            # Matching row numbers alone cannot establish a paired term hit.
            for tag in ("a", "b"):
                file = out / f"{tag}.report.json"
                data = json.loads(file.read_text("utf8"))
                del data["rows"][0]["start_time"]
                file.write_text(json.dumps(data), encoding="utf8")
            with patch("builtins.print"):
                benchmark.compare_reports(SimpleNamespace(
                    a=out / "a.report.json", b=out / "b.report.json", out=out, context_json=path,
                    seed=42, include_identical=False,
                ))
            comparison = (out / "comparison.md").read_text("utf8")
            self.assertIn("Comparable pairs: 1. Source mismatches: 1.", comparison)
            self.assertIn("| Verified term hits | 0 | 0 | +0 |", comparison)

    def test_exported_preset_language_guard_and_dnt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preset.json"
            ctx = ProjectTranslationContext("preset", target_language="简体中文",
                                            glossary=[GlossaryEntry("名前", "名字")],
                                            do_not_translate=[DoNotTranslateEntry("禁翻")])
            path.write_text(json.dumps(ctx.export_rules_payload()), encoding="utf-8-sig")
            loaded = benchmark.load_context(path, "简体中文")
            self.assertEqual(loaded.active_do_not_translate(), ctx.active_do_not_translate())
            with self.assertRaises(ValueError):
                benchmark.load_context(path, "英语")
            path.write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                benchmark.load_context(path, "简体中文")

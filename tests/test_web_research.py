import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtWidgets import QWidget

from app.components.glossary_workbench import AffectedRowsRetranslateDialog, GlossaryWorkbenchWidget
from app.components.subtitle_table_model import SubtitleTableModel
from app.components.web_research_dialog import QueryDialog, ResearchThread, ResultDialog, WebSettingsDialog
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.entities import SubtitleConfig, SubtitleTask, TranslatorServiceEnum
from app.core.subtitle_processor import web_research as wr, web_search_providers as providers
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.term_rules import (
    compute_batch_rules_version, find_affected_rows_for_glossary_changes,
    format_batch_glossary_prompt, has_unprotected_kana, match_glossary_for_texts,
)
from app.core.subtitle_processor.translation_alignment import assess_content_risks, make_translation_row
from app.core.subtitle_processor.translation_context import (
    DoNotTranslateEntry, GlossaryEntry, ProjectTranslationContext, resolve_glossary_conflicts,
)

LANG = "简体中文"
TITLE = "MOIW2025 アイ NEED 酒：酒厂里"
PROGRAM = providers.Page("https://idolmaster-official.jp/news/01_17610", "アイ NEED 酒（しゅ）",
                         "湊 みや（「学園アイドルマスター」紫雲 清夏役）\n吉田酒造株式会社\n島根県安来市")
PRODUCT = providers.Page("https://e-gassan.com/item/4886/", "月山 春陽", "吉田酒造株式会社")
SETTINGS = providers.SearchSettings("searxng", "https://search.example", automatic=True)
PAIR = dict(role_ja="紫雲清夏", va_ja="湊みや", role_reading="しうんすみか", va_reading="みなとみや")


def web(src="春陽", tgt="春阳", aliases=("春葉",)):
    return GlossaryEntry(src, tgt, aliases=aliases, reading="しゅんよう" if src == "春陽" else "",
                         status="web_verified", trust_level="high", source_kind="official_product",
                         source_urls=(PRODUCT.url,))


def config(*, cache=False):
    return SubtitleConfig(
        need_translate=True, need_split=False, need_optimize=False, target_language=LANG,
        translator_service=TranslatorServiceEnum.OPENAI, subtitle_layout="仅译文",
        llm_model="m", base_url="https://models.example/v1", api_key="example",
        thread_num=1, batch_size=10, use_cache=cache,
    )


def response(**payload):
    message = SimpleNamespace(content=json.dumps(payload))
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)


class WebRulesTests(unittest.TestCase):
    def test_alias_prompt_cache_and_affected_rows(self):
        term = web(aliases=("春葉", "主要って書く"))
        old = web(aliases=("春霞",))
        rules = match_glossary_for_texts(["春陽", "これは春葉", "主要って書く"], [term])
        prompt = format_batch_glossary_prompt(rules)
        for text in ("联网核实", "本批原文出现", "春葉", "主要って書く", "しゅんよう", "corrected_text", "null"):
            self.assertIn(text, prompt)

        def fingerprint(source, item):
            return compute_batch_rules_version(matched_glossary=match_glossary_for_texts([source], [item]))
        self.assertNotEqual(fingerprint("春葉", term), fingerprint("主要って書く", term))
        self.assertNotEqual(fingerprint("春陽", old), fingerprint("春陽", term))
        self.assertEqual(fingerprint("無関係", old), fingerprint("無関係", term))
        rows = [{"original_subtitle": x} for x in ("春霞", "春葉", "主要", "主要って書く", "春陽")]
        rows[0]["review_status"] = "frozen"
        impacts = find_affected_rows_for_glossary_changes([old], [term], rows)
        self.assertEqual([i.row_index for i in impacts], [0, 1, 3, 4])
        self.assertTrue(impacts[0].is_frozen)
        ctx = ProjectTranslationContext("p", glossary=[old])
        before = ctx.glossary_version()
        ctx.glossary = [term]
        self.assertNotEqual(before, ctx.glossary_version())

    def test_web_kana_local_exemption_and_r5(self):
        entry = web("湊みや", "湊みや", ("湊美亜",))
        ctx = ProjectTranslationContext("p", glossary=[entry])
        self.assertFalse(has_unprotected_kana("湊美亜です", "我是湊みや", LANG, ctx))
        self.assertTrue(has_unprotected_kana("別人です", "我是湊みや", LANG, ctx))
        self.assertTrue(has_unprotected_kana("湊美亜です", "湊みやです", LANG, ctx))
        city = web("安来市", "安来市", ("島根県安城市",))
        sources = ["湊美亜です", "湊みや", "湊美亜です", "島根県安城市"]
        risks = assess_content_risks(sources, {
            0: make_translation_row(sources[0], None, "我是湊みや"),
            1: make_translation_row(sources[1], None, "湊みや"),
            2: make_translation_row(sources[2], None, "我是小美"),
            3: make_translation_row(sources[3], "島根県安来市", "岛根县安来市"),
        }, LANG, source_language="ja", glossary_entries=[entry, city], verified_glossary=[entry, city])
        self.assertFalse(set(risks) & {0, 1, 2}, risks)
        self.assertTrue(any(f.code == "phonetic_divergence" for f in risks[3]))
        entry.trust_level = "medium"
        self.assertTrue(has_unprotected_kana("湊美亜です", "湊みや", LANG, ctx))
        self.assertFalse(match_glossary_for_texts(["湊みや"], [entry]))

    def test_import_conflicts_and_provenance(self):
        old = GlossaryEntry("ミヤ", "美弥", status="model_suggested")
        manual = GlossaryEntry("山田", "用户指定")
        rejected = GlossaryEntry("春陽", "春日", status="rejected")
        ctx = ProjectTranslationContext("p", target_language=LANG, glossary=[old, manual, rejected])
        entry = web("湊みや", "湊みや", ("みやちゃん",))
        ctx.import_rules_payload({"glossary": [e.to_dict() for e in (entry, web(), web("山田", "错"))]})
        self.assertEqual(old.superseded_by, "湊みや")
        self.assertFalse(old.enabled)
        self.assertEqual(ctx.verified_glossary(), [manual])
        self.assertEqual(ctx.rejected_glossary_sources(), {"春陽"})
        self.assertEqual(ctx.active_glossary_entries(), [manual, entry])
        ctx.merge_auto_glossary(LANG, [("みやちゃん", "小美", "人名")])
        self.assertEqual(ctx.glossary[-1].superseded_by, "湊みや")
        self.assertFalse(ctx.glossary[-1].enabled)
        ctx.merge_auto_glossary(LANG, [("みや", "美野", "人名")])
        self.assertFalse(ctx.glossary[-1].enabled)
        copy = ProjectTranslationContext.from_dict(ctx.to_dict())
        self.assertEqual(copy.glossary[0].superseded_by, "湊みや")
        self.assertEqual(copy.glossary[3].source_urls, entry.source_urls)
        old.enabled, old.status, old.superseded_by = True, "user_verified", ""
        resolve_glossary_conflicts(ctx.glossary)
        self.assertTrue(old.enabled)
        self.assertFalse(ctx.glossary[3].enabled)

    def test_grounding_and_cast(self):
        texts = ["新住彼役の湊美亜です", "7さん", "主要って書く", "春葉", "福田役"]
        data = dict(terms=[
            dict(page=0, source="湊みや", target="湊みや", aliases=["湊美亜", "7さん", "本片没有"]),
            dict(page=1, source="春陽", target="春阳", aliases=["主要", "主要って書く", "春葉"], note="酒名"),
            dict(page=0, source="福田", target="福田", aliases=["福田役"]),
        ], cast_pairs=[PAIR, dict(PAIR, va_reading=""), dict(PAIR, va_ja="安来市")], background="酒厂外景")
        out = wr.validate_result(data, [PROGRAM, PRODUCT], texts, {PROGRAM.url: "official_program"})
        self.assertEqual(len(out.entries), 2)
        self.assertEqual(out.entries[0].aliases, ("湊美亜",))
        self.assertEqual(out.entries[1].aliases, ("主要って書く", "春葉"))
        self.assertFalse(out.entries[1].enabled)
        self.assertEqual(len(out.cast_pairs), 1)
        self.assertEqual(out.background, "")
        ctx = ProjectTranslationContext("p", background="人工", do_not_translate=[DoNotTranslateEntry("春葉")])
        out.background = "酒厂外景"
        ctx.merge_web_research(LANG, out)
        self.assertEqual(ctx.background, "人工")
        self.assertEqual(ctx.web_background, "酒厂外景")
        self.assertEqual(len(ctx.cast_pairs), 1)
        self.assertEqual(len(ctx.glossary_for_language(LANG)), 1)
        self.assertFalse(wr._relevant("别的节目", [PROGRAM, PRODUCT], SETTINGS, ()))
        self.assertEqual(wr._relevant(TITLE, [PROGRAM, PRODUCT], SETTINGS, ()), {PROGRAM.url, PRODUCT.url})
        self.assertEqual(wr._kind("https://idolmaster-official.jp.evil.example/"), "web_other")


class ProviderTests(unittest.TestCase):
    def test_bounded_public_fetch(self):
        for addr in ("127.0.0.1", "::1", "10.0.0.1", "169.254.169.254", "fd00::1", "224.0.0.1"):
            with patch.object(socket, "getaddrinfo", return_value=[(0, 0, 0, "", (addr, 443))]):
                with self.assertRaises(ValueError):
                    providers.fetch_page("https://example.org")
        for url in ("file:///c:/x", "http://user@localhost", "ftp://example.org"):
            self.assertFalse(providers.http_url(url))
        pool = MagicMock()
        pool.__enter__.return_value = pool
        reply = pool.urlopen.return_value.__enter__.return_value
        reply.status = 302
        reply.headers = {"Location": "http://127.0.0.1"}
        with patch.object(providers, "_pool", side_effect=[(pool, "example.org"), ValueError()]):
            with self.assertRaises(ValueError):
                providers.fetch_page("https://example.org")
        reply.status, reply.headers = 200, {}
        reply.stream.return_value = [b"x" * (providers.MAX_BYTES + 1)]
        with patch.object(providers, "_pool", return_value=(pool, "example.org")):
            with self.assertRaises(ValueError):
                providers.fetch_page("https://example.org")

    def test_providers_and_html(self):
        for name in ("brave", "tavily", "searxng"):
            settings = providers.SearchSettings(name, "https://search.example", "secret")
            body = {"results": [{"url": PROGRAM.url}, {"url": "file:///x"}]}
            with patch.object(providers, "_request", return_value=("", "", json.dumps(
                    {"web": body} if name == "brave" else body))) as request:
                self.assertEqual(providers.search_links("query", settings), [PROGRAM.url])
                self.assertNotIn("secret", request.call_args.args[0])
                self.assertTrue(request.call_args.kwargs["api"])
        raw = "<title>节目</title><script>恶意</script><table><tr><td>角色</td><td>声优</td></tr></table>"
        with patch.object(providers, "_request", return_value=(PROGRAM.url, "text/html", raw.encode())):
            page = providers.fetch_page(PROGRAM.url)
            self.assertEqual(page.title, "节目")
            self.assertEqual(page.text, "角色 声优")

    def test_automatic_two_hop_and_ttl(self):
        searches = []

        def search(q, *args, **kwargs):
            searches.append(q)
            return [PROGRAM.url if len(searches) == 1 else PRODUCT.url]

        analyze = MagicMock(return_value=dict(terms=[
            dict(page=1, source="春陽", target="春阳", aliases=["春葉"])
        ]))
        with tempfile.TemporaryDirectory() as folder, patch.object(wr, "CACHE_PATH", Path(folder)), \
                patch.object(wr, "search_links", search), patch.object(wr, "fetch_page",
                side_effect=lambda u, **kw: PROGRAM if u == PROGRAM.url else PRODUCT), \
                patch.object(wr, "extract_recurring_terms", return_value=[
                    SimpleNamespace(category="domain_noun", forms=(f"ガッサン{i}",)) for i in range(12)]):
            args = (TITLE, ["春葉というお酒"], config(cache=True), LANG)
            opts = dict(automatic=True, settings=SETTINGS, analyze=analyze)
            self.assertFalse(wr.research(*args, automatic=True, settings=providers.SearchSettings()))
            wr.prefetch(TITLE, threading.Event(), SETTINGS)
            result = wr.research(*args, **opts)
            self.assertTrue(result.entries[0].enabled)
            self.assertIn("吉田酒造", searches[1])
            self.assertEqual(wr.research(*args, **opts), result)
            analyze.assert_called_once()
            self.assertEqual(len(searches), 4)
            wr._cache("expired", result)
            with patch.object(time, "time", return_value=time.time() + wr.TTL + 10):
                self.assertIsNone(wr._cache("expired"))
            stop = threading.Event()
            stop.set()
            self.assertFalse(wr.research(*args, stop=stop, **opts))

    def test_cast_gate_preserves_title_and_keeps_uncertain_role_pending(self):
        from app.core.subtitle_processor.cast_validator import validate_self_intro
        pair = wr.CastPair("福田のり子", "浜崎奈々", role_reading="ふくだのりこ", va_reading="はまさきなな")
        result = validate_self_intro("はいミリオンライブ福田のりこ役の浜崎奈々です", cast_pairs=[pair])
        self.assertEqual(result.status, "auto_corrected")
        self.assertEqual(result.corrected_ja, "はいミリオンライブ福田のり子役の浜崎奈々です")
        uncertain = validate_self_intro("楽園アイドルマスター新住彼役の湊美亜です!",
                                        cast_pairs=[wr.CastPair.from_dict(PAIR)])
        self.assertEqual(uncertain.status, "needs_review")

    def test_manual_urls_use_only_existing_chat_contract(self):
        with patch.object(wr, "search_links") as search, patch.object(wr, "fetch_page", return_value=PROGRAM), \
                patch.object(wr, "OpenAI") as factory:
            send = factory.return_value.__enter__.return_value.chat.completions.create
            send.return_value = response(cast_pairs=[PAIR])
            out = wr.research(TITLE, ["湊美亜です"], config(), LANG, urls=[PROGRAM.url], settings=SETTINGS)
            search.assert_not_called()
            send.assert_called_once()
            self.assertEqual(set(send.call_args.kwargs), {"model", "messages"})
            self.assertEqual(len(out.cast_pairs), 1)

    def test_manual_url_redirect_trust_and_unknown_charset(self):
        # Redirect within trusted official domain keeps manual trust even if video title doesn't match.
        redirected = providers.Page("https://e-gassan.co.jp/news/3676/", "吉田酒造", "吉田酒造株式会社 春陽")
        with patch.object(wr, "fetch_page", return_value=redirected):
            out = wr.research(
                "ep01.mp4", ["春葉です"], config(), LANG,
                urls=["https://e-gassan.co.jp/?p=3676&post_type=post"],
                settings=providers.SearchSettings(),
                analyze=lambda *_: dict(terms=[dict(page=0, source="春陽", target="春阳", aliases=["春葉"])]),
            )
            self.assertEqual(len(out.entries), 1)
            self.assertTrue(out.entries[0].enabled)
            self.assertEqual(out.entries[0].status, "web_verified")
        # Redirect onto an untrusted third-party domain must NOT inherit trust.
        untrusted = providers.Page("https://evil.example/post", "吉田酒造", "春陽")
        with patch.object(wr, "fetch_page", return_value=untrusted):
            out = wr.research(
                "ep01.mp4", ["春葉です"], config(), LANG,
                urls=["https://e-gassan.co.jp/?p=3676&post_type=post"],
                settings=providers.SearchSettings(),
                analyze=lambda *_: dict(terms=[dict(page=0, source="春陽", target="春阳", aliases=["春葉"])]),
            )
            self.assertEqual(len(out.entries), 1)
            self.assertFalse(out.entries[0].enabled)
            self.assertEqual(out.entries[0].status, "model_suggested")
        # Unknown charset falls back to UTF-8 instead of raising LookupError.
        raw = b'<meta charset="bogus-999"><title>T</title><p>hello</p>'
        with patch.object(providers, "_request", return_value=(PROGRAM.url, "text/html", raw)):
            page = providers.fetch_page(PROGRAM.url)
            self.assertEqual(page.title, "T")
            self.assertEqual(page.text, "hello")

    def test_cache_creates_missing_dir_and_prefetch_key_normalizes_case(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "nested" / "cache"
            with patch.object(wr, "CACHE_PATH", missing):
                res = wr.ResearchResult([web()], background="bg", sources=[PRODUCT.url])
                wr._cache("k1", res)
                self.assertEqual(wr._cache("k1"), res)
        self.assertEqual(wr._media_key("D:/Videos/Ep1.mp4"), wr._media_key("d:\\Videos\\Ep1.mp4"))


class IntegrationTests(unittest.TestCase):
    def test_pipeline_before_local_extraction_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "ep.raw.srt", Path(tmp) / "ep.srt"
            src.write_text("1\n00:00:01,000 --> 00:00:03,000\nこれは春葉です。\n", encoding="utf8")
            sub_cfg = config()
            sub_cfg.custom_prompt_text = "保留口语风格"
            task = SubtitleTask(subtitle_path=str(src), output_path=str(dest), subtitle_config=sub_cfg)
            prompts = []

            def send(**kwargs):
                prompts.append(kwargs["messages"][0]["content"])
                target = json.loads(kwargs["messages"][-1]["content"])["targets"][0]
                return response(items=[dict(id=target["id"], corrected_text=None, translation="这是春阳")])

            with patch.object(providers.SearchSettings, "configured", return_value=SETTINGS), \
                    patch.object(wr, "research", return_value=wr.ResearchResult([web()])) as research, \
                    patch("app.core.subtitle_processor.pipeline_runner.build_auto_glossary",
                          return_value=SimpleNamespace(status="no_candidates", fingerprint="none")) as local, \
                    patch("app.core.subtitle_processor.translate.OpenAI") as client:
                client.return_value.chat.completions.create.side_effect = send
                SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False)).run(task)
            research.assert_called_once()
            self.assertIn("春陽", local.call_args.kwargs["existing_prompt"])
            self.assertIn("本批原文出现：春葉", prompts[0])
            self.assertIn("保留口语风格", prompts[0])
            self.assertIn("这是春阳", dest.read_text(encoding="utf8"))
            self.assertIn("春葉", src.read_text(encoding="utf8"))

    def test_review_lookup_saves_and_only_offers_impacted_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.srt"
            path.write_text("1\n00:00:00,000 --> 00:00:01,000\n春葉です", encoding="utf-8")
            rows = {str(i): dict(start_time=i * 1000, end_time=i * 1000 + 900,
                                 original_subtitle=src, translated_subtitle="旧译", review_status="pending")
                    for i, src in enumerate(("春葉です", "無関係です"), 1)}
            ws = SubtitleWorkspace(model=SubtitleTableModel(rows))
            ws.subtitle_path, ws.target_language = str(path), LANG
            widget = GlossaryWorkbenchWidget(workspace=ws)
            self.addCleanup(widget.close)
            chosen = []
            widget.retranslate_rows_requested.connect(chosen.append)

            def start(worker):
                worker.ready.emit(wr.ResearchResult([web()]))
                worker.finished.emit()

            with patch.object(QueryDialog, "exec_", return_value=True), \
                    patch.object(ResearchThread, "start", start), \
                    patch.object(ResultDialog, "exec_", return_value=True), \
                    patch.object(AffectedRowsRetranslateDialog, "exec_", return_value=True), \
                    patch("app.components.glossary_workbench.InfoBar"):
                widget.investigate_web("春葉")
            self.assertEqual(chosen, [[0]])
            saved, _ = ProjectTranslationContext.load(str(path))
            self.assertEqual(saved.active_glossary_entries(LANG), [web()])
            self.assertEqual(rows["1"]["original_subtitle"], "春葉です")

    def test_workbench_and_dialogs(self):
        parent = QWidget()
        self.addCleanup(parent.close)
        settings = WebSettingsDialog(parent)
        self.assertFalse(settings.auto.isChecked())
        query = QueryDialog("video.mp4", "春葉", parent)
        query.urls.setPlainText(PRODUCT.url)
        self.assertTrue(query.yesButton.isEnabled())
        draft = wr.ResearchResult([web()], background="酒厂")
        preview = ResultDialog(draft, parent)
        self.assertEqual(preview.selected(), draft)
        ws = SubtitleWorkspace(model=SubtitleTableModel(""))
        ws.subtitle_path = "sample-web.srt"
        ws.target_language = LANG
        widget = GlossaryWorkbenchWidget(workspace=ws, parent=parent)
        widget._ctx.merge_web_research(LANG, draft)
        widget._load_ctx_into_widgets()
        widget._set_glossary_filter("web")
        self.assertEqual(widget.glossary_table.rowCount(), 1)
        self.assertIn(PRODUCT.url, widget.glossary_table.cellWidget(0, 5).toolTip())
        widget.glossary_table.item(0, 8).setText("春葉 | 春霞")
        self.assertEqual(widget._glossary_entries[0].aliases, ("春葉", "春霞"))
        widget._adopt_summary()
        self.assertEqual(widget.background_edit.toPlainText(), "酒厂")
        self.assertTrue(widget.has_unsaved_changes())
        application.processEvents()

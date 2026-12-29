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
from qt_test_support import application, IsolatedQtTestCase
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget

from app.components.glossary_workbench import AffectedRowsRetranslateDialog, CastPairDialog, GlossaryWorkbenchWidget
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
    def test_cast_preset_merge_replace_and_legacy_round_trip(self):
        pair = wr.CastPair.from_dict(dict(PAIR, role_aliases=["すみか"], va_aliases=["みやちゃん"], role_zh="紫云清夏"))
        payload = json.loads(json.dumps(ProjectTranslationContext("p", cast_pairs=[pair]).export_rules_payload()))
        dst = ProjectTranslationContext("other")
        self.assertEqual(dst.import_rules_payload(payload), (0, 0))
        self.assertEqual(dst.effective_cast_pairs(), [pair])
        dst.import_rules_payload({"cast_pairs": [PAIR, {}, None]})
        self.assertEqual(dst.cast_pairs, [pair])
        dst.import_rules_payload({"glossary": []}, merge=False)
        self.assertEqual(dst.cast_pairs, [pair])
        dst.import_rules_payload({"cast_pairs": [PAIR]}, merge=False)
        self.assertEqual(dst.cast_pairs, [wr.CastPair.from_dict(PAIR)])
        dst.import_rules_payload({"cast_pairs": []}, merge=False)
        self.assertFalse(dst.cast_pairs)

    def test_cast_import_does_not_split_strings_or_clear_on_invalid_replacement(self):
        pair = wr.CastPair.from_dict(dict(PAIR, role_aliases="すみか | しうん", va_aliases=3))
        self.assertEqual(pair.role_aliases, ("すみか", "しうん"))
        self.assertEqual(pair.va_aliases, ())
        ctx = ProjectTranslationContext("p", cast_pairs=[pair], glossary=[web()])
        before = ctx.glossary_version()
        with self.assertRaises(ValueError):
            ctx.import_rules_payload({"cast_pairs": [{"role": [], "va": "名前"}]}, merge=False)
        self.assertEqual(ctx.glossary_version(), before)

    def test_same_target_only_supersedes_fully_covered_forms(self):
        old = GlossaryEntry.from_dict(dict(source="ガッサン/ガッサンダ", target="月山", status="model_suggested"))
        entry = web("月山", "月山", ("ガッサン",))
        rules = [old, entry]
        self.assertEqual(resolve_glossary_conflicts(rules), 0)
        self.assertEqual([m.source for m in match_glossary_for_texts(["ガッサン"], rules)], ["月山"])
        self.assertIn(old.source, [m.source for m in match_glossary_for_texts(["ガッサンダ"], rules)])
        entry.aliases += ("がっさんだ",)
        self.assertEqual(resolve_glossary_conflicts(rules), 0)
        entry.aliases += ("ガッサンダ",)
        self.assertEqual(resolve_glossary_conflicts(rules), 1)
        self.assertEqual(old.superseded_by, "月山")
        self.assertFalse(old.enabled)
        self.assertEqual(resolve_glossary_conflicts(rules), 0)

    def test_readings_do_not_replace_literal_aliases_or_hide_verified_rules(self):
        old = GlossaryEntry("春陽", "春阳", aliases=("しゅんよう",), status="model_suggested")
        rules = [old, web()]
        self.assertEqual(resolve_glossary_conflicts(rules), 0)
        self.assertEqual([m.status for m in match_glossary_for_texts(["春陽"], rules)], ["web_verified"])
        self.assertEqual([m.status for m in match_glossary_for_texts(["しゅんよう"], rules)], ["model_suggested"])

    def test_auto_merge_persists_supersession_without_new_terms(self):
        with tempfile.TemporaryDirectory() as folder:
            sub = str(Path(folder) / "show.srt")
            ctx, path = ProjectTranslationContext.load(sub)
            ctx.set_glossary_for_language(LANG, [
                GlossaryEntry("ガッサン", "月山", status="model_suggested"),
                web("月山", "月山", ("ガッサン",)),
            ])
            ctx.save(path)
            _, count = ProjectTranslationContext.merge_auto_glossary_on_disk(sub, None, LANG, [])
            self.assertEqual(count, 0)
            loaded, _ = ProjectTranslationContext.load(sub)
            old = loaded.glossary_for_language(LANG)[0]
            self.assertFalse(old.enabled)
            self.assertEqual(old.superseded_by, "月山")
            again, _ = ProjectTranslationContext.merge_auto_glossary_on_disk(sub, None, LANG, [])
            self.assertEqual(again.context_revision, loaded.context_revision)

    def test_stale_cast_draft_cannot_overwrite_unseen_web_pairs(self):
        from app.core.subtitle_processor.translation_state import StateConflictError

        with tempfile.TemporaryDirectory() as folder:
            sub = str(Path(folder) / "show.srt")
            draft, path = ProjectTranslationContext.load(sub)
            draft.cast_pairs = [wr.CastPair.from_dict(PAIR)]
            draft.save(path)
            before = list(draft.cast_pairs)
            draft.cast_pairs.clear()
            added = wr.CastPair("双海亜美", "下田麻美")
            ProjectTranslationContext.merge_auto_glossary_on_disk(
                sub, None, LANG, [], web_result=wr.ResearchResult(cast_pairs=[added]))
            with self.assertRaises(StateConflictError):
                draft.save(path, expected_revision=draft.context_revision, expected_cast_pairs=before)
            loaded, _ = ProjectTranslationContext.load(sub)
            self.assertEqual(loaded.cast_pairs, [*before, added])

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
    def test_title_cleaning_matching_and_search_privacy(self):
        title = "【偶像大师_幕后花絮】THE IDOLM@STER 765PRO ALLSTARS LIVE ～NEVER END IDOL!!!!!!!!!!!!!～"
        self.assertTrue(wr._title_match(title, providers.Page("", "765PRO ALLSTARS LIVE NEVER END IDOL", "")))
        for name, code in [("avfan07.com@DSOD-155", "DSOD-155"),
                           ("[字幕组]avfan07.com@DSOD-155[1080p][LTX][中文字幕]", "DSOD-155"),
                           ("489155.com@START-606-U.mp4", "START-606"),
                           ("sub.host.example@START-606-C_1080p_LTX_中文搬运.mkv", "START-606")]:
            self.assertEqual(wr.clean_media_title(name), code)
            self.assertTrue(wr._title_match(name, providers.Page("", "", code.replace("-", ""))))
            self.assertFalse(wr._title_match(name, providers.Page("", "", code + "1")))
            with patch.object(wr, "search_links", return_value=[PRODUCT.url]) as search, \
                    patch.object(wr, "fetch_page", return_value=PRODUCT):
                analyze = MagicMock(return_value={})
                wr.prefetch(name, threading.Event(), SETTINGS)
                wr.research(name, [], config(), LANG, settings=SETTINGS, analyze=analyze, automatic=True)
                self.assertEqual(search.call_args.args[0], code + " 公式")
                self.assertEqual(analyze.call_args.args[0]["title"], code)
        for name in ["ep01_2025", "ep01_1080", "720p-1080p-LTX", "2025"]:
            self.assertFalse(wr._title_match(name, providers.Page("", "2025年のお知らせ", "1080p")))
        self.assertEqual(wr.clean_media_title("第1集 avfan07.com@DSOD-155.mp4"), "第1集 DSOD-155")
        self.assertEqual(wr.clean_media_title("THE.IDOLM@STER.765PRO.mp4"), "THE.IDOLM@STER.765PRO")
        self.assertFalse(wr._title_match("DSOD-155_特別映像_2025", providers.Page("", "DSOD-156", "特別映像")))

    def test_keyword_does_not_reuse_title_only_prefetch(self):
        with patch.object(wr, "_take_first") as reuse, patch.object(wr, "_first", return_value=[]) as search:
            wr.research("DSOD-155", [], config(), LANG, settings=SETTINGS, keyword="出演", analyze=MagicMock())
            reuse.assert_not_called()
            self.assertEqual(search.call_args.args[0], "出演 DSOD-155")

    def test_parallel_fetch_order_fallback_and_redirect_dedup(self):
        barrier = threading.Barrier(3, timeout=2)

        def fetch(url, **_):
            if url in "abc":
                barrier.wait()
            if url == "b":
                raise TimeoutError
            return providers.Page("a" if url == "c" else url, url, "text")

        with patch.object(wr, "fetch_page", side_effect=fetch):
            pages = wr._pages(["a", "b", "a", "c", "d", "e"], time.monotonic() + 3, threading.Event())
        self.assertEqual([p.title for p in pages], ["a", "d", "e"])

    def test_slow_page_does_not_delay_analysis_or_reduce_timeout(self):
        release = threading.Event()

        def fetch(url, **_):
            if url == PROGRAM.url:
                release.wait(3)
            return PRODUCT

        try:
            with patch.object(wr, "FETCH_SECONDS", .2), patch.object(wr, "fetch_page", fetch), \
                    patch.object(wr, "OpenAI") as client:
                client.return_value.__enter__.return_value.chat.completions.create.return_value = response(terms=[])
                start = time.monotonic()
                result = wr.research(TITLE, [], config(), LANG, urls=[PROGRAM.url, PRODUCT.url], settings=SETTINGS)
                self.assertLess(time.monotonic() - start, 2)
                self.assertEqual(result.sources, [PRODUCT.url])
                self.assertEqual(client.call_args.kwargs["timeout"], 22)
        finally:
            release.set()

    def test_examples_use_late_readings_and_preserve_both_ends(self):
        texts = [f"架空字幕{i}" for i in range(330)]
        texts[225:230] = ["こちらのしゅんよう", "合算の瓶", "みやちゃん", "ミナトさん", "ガスタンのサンブラー"]
        page = providers.Page(PRODUCT.url, "", "\n".join([f"Title{i}" for i in range(130)])
                              + "\n月山（がっさん） 春陽(しゅんよう)")
        examples = wr._examples(texts, [page], [], "")
        self.assertEqual(examples[:20], texts[:20])
        self.assertEqual(examples[-20:], texts[-20:])
        self.assertTrue(set(texts[225:230]) <= set(examples))
        self.assertLessEqual(len(examples), 112)
        self.assertEqual(wr._examples(texts[:30], [page], [], ""), texts[:30])

    def test_followups_prioritize_position_and_filter_generic_names(self):
        texts = ["こちらのメーカーさんです", "メーカーさん", "メーカーさんのお話", "吉田酒造株式会社代表をしております",
                 "吉田智恵と申します", "社長の田中と申します", "春葉というお酒"]
        terms = wr.extract_recurring_terms(texts)
        self.assertFalse(any("メーカー" in t.forms for t in terms))
        queries = wr._followup_queries(TITLE, ["吉田酒造"], "", terms, texts)
        self.assertEqual(queries[:2], ["吉田酒造 代表", "吉田酒造 社長"])
        self.assertLessEqual(len(queries), 3)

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
        ruby = "<ruby>紫雲清夏<rp>(</rp><rt>しうんすみか</rt><rp>)</rp></ruby>役 湊みや"
        with patch.object(providers, "_request", return_value=(PROGRAM.url, "text/html", ruby.encode())):
            page = providers.fetch_page(PROGRAM.url)
            self.assertEqual(page.text, "紫雲清夏（しうんすみか）役 湊みや")
            self.assertTrue(wr._pair_on_page(wr.CastPair.from_dict(PAIR), page))
        for ruby in ("<ruby>春<rt>しゅん</rt>陽<rt>よう</rt></ruby>",
                     "<ruby>春陽<rp>（<rt>しゅんよう<rp>）</ruby>"):
            raw = (ruby + "です<br>後の情報").encode()
            with patch.object(providers, "_request", return_value=(PRODUCT.url, "text/html", raw)):
                page = providers.fetch_page(PRODUCT.url)
                self.assertEqual(page.text, "春陽（しゅんよう）です\n後の情報")
                data = dict(terms=[dict(source="春陽", target="春阳", page=0)])
                self.assertTrue(wr.validate_result(data, [page], ["春陽"], {}))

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
        same = validate_self_intro("スタマス福田のり子役の浜崎奈々です", cast_pairs=[pair])
        self.assertEqual(same.corrected_ja, "スタマス福田のり子役の浜崎奈々です")
        uncertain = validate_self_intro("楽園アイドルマスター新住彼役の湊美亜です!",
                                        cast_pairs=[wr.CastPair.from_dict(PAIR)])
        self.assertEqual(uncertain.status, "needs_review")
        self.assertEqual(uncertain.intro.role, "新住彼")
        self.assertGreater(uncertain.role_similarity, .4)
        greeting = validate_self_intro("新住家役の美奈とみやですよろしくお願いします",
                                       cast_pairs=[wr.CastPair.from_dict(PAIR)], target_language=LANG)
        self.assertEqual(greeting.corrected_ja, "紫雲清夏役の湊みやですよろしくお願いします")
        self.assertIn("请多关照", greeting.updated_translation)
        self.assertEqual(validate_self_intro("新住家役の美奈とみやです別の話ですか").status, "none")

    def test_same_voice_requires_two_exact_roles_in_order(self):
        from app.core.subtitle_processor.cast_validator import resolve_cast_pairs, validate_self_intro
        pairs = resolve_cast_pairs(project_hint="765PRO")
        both = validate_self_intro("ふたみあみふたみまみ役の下田あさみです。", cast_pairs=pairs, target_language=LANG)
        self.assertEqual(both.corrected_ja, "双海亜美・双海真美役の下田麻美です。")
        self.assertIn("双海亚美和双海真美", both.updated_translation)
        partial = [p for p in pairs if p.role_ja != "双海真美"]
        for role in ("ふたみあみふたみまみ", "双海真美", "ふたみまみ"):
            result = validate_self_intro(role + "役の下田あさみです。", cast_pairs=partial)
            self.assertEqual(result.status, "needs_review")
            self.assertFalse(result.corrected_ja)
        exact = validate_self_intro("天海春香役の中村繪里子ですよろしくお願いします",
                                    cast_pairs=pairs, target_language=LANG,
                                    current_translation="我是饰演天海春香的中村绘里子。")
        self.assertEqual(exact.status, "exact")
        self.assertIn("请多关照", exact.updated_translation)
        for phrase in ("ふたみえみ役のしもだあさみです。", "ふたみあみふたみまみ役の今井麻美です。"):
            self.assertEqual(validate_self_intro(phrase, cast_pairs=pairs).status, "needs_review")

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


class ResearchUiTests(IsolatedQtTestCase):
    def test_persist_trust_only_on_confirmation_and_only_for_final_host(self):
        from app.common.config import cfg
        cfg.set(cfg.web_official_domains, "trusted.example", save=False)
        parent = QWidget()
        self._widgets.append(parent)
        untrusted = providers.Page("https://shop.other.example/info", "", "商品名")
        draft = wr.validate_result({"terms": [{"source": "商品名", "target": "商品", "page": 0}]},
                                   [untrusted], ["商品名"], {})
        draft.sources.extend([PROGRAM.url, "https://sub.trusted.example/", untrusted.url + "/2"])
        dlg = ResultDialog(draft, parent)
        self.assertEqual(dlg.domain_items.count(), 1)
        choice = dlg.domain_items.item(0)
        self.assertEqual(choice.checkState(), Qt.Unchecked)
        choice.setCheckState(Qt.Checked)
        self.assertEqual(cfg.web_official_domains.value, "trusted.example")
        self.assertFalse(dlg.selected().entries[0].enabled)
        dlg.yesButton.click()
        self.assertEqual(providers.SearchSettings.configured().domains, ("trusted.example", "shop.other.example"))
        self.assertFalse(draft.entries[0].enabled)
        self.assertEqual(ResultDialog(draft, parent).domain_items.count(), 0)

    def test_mixed_pages_keep_untrusted_content_out_of_prompt(self):
        other = providers.Page("https://unlisted.example/info", "不可信标题", "不可信内容")
        analyze = MagicMock(return_value=dict(cast_pairs=[PAIR]))
        with patch.object(wr, "fetch_page", side_effect=lambda url, **_: other if url == other.url else PROGRAM):
            result = wr.research(TITLE, [], config(), LANG, urls=[PROGRAM.url, other.url],
                                 settings=SETTINGS, analyze=analyze)
        self.assertEqual(result.sources, [PROGRAM.url])
        self.assertNotIn("不可信", str(analyze.call_args.args[0]))
        self.assertEqual(wr.trust_candidates(result, SETTINGS), {"unlisted.example": other.url})

    def test_cast_table_import_edit_delete_save_reload(self):
        with tempfile.TemporaryDirectory() as folder, patch("app.components.glossary_workbench.InfoBar"):
            path = Path(folder) / "show.srt"
            path.write_text("1\n00:00:00,000 --> 00:00:01,000\n自己紹介\n", encoding="utf8")
            workspace = SubtitleWorkspace(model=SubtitleTableModel(""))
            workspace.subtitle_path, workspace.target_language = str(path), LANG
            widget = GlossaryWorkbenchWidget(workspace=workspace)
            self._widgets.append(widget)
            widget._apply_imported_payload({"cast_pairs": [dict(PAIR, role_aliases=["すみか"]),
                                                           {"role": "双海亜美", "cv": "下田麻美"}]})
            self.assertEqual(widget.cast_table.rowCount(), 2)
            self.assertEqual(widget.cast_table.item(0, 1).text(), PAIR["va_ja"])

            def edit(dialog):
                dialog.fields["role_zh"].setText("紫云清夏")
                return True

            widget.cast_table.selectRow(0)
            with patch.object(CastPairDialog, "exec_", edit):
                widget.edit_cast_btn.click()
            self.assertEqual(widget._ctx.cast_pairs[0].role_zh, "紫云清夏")
            self.assertEqual(widget._ctx.cast_pairs[0].role_aliases, ("すみか",))
            self.assertTrue(widget.save_changes(prompt_retranslate=False))
            widget.reload_context()
            self.assertEqual(widget.cast_table.rowCount(), 2)
            widget.cast_table.selectRow(1)
            widget.delete_cast_btn.click()
            self.assertTrue(widget.has_unsaved_changes())
            updated, _ = ProjectTranslationContext.merge_auto_glossary_on_disk(
                str(path), None, LANG, [("温泉", "温泉", "")])
            workspace.project_context_updated.emit(updated)
            self.assertEqual(widget.cast_table.rowCount(), 1)
            self.assertTrue(widget.save_changes(prompt_retranslate=False))
            saved, _ = ProjectTranslationContext.load(str(path))
            self.assertIn("温泉", [e.source for e in saved.glossary_for_language(LANG)])
            self.assertEqual(len(saved.cast_pairs), 1)
            self.assertEqual(saved.cast_pairs[0].role_zh, "紫云清夏")


class IntegrationTests(unittest.TestCase):
    def test_l3_rewrite_cannot_inherit_cast_approval(self):
        from app.core.subtitle_processor.translate import OpenAITranslator

        def send(**kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            review = "risks" in payload
            return response(items=[dict(
                id=payload["targets"][0]["id"],
                corrected_text="東京都から来た山田太郎です" if review else None,
                translation="我是从东京来的山田太郎" if review else "我是饰演紫云清夏的湊みやです",
            )])

        with patch("app.core.subtitle_processor.translate.OpenAI") as factory:
            factory.return_value.chat.completions.create.side_effect = send
            translator = OpenAITranslator(
                target_language=LANG, source_language="ja", cast_pairs=[wr.CastPair.from_dict(PAIR)],
                base_url="https://example.com", api_key="fake", use_cache=False, enable_l3_review=True)
            self.addCleanup(translator.stop)
            row = translator._translate_chunk({"1": "新住家役の美奈とみやですよろしくお願いします"})["1"]
            self.assertIn("山田太郎", row.corrected_text)
            self.assertIn("高风险改写", row.review_note)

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

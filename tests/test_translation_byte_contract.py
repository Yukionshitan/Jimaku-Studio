"""Pinned offline request from the translator before the provider/batch split."""
import hashlib
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from app.core.subtitle_processor import translate


class TranslationByteContractTests(unittest.TestCase):
    def test_prompt_payload_and_both_segment_keys_are_byte_identical(self):
        with patch.object(translate.OpenAITranslator, "_init_client"), patch.object(translate, "CacheManager") as cm:
            tr = translate.OpenAITranslator(
                thread_num=1, model="contract-v1", target_language="简体中文",
                custom_prompt="保持语气", api_key="offline", base_url="https://example.invalid/v1",
            )
        self.addCleanup(tr.stop)
        cache = cm.return_value
        cache._use_segment_cache = True
        cache.get_segment_translation.return_value = None
        rows = {"7": {"id": "a", "gap": 0.0, "src": "おはよう。"},
                "8": {"id": "b", "gap": 0.1, "src": "元気ですか？"}}
        with patch.object(tr, "_invoke_api", side_effect=StopIteration) as send:
            with self.assertRaises(StopIteration):
                tr._translate_chunk(rows, before=({"src": "朝です。"},))
        prompt, payload, ids = send.call_args.args
        self.assertEqual(ids, ["a", "b"])
        digests = [hashlib.sha256(v.encode("utf-8")).hexdigest() for v in (prompt, payload)]
        keys = [call.args[0] for call in cache.get_segment_translation.call_args_list]
        self.assertEqual(digests + keys, [
            "20a93f98285bf1261207a8c5627bf8d79c3c84b128f19ad44a3bd3cc707e918e",
            "df196c8a67ad359d69f0dbbafcfa987667dbe4978eb6edfb40820f50c5a5cd56",
            "e178c8b1f2cdcff6a712d4e2ff07488aaedd56d1d00cc59813d3aa5cd7d48879",
            "4fd33f6879a3feb14ecff1e6604c6d2a2a8f0ace5131204da4b73bcda5ec5755",
        ])

    def test_format_recovery_bisects_once_and_persists_merged_rows(self):
        for second in (("{}", "length"), ("invalid", "stop")):
            with self.subTest(second=second), patch.object(translate.OpenAITranslator, "_init_client"), \
                    patch.object(translate, "CacheManager") as cm:
                tr = translate.OpenAITranslator(thread_num=1, api_key="offline")
                self.addCleanup(tr.stop)
                tr._format_level = 0
                cm.return_value._use_segment_cache = True
                cm.return_value.get_segment_translation.return_value = None
                rows = {"1": {"id": "a", "src": "はい"}, "2": {"id": "b", "src": "いいえ"}}
                split = {"1": object(), "2": object()}
                with (
                    patch.object(tr, "_invoke_api", side_effect=[("invalid", "stop"), second]) as send,
                    patch.object(tr, "_bisect_chunk", return_value=split) as bisect,
                    patch.object(translate, "persist_healthy_segment_cache") as persist,
                ):
                    self.assertEqual(tr._translate_chunk(rows), split)
                self.assertEqual(send.call_count, 2)
                bisect.assert_called_once()
                persist.assert_called_once()
                self.assertEqual(persist.call_args.kwargs["rows"], split)

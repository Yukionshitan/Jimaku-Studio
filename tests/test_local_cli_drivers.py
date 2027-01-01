"""Isolated unit tests for local CLI drivers (`agy`, `codex`, `claude`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import isolated_app_data  # noqa: F401  # must import before app modules

from app.core.subtitle_processor.local_cli import (
    LocalCLIQuotaError,
    LocalCLITimeoutError,
    LocalCLITranslationClient,
    LocalCLIUnavailableError,
    build_local_cli_url,
    get_cli_driver,
    is_local_cli_url,
    local_cli_provider_id,
    parse_local_cli_url,
    test_local_cli_connection,
)
from app.core.subtitle_processor.local_cli.process import build_cli_env


def _write_fake_cli_wrapper(directory: Path, name: str, py_body: str) -> Path:
    script = directory / f"fake_{name}.py"
    script.write_text(py_body, encoding="utf-8")
    if os.name == "nt":
        cmd = directory / f"fake_{name}.cmd"
        cmd.write_text(f'@echo off\r\n"{sys.executable}" -B -X utf8 "{script}" %*\r\n', encoding="utf-8")
        return cmd
    sh = directory / f"fake_{name}.sh"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B -X utf8 "{script}" "$@"\n', encoding="utf-8")
    sh.chmod(0o755)
    return sh


class TestLocalCLISpecAndEnv(unittest.TestCase):
    def test_uri_roundtrip_and_path_independent_provider_id(self):
        url_a = build_local_cli_url("codex", executable="C:/Tools/codex.cmd", effort="medium")
        url_b = build_local_cli_url("codex", executable="D:/Other/codex.cmd", effort="medium")
        self.assertTrue(is_local_cli_url(url_a))
        self.assertFalse(is_local_cli_url("https://api.openai.com/v1"))

        spec = parse_local_cli_url(url_a)
        self.assertEqual(spec.driver, "codex")
        self.assertEqual(spec.executable, "C:/Tools/codex.cmd")
        self.assertEqual(spec.effort, "medium")

        # Provider ID must ignore local executable path so moving the binary preserves cache.
        self.assertEqual(local_cli_provider_id(url_a), local_cli_provider_id(url_b))
        self.assertEqual(local_cli_provider_id(url_a), "local-cli://codex?effort=medium")

    def test_env_sanitizer_strips_raw_api_keys(self):
        old_gemini = os.environ.get("GEMINI_API_KEY")
        old_openai = os.environ.get("OPENAI_API_KEY")
        try:
            os.environ["GEMINI_API_KEY"] = "secret-gemini-key"
            os.environ["OPENAI_API_KEY"] = "secret-openai-key"
            env = build_cli_env()
            self.assertNotIn("GEMINI_API_KEY", env)
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertIn("PATH", env)
        finally:
            if old_gemini is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = old_gemini
            if old_openai is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = old_openai


class TestFakeCLIDrivers(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="jimaku-cli-test-")
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_codex_driver_stdin_jsonl_and_flags(self):
        fake = _write_fake_cli_wrapper(
            self.tmp_dir,
            "codex",
            """
import json, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("codex-cli 0.169.1")
    sys.exit(0)
assert "exec" in args and "--ephemeral" in args and "--json" in args
assert "project_doc_max_bytes=0" in args
prompt = sys.stdin.read()
assert "おはよう" in prompt
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps({"items": [{"id": "1", "corrected_text": None, "translation": "早上好"}]}, ensure_ascii=False)}}))
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 120, "cached_input_tokens": 80, "output_tokens": 30}}))
""",
        )
        url = build_local_cli_url("codex", executable=str(fake), effort="low")
        client = LocalCLITranslationClient(base_url=url, timeout=30)
        resp = client.chat.completions.create(
            model="gpt-5.3-codex",
            messages=[
                {"role": "system", "content": "Translate to Chinese."},
                {"role": "user", "content": '{"targets":[{"id":"1","src":"おはよう"}]}'},
            ],
            response_format={"type": "json_object"},
        )
        parsed = json.loads(resp.choices[0].message.content)
        self.assertEqual(parsed["items"][0]["translation"], "早上好")
        self.assertEqual(resp.usage.prompt_tokens, 120)
        self.assertEqual(resp.usage.completion_tokens, 30)
        self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 80)

    def test_claude_driver_system_file_and_no_tools_flags(self):
        fake = _write_fake_cli_wrapper(
            self.tmp_dir,
            "claude",
            """
import json, pathlib, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("2.1.231 (Claude Code)")
    sys.exit(0)
assert "--print" in args and "--no-session-persistence" in args
assert "--tools" in args and args[args.index("--tools") + 1] == ""
assert "--append-system-prompt-file" in args
sys_file = pathlib.Path(args[args.index("--append-system-prompt-file") + 1])
assert "IMPORTANT OUTPUT CONSTRAINT" in sys_file.read_text(encoding="utf-8")
user_in = sys.stdin.read()
assert "ありがとう" in user_in
print(json.dumps({"type": "result", "result": json.dumps({"items": [{"id": "1", "corrected_text": None, "translation": "谢谢"}]}, ensure_ascii=False), "usage": {"input_tokens": 90, "output_tokens": 25, "cache_read_input_tokens": 60}}))
""",
        )
        url = build_local_cli_url("claude", executable=str(fake))
        client = LocalCLITranslationClient(base_url=url, timeout=30)
        resp = client.chat.completions.create(
            model="sonnet",
            messages=[
                {"role": "system", "content": "Translate carefully."},
                {"role": "user", "content": '{"targets":[{"id":"1","src":"ありがとう"}]}'},
            ],
            response_format={"type": "json_object"},
        )
        parsed = json.loads(resp.choices[0].message.content)
        self.assertEqual(parsed["items"][0]["translation"], "谢谢")
        self.assertEqual(resp.usage.prompt_tokens_details.cached_tokens, 60)

    def test_agy_driver_large_prompt_spills_to_readonly_capsule_file(self):
        fake = _write_fake_cli_wrapper(
            self.tmp_dir,
            "agy",
            """
import json, pathlib, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("agy 1.5.20")
    sys.exit(0)
assert "--print" in args and "--sandbox" in args
prompt = args[args.index("--print") + 1]
assert "request_input.txt" in prompt
input_file = pathlib.Path("request_input.txt")
assert input_file.is_file()
body = input_file.read_text(encoding="utf-8")
assert len(body) > 22000
print(json.dumps({"type": "result", "result": '{"ok": true}', "usage": {"input_tokens": 500, "output_tokens": 10}}))
""",
        )
        url = build_local_cli_url("agy", executable=str(fake), effort="medium")
        client = LocalCLITranslationClient(base_url=url, timeout=30)
        big_text = "あ" * 24000
        resp = client.chat.completions.create(
            model="gemini-3.5-flash",
            messages=[{"role": "user", "content": big_text}],
            response_format={"type": "json_object"},
        )
        self.assertEqual(json.loads(resp.choices[0].message.content), {"ok": True})
        # When cached_tokens is omitted by the CLI, prompt_tokens_details must not be fabricated.
        self.assertFalse(hasattr(resp.usage, "prompt_tokens_details"))

    def test_agy_quota_and_stderr_error_classification(self):
        fake = _write_fake_cli_wrapper(
            self.tmp_dir,
            "agy_quota",
            """
import json, sys
sys.stderr.write('AGY_ERROR: ' + json.dumps({"short_error": "RESOURCE_EXHAUSTED: quota resets in 2h 15m"}) + '\\n')
sys.exit(1)
""",
        )
        url = build_local_cli_url("agy", executable=str(fake))
        driver = get_cli_driver(parse_local_cli_url(url))
        with self.assertRaises(LocalCLIQuotaError) as ctx:
            driver.complete([{"role": "user", "content": "hi"}], timeout=20)
        self.assertIn("额度已用完", str(ctx.exception))
        self.assertIsNotNone(ctx.exception.resets_at)

    def test_missing_executable_raises_unavailable_and_test_connection_reports_cleanly(self):
        missing = str(self.tmp_dir / "definitely_missing_cli.exe")
        url = build_local_cli_url("claude", executable=missing)
        ok, msg = test_local_cli_connection(url, "sonnet")
        self.assertFalse(ok)
        self.assertIn("未找到", msg)

        driver = get_cli_driver(parse_local_cli_url(url))
        with self.assertRaises(LocalCLIUnavailableError):
            driver.complete([{"role": "user", "content": "hi"}], timeout=10)

    def test_timeout_kills_hanging_cli_and_raises_timeout_error(self):
        fake = _write_fake_cli_wrapper(
            self.tmp_dir,
            "codex_hang",
            """
import time
time.sleep(30)
""",
        )
        url = build_local_cli_url("codex", executable=str(fake))
        driver = get_cli_driver(parse_local_cli_url(url))
        with self.assertRaises(LocalCLITimeoutError):
            driver.complete([{"role": "user", "content": "hi"}], timeout=5.0)

    def test_thread_cancel_event_interrupts_running_cli_and_raises_task_cancelled(self):
        import threading
        from app.core.subtitle_processor.local_cli.drivers import AgyCLIDriver
        from app.core.utils.cancellation import CancellationToken, TaskCancelled, cancellation_scope

        fake = _write_fake_cli_wrapper(
            self.tmp_dir,
            "codex_cancel",
            """
import time
time.sleep(30)
""",
        )
        url = build_local_cli_url("codex", executable=str(fake))
        client = LocalCLITranslationClient(base_url=url, timeout=60.0)
        self.assertEqual(client.default_timeout, 60.0)

        token = CancellationToken()
        timer = threading.Timer(0.25, token.cancel)
        timer.start()
        try:
            with cancellation_scope(token):
                with self.assertRaises(TaskCancelled):
                    client.chat.completions.create(
                        model="gpt-5.3-codex",
                        messages=[{"role": "user", "content": "hi"}],
                        timeout=15.0,
                    )
        finally:
            timer.cancel()

        # Verify AgyCLIDriver._parse_output concatenates streaming deltas and handles response envelopes.
        delta_stdout = "\n".join([
            json.dumps({"type": "delta", "text": '{"items": ['}),
            json.dumps({"type": "message", "delta": True, "content": '{"id": "1", "translation": "你好"}'}),
            json.dumps({"type": "delta", "text": "]}"}),
            json.dumps({"stats": {"input_tokens": 88, "output_tokens": 22}}),
        ])
        text, pt, ct, cached_pt, err = AgyCLIDriver._parse_output(delta_stdout, "")
        self.assertEqual(json.loads(text)["items"][0]["translation"], "你好")
        self.assertEqual((pt, ct, cached_pt, err), (88, 22, None, ""))

        env_stdout = json.dumps({"response": '{"ok": true}', "usage": {"input_tokens": 12, "output_tokens": 4}})
        text2, pt2, ct2, _, _ = AgyCLIDriver._parse_output(env_stdout, "")
        self.assertEqual(json.loads(text2), {"ok": True})
        self.assertEqual((pt2, ct2), (12, 4))

        # Exact agy 1.6.7 stream-json NDJSON schema ({"event":"step_update",...} + {"event":"result","result":{...}}).
        agy167_stdout = "\n".join([
            json.dumps({"event": "init", "conversation_id": "c1", "init": {"cwd": "D:/tmp"}}),
            json.dumps({
                "event": "step_update",
                "step_update": {"step_index": 1, "state": "ACTIVE", "step_type": "agent_response", "text_delta": '{"ok": '},
            }),
            json.dumps({
                "event": "step_update",
                "step_update": {
                    "step_index": 1,
                    "state": "DONE",
                    "step_type": "agent_response",
                    "text_delta": "true}\n",
                    "usage": {"input_tokens": 2493, "output_tokens": 75, "cache_read_tokens": 15797},
                },
            }),
            json.dumps({
                "event": "result",
                "result": {
                    "conversation_id": "c1",
                    "status": "SUCCESS",
                    "response": '{"ok": true}\n',
                    "usage": {"input_tokens": 20513, "output_tokens": 267, "cache_read_tokens": 15797, "total_tokens": 20780},
                },
            }),
        ])
        text3, pt3, ct3, cached3, err3 = AgyCLIDriver._parse_output(agy167_stdout, "")
        self.assertEqual(json.loads(text3), {"ok": True})
        self.assertEqual((pt3, ct3, cached3, err3), (20513, 267, 15797, ""))


if __name__ == "__main__":
    unittest.main()

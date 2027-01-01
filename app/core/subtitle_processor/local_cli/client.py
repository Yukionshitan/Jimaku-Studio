"""OpenAI-SDK-compatible client adapter backed by local CLI drivers (`agy`, `codex`, `claude`)."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any, Optional

from .drivers import CLIProbeResult, get_cli_driver
from .errors import LocalCLIError
from .spec import parse_local_cli_url


def _make_completion_response(resp) -> Any:
    usage_kwargs: dict[str, Any] = {
        "prompt_tokens": int(resp.prompt_tokens or 0),
        "completion_tokens": int(resp.completion_tokens or 0),
        "total_tokens": int((resp.prompt_tokens or 0) + (resp.completion_tokens or 0)),
    }
    if resp.cached_prompt_tokens is not None:
        usage_kwargs["prompt_tokens_details"] = SimpleNamespace(
            cached_tokens=int(resp.cached_prompt_tokens)
        )
    return SimpleNamespace(
        model=resp.model,
        choices=[
            SimpleNamespace(
                index=0,
                message=SimpleNamespace(role="assistant", content=resp.content),
                finish_reason=resp.finish_reason or "stop",
            )
        ],
        usage=SimpleNamespace(**usage_kwargs),
    )


class LocalCLITranslationClient:
    """Drop-in replacement for OpenAI / TranslationClient backed by a local CLI agent."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout: float = 180.0,
        max_retries: int = 0,
        **_ignored: Any,
    ) -> None:
        del api_key, max_retries
        self.base_url = base_url
        self.spec = parse_local_cli_url(base_url)
        self.default_timeout = max(30.0, float(timeout or 180.0))
        self._driver = get_cli_driver(self.spec)
        self._stop_event = threading.Event()
        self._external_stop_event: Optional[threading.Event] = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def bind_stop_event(self, stop_event: Optional[threading.Event]) -> None:
        self._external_stop_event = stop_event

    def _is_stopped(self) -> bool:
        return bool(
            self._stop_event.is_set()
            or (self._external_stop_event is not None and self._external_stop_event.is_set())
        )

    def _create(self, **options: Any) -> Any:
        if self._is_stopped():
            raise RuntimeError("翻译已取消")
        messages = options.get("messages") or ()
        model = str(options.get("model") or "")
        raw_timeout = options.get("timeout")
        timeout = (
            max(5.0, float(raw_timeout))
            if raw_timeout is not None
            else self.default_timeout
        )
        response_format = options.get("response_format")
        effective_stop = self._stop_event
        ext = self._external_stop_event
        if ext is not None and ext is not self._stop_event:
            class _CompositeEvent:
                def is_set(self_inner) -> bool:
                    return self._stop_event.is_set() or ext.is_set()
            effective_stop = _CompositeEvent()
        resp = self._driver.complete(
            messages,
            model=model,
            timeout=timeout,
            response_format=response_format,
            stop_event=effective_stop,
        )
        return _make_completion_response(resp)

    def close(self) -> None:
        self._stop_event.set()

    def __enter__(self) -> "LocalCLITranslationClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def probe_local_cli(base_url: str) -> CLIProbeResult:
    spec = parse_local_cli_url(base_url)
    return get_cli_driver(spec).probe()


def list_local_cli_models(base_url: str, *, timeout: float = 15.0) -> list[str]:
    try:
        spec = parse_local_cli_url(base_url)
        return get_cli_driver(spec).list_models(timeout=timeout)
    except Exception:
        return []


def test_local_cli_connection(
    base_url: str,
    model: str = "",
    *,
    timeout: float = 60.0,
) -> tuple[bool, str]:
    """Verify CLI binary availability and execute a minimal JSON round-trip."""
    try:
        spec = parse_local_cli_url(base_url)
        driver = get_cli_driver(spec)
        probe = driver.probe()
        if not probe.available:
            return False, probe.detail
        resp = driver.complete(
            [{"role": "user", "content": 'Reply with JSON only: {"ok": true}'}],
            model=(model or "").strip(),
            timeout=timeout,
            response_format={"type": "json_object"},
        )
        try:
            reply = json.loads(resp.content)
        except (TypeError, ValueError):
            reply = None
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            return False, f"{spec.label} 已启动，但未返回预期的 JSON 确认"
        version_note = f"（{probe.version}）" if probe.version else ""
        return True, f"{spec.label}{version_note} 连通成功，耗时 {resp.elapsed_seconds:.1f}s：{resp.content[:120]}"
    except LocalCLIError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, str(exc)

"""Non-interactive local CLI drivers for `codex`, `claude`, and `agy`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Mapping, Optional, Sequence

from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger

from .errors import (
    LocalCLIQuotaError,
    LocalCLITimeoutError,
    LocalCLITransientError,
    LocalCLIUnavailableError,
)
from .process import (
    build_cli_env,
    isolated_capsule,
    resolve_cli_executable,
    run_cli_subprocess,
)
from .spec import DRIVER_LABELS, LocalCLISpec

logger = setup_logger("local_cli_drivers")

_QUOTA_RE = re.compile(
    r"quota|resource[_\s-]*exhausted|usage\s*limit|daily\s*limit|"
    r"credit\s*balance|insufficient\s*quota",
    re.I,
)
_TRANSIENT_RATE_RE = re.compile(
    r"rate\s*limit\s*exceeded|too\s*many\s*requests|\b429\b",
    re.I,
)
_AUTH_RE = re.compile(
    r"not\s*logged\s*in|login\s*required|please\s*log\s*in|unauthenticated|"
    r"authentication\s*(?:failed|required|error)|invalid\s*(?:token|credentials)|"
    r"unauthorized|run\s+.*login",
    re.I,
)
_MODEL_RE = re.compile(
    r"model\s*(?:not\s*found|is\s*not\s*supported|does\s*not\s*exist)|"
    r"unknown\s*model|unsupported\s*model|invalid\s*model",
    re.I,
)
_RESETS_IN_RE = re.compile(r"resets?\s+in\s+((?:\d+\s*[dhms]\s*)+)", re.I)
_UNIT_MAP = {"d": "days", "h": "hours", "m": "minutes", "s": "seconds"}

# Windows CreateProcess command-line limit is 32,767 UTF-16 code units; cmd.exe batch limit is 8,191 chars.
_AGY_INLINE_MAX_CHARS = 22_000
_AGY_CMD_INLINE_MAX_CHARS = 6_000
_AGY_EXE_MAX_UTF16_CMDLINE = 28_000


@dataclass(frozen=True)
class CLIProbeResult:
    available: bool
    driver: str
    executable: str = ""
    version: str = ""
    detail: str = ""


@dataclass(frozen=True)
class CLIResponse:
    content: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: Optional[int] = None
    model: str = ""
    elapsed_seconds: float = 0.0


def _parse_reset_hint(text: str) -> Optional[str]:
    match = _RESETS_IN_RE.search(text or "")
    if not match:
        return None
    parts = {
        _UNIT_MAP[unit.lower()]: int(val)
        for val, unit in re.findall(r"(\d+)\s*([dhms])", match.group(1), re.I)
    }
    if not parts:
        return None
    try:
        moment = datetime.now() + timedelta(**parts)
        return moment.strftime("%H:%M" if moment.date() == datetime.now().date() else "%m-%d %H:%M")
    except OverflowError:
        return None


def _extract_agy_stderr_error(stderr: str) -> str:
    for line in reversed((stderr or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("AGY_ERROR:"):
            payload = stripped.removeprefix("AGY_ERROR:").strip()
            try:
                data = json.loads(payload)
                if isinstance(data, dict):
                    return str(data.get("short_error") or data.get("message") or payload)[:300]
            except ValueError:
                return payload[:300]
    return ""


def classify_cli_failure(driver: str, returncode: int, stdout: str, stderr: str) -> Exception:
    """Classify a non-zero CLI exit into quota, unavailable, or transient error."""
    label = DRIVER_LABELS.get(driver, driver)
    agy_err = _extract_agy_stderr_error(stderr) if driver == "agy" else ""
    combined = "\n".join(part for part in (agy_err, stderr[-2000:], stdout[-2000:]) if part).strip()
    # Keep raw stdout (which may contain subtitle text) out of user-facing error details.
    snippet = (agy_err or stderr.strip())[-300:].strip()

    if _QUOTA_RE.search(combined):
        resets_at = _parse_reset_hint(combined)
        msg = (
            f"{label} 额度已用完，约 {resets_at} 重置"
            if resets_at
            else f"{label} 额度已用完或请求过于频繁"
        )
        return LocalCLIQuotaError(msg, driver=driver, detail=snippet, resets_at=resets_at)
    if _TRANSIENT_RATE_RE.search(combined):
        return LocalCLITransientError(
            f"{label} 请求过于频繁（429），稍后自动重试",
            driver=driver,
            detail=snippet,
            status_code=429,
        )
    if _AUTH_RE.search(combined):
        return LocalCLIUnavailableError(
            f"{label} 未登录或认证已失效，请先在终端完成登录" + (f"：{snippet}" if snippet else ""),
            driver=driver,
            detail=snippet,
        )
    if _MODEL_RE.search(combined):
        return LocalCLIUnavailableError(
            f"{label} 不支持所配置的模型，请检查模型名称" + (f"：{snippet}" if snippet else ""),
            driver=driver,
            detail=snippet,
        )
    return LocalCLITransientError(
        f"{label} 执行失败（退出码 {returncode}）：{snippet or '无详细错误输出'}",
        driver=driver,
        detail=snippet,
    )


def render_messages_for_cli(
    messages: Sequence[Mapping[str, Any]],
    *,
    response_format: Any = None,
) -> tuple[str, str]:
    """Split OpenAI-style chat messages into `(system_text, user_prompt)` for non-interactive CLIs."""
    system_parts: list[str] = []
    convo_parts: list[str] = []

    def _flatten(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, Mapping) and part.get("type", "text") == "text"
            )
        return str(content or "")

    non_system = [m for m in messages if str(m.get("role", "")).lower() != "system"]
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        text = _flatten(msg.get("content")).strip()
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        elif len(non_system) == 1 and role == "user":
            convo_parts.append(text)
        else:
            tag = "USER" if role == "user" else "ASSISTANT"
            convo_parts.append(f"[{tag}]\n{text}")

    system_text = "\n\n".join(system_parts).strip()
    user_text = "\n\n".join(convo_parts).strip()

    expects_json = False
    if isinstance(response_format, Mapping):
        fmt_type = str(response_format.get("type") or "").lower()
        if fmt_type in ("json_object", "json_schema"):
            expects_json = True

    if expects_json:
        json_guard = (
            "IMPORTANT OUTPUT CONSTRAINT: Return ONLY a single valid JSON object matching the "
            "requested schema. Do not include markdown fences, commentary, or tool calls."
        )
        system_text = f"{system_text}\n\n{json_guard}".strip() if system_text else json_guard

    return system_text, user_text


def _strip_json_fences(text: str) -> str:
    body = (text or "").strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, flags=re.DOTALL | re.I)
    return m.group(1).strip() if m else body


def _try_extract_json_lines(stdout: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


def _optional_int(mapping: Any, *keys: str) -> Optional[int]:
    if not isinstance(mapping, Mapping):
        return None
    for key in keys:
        if key in mapping and mapping[key] is not None:
            try:
                return max(0, int(mapping[key]))
            except (TypeError, ValueError):
                return None
    return None


class BaseCLIDriver:
    driver_name: str = ""

    def __init__(self, spec: LocalCLISpec) -> None:
        self.spec = spec
        self._cached_exe: Optional[Path] = None

    def _resolve_exe(self) -> Path:
        cached = self._cached_exe
        if cached is not None and cached.is_file():
            return cached
        exe = resolve_cli_executable(self.driver_name, self.spec.executable)
        if exe is None:
            label = DRIVER_LABELS.get(self.driver_name, self.driver_name)
            hint = f"（指定路径不存在：{self.spec.executable}）" if self.spec.executable else "（未在 PATH 中找到，请在设置中手动指定路径）"
            raise LocalCLIUnavailableError(f"未找到 {label} 可执行文件{hint}", driver=self.driver_name)
        self._cached_exe = exe
        return exe

    def probe(self, *, timeout: float = 15.0) -> CLIProbeResult:
        try:
            exe = self._resolve_exe()
            with isolated_capsule(f"{self.driver_name}-probe") as capsule:
                outcome = run_cli_subprocess(
                    [str(exe), "--version"],
                    cwd=capsule,
                    env=build_cli_env(),
                    timeout=timeout,
                )
        except LocalCLIUnavailableError as exc:
            return CLIProbeResult(False, self.driver_name, detail=str(exc))
        if outcome.timed_out:
            return CLIProbeResult(False, self.driver_name, str(exe), detail="版本探测超时")
        if outcome.returncode != 0:
            detail = (outcome.stderr or outcome.stdout).strip()[:200]
            return CLIProbeResult(False, self.driver_name, str(exe), detail=detail or f"退出码 {outcome.returncode}")
        version = (outcome.stdout or outcome.stderr).strip().splitlines()[0].strip() if (outcome.stdout or outcome.stderr).strip() else ""
        return CLIProbeResult(True, self.driver_name, str(exe), version=version, detail="CLI 可用")

    def list_models(self, *, timeout: float = 15.0) -> list[str]:
        return []

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str = "",
        timeout: float = 180.0,
        response_format: Any = None,
        stop_event: Optional[threading.Event] = None,
    ) -> CLIResponse:
        raise NotImplementedError


class CodexCLIDriver(BaseCLIDriver):
    """OpenAI Codex CLI driver (`codex exec --ephemeral --json ...`)."""

    driver_name = "codex"

    def list_models(self, *, timeout: float = 15.0) -> list[str]:
        return []

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str = "",
        timeout: float = 180.0,
        response_format: Any = None,
        stop_event: Optional[threading.Event] = None,
    ) -> CLIResponse:
        exe = self._resolve_exe()
        system_text, user_text = render_messages_for_cli(messages, response_format=response_format)
        full_prompt = f"{system_text}\n\n{user_text}".strip() if system_text else user_text

        argv = [
            str(exe),
            "exec",
            "--ephemeral",
            "--json",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            "check_for_update_on_startup=false",
            "-c",
            "approval_policy='never'",
        ]
        if (model or "").strip():
            argv.extend(["--model", model.strip()])
        if self.spec.effort:
            argv.extend(["-c", f"model_reasoning_effort='{self.spec.effort}'"])
        argv.append("-")

        with isolated_capsule("codex") as capsule:
            outcome = run_cli_subprocess(
                argv,
                cwd=capsule,
                env=build_cli_env(),
                stdin_text=full_prompt,
                timeout=timeout,
                stop_event=stop_event,
            )
            if outcome.cancelled:
                check_cancelled()
                raise RuntimeError("翻译已取消")
            if outcome.timed_out:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                raise LocalCLITimeoutError(
                    f"Codex CLI 请求超时（>{int(timeout)}s）",
                    driver=self.driver_name,
                    detail=outcome.stderr[-300:],
                )
            if outcome.returncode != 0:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise classify_cli_failure(self.driver_name, outcome.returncode, outcome.stdout, outcome.stderr)

            text, pt, ct, cached_pt, err_msg = self._parse_output(outcome.stdout)
            if err_msg:
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise classify_cli_failure(self.driver_name, 1, err_msg, outcome.stderr)
            if outcome.stdout_truncated:
                logger.warning("Codex CLI 输出超过 4 MiB 上限被截断")
            if not text:
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise LocalCLITransientError("Codex CLI 返回空回复", driver=self.driver_name)

        return CLIResponse(
            content=text,
            finish_reason="stop",
            prompt_tokens=pt,
            completion_tokens=ct,
            cached_prompt_tokens=cached_pt,
            model=(model or "").strip() or "codex",
            elapsed_seconds=outcome.elapsed_seconds,
        )

    @staticmethod
    def _parse_output(stdout: str) -> tuple[str, int, int, Optional[int], str]:
        events = _try_extract_json_lines(stdout)
        if not events:
            return _strip_json_fences(stdout), 0, 0, None, ""
        messages: list[str] = []
        pt = 0
        ct = 0
        cached_pt: Optional[int] = None
        err_msg = ""
        for ev in events:
            ev_type = str(ev.get("type") or "")
            if ev_type == "item.completed":
                item = ev.get("item")
                if isinstance(item, Mapping) and str(item.get("type") or "") == "agent_message":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        messages.append(txt)
            elif ev_type == "turn.completed":
                usage = ev.get("usage")
                if isinstance(usage, Mapping):
                    pt += _optional_int(usage, "input_tokens", "prompt_tokens") or 0
                    ct += _optional_int(usage, "output_tokens", "completion_tokens") or 0
                    c_val = _optional_int(usage, "cached_input_tokens", "cached_tokens")
                    if c_val is not None:
                        cached_pt = (cached_pt or 0) + c_val
            elif ev_type in ("error", "turn.failed"):
                err = ev.get("error")
                if isinstance(err, Mapping):
                    err_msg = str(err.get("message") or err)
                else:
                    err_msg = str(ev.get("message") or err or "")
        final_text = _strip_json_fences(messages[-1]) if messages else ""
        return final_text, pt, ct, cached_pt, err_msg


class ClaudeCLIDriver(BaseCLIDriver):
    """Claude Code CLI driver (`claude --print --output-format stream-json --tools "" ...`)."""

    driver_name = "claude"

    def list_models(self, *, timeout: float = 15.0) -> list[str]:
        return []

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str = "",
        timeout: float = 180.0,
        response_format: Any = None,
        stop_event: Optional[threading.Event] = None,
    ) -> CLIResponse:
        exe = self._resolve_exe()
        system_text, user_text = render_messages_for_cli(messages, response_format=response_format)

        with isolated_capsule("claude") as capsule:
            argv = [
                str(exe),
                "--print",
                "--output-format",
                "stream-json",
                "--verbose",
                "--disable-slash-commands",
                "--no-session-persistence",
                "--setting-sources",
                "",
                "--tools",
                "",
                "--strict-mcp-config",
            ]
            if (model or "").strip():
                argv.extend(["--model", model.strip()])
            if self.spec.effort:
                argv.extend(["--effort", self.spec.effort])
            if system_text:
                sys_file = capsule / "system_prompt.txt"
                sys_file.write_text(system_text, encoding="utf-8")
                argv.extend(["--append-system-prompt-file", str(sys_file)])

            outcome = run_cli_subprocess(
                argv,
                cwd=capsule,
                env=build_cli_env(),
                stdin_text=user_text,
                timeout=timeout,
                stop_event=stop_event,
            )
            if outcome.cancelled:
                check_cancelled()
                raise RuntimeError("翻译已取消")
            if outcome.timed_out:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                raise LocalCLITimeoutError(
                    f"Claude Code CLI 请求超时（>{int(timeout)}s）",
                    driver=self.driver_name,
                    detail=outcome.stderr[-300:],
                )
            if outcome.returncode != 0:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise classify_cli_failure(self.driver_name, outcome.returncode, outcome.stdout, outcome.stderr)

            text, pt, ct, cached_pt, is_err, err_msg = self._parse_output(outcome.stdout)
            if is_err:
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise classify_cli_failure(self.driver_name, 1, err_msg or text, outcome.stderr)
            if not text:
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise LocalCLITransientError("Claude Code CLI 返回空回复", driver=self.driver_name)

        return CLIResponse(
            content=text,
            finish_reason="stop",
            prompt_tokens=pt,
            completion_tokens=ct,
            cached_prompt_tokens=cached_pt,
            model=(model or "").strip() or "claude",
            elapsed_seconds=outcome.elapsed_seconds,
        )

    @staticmethod
    def _parse_output(stdout: str) -> tuple[str, int, int, Optional[int], bool, str]:
        events = _try_extract_json_lines(stdout)
        if not events:
            return _strip_json_fences(stdout), 0, 0, None, False, ""
        result_text = ""
        assistant_chunks: list[str] = []
        pt = 0
        ct = 0
        cached_pt: Optional[int] = None
        is_err = False
        err_msg = ""

        for ev in events:
            ev_type = str(ev.get("type") or "")
            if ev_type == "assistant":
                msg = ev.get("message")
                if isinstance(msg, Mapping):
                    content = msg.get("content")
                    if isinstance(content, list):
                        parts = [
                            str(block.get("text") or "")
                            for block in content
                            if isinstance(block, Mapping) and block.get("type") == "text"
                        ]
                        joined = "".join(parts).strip()
                        if joined:
                            assistant_chunks.append(joined)
                    usage = msg.get("usage")
                    if isinstance(usage, Mapping):
                        pt = max(pt, _optional_int(usage, "input_tokens") or 0)
                        ct = max(ct, _optional_int(usage, "output_tokens") or 0)
                        c_val = _optional_int(usage, "cache_read_input_tokens")
                        if c_val is not None:
                            cached_pt = max(cached_pt or 0, c_val)
            elif ev_type == "result":
                if ev.get("is_error"):
                    is_err = True
                    err_msg = str(ev.get("result") or ev.get("error") or "")
                elif isinstance(ev.get("result"), str) and ev["result"].strip():
                    result_text = ev["result"].strip()
                usage = ev.get("usage")
                if isinstance(usage, Mapping):
                    pt = _optional_int(usage, "input_tokens") or pt
                    ct = _optional_int(usage, "output_tokens") or ct
                    c_val = _optional_int(usage, "cache_read_input_tokens")
                    if c_val is not None:
                        cached_pt = c_val

        final_text = _strip_json_fences(result_text or (assistant_chunks[-1] if assistant_chunks else ""))
        return final_text, pt, ct, cached_pt, is_err, err_msg


class AgyCLIDriver(BaseCLIDriver):
    """Antigravity CLI driver (`agy --print ... --output-format stream-json --sandbox`)."""

    driver_name = "agy"

    def list_models(self, *, timeout: float = 15.0) -> list[str]:
        return []

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str = "",
        timeout: float = 180.0,
        response_format: Any = None,
        stop_event: Optional[threading.Event] = None,
    ) -> CLIResponse:
        exe = self._resolve_exe()
        system_text, user_text = render_messages_for_cli(messages, response_format=response_format)
        full_prompt = f"{system_text}\n\n{user_text}".strip() if system_text else user_text

        with isolated_capsule("agy") as capsule:
            is_batch_shim = os.name == "nt" and exe.suffix.lower() in (".cmd", ".bat")
            must_spill = (
                len(full_prompt) > (_AGY_CMD_INLINE_MAX_CHARS if is_batch_shim else _AGY_INLINE_MAX_CHARS)
                or full_prompt.startswith("-")
                or (
                    is_batch_shim
                    and (
                        "\n" in full_prompt
                        or "\r" in full_prompt
                        or any(ch in full_prompt for ch in ('"', "&", "|", "<", ">", "%", "^"))
                    )
                )
            )
            if not must_spill and os.name == "nt":
                probe_cmdline = subprocess.list2cmdline([str(exe), "--print", full_prompt])
                if len(probe_cmdline.encode("utf-16-le")) // 2 >= _AGY_EXE_MAX_UTF16_CMDLINE:
                    must_spill = True
            if must_spill:
                input_file = capsule / "request_input.txt"
                input_file.write_text(full_prompt, encoding="utf-8")
                prompt_arg = (
                    "Read the file request_input.txt in the current directory in full and "
                    "follow every instruction inside it exactly. Do not edit or write any files. "
                    "Return ONLY the final answer."
                )
            else:
                prompt_arg = full_prompt

            argv = [
                str(exe),
                "--print",
                prompt_arg,
                "--output-format",
                "stream-json",
                "--disable-slash-commands",
                "--sandbox",
                "--print-timeout",
                f"{max(15, int(timeout))}s",
            ]
            if must_spill:
                argv.extend(["--add-dir", str(capsule.resolve())])
            if (model or "").strip():
                argv.extend(["--model", model.strip()])
            if self.spec.effort:
                argv.extend(["--effort", self.spec.effort])

            outcome = run_cli_subprocess(
                argv,
                cwd=capsule,
                env=build_cli_env(),
                stdin_text=None,
                timeout=timeout + 15.0,
                stop_event=stop_event,
            )
            if outcome.cancelled:
                check_cancelled()
                raise RuntimeError("翻译已取消")
            if outcome.timed_out:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                raise LocalCLITimeoutError(
                    f"Antigravity CLI 请求超时（>{int(timeout)}s）",
                    driver=self.driver_name,
                    detail=outcome.stderr[-300:],
                )
            if outcome.returncode != 0:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise classify_cli_failure(self.driver_name, outcome.returncode, outcome.stdout, outcome.stderr)

            text, pt, ct, cached_pt, err_msg = self._parse_output(outcome.stdout, outcome.stderr)
            if err_msg:
                (capsule / "stderr.log").write_text(outcome.stderr, encoding="utf-8", errors="replace")
                raise classify_cli_failure(self.driver_name, 1, err_msg, outcome.stderr)
            if outcome.stdout_truncated:
                logger.warning("Antigravity CLI 输出超过 4 MiB 上限被截断")
            if not text:
                (capsule / "stdout.log").write_text(outcome.stdout, encoding="utf-8", errors="replace")
                raise LocalCLITransientError("Antigravity CLI 返回空回复", driver=self.driver_name)

        return CLIResponse(
            content=text,
            finish_reason="stop",
            prompt_tokens=pt,
            completion_tokens=ct,
            cached_prompt_tokens=cached_pt,
            model=(model or "").strip() or "agy",
            elapsed_seconds=outcome.elapsed_seconds,
        )

    def list_models(self, *, timeout: float = 15.0) -> list[str]:
        try:
            exe = self._resolve_exe()
        except LocalCLIUnavailableError:
            return []
        with isolated_capsule("agy-models") as capsule:
            outcome = run_cli_subprocess(
                [str(exe), "models"],
                cwd=capsule,
                env=build_cli_env(),
                timeout=timeout,
            )
        if outcome.timed_out or outcome.returncode != 0:
            return []
        models: list[str] = []
        for raw_line in (outcome.stdout or "").splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith(("fetching", "available", "model")):
                continue
            model_id = line.split("\t", 1)[0].split()[0].strip()
            if (
                model_id
                and model_id.lower() not in ("id", "name", "provider", "status")
                and not all(ch in "-=_:|" for ch in model_id)
                and re.fullmatch(r"[a-zA-Z0-9._:-]+", model_id)
                and model_id not in models
            ):
                models.append(model_id)
        return ["", *models] if models else []

    @staticmethod
    def _parse_output(stdout: str, stderr: str) -> tuple[str, int, int, Optional[int], str]:
        events = _try_extract_json_lines(stdout)
        if not events:
            agy_err = _extract_agy_stderr_error(stderr)
            return _strip_json_fences(stdout), 0, 0, None, agy_err

        result_text = ""
        assistant_messages: list[str] = []
        delta_chunks: list[str] = []
        pt = 0
        ct = 0
        cached_pt: Optional[int] = None
        has_authoritative_result_usage = False
        err_msg = _extract_agy_stderr_error(stderr)

        def _extract_msg_text(ev_obj: Mapping[str, Any]) -> str:
            for key in ("response", "text", "content", "result", "output"):
                val = ev_obj.get(key)
                if isinstance(val, str) and val:
                    return val
                if isinstance(val, list):
                    joined = "".join(
                        str(b.get("text") or "")
                        for b in val
                        if isinstance(b, Mapping) and b.get("type", "text") == "text"
                    )
                    if joined:
                        return joined
            msg_obj = ev_obj.get("message")
            if isinstance(msg_obj, Mapping):
                return _extract_msg_text(msg_obj)
            return ""

        def _apply_usage(usage_obj: Any, *, authoritative: bool = False) -> None:
            nonlocal pt, ct, cached_pt, has_authoritative_result_usage
            if not isinstance(usage_obj, Mapping):
                return
            u_pt = _optional_int(usage_obj, "input_tokens", "prompt_tokens")
            u_ct = _optional_int(usage_obj, "output_tokens", "completion_tokens")
            u_cached = _optional_int(
                usage_obj,
                "cache_read_tokens",
                "cached_tokens",
                "cache_read_input_tokens",
                "cached_input_tokens",
            )
            if authoritative:
                has_authoritative_result_usage = True
                if u_pt is not None:
                    pt = u_pt
                if u_ct is not None:
                    ct = u_ct
                if u_cached is not None:
                    cached_pt = u_cached
                return
            if has_authoritative_result_usage:
                return
            if u_pt is not None:
                pt = max(pt, u_pt)
            if u_ct is not None:
                ct = max(ct, u_ct)
            if u_cached is not None:
                cached_pt = max(cached_pt or 0, u_cached)

        for ev in events:
            ev_kind = str(ev.get("event") or ev.get("type") or "")
            is_delta = ev_kind == "delta" or ev.get("delta") is True

            if ev_kind == "step_update" and isinstance(ev.get("step_update"), Mapping):
                su = ev["step_update"]
                step_type = str(su.get("step_type") or "")
                if step_type == "agent_response" and isinstance(su.get("text_delta"), str) and su["text_delta"]:
                    delta_chunks.append(su["text_delta"])
                if str(su.get("state") or "").upper() in ("ERROR", "FAILED") and su.get("error"):
                    err_msg = str(su.get("error"))
                _apply_usage(su.get("usage"))
                continue

            if ev_kind in ("result", "final", "turn.completed") or (not ev_kind and any(
                k in ev for k in ("response", "result", "output", "structured_output")
            )):
                res_obj: Mapping[str, Any] = ev["result"] if isinstance(ev.get("result"), Mapping) else ev
                status_upper = str(res_obj.get("status") or ev.get("status") or "").upper()
                has_res_error = bool(
                    res_obj.get("is_error")
                    or ev.get("is_error")
                    or res_obj.get("error")
                    or ev.get("error")
                    or status_upper in ("ERROR", "FAILED", "CANCELLED")
                )
                if has_res_error:
                    err_msg = str(
                        res_obj.get("error")
                        or ev.get("error")
                        or res_obj.get("response")
                        or (ev.get("result") if isinstance(ev.get("result"), str) else "")
                        or status_upper
                        or err_msg
                    )
                else:
                    if status_upper == "SUCCESS":
                        err_msg = ""
                    structured = res_obj.get("structured_output")
                    if structured is None and res_obj is not ev:
                        structured = ev.get("structured_output")
                    if isinstance(structured, (Mapping, list)):
                        result_text = json.dumps(structured, ensure_ascii=False)
                    elif isinstance(structured, str) and structured.strip():
                        result_text = structured.strip()
                    else:
                        extracted = _extract_msg_text(res_obj).strip()
                        if not extracted and res_obj is not ev:
                            extracted = _extract_msg_text(ev).strip()
                        if extracted:
                            result_text = extracted
                if isinstance(res_obj.get("usage"), Mapping):
                    _apply_usage(res_obj.get("usage"), authoritative=True)
                else:
                    _apply_usage(ev.get("usage") or ev.get("stats"), authoritative=True)
                continue

            if is_delta:
                role = str(ev.get("role") or (ev.get("message") or {}).get("role") or "assistant").lower()
                if role != "user":
                    chunk = _extract_msg_text(ev)
                    if chunk:
                        delta_chunks.append(chunk)
            elif ev_kind in ("assistant", "message", "agent_message", "text"):
                role = str(ev.get("role") or (ev.get("message") or {}).get("role") or "assistant").lower()
                if role != "user":
                    msg_txt = _extract_msg_text(ev).strip()
                    if msg_txt:
                        assistant_messages.append(msg_txt)
            elif ev_kind == "error":
                err_msg = str(ev.get("message") or ev.get("error") or err_msg)

            _apply_usage(ev.get("usage") or (ev.get("stats") if isinstance(ev.get("stats"), Mapping) else None))

        assembled = (
            result_text
            or (assistant_messages[-1] if assistant_messages else "")
            or "".join(delta_chunks).strip()
        )
        final_text = _strip_json_fences(assembled)
        return final_text, pt, ct, cached_pt, err_msg


_DRIVER_MAP = {
    "codex": CodexCLIDriver,
    "claude": ClaudeCLIDriver,
    "agy": AgyCLIDriver,
}


def get_cli_driver(spec: LocalCLISpec) -> BaseCLIDriver:
    cls = _DRIVER_MAP.get(spec.driver)
    if cls is None:
        raise LocalCLIUnavailableError(f"不支持的本地 CLI 驱动：{spec.driver}", driver=spec.driver)
    return cls(spec)

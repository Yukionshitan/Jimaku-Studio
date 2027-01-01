"""Isolated subprocess capsule, environment sanitizer, and Windows Job Object lifecycle."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import locale
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Iterator, Mapping, Optional, Sequence
from uuid import uuid4

from app.core.bk_asr.gpu_runtime import app_temp_dir
from app.core.utils.cancellation import (
    TaskCancelled,
    check_cancelled,
    current_cancel_event,
    register_task_process,
)
from app.core.utils.logger import setup_logger
from .errors import LocalCLIUnavailableError

logger = setup_logger("local_cli_process")

_HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_MAX_PIPE_BYTES = 4 * 1024 * 1024
_RETAINED_FAILED_CAPSULES = 10

_ENV_KEEP_EXACT = frozenset({
    "ALL_PROXY",
    "APPDATA",
    "CLAUDE_CODE_GIT_BASH_PATH",
    "CLAUDE_CONFIG_DIR",
    "CODEX_CA_CERTIFICATE",
    "CODEX_HOME",
    "COMSPEC",
    "GEMINI_CLI_HOME",
    "HOME",
    "HOMEDRIVE",
    "HOMEPATH",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "LANG",
    "LC_ALL",
    "LOCALAPPDATA",
    "NO_PROXY",
    "NODE_EXTRA_CA_CERTS",
    "NUMBER_OF_PROCESSORS",
    "OS",
    "PATH",
    "PATHEXT",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERDOMAIN",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
    "XDG_CONFIG_HOME",
})

_WINDOWS_EXTRA_BIN_DIRS = (
    lambda: Path(os.environ.get("APPDATA", "")) / "npm",
    lambda: Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
    lambda: Path.home() / ".local" / "bin",
    lambda: Path.home() / ".cargo" / "bin",
    lambda: Path("D:/DevTools/bin"),
)


def _windows_driver_candidates(name: str) -> list[Path]:
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    roaming_app = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
    candidates: list[Path] = []
    if name == "agy":
        candidates.extend([
            local_app / "agy" / "bin" / "agy.exe",
            local_app / "agy" / "bin" / "agy.cmd",
            home / ".gemini" / "antigravity" / "bin" / "agy.exe",
            home / ".gemini" / "antigravity" / "bin" / "agy.cmd",
            roaming_app / "Antigravity" / "bin" / "agy.exe",
            roaming_app / "Antigravity" / "bin" / "agy.cmd",
            home / ".local" / "bin" / "agy.exe",
        ])
    elif name == "codex":
        codex_bin_root = local_app / "OpenAI" / "Codex" / "bin"
        try:
            if codex_bin_root.is_dir():
                bins = sorted(
                    codex_bin_root.glob("*/codex.exe"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0,
                    reverse=True,
                )
                candidates.extend(bins)
        except OSError:
            pass
        candidates.extend([
            roaming_app / "npm" / "codex.cmd",
            home / ".local" / "bin" / "codex.exe",
        ])
    elif name == "claude":
        candidates.extend([
            home / ".local" / "bin" / "claude.exe",
            roaming_app / "npm" / "claude.cmd",
        ])
    return candidates


_WINDOWS_EXEC_EXTS = (".exe", ".cmd", ".bat", ".com")


def _is_windows_launchable(path: Path) -> bool:
    return path.suffix.lower() in _WINDOWS_EXEC_EXTS


def _search_extra_windows_paths(name: str) -> Optional[Path]:
    if os.name != "nt":
        return None
    for candidate in _windows_driver_candidates(name):
        try:
            if candidate.is_file() and _is_windows_launchable(candidate):
                return candidate
        except OSError:
            continue
    for dir_fn in _WINDOWS_EXTRA_BIN_DIRS:
        try:
            root = dir_fn()
            if not root.is_dir():
                continue
        except OSError:
            continue
        for ext in _WINDOWS_EXEC_EXTS:
            candidate = root / f"{name}{ext}"
            if candidate.is_file():
                return candidate
    return None


def resolve_cli_executable(driver: str, explicit_path: str = "") -> Optional[Path]:
    """Resolve a local CLI executable from an explicit path, PATH, or common Windows dirs."""
    raw = (explicit_path or "").strip().strip('"')
    if raw:
        expanded = Path(os.path.expandvars(os.path.expanduser(raw)))
        if expanded.is_file():
            return expanded.resolve()
        found = shutil.which(str(expanded))
        return Path(found).resolve() if found else None

    if os.name == "nt":
        for ext in _WINDOWS_EXEC_EXTS:
            found_ext = shutil.which(f"{driver}{ext}")
            if found_ext:
                cand = Path(found_ext).resolve()
                if _is_windows_launchable(cand):
                    return cand
    found = shutil.which(driver)
    if found:
        cand = Path(found).resolve()
        if os.name != "nt" or _is_windows_launchable(cand):
            return cand
    extra = _search_extra_windows_paths(driver)
    return extra.resolve() if extra is not None else None


def build_cli_env(extra: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Construct a clean environment keeping system/proxy/CLI-login dirs without leaking third-party API keys."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.upper() in _ENV_KEEP_EXACT:
            env[key] = value
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("NO_COLOR", "1")
    if extra:
        for key, value in extra.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
    return env


class _WindowsJobGuard:
    """Bind a child process to a KILL_ON_JOB_CLOSE Windows Job Object so process trees never leak."""

    def __init__(self) -> None:
        self._handle = None

    def attach(self, pid: int) -> None:
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class _BasicLimit(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _IoCounters(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
                )]

            class _ExtendedLimit(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BasicLimit),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _ExtendedLimit()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job, 9, ctypes.byref(info), ctypes.sizeof(info)
            )
            if not ok:
                kernel32.CloseHandle(job)
                return

            proc_handle = kernel32.OpenProcess(0x001F0FFF, False, int(pid))
            if not proc_handle:
                kernel32.CloseHandle(job)
                return
            try:
                if kernel32.AssignProcessToJobObject(job, proc_handle):
                    self._handle = job
                else:
                    kernel32.CloseHandle(job)
            finally:
                kernel32.CloseHandle(proc_handle)
        except Exception:
            self.close()

    def terminate_all(self) -> None:
        if os.name == "nt" and self._handle:
            try:
                ctypes.windll.kernel32.TerminateJobObject(self._handle, 1)
            except Exception:
                pass
        self.close()

    def close(self) -> None:
        if os.name == "nt" and self._handle:
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


class _PipeCollector(threading.Thread):
    """Drain a subprocess pipe without deadlocking, capping retained memory."""

    def __init__(self, stream, *, max_bytes: int = _MAX_PIPE_BYTES) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._max_bytes = max_bytes
        self._chunks: list[bytes] = []
        self._size = 0
        self.truncated = False

    def run(self) -> None:
        try:
            while True:
                data = self._stream.read(65536)
                if not data:
                    break
                if self._size < self._max_bytes:
                    keep = data[: self._max_bytes - self._size]
                    self._chunks.append(keep)
                    self._size += len(keep)
                else:
                    self.truncated = True
        except OSError:
            pass
        finally:
            try:
                self._stream.close()
            except OSError:
                pass

    def text(self) -> str:
        raw = b"".join(self._chunks)
        if not raw:
            return ""
        # Truncation at _MAX_PIPE_BYTES can bisect a trailing UTF-8 multibyte sequence;
        # trim incomplete tail bytes first so UTF-8 output is not mis-decoded as OEM/ACP.
        decode_buf = raw
        if self.truncated:
            for trim in range(min(4, len(decode_buf))):
                candidate = decode_buf if trim == 0 else decode_buf[:-trim]
                try:
                    return candidate.decode("utf-8")
                except UnicodeDecodeError:
                    continue
        try:
            return decode_buf.decode("utf-8")
        except UnicodeDecodeError:
            candidates: list[str] = []
            if os.name == "nt":
                for fn_name in ("GetOEMCP", "GetACP"):
                    try:
                        cp = int(getattr(ctypes.windll.kernel32, fn_name)())
                        if cp > 0:
                            enc = f"cp{cp}"
                            if enc not in candidates:
                                candidates.append(enc)
                    except Exception:
                        pass
            pref = locale.getpreferredencoding(False)
            if pref and pref.lower() not in ("utf-8", "utf8") and pref not in candidates:
                candidates.append(pref)
            for enc in candidates:
                try:
                    return raw.decode(enc)
                except (LookupError, UnicodeDecodeError):
                    continue
            for enc in candidates:
                try:
                    return raw.decode(enc, errors="replace")
                except LookupError:
                    continue
            return raw.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class SubprocessOutcome:
    returncode: int
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False
    cancelled: bool = False
    stdout_truncated: bool = False


def _kill_process_tree(proc: subprocess.Popen, job: _WindowsJobGuard) -> None:
    try:
        job.terminate_all()
    except Exception:
        pass
    if proc.poll() is None:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=_HIDDEN,
                )
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def run_cli_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdin_text: Optional[str] = None,
    timeout: float = 180.0,
    stop_event: Optional[threading.Event] = None,
) -> SubprocessOutcome:
    """Run a non-interactive CLI command with pipe draining, job-object cleanup, and cancellation."""
    check_cancelled()
    started = time.monotonic()
    deadline = started + max(5.0, float(timeout))
    thread_cancel_ev = current_cancel_event()

    def _is_cancelled() -> bool:
        return bool(
            (stop_event is not None and stop_event.is_set())
            or (thread_cancel_ev is not None and thread_cancel_ev.is_set())
        )

    popen_args: Sequence[str] | str = list(argv)
    popen_exe: Optional[str] = None
    popen_env = dict(env)
    if (
        os.name == "nt"
        and argv
        and str(argv[0]).lower().endswith((".cmd", ".bat"))
        and not any(any(ch in str(a) for ch in ('"', "\r", "\n")) for a in argv)
    ):
        arg_refs = []
        for idx, arg in enumerate(argv):
            text_arg = str(arg)
            if text_arg == "":
                arg_refs.append('""')
            else:
                var_name = f"JIMAKU_STUDIO_CLI_ARG_{idx}"
                popen_env[var_name] = text_arg
                arg_refs.append(f'"%{var_name}%"')
        cmd_body = " ".join(arg_refs)
        sys_root = popen_env.get("SYSTEMROOT") or os.environ.get("SystemRoot") or r"C:\Windows"
        cmd_exe = Path(sys_root) / "System32" / "cmd.exe"
        if cmd_exe.is_file():
            popen_args = f'cmd.exe /d /s /v:off /c "{cmd_body}"'
            popen_exe = str(cmd_exe)

    try:
        proc = subprocess.Popen(
            popen_args,
            executable=popen_exe,
            cwd=str(cwd),
            env=popen_env,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_HIDDEN,
        )
    except OSError as exc:
        exe_hint = str(argv[0]) if argv else ""
        raise LocalCLIUnavailableError(
            f"无法启动本地 CLI 可执行文件（{exe_hint}）：{exc}"
        ) from exc
    register_task_process(proc)
    job = _WindowsJobGuard()
    job.attach(proc.pid)

    stdout_pump = _PipeCollector(proc.stdout)
    stderr_pump = _PipeCollector(proc.stderr)
    stdout_pump.start()
    stderr_pump.start()

    if stdin_text is not None and proc.stdin is not None:
        def _feed_stdin() -> None:
            try:
                proc.stdin.write(stdin_text.encode("utf-8"))
                proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        feeder = threading.Thread(target=_feed_stdin, daemon=True)
        feeder.start()
    else:
        feeder = None

    timed_out = False
    cancelled = False
    try:
        while proc.poll() is None:
            if _is_cancelled():
                cancelled = True
                _kill_process_tree(proc, job)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_process_tree(proc, job)
                break
            try:
                proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            _kill_process_tree(proc, job)
        job.close()
        if feeder is not None:
            feeder.join(timeout=2.0)
        stdout_pump.join(timeout=2.0)
        stderr_pump.join(timeout=2.0)

    return SubprocessOutcome(
        returncode=proc.returncode if proc.returncode is not None else -1,
        stdout=stdout_pump.text(),
        stderr=stderr_pump.text(),
        elapsed_seconds=round(time.monotonic() - started, 3),
        timed_out=timed_out,
        cancelled=cancelled,
        stdout_truncated=stdout_pump.truncated,
    )


def _capsule_root() -> Path:
    root = Path(app_temp_dir()) / "cli-capsules"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _prune_failed_capsules(root: Path, keep: int = _RETAINED_FAILED_CAPSULES) -> None:
    try:
        failed = sorted(
            (p for p in root.iterdir() if p.is_dir() and p.name.startswith("failed-")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in failed[keep:]:
            shutil.rmtree(old, ignore_errors=True)
    except OSError:
        pass


@contextmanager
def isolated_capsule(driver: str) -> Iterator[Path]:
    """Create a fresh empty workspace directory per CLI call; retain bounded diagnostics only on error."""
    root = _capsule_root()
    capsule = Path(tempfile.mkdtemp(prefix=f"{driver}-{uuid4().hex[:8]}-", dir=root))
    failed = False
    try:
        yield capsule
    except TaskCancelled:
        raise
    except RuntimeError as exc:
        if "已取消" not in str(exc):
            failed = True
        raise
    except BaseException:
        failed = True
        raise
    finally:
        if failed:
            try:
                # The input may contain full subtitles or private glossary notes.
                for name in ("request_input.txt", "system_prompt.txt"):
                    (capsule / name).unlink(missing_ok=True)
                target = root / f"failed-{capsule.name}"
                capsule.rename(target)
                _prune_failed_capsules(root)
            except OSError:
                shutil.rmtree(capsule, ignore_errors=True)
        else:
            shutil.rmtree(capsule, ignore_errors=True)

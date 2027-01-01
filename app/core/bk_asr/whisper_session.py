"""Process-local warm Whisper CUDA worker session with live progress tailing."""

from __future__ import annotations

import atexit
import codecs
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Callable, Optional, Sequence
from uuid import uuid4

from app.core.utils.cancellation import check_cancelled, kill_process, register_task_process


def _signature(command: Sequence[str], model_dir: Path, compute_type: str) -> tuple:
    """Invalidate the warm Whisper worker if weights, runtime, worker script, or compute_type change."""
    paths = [Path(command[0]), Path(command[2])]
    if model_dir.is_dir():
        paths.extend(sorted(model_dir.iterdir()))
    stamps = []
    for path in paths:
        if path.is_file():
            try:
                stat = path.stat()
                stamps.append((path.name, stat.st_size, stat.st_mtime_ns, stat.st_ino))
            except OSError:
                continue
    return tuple(command), str(model_dir.resolve()), str(compute_type), tuple(stamps)


class WhisperGpuSession:
    """Keep one Faster-Whisper CTranslate2 CUDA model warm between runs and evict on demand."""

    def __init__(self, idle_seconds: float = 120.0) -> None:
        self.idle_seconds = float(idle_seconds)
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._timer: Optional[threading.Timer] = None
        self._log = None
        self._signature = None

    def _stop(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        proc, log = self._process, self._log
        self._process = self._log = self._signature = None
        try:
            if proc is not None and proc.poll() is None:
                kill_process(proc)
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
        finally:
            if proc is not None and proc.stdin is not None:
                with suppress(OSError):
                    proc.stdin.close()
            if log is not None:
                with suppress(OSError):
                    log.close()

    def _stderr_tail(self) -> bytes:
        if self._log is not None:
            with suppress(OSError, ValueError):
                size = self._log.seek(0, os.SEEK_END)
                self._log.seek(max(0, size - 4096))
                return self._log.read(4096)
        return b""

    def _start(self, command: Sequence[str], env: dict[str, str], signature: tuple) -> None:
        self._log = tempfile.TemporaryFile(dir=env.get("TEMP"))
        self._process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._log,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        register_task_process(self._process)
        self._signature = signature

    def close(self) -> None:
        with self._lock:
            self._stop()

    def is_alive(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def _expire(self) -> None:
        with self._lock:
            if self._timer is threading.current_thread():
                self._stop()

    def run(
        self,
        *,
        python: Path,
        worker_script: Path,
        model_dir: Path,
        compute_type: str,
        config_path: Path,
        env: dict[str, str],
        on_line: Optional[Callable[[str], None]] = None,
        timeout: float = 4 * 60 * 60,
    ) -> tuple[bool, int, str]:
        """Execute one transcription config on the warm worker.

        Returns `(started, return_code, detail_tail)`:
        - `started=False` only when launching the worker failed before any request was sent.
        - `return_code=0` when the job succeeded (marker recorded ok).
        """
        with self._lock:
            check_cancelled()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

            command = [
                str(python),
                "-s",
                str(worker_script),
                str(model_dir),
                str(compute_type),
                "--serve",
            ]
            token = uuid4().hex
            marker = config_path.with_name(f".whisper-{token}.done")
            progress_log = config_path.with_name(f".whisper-{token}.log")
            progress_log.touch()

            try:
                sig = _signature(command, model_dir, compute_type)
                reused = (
                    self._process is not None
                    and self._process.poll() is None
                    and sig == self._signature
                )
                if not reused:
                    self._stop()
                    try:
                        self._start(command, env, sig)
                    except OSError as exc:
                        self._stop()
                        return False, -1, str(exc)

                payload = json.dumps(
                    [str(config_path.resolve()), str(marker.resolve()), str(progress_log.resolve())],
                    ensure_ascii=False,
                )
                request = (payload + "\n").encode("utf-8")
                prior_tail = b""

                for attempt in range(2):
                    check_cancelled()
                    proc = self._process
                    assert proc is not None and proc.stdin is not None
                    try:
                        proc.stdin.write(request)
                        proc.stdin.flush()
                        break
                    except (BrokenPipeError, OSError):
                        tail = self._stderr_tail() or prior_tail
                        if attempt or not reused or marker.exists():
                            self._stop()
                            return True, 1, tail.decode("utf-8", errors="replace")
                        prior_tail = tail
                        self._stop()
                        check_cancelled()
                        try:
                            self._start(command, env, sig)
                        except OSError as exc:
                            self._stop()
                            return False, -1, str(exc)

                started = time.monotonic()
                read_offset = 0
                pending_buf = ""
                utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

                def _drain_progress(*, final: bool = False) -> None:
                    nonlocal read_offset, pending_buf
                    chunk = b""
                    try:
                        with progress_log.open("rb") as fh:
                            fh.seek(read_offset)
                            chunk = fh.read()
                            if chunk:
                                read_offset += len(chunk)
                    except OSError:
                        chunk = b""
                    if chunk or final:
                        pending_buf += utf8_decoder.decode(chunk, final=final)
                    while "\n" in pending_buf:
                        line, pending_buf = pending_buf.split("\n", 1)
                        line = line.rstrip("\r")
                        if line and on_line is not None:
                            on_line(line)

                while not marker.exists():
                    check_cancelled()
                    _drain_progress()
                    proc = self._process
                    if proc is None or proc.poll() is not None:
                        _drain_progress(final=True)
                        rc = proc.returncode if proc is not None else 1
                        detail = (self._stderr_tail() or prior_tail).decode("utf-8", errors="replace")
                        self._stop()
                        return True, int(rc or 1), detail
                    if (time.monotonic() - started) >= timeout:
                        detail = (self._stderr_tail() or prior_tail).decode("utf-8", errors="replace")
                        self._stop()
                        return True, -1, f"Whisper 常驻进程超时 ({int(timeout)}s) {detail}".strip()
                    time.sleep(0.05)

                _drain_progress(final=True)
                if pending_buf.strip() and on_line is not None:
                    on_line(pending_buf.strip())
                check_cancelled()

                marker_body = ""
                for _read_try in range(6):
                    with suppress(OSError):
                        marker_body = marker.read_text(encoding="utf-8", errors="replace").strip()
                    if marker_body:
                        break
                    time.sleep(0.02)

                status_ok = False
                err_detail = ""
                if marker_body:
                    try:
                        info = json.loads(marker_body)
                        status_ok = bool(info.get("ok", False))
                        err_detail = str(info.get("error") or "")
                    except ValueError:
                        status_ok = marker_body.lower() == "ok"
                        if not status_ok:
                            err_detail = marker_body
                else:
                    err_detail = "Whisper 常驻进程状态标记读取为空"

                if not status_ok:
                    # Drop the worker on job error so CUDA allocator state starts clean next run.
                    tail = self._stderr_tail().decode("utf-8", errors="replace")
                    self._stop()
                    return True, 1, (err_detail or tail).strip()

                if self._log is not None:
                    with suppress(OSError, ValueError):
                        self._log.seek(0)
                        self._log.truncate()
                self._timer = threading.Timer(self.idle_seconds, self._expire)
                self._timer.daemon = True
                self._timer.start()
                return True, 0, ""
            except BaseException:
                with suppress(OSError, subprocess.TimeoutExpired):
                    self._stop()
                raise
            finally:
                with suppress(OSError):
                    marker.unlink(missing_ok=True)
                with suppress(OSError):
                    progress_log.unlink(missing_ok=True)


whisper_gpu_session = WhisperGpuSession()
atexit.register(whisper_gpu_session.close)

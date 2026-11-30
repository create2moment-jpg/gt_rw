"""Subprocess runner for the validation stages (stdlib).

Every child runs in its own process group / session so a stage time-out or Ctrl-C can terminate it (and its
children) without touching the validator; stdout + stderr go to one log file under ``<out>/logs``. While the child
runs, its resident memory is sampled (Linux ``/proc/<pid>/status`` VmRSS, Windows ``tasklist``) and an optional
``watch`` callback is called every poll (used to follow a running capture's ``progress.json``).
"""
from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

POSIX = os.name == "posix"


@dataclass
class ProcResult:
    cmd: list[str]
    returncode: int | None
    duration_s: float
    log_path: str
    timed_out: bool = False
    interrupted: bool = False
    max_rss_mb: float | None = None
    error: str | None = None
    watch_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.interrupted and self.error is None

    def tail(self, lines: int = 40) -> str:
        return tail_file(self.log_path, lines)

    def text(self, max_bytes: int = 8 << 20) -> str:
        try:
            with open(self.log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - max_bytes))
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def summary(self) -> dict:
        return {"cmd": " ".join(self.cmd), "returncode": self.returncode, "duration_s": round(self.duration_s, 1),
                "timed_out": self.timed_out, "interrupted": self.interrupted, "max_rss_mb": self.max_rss_mb,
                "log": self.log_path, "error": self.error}


class ProgressTail:
    """Follows a child's log file and passes its progress lines on (``[capture ...]`` from run_capture and
    ``[progress]`` lines); everything else stays in the log file. Reads only new bytes; at most ``max_lines`` per
    poll (the rest is summarised) so a chatty child cannot flood the main log."""

    PREFIXES = ("[capture ", "[progress]")

    def __init__(self, path: str | os.PathLike, emit: Callable[[str], None], max_lines: int = 20) -> None:
        self.path = str(path)
        self.emit = emit
        self.max_lines = max_lines
        self.pos = 0
        self.buf = b""

    def poll(self) -> int:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(1 << 20)
        except OSError:
            return 0
        if not data:
            return 0
        self.pos += len(data)
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        hits = [ln.decode("utf-8", "replace").rstrip() for ln in lines]
        hits = [ln for ln in hits if ln.startswith(self.PREFIXES)]
        if len(hits) > self.max_lines:
            skipped = len(hits) - self.max_lines
            hits = [f"... ({skipped} progress lines in the step log)", *hits[-self.max_lines:]]
        for ln in hits:
            self.emit(ln)
        return len(hits)


def tail_file(path: str | os.PathLike, lines: int = 40, max_bytes: int = 256 << 10) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(data.splitlines()[-lines:])


def rss_mb(pid: int) -> float | None:
    """Resident set size of ``pid`` in MB, or None when it cannot be read."""
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return round(int(line.split()[1]) / 1024, 1)
        except (OSError, ValueError, IndexError):
            return None
        return None
    if os.name == "nt":
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                 text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        m = re.search(r'"([\d.,\s\xa0]+) K"', out)
        return round(int(re.sub(r"\D", "", m.group(1))) / 1024, 1) if m else None
    return None


class ProcRegistry:
    """Live children of the validator; ``kill_all`` on time-out / Ctrl-C."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()

    def add(self, p: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(p)

    def discard(self, p: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(p)

    def kill_all(self) -> int:
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            terminate(p)
        return len(procs)


def _popen_kwargs() -> dict:
    if POSIX:
        return {"start_new_session": True}
    return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}


def terminate(p: subprocess.Popen, grace_s: float = 10.0) -> None:
    """SIGTERM the child's process group, then SIGKILL after ``grace_s`` (Windows: terminate / taskkill /T)."""
    if p.poll() is not None:
        return
    try:
        if POSIX:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                getattr(os, "killpg")(p.pid, signal.SIGTERM)  # noqa: B009 - POSIX only (pyrefly checks win32 too)
        else:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T"], capture_output=True, timeout=10)
        try:
            p.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            if POSIX:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    getattr(os, "killpg")(p.pid, getattr(signal, "SIGKILL", signal.SIGTERM))  # noqa: B009
            else:
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, timeout=10)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=grace_s)
    except Exception:  # never let cleanup raise
        with contextlib.suppress(Exception):
            p.kill()


def run(cmd: Sequence[str], *, log_path: str | os.PathLike, timeout_s: float, cwd: str | os.PathLike | None = None,
        env: Mapping[str, str] | None = None, registry: ProcRegistry | None = None,
        watch: Callable[[subprocess.Popen], None] | None = None, poll_s: float = 0.5,
        cancelled: Callable[[], bool] | None = None, sample_rss: bool = True) -> ProcResult:
    """Run ``cmd`` to completion or until ``timeout_s`` / ``cancelled()``; never raises for child failures."""
    cmd = [str(c) for c in cmd]
    log_path = str(log_path)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    max_rss: float | None = None
    watch_errors: list[str] = []
    with open(log_path, "ab") as log:
        log.write(f"$ {' '.join(cmd)}\n# cwd={cwd or os.getcwd()}\n".encode())
        log.flush()
        try:
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd,
                                 env=dict(env) if env is not None else None, **_popen_kwargs())
        except OSError as e:
            return ProcResult(cmd, None, time.monotonic() - t0, log_path, error=f"{type(e).__name__}: {e}")
        if registry is not None:
            registry.add(p)
        timed_out = interrupted = False
        last_rss = 0.0
        try:
            while True:
                try:
                    p.wait(timeout=poll_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = time.monotonic()
                if sample_rss and now - last_rss >= 2.0:
                    last_rss = now
                    r = rss_mb(p.pid)
                    if r is not None:
                        max_rss = r if max_rss is None else max(max_rss, r)
                if watch is not None:
                    try:
                        watch(p)
                    except Exception as e:  # a watcher bug must not kill the stage
                        if len(watch_errors) < 20:
                            watch_errors.append(f"{type(e).__name__}: {e}")
                if now - t0 > timeout_s:
                    timed_out = True
                    terminate(p)
                    break
                if cancelled is not None and cancelled():
                    interrupted = True
                    terminate(p)
                    break
        except KeyboardInterrupt:
            terminate(p)
            raise
        finally:
            if registry is not None:
                registry.discard(p)
        if timed_out:
            log.write(f"\n# [validator] killed after {timeout_s:.0f} s (stage time box)\n".encode())
    return ProcResult(cmd, p.returncode, time.monotonic() - t0, log_path, timed_out=timed_out,
                      interrupted=interrupted, max_rss_mb=max_rss, watch_errors=watch_errors)


def start(cmd: Sequence[str], *, log_path: str | os.PathLike, cwd: str | os.PathLike | None = None,
          env: Mapping[str, str] | None = None, registry: ProcRegistry | None = None) -> subprocess.Popen:
    """Start a long-running child (backend, live server); the caller stops it with :func:`terminate`."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")  # noqa: SIM115 - closed by the OS when the child exits; kept for its lifetime
    log.write(f"$ {' '.join(str(c) for c in cmd)}\n".encode())
    log.flush()
    p = subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         cwd=cwd, env=dict(env) if env is not None else None, **_popen_kwargs())
    if registry is not None:
        registry.add(p)
    return p

"""The shared process runner (migration card P6.4): the one place the workbench starts child processes.

Rules every caller gets and none can skip: the command is an argument list of non-empty strings (never one string, never
a shell: ``shell=False``), standard input is closed, and nothing here reads a setting or a request. Callers keep their own
gates (launch gate, program-identity confirmation, single job slot, paths); this module only starts and waits.

``run`` waits for a short command and returns its output; ``start`` returns the running process (the caller owns its
output file, its reaping and its stopping, e.g. the Run Control job table). Stdlib only.
"""
from __future__ import annotations

import contextlib
import subprocess
import sys
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import IO, Any

CompletedProcess = subprocess.CompletedProcess
Popen = subprocess.Popen
TimeoutExpired = subprocess.TimeoutExpired
SubprocessError = subprocess.SubprocessError
PIPE = subprocess.PIPE
STDOUT = subprocess.STDOUT
DEVNULL = subprocess.DEVNULL


_helpers: weakref.WeakSet[subprocess.Popen] = weakref.WeakSet()    # started for this server alone; a run of Run Control has its own group and is not in here


def stop_all(wait_s: float) -> None:
    """Kill the helper processes that still run and wait for their end, at most ``wait_s`` (before a restart)."""
    left = [p for p in list(_helpers) if p.poll() is None]
    for p in left:
        p.kill()
    until = time.monotonic() + wait_s
    for p in left:
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(max(0.0, until - time.monotonic()))


def _checked(argv: Sequence[str]) -> list[str]:
    if isinstance(argv, (str, bytes)) or not argv or not all(isinstance(a, str) and "\0" not in a for a in argv) or not argv[0]:
        raise ValueError("a command is a non-empty list of strings (no shell, no single command line)")
    return list(argv)


def run(argv: Sequence[str], *, timeout: float, cwd: str | None = None, env: Mapping[str, str] | None = None,
        text: bool = True, no_window: bool = False) -> subprocess.CompletedProcess:
    """Run ``argv`` to the end (at most ``timeout`` seconds) with its output captured; never raises for a non-zero exit.
    Raises ``TimeoutExpired`` / ``OSError`` (program missing) / ``ValueError`` (a malformed ``argv``)."""
    kw: dict[str, Any] = {}
    if no_window and sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(_checked(argv), cwd=cwd, env=None if env is None else dict(env), capture_output=True, text=text,
                          timeout=timeout, stdin=subprocess.DEVNULL, shell=False, check=False, **kw)


def start(argv: Sequence[str], *, cwd: str | None = None, env: Mapping[str, str] | None = None,
          stdout: int | IO[Any] | None = None, stderr: int | IO[Any] | None = None, new_session: bool = False,
          child_setup: Callable[[], None] | None = None) -> subprocess.Popen:
    """Start ``argv`` and return the process. ``new_session``: its own process group (POSIX), so a stop reaches the whole
    tree; ``child_setup`` runs in the child before ``exec`` (POSIX only)."""
    kw: dict[str, Any] = {}
    if new_session:
        kw["start_new_session"] = True
    if child_setup is not None:
        kw["preexec_fn"] = child_setup
        kw["close_fds"] = True
    proc = subprocess.Popen(_checked(argv), cwd=cwd, env=None if env is None else dict(env), stdin=subprocess.DEVNULL,
                            stdout=stdout, stderr=stderr, shell=False, **kw)
    if not new_session:
        _helpers.add(proc)
    return proc

"""A clean restart in place: the same process number and command line, the new code.

1. ``problem()`` starts the code on disk once with ``--check`` in a process of its own. When it does not come up, the running workbench stays.
2. ``request(app)`` stops the HTTP loop; ``main`` closes the port and ends here, in ``replace``: the helper processes of this server are stopped first (pool workers,
   calculations). They would stay behind, and a forked one keeps the port open, so the new server would move to the next port and the open page would wait for nothing.
3. The new server gets the port that was really bound, also when that was not the configured one.

Runs of Run Control are in their own process groups and are not touched. Background jobs go on by themselves (jobs/resume.py). Stdlib only.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
from typing import Any

from . import parallel, procrun

CHECK_S = 25.0        # below the 30 s the page waits for an answer
STOP_S = 3.0


def command(port: int | None = None, argv: list[str] | None = None) -> list[str]:
    """The command line this process was started with; ``port`` replaces the one in it."""
    old = list(argv if argv is not None else (getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv]))[1:]
    if port is None:
        return [sys.executable, *old]
    out: list[str] = []
    skip = False
    for a in old:
        if skip or a == "--port":
            skip = not skip
        elif not a.startswith("--port="):
            out.append(a)
    return [sys.executable, *out, "--port", str(port)]


def problem(argv: list[str] | None = None, timeout: float = CHECK_S) -> str:
    """Why the code on disk does not start ('' = it does, or it takes longer than ``timeout`` and nothing can be said)."""
    try:
        r = procrun.run([*command(argv=argv), "--check"], timeout=timeout)
    except procrun.TimeoutExpired:
        return ""
    except OSError as e:
        return str(e)
    if r.returncode == 0:
        return ""
    lines = [x.strip() for x in (r.stderr or r.stdout).splitlines() if x.strip()]
    return lines[-1][:300] if lines else f"it ended with code {r.returncode}"


def request(app: Any, delay_s: float = 0.6) -> bool:
    """Restart as soon as the answer of this request is out. False: this server was not started by ``main``."""
    srv = getattr(app, "server", None)
    if srv is None:
        return False
    app.restart = True

    def go() -> None:
        time.sleep(delay_s)
        srv.shutdown()          # serve_forever returns in the main thread, which does the rest

    threading.Thread(target=go, name="restart", daemon=True).start()
    return True


def stop_helpers() -> None:
    """End what this server started for itself, and wait for it, so that the port and the memory are free."""
    parallel.shutdown()
    procrun.stop_all(STOP_S)
    kids = multiprocessing.active_children()
    for k in kids:
        k.terminate()
    until = time.monotonic() + STOP_S
    for k in kids:
        k.join(max(0.0, until - time.monotonic()))
        if k.is_alive():
            k.kill()
            k.join(1.0)


def replace(port: int) -> None:
    """Become the new server. Returns only when that failed."""
    stop_helpers()
    print("restarting with the code on disk", flush=True)
    sys.stderr.flush()
    argv = command(port)
    os.execv(argv[0], argv)

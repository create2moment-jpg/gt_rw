"""/api/x/update/... : Software Update from the workbench (owner request 2026-12-05).

Routes
  GET  status[?fetch=1]   this checkout: branch, commit, upstream, commits not yet here (HEAD..@{u}: sha, subject,
                          date, author), commits only here, local changes, whether the running server is older than
                          its code on disk (codeversion), the last check; fetch=1 runs `git fetch` now, otherwise a
                          fetch older than FETCH_EVERY_S starts in the background (the answer never waits for it)
  POST run {stash}        start commands/05_update.sh as a Run Control job (pull, clean caches, uv sync); the job's
                          output is followed with /api/x/launcher/job?id=<job>. The script does not restart the
                          workbench itself when started from here (GTWB_LAUNCHED_BY=workbench)
  POST restart            restart this server in place (same process, same command line: os.execv) after the
                          answer is sent; runs started from Run Control are separate processes and keep running

Starting and restarting follow Run Control's rules (Linux, loopback-bound server or GTWB_ALLOW_LAUNCH=1; same-origin
JSON). git runs only in this workspace, never in the reference. Python stdlib only.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .. import codeversion, procrun
from ..store import BadRequest, Forbidden, NotFound
from . import launcher as XL

NAME = "update"
DESCRIPTION = "Software Update: new commits of this workspace, update (pull + sync) and restart from the workbench"
FETCH_EVERY_S = 30 * 60
MAX_COMMITS = 50
request_guard = XL.request_guard      # same header checks as Run Control

_lock = threading.Lock()
_fetch: dict[str, Any] = {"at": 0.0, "error": None, "running": False}


def _git(ws: str, *args: str, timeout: float = 20.0) -> tuple[int, str]:
    try:
        r = procrun.run(["git", *args], cwd=ws, timeout=timeout,
                        env={**os.environ, "LC_ALL": "C", "GIT_TERMINAL_PROMPT": "0"})
    except (OSError, procrun.SubprocessError) as e:
        return 1, f"{type(e).__name__}: {e}"
    # rstrip only: `status --porcelain` lines start with a status column that may be a space
    return r.returncode, (r.stdout if r.returncode == 0 else (r.stderr or r.stdout)).rstrip()


def fetch(ws: str) -> str | None:
    """git fetch --prune (one at a time); returns an error text or None."""
    with _lock:
        if _fetch["running"]:
            return None
        _fetch["running"] = True
    try:
        rc, out = _git(ws, "fetch", "--prune", "--quiet", timeout=60.0)
        err = None if rc == 0 else (out.splitlines()[-1] if out else f"git fetch exit {rc}")
        with _lock:
            _fetch.update(at=time.time(), error=err)
        return err
    finally:
        with _lock:
            _fetch["running"] = False


def parse_log(text: str) -> list[dict]:
    """`git log --format=%h%x1f%s%x1f%cI%x1f%an` lines -> [{sha, subject, date, author}]."""
    out = []
    for line in text.splitlines():
        parts = line.split("\x1f")
        if len(parts) >= 4:
            out.append({"sha": parts[0], "subject": parts[1], "date": parts[2], "author": parts[3]})
    return out


def status(ws: str, *, do_fetch: bool = False, app: Any = None) -> dict:
    if do_fetch:
        fetch(ws)
    elif time.time() - float(_fetch["at"]) > FETCH_EVERY_S and not _fetch["running"]:
        threading.Thread(target=fetch, args=(ws,), name="update-fetch", daemon=True).start()
    rc, branch = _git(ws, "rev-parse", "--abbrev-ref", "HEAD")
    if rc != 0:
        return {"available": False, "reason": f"not a git checkout: {branch}", "running": codeversion.status()}
    _rc, head = _git(ws, "rev-parse", "--short", "HEAD")
    urc, upstream = _git(ws, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    fmt = "--format=%h%x1f%s%x1f%cI%x1f%an"
    new: list[dict] = []
    mine: list[dict] = []
    if urc == 0:
        rc1, t1 = _git(ws, "log", fmt, f"-{MAX_COMMITS}", "HEAD..@{u}")
        new = parse_log(t1) if rc1 == 0 else []
        rc2, t2 = _git(ws, "log", fmt, f"-{MAX_COMMITS}", "@{u}..HEAD")
        mine = parse_log(t2) if rc2 == 0 else []
        _rcb, behind = _git(ws, "rev-list", "--count", "HEAD..@{u}")
        _rcu, upstream_sha = _git(ws, "rev-parse", "--short", "@{u}")
    else:
        behind, upstream_sha = "0", ""
    _rcs, porcelain = _git(ws, "status", "--porcelain", "--untracked-files=no")
    ok, why = XL.launch_allowed(app) if app is not None else (False, "server not ready")
    with _lock:
        fetched = {"at": _fetch["at"] or None, "error": _fetch["error"], "running": _fetch["running"]}
    return {"available": True, "branch": branch, "head": head, "version": codeversion.version_of(head, Path(ws)),
            "new_version": codeversion.version_of(upstream_sha, Path(ws)), "upstream": upstream if urc == 0 else None,
            "behind": int(behind) if str(behind).isdigit() else len(new), "commits": new, "ahead": len(mine),
            "local_commits": mine, "local_changes": [ln for ln in porcelain.splitlines() if ln.strip()],
            "running": codeversion.status(), "fetch": fetched, "can_update": ok, "reason": why}


def badge(st: dict) -> dict:
    """What the top bar shows: new commits and / or a restart pending."""
    n = int(st.get("behind") or 0)
    stale = bool((st.get("running") or {}).get("stale"))
    return {"show": n > 0 or stale, "count": n, "restart": stale}


def restart_soon(delay_s: float = 0.6) -> None:
    """Replace this process with a fresh start of the same command line (after the HTTP answer is out)."""
    def go() -> None:
        time.sleep(delay_s)
        sys.stdout.flush()
        sys.stderr.flush()
        argv = list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv])
        os.execv(sys.executable, [sys.executable, *argv[1:]])

    threading.Thread(target=go, name="update-restart", daemon=True).start()


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    ws = str(app.workspace_root)
    route = "/".join(parts)
    if route in ("", "status") and method in ("GET", "HEAD"):
        f = query.get("fetch")
        val = f[0] if isinstance(f, list) and f else f
        st = status(ws, do_fetch=str(val or "") in ("1", "true", "yes"), app=app)
        st["badge"] = badge(st)
        return st
    if method != "POST":
        raise NotFound(f"no route {method} /api/x/update/{route}")
    ok, why = XL.launch_allowed(app)
    if not ok:
        raise Forbidden(why)
    b = XL._body(body)
    if route == "run":
        lc = XL.L.get(app)
        return lc.start("update", {"UPDATE_STASH": "1" if b.get("stash") is True else ""}, force=True)
    if route == "restart":
        if os.name != "posix":
            raise BadRequest("restarting from the workbench needs Linux")
        restart_soon()
        return {"restarting": True, "running": codeversion.status()}
    raise NotFound(f"no route POST /api/x/update/{route}")

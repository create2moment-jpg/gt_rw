"""Is the running workbench older than its code on disk? (owner report 2026-12-05)

After `git pull` the browser already gets the new page (HTML / CSS / JS are read from disk on every request), but the
backend process keeps running the Python it loaded at start: Run Control's command list, its options and every API
stay old until the workbench restarts. That mix is confusing ("I pulled, why is it not there?"). At start-up this
module records the newest modification time of the backend's own ``*.py`` files and the git commit; ``status()``
(cached for a few seconds) says ``stale`` once a file on disk is newer, and ``/api/health`` carries it so the page
can say "restart the workbench to use the update". Stdlib only; never raises.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from . import procrun, workspace

PKG = Path(__file__).resolve().parent
WS = workspace.root()
CACHE_S = 10.0
_lock = threading.Lock()
_cache: dict[str, Any] = {"at": 0.0, "value": None}
_versions: dict[str, str | None] = {}


def newest_py(root: Path = PKG) -> float:
    """Newest modification time of the package's .py files (0.0 when none can be read)."""
    newest = 0.0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__" and not d.startswith(".")]
        for f in filenames:
            if f.endswith(".py"):
                try:
                    newest = max(newest, os.stat(os.path.join(dirpath, f)).st_mtime)
                except OSError:
                    continue
    return newest


def newest_code() -> float:
    """Newest ``*.py`` of the backend package and of the tracked ``integrations/`` folder (when there is one)."""
    return max(newest_py(), newest_py(WS / "integrations"))


def git_commit(ws: Path = WS) -> str | None:
    """The checked-out commit (short), read from .git without running git."""
    try:
        gd = ws / ".git"
        if gd.is_file():   # worktree: "gitdir: <path>"
            gd = Path(gd.read_text(encoding="utf-8").split(":", 1)[1].strip())
        head = (gd / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head.split(":", 1)[1].strip()
        p = gd / ref
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()[:7]
        packed = gd / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0][:7]
    except (OSError, IndexError, ValueError):
        return None
    return None


def version_of(commit: str | None, ws: Path = WS) -> str | None:
    """The version of a commit, "v5.319": the number in ``VERSION`` and the count of commits up to it. It grows with every change and needs no
    hand; None without git or in a shallow clone. Kept per commit."""
    if not commit:
        return None
    if commit not in _versions:
        try:
            major = (ws / "VERSION").read_text(encoding="utf-8").strip()
            r = procrun.run(["git", "rev-list", "--count", commit], cwd=str(ws), timeout=10.0)
            count = r.stdout.strip()
            shallow = (ws / ".git" / "shallow").exists()
            _versions[commit] = f"v{major}.{count}" if r.returncode == 0 and count.isdigit() and not shallow else None
        except (OSError, procrun.SubprocessError):
            return None
        while len(_versions) > 8:
            _versions.pop(next(iter(_versions)))
    return _versions[commit]


STARTED_AT = time.time()
STARTED_NEWEST = newest_code()
STARTED_COMMIT = git_commit()


def status(now: float | None = None, newest: float | None = None, commit: str | None = None) -> dict:
    """{stale, running_commit, disk_commit, running_version, disk_version, started}; ``newest`` / ``commit`` are for tests."""
    t = time.time() if now is None else now
    if newest is None and commit is None:
        with _lock:
            if _cache["value"] is not None and t - _cache["at"] < CACHE_S:
                return _cache["value"]
    n = newest_code() if newest is None else newest
    c = git_commit() if commit is None else commit
    value = {"stale": bool(n > STARTED_NEWEST + 1.0), "running_commit": STARTED_COMMIT, "disk_commit": c,
             "running_version": version_of(STARTED_COMMIT), "disk_version": version_of(c),
             "started": STARTED_AT}
    if newest is None and commit is None:
        with _lock:
            _cache.update(at=t, value=value)
    return value

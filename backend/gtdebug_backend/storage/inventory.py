"""The inventory: every run with its size split by part, the totals per checkpoint, the derived caches and read-only locations.

A scan is a background thread (``Scanner``): started by the tab, bounded by ``storage.scan_timeout_s`` (what it did not reach is
reported as not measured), its last result is kept (the cache) and every mutation patches it in place, so the tab never waits for a
folder walk. Nothing here writes into a run.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..store import RUN_ID_RE
from . import ops
from .sizes import HEAVY, PARTS, checkpoint_files, same_folder, walk_size
from .state import State

RUNS_SHARE = 0.6          # of the time limit for the runs
STORE_SHARE = 0.2         # for the results store (many small files); the rest for caches and checkpoint folders
MIN_OTHER_S = 3.0

# What the folders of ``artifacts/`` hold, one true sentence each. A folder that is not named here says only that it is read-only.
ARTIFACTS = {
    "aeb": "results of the AEB simulator",
    "bench": "results of speed measurements",
    "command_runs": "logs and settings of the commands started in Run Control",
    "data_mirror": "local copy of original data, made by the data mirror command",
    "evidence": "tables that Query & Cohorts made from captures; they can be made again from them",
    "jobs": "state of background jobs of the workbench",
    "mf_bridge": "files of the Model Forensic add-on",
    "screenshots": "pictures of the workbench",
    "sensor_state": "results stores that were put into the workspace",
    "storage": "pins and notes of this tab",
    "training": "training logs for the tab Training & Loss",
}


@dataclass
class ScanParams:
    root: str
    sessions_root: str | None
    state: State
    workspace: str
    timeout_s: float = 120.0
    warn_free_gb: float = 20.0
    checkpoint_roots: list[str] = field(default_factory=list)
    mf_cache_dir: str = ""
    cache_root: str = ""
    results_store: str = ""      # the folder of the sensor state store, '' = none chosen
    loaded: Callable[[], list[str]] = lambda: []


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def run_names(root: str) -> list[str]:
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    return [n for n in names if RUN_ID_RE.match(n) and not n.startswith(("_", ".")) and os.path.isfile(os.path.join(root, n, "manifest.json"))]


def _manifest_facts(path: str) -> dict:
    try:
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
            m = json.load(fh)
    except (OSError, ValueError):
        return {"unreadable": True}
    if not isinstance(m, dict):
        return {"unreadable": True}
    src = m.get("source") if isinstance(m.get("source"), dict) else {}
    seqs = m.get("sequences") if isinstance(m.get("sequences"), list) else []
    ck = src.get("checkpoint")
    return {"created": str(m.get("created") or ""), "checkpoint": ck if isinstance(ck, str) else "",
            "checkpoint_sha256": src.get("checkpoint_sha256") if isinstance(src.get("checkpoint_sha256"), str) else "",
            "config_name": str(src.get("config_name") or ""), "capture_level": str(src.get("capture_level") or ""),
            "kind": str(src.get("kind") or ""), "sequences": len(seqs),
            "frames": sum(len(s.get("frames") or []) for s in seqs if isinstance(s, dict)),
            "slimmed": src.get("slimmed") if isinstance(src.get("slimmed"), dict) else None}


def run_entry(p: ScanParams, name: str, deadline: float, pins: dict, opened: dict, refs: dict) -> dict:
    from .sizes import run_parts
    path = os.path.join(p.root, name)
    facts = _manifest_facts(path)
    try:
        mtime = os.path.getmtime(os.path.join(path, "manifest.json"))
    except OSError:
        mtime = 0.0
    e: dict[str, Any] = {"run_id": name, **facts, "mtime": _iso(mtime) if mtime else "", "last_opened": opened.get(name, ""),
                         "pinned": name in pins, "pin_note": (pins.get(name) or {}).get("note", "") if isinstance(pins.get(name), dict) else "",
                         "protected": ops.protection(p.root, name, pins, None, refs)}
    if time.monotonic() > deadline:
        return {**e, "measured": False, "bytes": None, "parts": None}
    parts, files, complete = run_parts(path, deadline)
    return {**e, "measured": complete, "bytes": sum(parts.values()), "parts": parts, "files": files,
            "slim_saves": sum(parts[k] for k in HEAVY)}


def by_checkpoint(runs: list[dict]) -> list[dict]:
    agg: dict[str, dict] = {}
    for r in runs:
        key = r.get("checkpoint") or "(none recorded)"
        a = agg.setdefault(key, {"checkpoint": key, "runs": 0, "bytes": 0, "run_ids": []})
        a["runs"] += 1
        a["bytes"] += r.get("bytes") or 0
        a["run_ids"].append(r["run_id"])
    return sorted(agg.values(), key=lambda a: -a["bytes"])


def totals(runs: list[dict]) -> dict:
    parts = dict.fromkeys(PARTS, 0)
    for r in runs:
        for k, v in (r.get("parts") or {}).items():
            parts[k] += v
    return {"runs": len(runs), "bytes": sum(r.get("bytes") or 0 for r in runs), "parts": parts,
            "unmeasured": sum(1 for r in runs if not r.get("measured"))}


def disk_info(p: ScanParams) -> dict:
    try:
        du = shutil.disk_usage(p.root)
    except OSError:
        return {"path": p.root, "total": None, "free": None, "warn_free_gb": p.warn_free_gb, "low": False}
    return {"path": p.root, "total": du.total, "free": du.free, "warn_free_gb": p.warn_free_gb, "low": du.free < p.warn_free_gb * 2**30}


def _children(path: str, deadline: float, skip: str = "", store: str = "") -> list[dict]:
    out = []
    try:
        names = sorted(os.listdir(path))
    except OSError:
        return out
    for n in names:
        full = os.path.join(path, n)
        if os.path.realpath(full) == skip or os.path.islink(full) or not os.path.isdir(full):
            continue
        if store and same_folder(full, store):
            continue                                  # it has its own card
        w = walk_size(full, deadline, skip=store)
        out.append({"name": n, "path": full, "bytes": w.bytes, "complete": w.complete})
    return out


def results_store(p: ScanParams, deadline: float) -> dict | None:
    """Read-only: what the results store takes on the disk, with the copies that can be made again and the work folders of night runs beside it.
    None without a store. What is in it comes from its own descriptions (``result_layers/catalogue.py``), not from this walk."""
    root = p.results_store.rstrip("/\\")
    if not root or not os.path.isdir(os.path.join(root, "catalog")):
        return None
    parts = {}
    for name in ("compact", "export"):
        parts[name] = walk_size(os.path.join(root, name), deadline)
    objects = walk_size(os.path.join(root, "objects"), deadline)
    small = [walk_size(os.path.join(root, n), deadline) for n in ("catalog", "datasets", "runs", "matches")]
    parent, prefix = os.path.dirname(os.path.abspath(root)), f"{os.path.basename(root)}.night".lower()
    try:
        nights = [n for n in sorted(os.listdir(parent)) if n.lower().startswith(prefix) and os.path.isdir(os.path.join(parent, n))]
    except OSError:
        nights = []
    work = [walk_size(os.path.join(parent, n), deadline) for n in nights]
    every = [*parts.values(), objects, *small]
    return {"path": root, "bytes": sum(w.bytes for w in every), "objects": objects.bytes, "compact": parts["compact"].bytes, "export": parts["export"].bytes,
            "nights": {"count": len(nights), "bytes": sum(w.bytes for w in work)}, "complete": all(w.complete for w in [*every, *work])}


def other_locations(p: ScanParams, deadline: float) -> dict:
    """Read-only: caches, state folders and checkpoint folders. Nothing listed here is ever deleted by the Storage tab, except the one
    cache the ``derived`` clear action names (a regenerable cache)."""
    caches = []
    if p.cache_root and os.path.isdir(p.cache_root):
        for c in _children(p.cache_root, deadline):
            clear = "namespace:derived" if c["name"] == "objects" else ""
            caches.append({**c, "kind": "data cache", "clear_scope": clear,
                           "what": "persistent results tier and jobs cache (regenerable)" if clear else "data cache folder (read-only here)"})
    arts = os.path.join(p.workspace, "artifacts")
    for c in _children(arts, deadline, skip=os.path.realpath(p.root), store=p.results_store):
        what = ARTIFACTS.get(c["name"])
        caches.append({**c, "kind": "workspace artifacts", "clear_scope": "", "what": f"{what} (read-only here)" if what else "workspace folder (read-only here)"})
    ck = [checkpoint_files(r, deadline) for r in p.checkpoint_roots]
    mf = None
    if p.mf_cache_dir:
        w = walk_size(p.mf_cache_dir, deadline) if os.path.isdir(p.mf_cache_dir) else None
        mf = {"path": p.mf_cache_dir, "exists": w is not None, "bytes": w.bytes if w else 0, "complete": w.complete if w else True}
    return {"caches": caches, "checkpoint_roots": ck, "mf": mf}


def build(p: ScanParams, progress: Callable[[int, int], None] | None = None) -> dict:
    t0 = time.monotonic()
    names = run_names(p.root)
    pins, problem = p.state.pins_safe()
    opened = p.state.opened()
    refs = ops.session_refs(p.sessions_root, set(names))
    try:
        p.state.touch_opened([n for n in p.loaded() if n in names])
        opened = p.state.opened()
    except OSError:
        pass
    run_deadline = t0 + p.timeout_s * RUNS_SHARE
    runs = []
    for i, n in enumerate(names):
        runs.append(run_entry(p, n, run_deadline, pins, opened, refs))
        if progress:
            progress(i + 1, len(names))
    store = results_store(p, max(run_deadline, time.monotonic()) + max(MIN_OTHER_S, p.timeout_s * STORE_SHARE))
    other_deadline = max(run_deadline, time.monotonic()) + max(MIN_OTHER_S, p.timeout_s * (1 - RUNS_SHARE - STORE_SHARE))
    other = other_locations(p, other_deadline)
    complete = all(r.get("measured") for r in runs) and all(c["complete"] for c in other["caches"]) and (store is None or store["complete"])
    return {"root": p.root, "scanned": _iso(time.time()), "elapsed_s": round(time.monotonic() - t0, 2), "complete": complete, "state_problem": problem,
            "runs": runs, "totals": totals(runs), "by_checkpoint": by_checkpoint(runs), "disk": disk_info(p), "results_store": store, **other}


class Scanner:
    """One background scan at a time; ``result`` is the last finished one (kept until the next finishes)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state = "idle"        # idle | running | done | failed
        self.result: dict | None = None
        self.error = ""
        self.started = 0.0
        self.progress = (0, 0)
        self._thread: threading.Thread | None = None

    def start(self, p: ScanParams) -> bool:
        with self._lock:
            if self.state == "running":
                return False
            self.state, self.error, self.started, self.progress = "running", "", time.time(), (0, 0)
        self._thread = threading.Thread(target=self._run, args=(p,), name="gtwb-storage-scan", daemon=True)
        self._thread.start()
        return True

    def _run(self, p: ScanParams) -> None:
        try:
            res = build(p, lambda d, n: setattr(self, "progress", (d, n)))
            with self._lock:
                self.result, self.state = res, "done"
        except Exception as e:  # a failed scan must not take the server down; the message is shown in the tab
            with self._lock:
                self.state, self.error = "failed", f"{type(e).__name__}: {e}"

    def wait(self, timeout: float = 30.0) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)

    def snapshot(self) -> dict:
        with self._lock:
            return {"state": self.state, "error": self.error, "started": self.started, "progress": {"done": self.progress[0], "total": self.progress[1]},
                    "result": self.result}

    def patch_remove(self, run_id: str) -> None:
        """A run left the root (trash): drop it from the cached result."""
        with self._lock:
            if self.result:
                self.result["runs"] = [r for r in self.result["runs"] if r["run_id"] != run_id]
                self.result["totals"] = totals(self.result["runs"])
                self.result["by_checkpoint"] = by_checkpoint(self.result["runs"])

    def patch_run(self, entry: dict) -> None:
        with self._lock:
            if self.result:
                rs = [entry if r["run_id"] == entry["run_id"] else r for r in self.result["runs"]]
                if all(r["run_id"] != entry["run_id"] for r in self.result["runs"]):
                    rs.append(entry)
                    rs.sort(key=lambda r: r["run_id"])
                self.result["runs"] = rs
                self.result["totals"] = totals(rs)
                self.result["by_checkpoint"] = by_checkpoint(rs)

"""Probe bundles on disk: naming, the per-training-run index, bounded retention, output root (pure stdlib).

Layout below the output root (a flat bundle folder: the workbench store lists every ``<root>/<run>/manifest.json``)::

    <root>/<training_run_id>__s<step:09d>/manifest.json ...         one bundle per probe step (and task)
    <root>/<training_run_id>__s<step:09d>__<task_id>/...            with more than one sparse-detection task
    <root>/_trainprobe/<training_run_id>/index.json                 the index (folders starting with '_' are not runs)
    <root>/_trainprobe/<training_run_id>/batch/step_<step:09d>.json training-batch snapshots (what the loss saw)
    <root>/_trainprobe/<training_run_id>/_env/                      composed eval config of the probe data module

Output root, first that applies: ``ProbeConfig.output_root``; the W24 cache resolver
(``gtdebug_backend.resources.config.capture_run_dir``: ``<cache_root>/bundles``) when that module is importable;
the capture layout's ``<output_root>/artifacts/runs`` (``safety.resolve_layout``).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from .config import PROBE_INDEX_VERSION, PROBE_SCHEMA

INDEX_DIR = "_trainprobe"
_BUNDLE_RE = re.compile(r"^(.+)__s(\d{9})(?:__(.+))?$")


def bundle_name(training_run_id: str, step: int, task_id: str | None = None) -> str:
    base = f"{training_run_id}__s{int(step):09d}"
    return f"{base}__{task_id}" if task_id else base


def parse_bundle_name(name: str) -> tuple[str, int, str | None] | None:
    """Inverse of :func:`bundle_name` (None if the name is not a probe bundle)."""
    m = _BUNDLE_RE.match(name)
    if m is None:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def index_dir(root: Path | str, training_run_id: str) -> Path:
    return Path(root) / INDEX_DIR / training_run_id


def resolve_output_root(explicit: str | None, training_run_id: str, *,
                        layout_output_root: Path | None = None) -> tuple[Path, str]:
    """(root, how): explicit > W24 cache resolver > capture layout ``artifacts/runs``."""
    if explicit:
        return Path(os.path.expanduser(explicit)).resolve(), "config"
    try:  # W24 resolver (workspace backend on sys.path); stdlib only
        from gtdebug_backend.resources.config import capture_run_dir  # type: ignore[import-not-found]

        return capture_run_dir(bundle_name(training_run_id, 0), create_parent=True).parent, "cache_resolver"
    except Exception:
        pass
    if layout_output_root is None:
        from ..safety import resolve_layout

        layout_output_root = resolve_layout().output_root
    return Path(layout_output_root) / "artifacts" / "runs", "capture_layout"


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, allow_nan=False)
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader holds the file open
            import time

            time.sleep(0.05)
    os.replace(tmp, path)


def tree_bytes(path: Path | str) -> int:
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dirpath, f))
    return total


def thin_candidate(entries: list[dict], keep_checkpoints: bool = True) -> int | None:
    """Index (into ``entries``, sorted by step) of the probe to drop so the kept steps stay as uniform as possible.

    The first and the last probe are never dropped; checkpoint probes only when nothing else can go. The probe whose
    neighbours are closest together is dropped (smallest merged gap), ties -> the earlier one.
    """
    n = len(entries)
    if n <= 2:
        return None

    def pick(allow_ck: bool) -> int | None:
        best, best_gap = None, None
        for i in range(1, n - 1):
            if not allow_ck and keep_checkpoints and entries[i].get("checkpoint_path"):
                continue
            gap = int(entries[i + 1]["step"]) - int(entries[i - 1]["step"])
            if best_gap is None or gap < best_gap:
                best, best_gap = i, gap
        return best

    i = pick(False)
    return i if i is not None else pick(True)


class ProbeIndex:
    """``_trainprobe/<training_run_id>/index.json``: probe steps, bundles, cost, failures, removals."""

    def __init__(self, root: Path | str, training_run_id: str, *, meta: dict | None = None) -> None:
        self.root = Path(root)
        self.training_run_id = training_run_id
        self.dir = index_dir(self.root, training_run_id)
        self.path = self.dir / "index.json"
        self.data: dict[str, Any]
        if self.path.is_file():
            with open(self.path, encoding="utf-8") as fh:
                self.data = json.load(fh)
            if meta:
                self.data.setdefault("meta", {}).update(meta)
        else:
            self.data = {"schema": PROBE_SCHEMA, "version": PROBE_INDEX_VERSION, "training_run_id": training_run_id,
                         "created": _now(), "updated": _now(), "meta": dict(meta or {}), "probes": [],
                         "removed": [], "failures": [], "batch_snapshots": []}

    # ------------------------------------------------------------------------------------------------ queries
    @property
    def probes(self) -> list[dict]:
        return self.data["probes"]

    def ok_probes(self) -> list[dict]:
        return sorted((p for p in self.probes if p.get("status") == "ok"), key=lambda p: int(p["step"]))

    def find(self, step: int) -> dict | None:
        return next((p for p in self.probes if int(p["step"]) == int(step) and p.get("status") == "ok"), None)

    # ------------------------------------------------------------------------------------------------ updates
    def add_probe(self, entry: dict) -> None:
        self.probes[:] = [p for p in self.probes if int(p["step"]) != int(entry["step"])]
        self.probes.append(entry)
        self.probes.sort(key=lambda p: int(p["step"]))
        self.save()

    def add_failure(self, step: int, trigger: str, error: str) -> None:
        self.data["failures"].append({"step": int(step), "trigger": trigger, "error": error[:2000], "time": _now()})
        del self.data["failures"][:-200]  # bounded
        self.save()

    def add_batch_snapshot(self, step: int, relpath: str, n_bytes: int) -> None:
        self.data["batch_snapshots"].append({"step": int(step), "path": relpath, "bytes": int(n_bytes)})
        self.save()

    def annotate_checkpoint(self, step: int, path: str | None) -> bool:
        p = self.find(step)
        if p is None:
            return False
        p["checkpoint_path"] = path
        p.setdefault("triggers", [p.get("trigger")])
        if "checkpoint" not in p["triggers"]:
            p["triggers"].append("checkpoint")
        self.save()
        return True

    def enforce_retention(self, max_probes: int, keep_checkpoints: bool = True) -> list[dict]:
        """Drop probes (index entries and their bundle folders) until at most ``max_probes`` are kept."""
        removed = []
        while True:
            ok = self.ok_probes()
            if len(ok) <= max_probes:
                break
            i = thin_candidate(ok, keep_checkpoints)
            if i is None:
                break
            victim = ok[i]
            for b in (victim.get("bundles") or {}).values():
                self._remove_bundle(b)
            self.probes.remove(victim)
            rec = {"step": int(victim["step"]), "reason": "retention", "time": _now(),
                   "bundles": victim.get("bundles")}
            self.data["removed"].append(rec)
            removed.append(rec)
        del self.data["removed"][:-1000]
        if removed:
            self.save()
        return removed

    def _remove_bundle(self, name: str) -> None:
        parsed = parse_bundle_name(name)
        if parsed is None or parsed[0] != self.training_run_id:  # only our own bundles, never anything else
            return
        target = (self.root / name).resolve()
        if target.parent != self.root.resolve():
            return
        shutil.rmtree(target, ignore_errors=True)

    def save(self) -> None:
        self.data["updated"] = _now()
        _atomic_json(self.path, self.data)

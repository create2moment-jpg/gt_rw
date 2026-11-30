"""Find training runs and their probe steps in the run store (stdlib).

Preferred source: ``<runs_dir>/_trainprobe/<training_run_id>/index.json`` (written by the probe controller). Steps
whose bundles are missing from the store (thinned, not copied) are dropped. Fallback / complement: every run whose
manifest has ``training.training_run_id`` (bundles copied without the index) - those steps are added with
``source = "manifest"``.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from dataclasses import dataclass, field

from ..store import NotFound, SchemaError, Store

INDEX_DIR = "_trainprobe"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


@dataclass
class ProbeStep:
    step: int
    epoch: int | None
    trigger: str | None
    checkpoint_path: str | None
    bundles: dict[str, str]                       # task id -> run key in the store
    wall_time: str | None = None
    seconds: float | None = None
    bytes: int | None = None
    frames: int | None = None
    source: str = "index"

    def as_dict(self) -> dict:
        return {"step": self.step, "epoch": self.epoch, "trigger": self.trigger,
                "checkpoint_path": self.checkpoint_path, "bundles": dict(self.bundles), "wall_time": self.wall_time,
                "seconds": self.seconds, "bytes": self.bytes, "frames": self.frames, "source": self.source}


@dataclass
class TrainingRun:
    id: str
    steps: list[ProbeStep]
    meta: dict = field(default_factory=dict)
    index_path: str | None = None
    batch_snapshots: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    removed: list[dict] = field(default_factory=list)

    @property
    def tasks(self) -> list[str]:
        seen: list[str] = []
        for s in self.steps:
            for t in s.bundles:
                if t not in seen:
                    seen.append(t)
        return seen

    def step(self, step: int) -> ProbeStep:
        for s in self.steps:
            if s.step == int(step):
                return s
        raise NotFound(f"training run {self.id!r} has no probe at step {step}")

    def run_key(self, step: int, task: str | None) -> str:
        s = self.step(step)
        t = task or (self.tasks[0] if self.tasks else None)
        if t not in s.bundles:
            raise NotFound(f"step {step} of {self.id!r} has no bundle for task {t!r}")
        return s.bundles[t]

    def summary(self) -> dict:
        st = [s.step for s in self.steps]
        return {"training_run_id": self.id, "n_steps": len(st), "first_step": st[0] if st else None,
                "last_step": st[-1] if st else None, "tasks": self.tasks,
                "training_log": self.meta.get("training_log"), "synthetic": bool(self.meta.get("synthetic")),
                "checkpoints": sum(1 for s in self.steps if s.checkpoint_path),
                "has_index": self.index_path is not None, "batch_snapshots": len(self.batch_snapshots),
                "failures": len(self.failures),
                "bytes": sum(s.bytes or 0 for s in self.steps)}


def _read(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def signature(store: Store) -> tuple:
    """Cheap change detector: run keys + manifest mtimes + index mtimes."""
    root = store.runs_dir
    sig = []
    for k in store.run_keys():
        with contextlib.suppress(OSError):
            sig.append((k, os.path.getmtime(os.path.join(root, k, "manifest.json"))))
    idir = os.path.join(root, INDEX_DIR)
    if os.path.isdir(idir):
        for d in sorted(os.listdir(idir)):
            p = os.path.join(idir, d, "index.json")
            if os.path.isfile(p):
                sig.append((f"_index/{d}", os.path.getmtime(p)))
    return tuple(sig)


def discover(store: Store) -> dict[str, TrainingRun]:
    root = store.runs_dir
    keys = set(store.run_keys())
    runs: dict[str, TrainingRun] = {}
    idir = os.path.join(root, INDEX_DIR)
    if os.path.isdir(idir):
        for d in sorted(os.listdir(idir)):
            p = os.path.join(idir, d, "index.json")
            if not _ID_RE.match(d) or not os.path.isfile(p):
                continue
            try:
                ix = _read(p)
            except (OSError, ValueError):
                continue
            if ix.get("schema") != "gtdebug.trainprobe_index":
                continue
            steps = []
            for e in ix.get("probes") or []:
                if e.get("status") != "ok":
                    continue
                b = {t: n for t, n in (e.get("bundles") or {}).items() if n in keys}
                if not b:
                    continue
                steps.append(ProbeStep(int(e["step"]), e.get("epoch"), e.get("trigger"), e.get("checkpoint_path"), b,
                                       e.get("wall_time"), e.get("seconds"), e.get("bytes"), e.get("frames")))
            runs[d] = TrainingRun(d, steps, dict(ix.get("meta") or {}), p, list(ix.get("batch_snapshots") or []),
                                  list(ix.get("failures") or []), list(ix.get("removed") or []))
    # manifests with a training block (complements the index; the only source without one)
    for k in sorted(keys):
        try:
            m = store.get(k).manifest
        except (NotFound, SchemaError):
            continue
        tr = m.get("training")
        if not isinstance(tr, dict) or not _ID_RE.match(str(tr.get("training_run_id") or "")):
            continue
        rid = str(tr["training_run_id"])
        run = runs.setdefault(rid, TrainingRun(rid, []))
        task = (m.get("model") or {}).get("task_id") or (m.get("source") or {}).get("task_id") or "sparse_detection"
        step = int(tr.get("step", 0))
        ps = next((s for s in run.steps if s.step == step), None)
        if ps is None:
            run.steps.append(ProbeStep(step, tr.get("epoch"), tr.get("trigger"), tr.get("checkpoint_path"), {task: k},
                                       tr.get("wall_time"), source="manifest"))
        elif task not in ps.bundles:
            ps.bundles[task] = k
        if "synthetic" in m and "synthetic" not in run.meta:
            run.meta["synthetic"] = True
    for r in runs.values():
        r.steps.sort(key=lambda s: s.step)
        if not r.meta.get("training_log"):
            r.meta.setdefault("training_log", r.id)
    return {k: v for k, v in runs.items() if v.steps}

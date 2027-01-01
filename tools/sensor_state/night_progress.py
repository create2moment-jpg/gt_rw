"""Where a night stands, as a small file for Run Control: ``progress.json`` in the run folder, drawn as the bar under the log.

    p = Progress(Path(run_dir), steps=STEPS)
    p.begin(total=340)
    p.step("evaluate"); p.part(number=4, of=11, recordings=32, chunks=state["chunks"], kept=0)
    p.look(timing, cdir)          # every few seconds while the evaluator runs
    p.counted(state["chunks"], 0) # when a part has ended

"Done" are sequences with results. While a part runs, the sequences that already left the batch are added (``live.json``, written by lean_run.py). Without
a run folder, or before ``begin``, nothing is written. Never raises for a disk that is full or a file that is read just now: it is only for looking."""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

VERSION = 1
FILE = "progress.json"
LIVE = "live.json"
STEPS = (("facts", "Scene facts"), ("evaluate", "Inference"), ("again", "Second try"), ("match", "Matching"), ("export", "Tables"), ("report", "Report"))
PHASES = ("start", "data", "predict", "write", "metrics")  # of one evaluator run
TIMES = {"start": "startup_s", "data": "warmup_s", "predict": "predict_s", "write": "write_s", "metrics": "rest_s"}  # their names in part_timing.py
ENOUGH = 3  # finished sequences of a part, before its own speed says something


def with_results(chunks: Mapping[str, Mapping[str, Any]]) -> tuple[int, int]:
    """(sequences with results, sequences tried without one), each counted once per model. A sequence of a second try counts once."""
    done, tried = set[tuple[str, str]](), set[tuple[str, str]]()
    for c in chunks.values():
        model, asked = str(c.get("model", "")), c.get("hashes") or []
        if c.get("status") == "stopped":
            continue
        lack = set(c.get("missing") or []) if c.get("frames") else set(asked)
        tried |= {(model, h) for h in asked}
        done |= {(model, h) for h in asked if h not in lack}
    return len(done), len(tried - done)


def live_of(cdir: Path) -> dict[str, Any]:
    try:
        doc = json.loads((cdir / LIVE).read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


class Progress:
    def __init__(self, folder: Path | None, *, clock: Callable[[], float] = time.time) -> None:
        self.file, self.clock = folder / FILE if folder else None, clock
        self.doc: dict[str, Any] = {}
        self._lock = threading.Lock()  # the scene facts can be built beside the evaluation
        self._metrics_t0: float | None = None
        self._rates: dict[bool, list[float]] = {}  # second time? -> [seconds, sequences] of the good parts

    def _write(self) -> None:
        if not self.file or not self.doc:
            return
        self.doc["updated"] = round(self.clock(), 1)
        tmp = self.file.with_suffix(".tmp")
        with contextlib.suppress(OSError):
            tmp.write_text(json.dumps(self.doc), encoding="utf-8")
            os.replace(tmp, self.file)

    def begin(self, total: int, steps: Sequence[tuple[str, str]] = STEPS) -> None:
        """``total``: sequences to get results for, times the models. What a build of the facts before it said stays."""
        with self._lock:
            self.doc = {"version": VERSION, "steps": [{"id": i, "label": t} for i, t in steps], "step": self.doc.get("step", steps[0][0]), "facts": self.doc.get("facts"),
                        "total": total, "done": 0, "without": 0, "again": None, "part": None, "to_go_s": None, "spent": {}}
            self._write()

    def step(self, name: str) -> None:
        with self._lock:
            if self.doc:
                self.doc.update(step=name, part=None, to_go_s=None)
                self._write()

    def facts(self, done: int, of: int) -> None:
        with self._lock:
            if self.doc:
                self.doc["facts"] = {"done": done, "of": of}
                self._write()

    def again(self, total: int) -> None:
        """So many sequences are evaluated a second time, because the first time did not reach their end."""
        with self._lock:
            if self.doc:
                self.doc.update(step="again", again={"done": 0, "total": total})
                self._write()

    def counted(self, chunks: Mapping[str, Mapping[str, Any]], kept: int) -> None:
        with self._lock:
            if not self.doc:
                return
            done, without = with_results(chunks)
            self._rates = {}
            for cid, c in chunks.items():
                if c.get("status") == "done" and c.get("frames") and not c.get("missing"):
                    rate = self._rates.setdefault("_catch" in cid, [0.0, 0.0])
                    rate[0] += c.get("seconds", 0)
                    rate[1] += c.get("recordings", 0)
            spent = {p: round(sum((c.get("timing") or {}).get(k) or 0 for c in chunks.values()), 1) for p, k in TIMES.items()}
            self.doc.update(done=min(self.doc["total"], kept + done), without=without, spent=spent)
            self._write()

    def part(self, number: int, of: int, recordings: int, *, second: bool = False) -> None:
        """An evaluator run begins. ``second``: its sequences have results already, or are in no count yet when they had none."""
        with self._lock:
            if self.doc:
                self._metrics_t0 = None
                self.doc["part"] = {"number": number, "of": of, "total": recordings, "done": 0, "phase": "start", "phases": {"start": 0}, "second": second, "gpu_pct": None}
                self._write()

    def look(self, timing: Any, cdir: Path, gpu_pct: int | None = None) -> None:
        """``timing``: the PartTiming of the run (when its phases began)."""
        with self._lock:
            part = self.doc.get("part") if self.doc else None
            if not part:
                return
            now, live = self.clock(), live_of(cdir)
            first = min((t for t in (timing.first, live.get("first")) if t), default=None)
            written = (cdir / "dump" / "dataset_manifest.json").is_file()
            if written and self._metrics_t0 is None:
                self._metrics_t0 = now
            marks = [("start", timing.t0), ("data", timing.start), ("predict", first if timing.start else None), ("write", timing.written), ("metrics", self._metrics_t0)]
            seen = [(p, t) for p, t in marks if t]
            part["phases"] = {p: round(max(0.0, (seen[i + 1][1] if i + 1 < len(seen) else now) - t), 1) for i, (p, t) in enumerate(seen)}
            part.update(phase=seen[-1][0], gpu_pct=gpu_pct)
            part["done"] = part["total"] if timing.written else min(part["total"], int(live.get("done") or 0))
            self.doc["to_go_s"] = self._to_go(part, first, now)
            self._write()

    def ended(self) -> None:
        """The evaluator run is over."""
        with self._lock:
            if part := self.doc.get("part") if self.doc else None:
                if part["second"] and self.doc["again"]:
                    self.doc["again"]["done"] = min(self.doc["again"]["total"], self.doc["again"]["done"] + part["total"])
                self.doc["part"] = None
                self._write()

    def _to_go(self, part: dict[str, Any], first: float | None, now: float) -> float | None:
        """Seconds until this step is through, None = not known yet."""
        goal = self.doc["again"] if part["second"] and self.doc["again"] else self.doc
        left = max(0, goal["total"] - goal["done"] - (0 if goal is self.doc and part["second"] else part["done"]) - (goal.get("without") or 0))
        secs, count = self._rates.get(part["second"], [0.0, 0.0])
        if not count and first and part["done"] >= ENOUGH:
            secs, count = now - first, part["done"]
        return round(left * secs / count) if count and left else None

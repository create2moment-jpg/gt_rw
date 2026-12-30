"""Where the time of one evaluator run goes, and how busy GPU and CPU are while it predicts. Standard library only; no import of the driver.

The evaluator prints no batch lines in some configs, so the phases come from marks that are always there: the log line of its data set when a stream
of data begins (the last one counts: the setup may start one for a summary), the first GPU work after it, the first file of the saver, its manifest.
What was not seen is None, never 0."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

START_MARK = b"Starting new iterator"  # xtorch_extensions/datasets/loomy/dataset.py, LoomyIterableDataset.__iter__
SAMPLE_S = 4.0
GPU_WORKS = 5  # per cent: below it, only the desktop draws
BUSY, IDLE = 70, 50  # per cent of the time in which the GPU computes
LITTLE_S = 60  # fewer seconds of predictions say little
MAX_ROWS = 20

Gpu = Callable[[], tuple[int, int | None]]
"""() -> (memory used in MB, per cent of the time the GPU computed; None = not known)"""


def cores_here() -> int:
    """Cores this process may use."""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except AttributeError:
        return os.cpu_count() or 1


def group_ticks(pgid: int, proc: Path = Path("/proc")) -> dict[int, int]:
    """Clock ticks each living process of a process group has used; {} where there is no /proc."""
    out: dict[int, int] = {}
    with contextlib.suppress(OSError):
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            with contextlib.suppress(OSError, ValueError, IndexError):  # it may end while we look
                f = (d / "stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()  # the name may hold anything
                if int(f[2]) == pgid:
                    out[int(d.name)] = int(f[11]) + int(f[12])
    return out


def machine_ticks(proc: Path = Path("/proc")) -> int | None:
    """Busy clock ticks of all cores since the start of the machine."""
    try:
        v = [int(x) for x in (proc / "stat").read_text(encoding="ascii").split("\n", 1)[0].split()[1:9]]
        return sum(v) - v[3] - v[4]  # without idle and waiting for the disk
    except (OSError, ValueError, IndexError):
        return None


class PartTiming:
    """Watches one evaluator run. ``tick(pid)`` from the loop that waits for it, ``result()`` when it has ended."""

    def __init__(self, log: Path, dump: Path, gpu: Gpu, *, clock: Callable[[], float] = time.time, proc: Path = Path("/proc")) -> None:
        self.log, self.dump, self.gpu, self.clock, self.proc = log, dump, gpu, clock, proc
        self.t0 = clock()
        self.start: float | None = None  # the data of the predictions begin
        self.first: float | None = None  # first GPU work after it
        self.written: float | None = None  # first file of the saver
        self._pos, self._carry = 0, b""
        self._last_sample = 0.0
        self._ticks: tuple[float, dict[int, int], int | None] | None = None
        self._zero()

    def _zero(self) -> None:
        self.first = None
        self._gpu: list[float] = [0, 0]  # sum, number
        self._cpu = {"seconds": 0.0, "group": 0.0, "main": 0.0, "machine": 0.0}

    def _read_log(self, now: float) -> None:
        with contextlib.suppress(OSError), self.log.open("rb") as fh:
            fh.seek(self._pos)
            while block := fh.read(1 << 20):
                self._pos += len(block)
                text = self._carry + block
                if START_MARK in text:
                    self.start = now
                    self._zero()
                    self._carry = b""
                else:
                    self._carry = text[-(len(START_MARK) - 1):]

    def tick(self, pid: int) -> None:
        now = self.clock()
        if self.written is None:
            self._read_log(now)
            if self.start is not None and any(self.dump.glob("*.parquet")):
                self.written = now
        if now - self._last_sample < SAMPLE_S:
            return
        self._last_sample = now
        util = self.gpu()[1]  # also after the predictions: it keeps the peak of the memory
        if self.start is None or self.written is not None:
            return
        if self.first is None and util is not None and util >= GPU_WORKS:
            self.first, self._ticks = now, None
        if util is not None and self.first is not None:
            self._gpu[0] += util
            self._gpu[1] += 1
        self._sample_cpu(now, pid)

    def _sample_cpu(self, now: float, pid: int) -> None:
        group, machine = group_ticks(pid, self.proc), machine_ticks(self.proc)
        then, before, machine_before = self._ticks or (now, {}, None)
        if self.first is not None and group and machine is not None and machine_before is not None:
            used = {p: t - before.get(p, 0) for p, t in group.items()}
            self._cpu["seconds"] += now - then
            self._cpu["group"] += sum(used.values())
            self._cpu["main"] += used.get(pid, 0)
            self._cpu["machine"] += machine - machine_before
        self._ticks = (now, group, machine)

    def result(self) -> dict[str, Any]:
        """Seconds of the phases and means while predicting. ``warmup_s``: the loader starts and brings the first batch; None = no GPU numbers, then it
        is part of ``predict_s``."""
        end = self.clock()
        files = {}
        with contextlib.suppress(OSError):
            files = {f.name: f.stat().st_mtime for f in self.dump.iterdir()}
        done = files.get("dataset_manifest.json")
        seen = [t for t in (self.written, files.get("predictions.parquet"), done) if t is not None]  # a look every few seconds comes late
        written = min(seen) if seen else None
        out: dict[str, Any] = dict.fromkeys(("startup_s", "warmup_s", "predict_s", "write_s", "rest_s", "gpu_pct", "cpu_cores", "main_cores", "machine_cores"))
        out["total_s"] = end - self.t0
        if self.start is not None:
            out["startup_s"] = self.start - self.t0
            if self.first is not None:
                out["warmup_s"] = self.first - self.start
            if written is not None:
                out["predict_s"] = max(0.0, written - (self.first if self.first is not None else self.start))
                if done is not None:
                    out["write_s"], out["rest_s"] = max(0.0, done - written), max(0.0, end - max(done, written))
        if self._gpu[1]:
            out["gpu_pct"] = self._gpu[0] / self._gpu[1]
        if self._cpu["seconds"]:
            per_core = self._cpu["seconds"] * os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else self._cpu["seconds"] * 100
            out.update(cpu_cores=self._cpu["group"] / per_core, main_cores=self._cpu["main"] / per_core, machine_cores=self._cpu["machine"] / per_core)
        return {k: None if v is None else round(v, 1) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ in words
def seconds(v: float | None) -> str:
    return "?" if v is None else f"{int(v) // 60}m{int(v) % 60:02d}s" if v >= 60 else f"{v:.0f}s"


def part_line(t: dict[str, Any], frames: int, cores: int) -> str:
    """One line about a part."""
    if t.get("predict_s") is None:
        return "time: the phases are not known (its log did not say when it began to read the data, or it wrote nothing)"
    rate = f" ({frames / t['predict_s']:.1f} frames/s)" if frames and t["predict_s"] >= 1 else ""
    warm = f", first data {seconds(t['warmup_s'])}" if t.get("warmup_s") is not None else ""
    load = [f"GPU computing {t['gpu_pct']:.0f} % of the time"] if t.get("gpu_pct") is not None else []
    if t.get("cpu_cores") is not None:
        load.append(f"its CPU use {t['cpu_cores']:.1f} of {cores} cores (all programs {t['machine_cores']:.1f})")
    return (f"time: start-up {seconds(t['startup_s'])}{warm}, predictions {seconds(t['predict_s'])}{rate}, writing {seconds(t['write_s'])}, end {seconds(t['rest_s'])}"
            + (f"; while predicting: {', '.join(load)}" if load else ""))


def total_of(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """All parts as one: sums of the seconds, means weighted with the seconds of predictions. Only parts whose phases are known."""
    known = [p for p in parts if p.get("predict_s") is not None]
    out: dict[str, Any] = {"parts": len(known)}
    for k in ("startup_s", "warmup_s", "predict_s", "write_s", "rest_s", "total_s"):
        out[k] = round(sum(p.get(k) or 0 for p in known), 1)
    for k in ("gpu_pct", "cpu_cores", "main_cores", "machine_cores"):
        have = [(p[k], p["predict_s"]) for p in known if p.get(k) is not None and p["predict_s"] > 0]
        out[k] = round(sum(v * w for v, w in have) / sum(w for _v, w in have), 1) if have else None
    return out


def table(chunks: dict[str, dict[str, Any]]) -> list[str]:
    """The table of the summary; [] when nothing was timed."""
    rows = [(k, c["timing"]) for k, c in sorted(chunks.items()) if c.get("timing")]
    if not rows:
        return []

    def number(v: float | None, form: str) -> str:
        return "?" if v is None else format(v, form)

    def line(name: str, t: dict[str, Any]) -> str:
        cells = [seconds(t.get(k)) for k in ("startup_s", "warmup_s", "predict_s", "write_s", "rest_s", "total_s")]
        return f"  {name[:28]:28}" + "".join(f"{x:>10}" for x in cells) + f"{number(t.get('gpu_pct'), '.0f'):>7}{number(t.get('cpu_cores'), '.1f'):>7}"

    out = ["TIME OF THE PARTS", f"  {'part':28}" + "".join(f"{x:>10}" for x in ("start-up", "1st data", "predict", "write", "end", "all")) + f"{'GPU %':>7}{'cores':>7}"]
    out += [line(k, t) for k, t in rows[:MAX_ROWS]]
    if len(rows) > MAX_ROWS:
        out.append(f"  ... and {len(rows) - MAX_ROWS} more, see state.json")
    total = total_of([t for _k, t in rows])
    return [*out, line("all with known phases", total)] if total["parts"] else out


def limit_text(chunks: dict[str, dict[str, Any]], *, batch: int, workers: int, cores: int, rehearsal: bool) -> str:
    """What the numbers say about the limit, "" when nothing was timed. The second tries are not judged: they run with other settings."""
    timed = {k: c for k, c in chunks.items() if c.get("timing")}
    if not timed:
        return ""
    first = [c for k, c in timed.items() if c.get("status") == "done" and "_catch" not in k and not k.endswith("_retry")]
    t = total_of([c["timing"] for c in first if c.get("batch") == batch] or [c["timing"] for c in first])
    if not t["parts"]:
        return "not known: no finished part showed its phases"
    if t["gpu_pct"] is None:
        said = ["not known: the use of the GPU could not be read"]
    elif t["gpu_pct"] >= BUSY:
        said = [f"the GPU is rarely idle while predicting ({t['gpu_pct']:.0f} % of the time busy): the data come fast enough"]
    elif t["gpu_pct"] >= IDLE:
        said = [f"no clear limit: the GPU is busy {t['gpu_pct']:.0f} % of the time while predicting"]
    else:
        said = [f"the GPU waits: it is busy only {t['gpu_pct']:.0f} % of the time while predicting. {_why_waiting(t, workers, cores)}"]
    if t["predict_s"] < LITTLE_S:
        said.append(f"only {seconds(t['predict_s'])} of predictions were measured, which is little to judge from")
    if not rehearsal:  # a rehearsal is one small part: its shares say nothing about the night
        whole = sum(c["timing"]["total_s"] or 0 for c in timed.values())
        again = sum(c["timing"]["total_s"] or 0 for k, c in timed.items() if "_catch" in k)
        if t["total_s"] and t["startup_s"] / t["total_s"] >= 0.25:
            said.append(f"start-up takes {100 * t['startup_s'] / t['total_s']:.0f} % of the time: more recordings per evaluator run (NIGHT_CHUNK) save start-ups")
        if whole and again / whole >= 0.1:
            said.append(f"recordings evaluated a second time take {100 * again / whole:.0f} % of the time: with batch 1 (NIGHT_BATCH) no recording loses its end")
    return ". ".join(said)


def _why_waiting(t: dict[str, Any], workers: int, cores: int) -> str:
    if t["cpu_cores"] is None:
        return "Why is not known: the use of the CPU could not be read"
    loaders = max(0.0, t["cpu_cores"] - t["main_cores"])
    if t["machine_cores"] >= 0.85 * cores:
        return f"The CPU is full ({t['machine_cores']:.1f} of {cores} cores): reading and decoding the data takes longer than the model. More loader workers do not help"
    if loaders >= 0.8 * workers:
        return f"The {workers} loader workers are busy all the time and {cores - t['machine_cores']:.0f} cores are free: more loader workers (NIGHT_WORKERS) can help"
    if t["main_cores"] >= 0.9:
        return "The main process of the evaluator is busy all the time, its loader workers are not: more loader workers will hardly help"
    return "CPU and loader workers have room too, so it may wait for the disk; these numbers cannot tell"

"""Tune: which speed settings of the evaluator are the fastest on this machine, and what holds it up (``commands/63_overnight.sh --tune`` starts it).

It evaluates the same few recordings again and again, each time with one setting changed, and times the batches in the steady middle part of each trial
(``batch_marks.py``), large values first; what the results before a trial have answered is left out (``needless``). Timed is not the start, and not the batches that were loaded before the first one was worked on. Speed only: the model, its thresholds and
the data stay as they are, and no predictions are kept. Settings: the ``NIGHT_*`` variables of the night, and NIGHT_TUNE_MINUTES (90), the limit for all.

The best number of loader processes is saved for this machine, config and dataset (``night_tuning.py``); a night whose NIGHT_WORKERS is "auto" uses it.
Everything else is advice. The work folder is a temporary one; the result (``report/tuning.txt``, ``tuning.json``) and the logs of failed trials go to the
run folder of Run Control (RUN_DIR). Plan and reasons: worklog/speed_a6000.md.
Exit: 0 = there is a result, 1 = nothing could be compared, 2 = refused, 130 = stopped."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the folder of the script out
import batch_marks as BM  # pyrefly: ignore[missing-import]
import debug_text as DT  # pyrefly: ignore[missing-import]
import failure as FL  # pyrefly: ignore[missing-import]
import load_meter as LM  # pyrefly: ignore[missing-import]
import night_tuning as NT  # pyrefly: ignore[missing-import]
import overnight as OV  # pyrefly: ignore[missing-import]
import part_timing as PT  # pyrefly: ignore[missing-import]
import performance as PF  # pyrefly: ignore[missing-import]
import profile_run as PR  # pyrefly: ignore[missing-import]

RECORDINGS = 96  # about 5800 frames: enough for MEASURE_S up to some 40 frames per second. A trial ends when it is timed, so more of them cost nothing
MEASURE_S = 120.0  # a trial is timed at least so long
TRIAL_LIMIT_S = 12 * 60
PROGRESS_S = 30.0
FIRST_GUESS_S = 6 * 60  # a trial takes about so long: a guess, until the first one is done
MOST_LOADERS = 18
LARGE_BATCHES = (24, 16)  # the second one only when the first does not fit into the GPU memory
CLEARLY = 0.05  # a gain below this is not called one, however small the noise
FREE_GB = 2.0
FORGET_S = 300
GPU_BUSY_MB = 3000
LOOK_S = PR.SHORT_S  # the look inside at the end counts so long


@dataclass(frozen=True)
class Trial:
    id: str
    label: str
    workers: int  # of each evaluator
    batch: int
    copy: bool = False
    evaluators: int = 1
    cached: bool = False  # the data stay in memory from the trial before
    needed: bool = False  # without it nothing can be compared
    lean: bool = True  # with the lighter main process, when the settings have it


@dataclass
class Row:
    """What a trial gave. ``rate`` (frames per second) None: ``note`` says why."""
    trial: Trial
    seconds: float = 0.0
    rate: float | None = None
    note: str = ""
    startup_s: float | None = None
    measured_s: float | None = None
    rounds: int = 0
    gpu_mb: int = 0
    load: dict[str, Any] | None = None

    def of(self, name: str) -> float | None:
        return (self.load or {}).get(name)


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    rounds: int  # each loader process gave so many batches in it


# ------------------------------------------------------------------------------------------------ the timing
def window(marks: Sequence[float], workers: int, *, since: float = 0.0, until: float = float("inf"), rounds: int = 0) -> Window | None:
    """The part of a trial that counts; None = too little yet. Two batches per loader process are loaded before the first one is worked on: they are left out.
    The loader processes deliver in turn, so only whole rounds are compared. At least MEASURE_S, or exactly ``rounds``."""
    first = next((i for i, t in enumerate(marks) if i >= 2 * workers and t >= since), None)
    if first is None:
        return None
    for k in range(rounds or 1, (rounds or len(marks)) + 1):
        last = first + k * workers
        if last >= len(marks) or marks[last] > until:
            return None
        if rounds or marks[last] - marks[first] >= MEASURE_S:
            return Window(marks[first], marks[last], k)
    return None


def windows(all_marks: Sequence[Sequence[float]], workers: int, rounds: int = 0) -> list[Window] | None:
    """The same for one or two evaluators: of two only the time in which both are past their first batches."""
    if any(len(m) <= 2 * workers for m in all_marks):
        return None
    since, until = max(m[2 * workers] for m in all_marks), min(m[-1] for m in all_marks)
    got = [window(m, workers, since=since, until=until, rounds=rounds) for m in all_marks]
    return [w for w in got if w] if all(got) else None


def read_marks(file: Path) -> list[float]:
    try:
        lines = file.read_text(encoding="ascii").split("\n")[:-1]  # the last one may be half written
        return [float(x) for x in lines]
    except (OSError, ValueError):
        return []


# ------------------------------------------------------------------------------------------------ one trial
def trials_of(now: int, batch: int, threads: int, lean: bool = False) -> list[Trial]:
    """What can be tried, in this order. Large values come before small ones: ``needless`` leaves out what the results before a trial have answered."""
    most = max(1, min(MOST_LOADERS, threads - 2))
    counts = dict.fromkeys((most, (now + most) // 2, max(1, round(0.6 * now))))
    half = max(1, most // 2)
    return [Trial("now", f"as now ({now} loader processes, batch {batch})", now, batch, needed=True),
            Trial("memory", "as now, data already in memory", now, batch, cached=True),
            Trial("now_again", "as now, once more", now, batch, needed=True),
            *([Trial("lean_off", "without the lighter main process", now, batch, lean=False)] if lean else []),
            *(Trial(f"loaders_{w}", f"{w} loader processes", w, batch) for w in counts if w != now and w <= most),
            *(Trial(f"batch_{b}", f"batch {b} ({now} loader processes)", now, b) for b in LARGE_BATCHES if b > batch),
            *([Trial("batch_1", f"batch 1 ({now} loader processes)", now, 1)] if batch > 1 else []),
            Trial("copy_ahead", "copy to the GPU ahead", now, batch, copy=True),
            Trial("two", f"two evaluators at once ({half} loader processes each)", half, batch, evaluators=2)]


def needless(t: Trial, rows: Sequence[Row]) -> str:
    """Why the results so far make this trial unnecessary; "" = it has to be tried. A trial without a rate (it did not fit) answers nothing: then the next
    smaller value has its turn."""
    v = judge(rows)
    if v is None or t.needed or t.cached:
        return ""
    now = next(r for r in rows if r.trial.id == "now")
    if t.id.startswith("loaders_"):
        for r in rows:
            if r.trial.id in v.gains and r.trial.id.startswith("loaders_") and r.trial.workers > t.workers and v.gains[r.trial.id] >= -v.limit:
                return f"{r.trial.workers} are {'faster than now' if v.gains[r.trial.id] > v.limit else 'as fast as now'}"
    elif t.id.startswith("batch_"):
        for r in rows:
            if r.trial.id in v.gains and r.trial.id.startswith("batch_") and r.trial.batch > t.batch and (t.batch > 1 or v.gains[r.trial.id] > v.limit):
                return f"batch {r.trial.batch} fits" + (" and is faster" if v.gains[r.trial.id] > v.limit else "")
    elif v.disk is not None and v.disk > max(v.limit, PF.DISK_LIMIT):
        return "the disk is the limit"
    elif t.evaluators > 1 and (now.of("gpu_pct") or 0) >= PT.BUSY:
        return "the GPU is busy already"
    return ""


def copies(s: Any, t: Trial) -> str:
    given = next((x.split("=", 1)[1].lower() for x in s.extra if x.startswith(OV.COPY_AHEAD + "=")), "")
    return {"true": "on", "false": "off"}.get(given, given) or {"1": "on", "0": "off"}.get("1" if t.copy else s.copy_ahead, "as config")


def plan_lines(s: Any, todo: Sequence[Trial], recordings: int) -> list[str]:
    """Everything that can be tried, as a table, and what is the same in all of it."""
    widths = (4, 5, 7, 10, 10, 9, 0)
    out = [DT.head("WHAT CAN BE TRIED"), DT.table_row(("#", "batch", "loaders", "evaluators", "copy ahead", "data from", "trial"), widths)]
    out += [DT.table_row((i, t.batch, t.workers, t.evaluators, copies(s, t), "memory" if t.cached else "disk", t.label), widths) for i, t in enumerate(todo, 1)]
    same = {"config": s.config, "checkpoint": Path(s.checkpoints[0][1]).name, "split": s.split, "cameras": s.cameras, "recordings": recordings, "overrides": " ".join(s.extra) or "none"}
    return [*out, *DT.block("THE SAME IN EVERY TRIAL", same.items(), end=True)]


def trial_lines(s: Any, i: int, t: Trial, now: Trial) -> list[str]:
    """The settings of a trial; what differs from "as now" is marked."""
    values = [("batch", t.batch, now.batch, "batch_size_val"), ("loader processes", t.workers, now.workers, "num_workers_val"), ("evaluators", t.evaluators, now.evaluators, ""),
              ("copy ahead", copies(s, t), copies(s, now), "transfer_to_gpu"), ("data from", "memory" if t.cached else "disk", "disk", ""), ("lighter main process", "on" if s.lean and t.lean else "off", "on" if s.lean else "off", "")]
    return DT.block(f"TRIAL {i}: {t.label}", [(name, value, f"{f'<- instead of {old}' if value != old else '':<25}{key}") for name, value, old, key in values])


def result_lines(i: int, r: Row) -> list[str]:
    """The numbers of a trial; ? = not measured."""
    return DT.block(f"RESULT {i}: {r.trial.label}", [
        ("speed", DT.of(None if r.rate is None else round(r.rate, 1), "frames/s")), ("GPU busy", DT.of(r.of("gpu_pct"), "%")), ("GPU memory", DT.of(r.gpu_mb or None, "MB at most")),
        ("processor", DT.of(r.of("cpu_cores"), "threads, the evaluator")), ("  main process", DT.of(r.of("main_cores"), "of these")), ("  all programs", DT.of(r.of("machine_cores"), "threads")),
        ("waiting for disk", DT.of(r.of("wait_pct"), "% of the processor time")), ("read from disk", DT.of(r.of("disk_mb_s"), "MB/s")),
        ("start-up", DT.of(r.startup_s, "s")), ("timed for", DT.of(r.measured_s, "s"))], end=True)


class Progress:
    """A debug line every PROGRESS_S while a trial runs: how far it is, and what the machine did since the line before."""
    WIDTHS = (6, 13, 8, 8, 9, 6, 7, 11, 11, 9)
    NAMES = ("time", "step", "batches", "frames", "frames/s", "GPU %", "GPU MB", "CPU threads", "disk wait %", "disk MB/s")

    def __init__(self, n: Any, t: Trial, meter: LM.Meter, marks: Callable[[], list[list[float]]]) -> None:
        self.n, self.t, self.meter, self.marks = n, t, meter, marks
        self.began = self.last = time.time()
        self.done = 0

    def tick(self) -> None:
        now = time.time()
        if not self.n.debug_lines or now - self.last < PROGRESS_S:
            return
        if self.last == self.began:
            self.n.debug([DT.table_row(self.NAMES, self.WIDTHS)])
        marks = self.marks()
        done = sum(max(0, len(m) - 1) for m in marks)  # a mark is a request for a batch: the last one is still worked on
        step = "starting" if not all(marks) else "first batches" if any(len(m) <= 2 * self.t.workers for m in marks) else "timing"
        load = self.meter.between(self.last, now)
        rate = round((done - self.done) * self.t.batch / (now - self.last), 1) if done else None
        cells = (PT.seconds(now - self.began), step, done, done * self.t.batch, rate, load["gpu_pct"], self.meter.peak_mb or None, load["machine_cores"], load["wait_pct"], load["disk_mb_s"])
        self.n.debug([DT.table_row(cells, self.WIDTHS)])
        self.last, self.done = now, done


def run_trial(n: Any, t: Trial, hashes: list[str], limit_s: int, device: str, rounds: int = 0) -> Row:
    """One trial, from the start of the evaluator to its end by us. ``rounds``: count exactly so many (the trial with the data in memory: it must not read
    further than the one before it did)."""
    s = replace(n.s, copy_ahead="1" if t.copy else n.s.copy_ahead, lean=n.s.lean and t.lean)
    share = len(hashes) // t.evaluators
    folders = [n.work / "chunks" / (t.id if t.evaluators == 1 else f"{t.id}_{i + 1}") for i in range(t.evaluators)]
    meters = [LM.Meter(OV.gpu_now if i == 0 else lambda: (0, None), time.time, device) for i in range(t.evaluators)]  # the GPU is looked at once
    ended: list[tuple[int, str]] = [(-1, "")] * t.evaluators
    progress = Progress(n, t, meters[0], lambda: [read_marks(f / "marks.txt") for f in folders])
    over = threading.Event()  # one of two ended: the other one alone says nothing
    began = time.time()

    def found() -> list[Window] | None:
        return windows([read_marks(f / "marks.txt") for f in folders], t.workers, rounds)

    def look(pid: int) -> None:
        meters[0].tick(pid)
        progress.tick()

    def one(i: int) -> None:
        cdir = folders[i]
        try:
            (cdir / "out").mkdir(parents=True)
            (cdir / "dump").mkdir()
            cmd = OV.evaluate_command(s, hashes[i * share:(i + 1) * share], str(cdir / "out"), str(cdir / "dump"), s.checkpoints[0][1], t.batch, t.workers)
            env = {**OV.eval_env(s), BM.ENV_OUT: str(cdir / "marks.txt")}
            cmd = OV.lean(s, cmd, env)
            ended[i] = n.run_proc([*cmd[:2], str(Path(BM.__file__).resolve()), *cmd[2:]], cdir / "log.txt", env=env, cwd=cdir, timeout_s=limit_s, watch=meters[i].tick if i else look,
                                  enough=lambda: over.is_set() or found() is not None or OV.saver_finished(cdir / "dump"))
        except OSError as exc:
            ended[i] = (-1, f"it could not be started: {exc}")
        finally:
            over.set()

    others = [threading.Thread(target=one, args=(i,)) for i in range(1, t.evaluators)]
    for x in others:
        x.start()
    one(0)
    for x in others:
        x.join()
    row = Row(t, seconds=round(time.time() - began, 1), gpu_mb=meters[0].peak_mb)
    got = found()
    if got:
        start, end = max(w.start for w in got), min(w.end for w in got)
        row.rate = sum(w.rounds * t.workers * t.batch / (w.end - w.start) for w in got)
        row.rounds, row.measured_s = got[0].rounds, round(end - start, 1)
        row.startup_s = round(max(read_marks(f / "marks.txt")[1] for f in folders) - began, 1)
        loads = [m.between(start, end) for m in meters]
        row.load = {**loads[0], **{k: round(sum(x[k] for x in loads), 1) if all(x[k] is not None for x in loads) else None for k in ("cpu_cores", "main_cores")}}
    else:
        row.note = _why_no_rate(n, t, folders, ended, limit_s)
    for f in folders:
        shutil.rmtree(f, ignore_errors=True)
    return row


def _why_no_rate(n: Any, t: Trial, folders: list[Path], ended: list[tuple[int, str]], limit_s: int) -> str:
    if OV.STOP.is_set():
        return "stopped"
    bad = next((i for i, (rc, why) in enumerate(ended) if why == "timeout" or (why != "enough" and (rc or why))), None)
    i = bad or 0
    log, (rc, why) = folders[i] / "log.txt", ended[i]
    if bad is None:
        off = [x for x in FL.read_end(log).split("\n") if x.startswith("PROFILER: ")]
        batches = min(len(read_marks(f / "marks.txt")) for f in folders)
        if not off and batches:
            return f"too short to judge: the recordings were at their end after {batches} batches"
        note = "its batches could not be timed" + (f" ({off[-1][10:]})" if off else ": it never asked its Trainer for one")
    elif why.startswith("it could not be started"):
        return why
    else:
        note = FL.explain(log, rc, why, limit_s).text
    if run_dir := os.environ.get("RUN_DIR"):
        copy = Path(run_dir) / "report" / f"evaluator_{t.id}.txt"  # Run Control offers it as "Evaluator log"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(FL.read_end(log), encoding="utf-8")
        note += f"; log: report/{copy.name}"
    return note


def with_profiler() -> bool:
    """The look inside at the end; only a clear no leaves it out (NIGHT_TUNE_LOOK)."""
    return OV._env("NIGHT_TUNE_LOOK", "1").lower() not in ("0", "no", "off")


def look_inside(n: Any, t: Trial, hashes: list[str], limit_s: int, device: str, data_from: str, rate: float | None) -> tuple[dict[str, Any], str]:
    """One more run with the settings of ``t`` and the profiler, ended after LOOK_S: (sections of the performance report, why there are none)."""
    s, cdir = n.s, n.work / "chunks" / "look_inside"
    meter = LM.Meter(OV.gpu_now, time.time, device)
    try:
        (cdir / "out").mkdir(parents=True)
        (cdir / "dump").mkdir()
        profile = cdir / "profile.json"
        cmd = OV.evaluate_command(s, hashes, str(cdir / "out"), str(cdir / "dump"), s.checkpoints[0][1], t.batch, t.workers)
        env = {**OV.eval_env(s), PR.ENV_OUT: str(profile), PR.ENV_SECONDS: str(LOOK_S), PR.ENV_SKIP: str(2 * t.workers)}
        cmd = OV.lean(s, cmd, env)
        rc, why = n.run_proc([*cmd[:2], str(Path(PR.__file__).resolve()), *cmd[2:]], cdir / "log.txt", env=env, cwd=cdir, timeout_s=limit_s, watch=meter.tick, enough=profile.exists)
        seen = OV.RF.read_json(profile)
        if seen:
            inside = PF.look_inside(seen, t.batch, data_from=data_from, rate=rate, **meter.measured(seen))
            return inside, "" if inside else "too few batches to look inside"
        said = [x[10:] for x in FL.read_end(cdir / "log.txt").split("\n") if x.startswith("PROFILER: ") and "on for this run" not in x]
        return {}, "stopped" if OV.STOP.is_set() else said[-1] if said else FL.explain(cdir / "log.txt", rc, why, limit_s).text if rc or why else "the profiler wrote nothing"
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return {}, f"{type(exc).__name__}"
    finally:
        shutil.rmtree(cdir, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ what it means
@dataclass(frozen=True)
class Verdict:
    base: float  # frames per second as now
    noise: float  # difference of the two trials "as now", as a share
    limit: float  # a gain above this counts
    gains: dict[str, float]  # trial -> gain against "as now", as a share
    disk: float | None  # gain with the data in memory
    best: Trial  # the best single evaluator with other loader processes, or as now


def judge(rows: Sequence[Row]) -> Verdict | None:
    """None = "as now" was not measured twice: then nobody knows what is a gain and what is chance."""
    rate = {r.trial.id: r.rate for r in rows if r.rate}
    if "now" not in rate or "now_again" not in rate:
        return None
    base = (rate["now"] + rate["now_again"]) / 2
    noise = abs(rate["now"] - rate["now_again"]) / base
    limit = max(CLEARLY, noise)
    gains = {k: v / base - 1 for k, v in rate.items() if k not in ("now", "now_again", "memory")}
    best = max((r for r in rows if r.trial.id.startswith(("loaders_", "batch_")) and gains.get(r.trial.id, 0) > limit), key=lambda r: gains[r.trial.id], default=rows[0])
    return Verdict(base, noise, limit, gains, rate["memory"] / rate["now"] - 1 if "memory" in rate else None, best.trial)


def bottleneck(v: Verdict, rows: Sequence[Row], threads: int) -> str:
    """What holds the evaluation up, in one sentence."""
    now = next(r for r in rows if r.trial.id == "now")
    gpu, cpu, main, wait = (now.of(k) for k in ("gpu_pct", "machine_cores", "main_cores", "wait_pct"))
    if v.disk is not None and v.disk > max(v.limit, PF.DISK_LIMIT):
        return f"the disk. With the data already in memory it is {v.disk:.0%} faster"
    if v.disk is None and wait is not None and wait >= 20:
        return f"probably the disk: the processor waits for it {wait:.0f} % of its time"
    if gpu is not None and gpu >= PT.BUSY:
        return f"the GPU. It computes {gpu:.0f} % of the time, so the data come fast enough"
    if cpu is not None and cpu >= 0.85 * threads:
        return f"the processor. {cpu:.1f} of its {threads} threads are busy: reading and decoding the data takes longer than the model"
    if v.gains.get("copy_ahead", 0) > v.limit or (main is not None and main >= 0.9):
        return "the main process of the evaluator (it copies the data to the GPU and collects the boxes). It is one process, more loader processes do not relieve it"
    if v.best.workers > now.trial.workers:
        return "the loader processes: they are too few, the processor has room for more"
    return "cannot tell: disk, processor and GPU all had room in these trials"


def disk_text(v: Verdict, dropped: bool) -> str:
    if v.disk is None or not dropped:
        return "What a faster disk would bring is not known: " + ("the trial with the data in memory gave no number." if dropped else "the files could not be taken out of the memory here.")
    if v.limit < v.disk <= PF.DISK_LIMIT:
        return (f"The disk costs a little, about {1 - 1 / (1 + v.disk):.0%} of the time, but it does not set the speed: an SSD would bring no more than that. "
                "The night now reads the next part into free memory by itself (Read ahead into RAM).")
    if v.disk > v.limit:
        return f"Your disk costs about {1 - 1 / (1 + v.disk):.0%} of the time: copying the test sequences to an SSD could make the predictions up to {1 + v.disk:.1f} times as fast. The night now reads the next part into free memory by itself (Read ahead into RAM)."
    return "The disk is not the limit: an SSD would bring little now."


def table(rows: Sequence[Row], base: float | None) -> list[str]:
    def cell(x: float | None, form: str = ".0f") -> str:
        return "?" if x is None else format(x, form)

    names = ("frames/s", "to now", "start-up", "GPU %", "GPU MB", "CPU", "disk wait %", "disk MB/s")
    out = [f"  {'trial':54}" + "".join(f"{x:>12}" for x in names)]
    for r in rows:
        if r.rate is None:
            out.append(f"  {r.trial.label:54}   no rate: {r.note}")
            continue
        gain = f"{r.rate / base - 1:+.0%}" if base and r.trial.id not in ("now", "now_again") else ""
        out.append(f"  {r.trial.label:54}" + "".join(f"{x:>12}" for x in (cell(r.rate, ".1f"), gain, PT.seconds(r.startup_s), cell(r.of("gpu_pct")), str(r.gpu_mb or "?"),
                                                                           cell(r.of("cpu_cores"), ".1f"), cell(r.of("wait_pct")), cell(r.of("disk_mb_s")))))
    return out


def advice(v: Verdict, rows: Sequence[Row]) -> list[str]:
    """Faster settings that are not saved, each with what to do first."""
    out = []
    by = {r.trial.id: r for r in rows}
    if "lean_off" in v.gains and (off := by["lean_off"].rate):
        out.append(f"The lighter main process brings {v.base / off - 1:+.0%}: {v.base:.1f} frames/s with it, {off:.1f} without.")
    if v.gains.get("copy_ahead", 0) > v.limit:
        out.append(f"Copy to the GPU ahead is {v.gains['copy_ahead']:.0%} faster. Not saved: that the boxes stay the same is not checked yet. To try it: set 'Copy to the GPU ahead' to On "
                   "for one rehearsal and compare its results with one without.")
    if big := next((r for r in rows if r.rate and r.trial.batch > by["now"].trial.batch), None):
        word = "faster" if v.gains[big.trial.id] > v.limit else "not clearly faster"
        out.append(f"Batch {big.trial.batch} fits: {big.gpu_mb} MB of GPU memory at most. It gives {big.rate:.1f} frames/s, batch {by['now'].trial.batch} gives {v.base:.1f}: {word}. {'Saved' if v.best.id == big.trial.id else 'Not saved'}. "
                   "A larger batch loses the ends of more recordings, which are evaluated a second time." + (" Rehearse with it once before a long night." if v.best.id == big.trial.id else ""))
    if "batch_1" in v.gains:
        now = by["now"].trial.batch
        out.append(f"Batch 1 gives {by['batch_1'].rate:.1f} frames/s, batch {now} gives {v.base:.1f}. {'Saved' if v.best.id == 'batch_1' else 'Not saved'}. Batch {now} also pays for the recordings that lose their end and are evaluated a second "
                   "time (the summary of a night lists them); batch 1 needs no second time. So batch 1 can be faster over a whole night even when it is a little slower here.")
    if v.gains.get("two", 0) > v.limit and (both := by["two"].rate):
        single = max(r.rate for r in rows if r.rate and r.trial.evaluators == 1 and not r.trial.cached)
        out.append(f"Two evaluators at once are {v.gains['two']:.0%} faster than now ({both / single - 1:+.0%} against the best single one). Overnight cannot do that yet.")
    return out


# ------------------------------------------------------------------------------------------------ before it starts
def other_evaluators(script: str, proc: Path = Path("/proc")) -> list[int]:
    """Processes that run the project's evaluator now; [] also where there is no /proc."""
    out = []
    for d in proc.iterdir() if proc.is_dir() else []:
        if d.name.isdigit():
            try:
                words = (d / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if b"--output_folder" in words and any(w.endswith(b"/" + Path(script).name.encode()) for w in words):
                out.append(int(d.name))
    return sorted(out)


def problems_of(n: Any) -> tuple[list[str], list[str]]:
    """(what is wrong, each with its fix; the recordings)"""
    s = n.s
    bad = []
    if not Path(s.data).is_dir() or not s.data:
        bad.append("the dataset folder is not there: choose Dataset folder (NIGHT_DATA)")
    if not s.checkpoints or not Path(s.checkpoints[0][1]).is_file():
        bad.append("the checkpoint is not there: choose Checkpoint (NIGHT_CHECKPOINT)")
    if not s.dataset_version.isdigit():
        bad.append("Dataset version (NIGHT_DATASET_VERSION) must be a number")
    if s.batch < 1:
        bad.append("Batch (NIGHT_BATCH) must be at least 1")
    script = s.evaluator or str(Path(s.reference) / OV.EVALUATE_REL)
    if not Path(script).is_file():
        bad.append(f"the model project was not found ({script}): set it in Settings > Paths & variables > Model project")
    if running := other_evaluators(script):
        bad.append(f"another evaluation is running (process {running[0]}): it would falsify every number. Wait for its end or stop it in Run Control, then start Tune again")
    if (free := OV.free_gb(str(n.work))) < FREE_GB:
        bad.append(f"only {free:.1f} GB are free for temporary files in {n.work.parent}, {FREE_GB:.0f} are needed: free some, or set TMPDIR to another folder")
    if bad:
        return bad, []
    ok, text = OV.eval_python_report(s, n)
    n.say(f"check model python: {text}", warn=not ok)
    if not ok:
        return ["the model python sees no GPU: choose Model Python in Settings > Paths & variables"], []
    hashes, why = OV.doctor_keys(s, n)
    if not hashes:
        return [f"the dataset has no recordings that can be used: {why or 'check Dataset name, version and Split'}"], []
    if len(hashes) < s.batch:
        return [f"the dataset has {len(hashes)} recordings, fewer than the batch of {s.batch}: choose a smaller Batch (NIGHT_BATCH)"], []
    count = max(s.batch, min(RECORDINGS, len(hashes)))
    hashes = hashes[:count - count % s.batch]
    why = OV.start_problem(n, hashes)
    return ([why] if why else []), hashes


# ------------------------------------------------------------------------------------------------ the tuning
def tune(n: Any, minutes: int) -> int:
    s, t0 = n.s, time.time()
    n.say(f"workbench version {OV.version_text()}")
    bad, hashes = problems_of(n)
    if OV.STOP.is_set():
        n.say("STATUS stopped before the first trial. Nothing was saved")
        return 130
    if bad:
        for x in bad:
            n.say("CHECK FAILED: " + x, warn=True)
        return 2
    used, util = OV.gpu_now()
    if used > GPU_BUSY_MB or (util or 0) >= 20:
        n.say(f"the GPU is used already ({used} MB, {util} % busy): end the other program, or the numbers are too low", warn=True)
    threads = os.cpu_count() or 1
    todo = trials_of(OV.loader_workers(s), s.batch, threads, s.lean)
    if any(x.startswith(OV.COPY_AHEAD + "=") for x in s.extra) or s.copy_ahead == "1":
        todo = [t for t in todo if not t.copy]
    todo = [t for t in todo if len(hashes) >= t.batch * t.evaluators]  # each evaluator needs a recording for every place of its batch
    n.say(f"listing the files of the dataset, at most {FORGET_S // 60} minutes")
    until = time.time() + FORGET_S
    listed = LM.files_of(s.data, s.reader_split, lambda end=until: not OV.STOP.is_set() and time.time() < end)
    if OV.STOP.is_set():
        n.say("STATUS stopped before the first trial. Nothing was saved")
        return 130
    files = listed or []
    disk = LM.disk_of(Path(files[0] if files else s.data))
    ram = LM.free_ram_gb()
    n.say(f"disk under the dataset: {disk.kind}; {len(files)} files; free memory {'not known' if ram is None else f'{ram:.0f} GB'}; {threads} processor threads")
    likely = max(3, len(todo) - 3)  # each result can make later trials unnecessary
    n.say(f"plan: at most {len(todo)} trials, likely about {likely}, with the same {len(hashes)} recordings; what the results have answered is left out. Each takes about {FIRST_GUESS_S // 60} minutes (a guess until the first is done) and at most "
          f"{TRIAL_LIMIT_S // 60}: likely {min(minutes, likely * FIRST_GUESS_S // 60)} minutes in all, never more than about {minutes} (NIGHT_TUNE_MINUTES)")
    rows: list[Row] = []
    skipped: list[Trial] = []
    answered: list[tuple[Trial, str]] = []
    dropped = listed is not None
    if not dropped:
        n.say("the dataset has too many files to list in time: they stay in the memory once read, so nothing can be said about the disk and later trials may look faster", warn=True)
    size: int | None = None

    def left() -> float:
        return t0 + minutes * 60 - time.time()

    n.debug(plan_lines(s, todo, len(hashes)))
    for i, t in enumerate(todo, 1):
        if OV.STOP.is_set():
            break
        if why := needless(t, rows):
            answered.append((t, why))
            n.say(f"left out: {t.label}: {why}")
            continue
        took = max((r.seconds for r in rows), default=0.0)  # a new trial takes as long as the longest so far
        reserve = (took if any(x.needed for x in todo[i:]) else 0.0) + (took if with_profiler() else 0.0) if not t.needed else 0.0  # and for the look inside: it says more than the last trials
        if left() < max(took + reserve, 1.0):
            skipped.append(t)
            continue
        if t.cached and (not rows or not dropped):
            continue  # nothing to compare it with
        n.say(f"STATUS trial {i} of {len(todo)}: {t.label}; at most {PT.seconds(left())} left for all")
        if not t.cached and dropped:
            until = time.time() + min(FORGET_S, left())
            size = LM.forget_files(files, lambda end=until: not OV.STOP.is_set() and time.time() < end)
            dropped = size is not None
            if OV.STOP.is_set():
                break
            if not dropped:
                n.say("the files of the dataset could not be taken out of the memory: later trials may look faster than they are", warn=True)
            elif not rows:
                n.say(f"the files of the split: {size / 1e9:.0f} GB")
        n.debug(trial_lines(s, i, t, todo[0]))
        row = run_trial(n, t, hashes, int(max(1, min(TRIAL_LIMIT_S, left()))), disk.device, rows[-1].rounds if t.cached else 0)
        rows.append(row)
        n.say(f"trial {i}: " + (f"{row.rate:.1f} frames/s, took {PT.seconds(row.seconds)}" if row.rate else f"no rate: {row.note}"), warn=not row.rate and row.note != "stopped")
        if row.rate:
            n.debug(result_lines(i, row))
        if t.id == "now" and not row.rate:
            break  # nothing to compare the others with: no hour of waiting for that

    def look(t: Trial, rate: float | None) -> tuple[dict[str, Any], str]:
        if not with_profiler():
            return {}, "off"
        if left() < max((r.seconds for r in rows), default=0.0):
            return {}, "time"
        end = time.time() + min(FORGET_S, left())
        memory = not dropped or LM.forget_files(files, lambda: not OV.STOP.is_set() and time.time() < end) is None
        n.say(f"STATUS profiling, the last step: which code takes the time ({t.label}); at most {PT.seconds(left())} left for all")
        return look_inside(n, t, hashes, int(max(1, min(TRIAL_LIMIT_S, left()))), disk.device, "memory" if memory else "disk", rate)

    return finish(n, rows, skipped, answered, threads, disk, dropped, size, look)


def finish(n: Any, rows: list[Row], skipped: list[Trial], answered: list[tuple[Trial, str]], threads: int, disk: LM.Disk, dropped: bool, size: int | None,
           look: Callable[[Trial, float | None], tuple[dict[str, Any], str]] | None = None) -> int:
    """The result in words and as a file, and what the next night uses."""
    s, stopped = n.s, OV.STOP.is_set()
    v = None if stopped else judge(rows)
    out = [f"TUNING of {s.config}, batch {s.batch}, {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if v:
        out += [f"WHAT HOLDS IT UP: {bottleneck(v, rows, threads)}.", disk_text(v, dropped), ""]
    out += [f"Disk under the dataset: {disk.kind}" + (f", {size / 1e9:.0f} GB in the split" if size is not None else ""), *table(rows, v.base if v else None),
            *([f"  Left out, no longer needed: {'; '.join(f'{t.label} ({why})' for t, why in answered)}."] if answered else []),
            *([f"  Not tried, the time was not enough: {', '.join(t.label for t in skipped)}. More time: NIGHT_TUNE_MINUTES"] if skipped else []), ""]
    code = 130 if stopped else 0 if v else 1
    if v:
        better = v.best.id != "now"
        file = NT.save(NT.Tuning(time.strftime("%Y-%m-%d"), v.best.workers, v.best.batch, v.disk is not None and v.disk > v.limit), NT.key_of(s.config, s.data))
        out += [f"FASTEST: {v.best.label}, {v.gains[v.best.id]:.0%} faster than now." if better else "FASTEST: as now. No other number of loader processes and no other batch was clearly faster.",
                f"The two trials 'as now' differ by {v.noise:.0%}: only a gain above {v.limit:.0%} counts.",
                f"SAVED as the default of the nights: batch {v.best.batch}, {v.best.workers} loader processes, for this machine, config and dataset ({file}). Every new night and rehearsal uses them while Batch and "
                "Loader processes are on Automatic. A night that goes on keeps its batch.",
                *advice(v, rows)]
        row = next(r for r in rows if r.trial.id == v.best.id)
        try:
            OV.note_speed(n, NT.Speed("tune", time.strftime("%Y-%m-%d"), OV.version_text(), round((row.rate or v.base) if better else v.base, 1), v.best.batch, v.best.workers, row.of("gpu_pct"), row.startup_s,
                                      Path(os.environ.get("RUN_DIR", "")).name))
        except OSError as exc:  # the settings are saved, only the table misses a line
            n.say(f"the speed was not noted: {exc}", warn=True)
    elif stopped:
        out += ["STOPPED: nothing was saved, the settings stay as they were."]
    else:
        out += ["NO RESULT: the setting of now was not measured twice, so nothing can be compared. Nothing was saved. "
                "The reasons are in the table: correct them, or give it more time (NIGHT_TUNE_MINUTES), then start Tune again."]
    out += ["", "WHAT THIS DOES NOT SAY",
            "  The rate is that of the predictions only. Start-ups, writing and recordings evaluated a second time come on top in a night.",
            "  With a batch above 1, more loader processes lose the ends of more recordings; the night evaluates these again.",
            "  One measurement of a few recordings: other recordings, or other programs beside it, can change the order.", ""]
    text = "\n".join(out)
    if run_dir := os.environ.get("RUN_DIR"):
        folder = Path(run_dir) / "report"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tuning.txt").write_text(text, encoding="utf-8")
        (folder / "tuning.json").write_text(json.dumps({"schema": "gtwb.tuning_result/1", "disk": disk.kind, "threads": threads, "rows": [asdict(r) for r in rows],
                                                        "skipped": [t.id for t in skipped], "answered": {t.id: why for t, why in answered}, "verdict": asdict(v) if v else None}, indent=1), encoding="utf-8")
    OV.show(text)
    if not stopped and look is not None and any(r.rate for r in rows):  # the result is saved: whatever happens now does not touch it
        performance(n, rows, v, threads, look)
    n.say("STATUS " + ("tuning stopped" if stopped else "tuning finished" if v else "tuning ended without a result"))
    return code


def performance(n: Any, rows: list[Row], v: Verdict | None, threads: int, look: Callable[[Trial, float | None], tuple[dict[str, Any], str]]) -> None:
    """The look inside and the report for the page "Performance"."""
    s = n.s
    t = v.best if v else rows[0].trial
    rate = v.base if v and t.id == "now" else next((r.rate for r in rows if r.trial.id == t.id), None)
    try:
        inside, why = look(t, rate)
        if why:
            n.say("no look inside: " + {"time": "the time was not enough (NIGHT_TUNE_MINUTES)", "off": "the run time profiler is off (NIGHT_TUNE_LOOK)"}.get(why, why))
        settings = {"config": s.config, "batch": t.batch, "workers": t.workers, "lean": s.lean, "chunk": s.chunk, "threads": threads}
        d = PF.document("tune", OV.version_text(), settings, inside=inside, trials=PF.trials_of([asdict(r) for r in rows], asdict(v) if v else None),
                        said=f"The limit: {bottleneck(v, rows, threads)}." if v else "", left_out=why)
        said = d["answer"]["sentence"]
        n.say(f"PERFORMANCE: {said}" + (" The page Performance shows it" if PF.save(d, os.environ.get("RUN_DIR", "")) else " (no page: not started from Run Control)"))
    except Exception as exc:  # the tuning is saved, only the picture is missing
        n.say(f"no performance report: {type(exc).__name__}: {exc}")


def main() -> int:
    OV.utf8_output()
    s = OV.settings_from_env(False)
    minutes = OV._int("NIGHT_TUNE_MINUTES", 90)
    if minutes < 1:
        raise SystemExit("NIGHT_TUNE_MINUTES must be at least 1")

    def handler(_signum: int, _frame: Any) -> None:
        OV.STOP.set()  # every ``run_proc`` sees it within a moment and ends its evaluator with all loader processes

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    with tempfile.TemporaryDirectory(prefix="overnight_tune_", ignore_cleanup_errors=True) as tmp:
        n = OV.Night(replace(s, store="", base="", work=tmp, runs="", profiler=False))
        n.temporary = True
        try:
            return tune(n, minutes)
        except Exception as exc:  # no traceback that hides what was measured
            n.say(f"unexpected error: {type(exc).__name__}: {exc}. Nothing was saved", warn=True)
            return 3


if __name__ == "__main__":
    raise SystemExit(main())

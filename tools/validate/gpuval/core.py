"""Stage machinery: checks, statuses, time-boxing, failure isolation, Ctrl-C (stdlib, unit-tested with fakes).

A *stage* is a function ``fn(sc: StageCtx) -> None`` that records *checks* (``sc.check``) and *numbers*
(``sc.number``). The runner

- skips a stage whose requirements are missing (``needs``: torch, cuda, checkpoint, data, ...) with the reason;
- in ``--dry-run`` runs only stages marked ``dry_ok`` and records the plan (what would run) of the others;
- runs each stage in a worker thread joined with the stage's time box: on time-out every child process of the stage
  is killed, a FAIL check ``timeout`` is recorded and the next stage starts (the thread's later calls are ignored);
- turns an exception in a stage into a FAIL check ``stage_error`` with the traceback (failure isolation);
- on Ctrl-C kills the children, marks the running stage INTERRUPTED and the rest NOT_RUN, then still runs the
  ``final`` stages (integrity after) under a short time box and writes the report;
- calls ``on_progress`` after every stage (the report is rewritten, so a crash leaves a partial report).
"""
from __future__ import annotations

import contextlib
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from . import proc

PASS, FAIL, WARN, SKIP, MANUAL, INFO = "PASS", "FAIL", "WARN", "SKIP", "MANUAL", "INFO"
INTERRUPTED, NOT_RUN = "INTERRUPTED", "NOT_RUN"
CHECK_STATUSES = (PASS, FAIL, WARN, SKIP, MANUAL, INFO)
SEVERITY = {FAIL: 5, INTERRUPTED: 4, WARN: 3, PASS: 2, INFO: 2, MANUAL: 1, SKIP: 0, NOT_RUN: 0}


@dataclass
class Check:
    id: str
    title: str
    status: str
    value: Any = None
    criterion: str = ""
    detail: str = ""
    blocks_pilot: bool = False
    data: Any = None


@dataclass
class StageResult:
    id: str
    title: str
    status: str = NOT_RUN
    reason: str = ""
    started: str | None = None
    duration_s: float = 0.0
    budget_s: float = 0.0
    checks: list[Check] = field(default_factory=list)
    numbers: dict[str, Any] = field(default_factory=dict)
    plan: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    processes: list[dict] = field(default_factory=list)
    excerpt: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def blocking_failures(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL and c.blocks_pilot]


def aggregate(checks: Iterable[Check]) -> str:
    """Stage status from its checks: FAIL > WARN > PASS/INFO; only MANUAL/SKIP -> MANUAL / SKIP."""
    sts = [c.status for c in checks]
    if not sts:
        return SKIP
    if FAIL in sts:
        return FAIL
    if WARN in sts:
        return WARN
    if PASS in sts or INFO in sts:
        return PASS
    if MANUAL in sts:
        return MANUAL
    return SKIP


@dataclass
class Stage:
    id: str
    title: str
    fn: Callable[[StageCtx], None]
    budget_min: float                       # full run, A6000 estimate x ~2 safety margin
    quick_budget_min: float | None = None   # --quick
    needs: tuple[str, ...] = ()             # capability names, see Runner.missing
    dry_ok: bool = False                    # runs (its non-torch part) in --dry-run
    plan: Callable[[Runner], list[str]] | None = None
    final: bool = False                     # runs after Ctrl-C / budget exhaustion too (integrity after)
    estimate_min: float = 0.0               # expected duration on the A6000 (runbook, report)
    quick_estimate_min: float | None = None
    describe: str = ""                      # what it checks (report / --list)


def step_purpose(name: str) -> str:
    """One line on what a child step does and whether it reads the data again (each step is its own process)."""
    n = name.lower()
    if n.startswith("s1_data") or n.startswith("data"):
        return "data check: Loomy loads the frames (frame spacing, ego motion, label cap); reads the frames"
    if n.startswith("equiv_"):
        return ("equivalence: the same frames twice in one process, hooks off vs on, outputs must be identical; "
                "reads the frames again (own process)")
    if n.startswith("capture_"):
        return f"capture: model + hooks write the bundle '{name[len('capture_'):]}'; reads the frames again (own process)"
    if n.startswith("report_"):
        return "bundle checks on the capture just written; no data reading"
    if "integrity" in n:
        return "integrity: reference checkout and checkpoint unchanged; no data reading"
    if n.startswith(("probe", "check_lidar", "f58")):
        return "probe of the model / data setup; reads a few frames"
    if n.startswith("live"):
        return "live model server check"
    return "child step"


class StageCtx:
    """The handle a stage function works with. Calls after the stage was closed (time-out) are ignored."""

    def __init__(self, runner: Runner, stage: Stage, result: StageResult, budget_s: float) -> None:
        self.runner = runner
        self.stage = stage
        self.result = result
        self.t0 = time.monotonic()
        self.deadline = self.t0 + budget_s
        self.closed = threading.Event()
        self._lock = threading.Lock()
        self._step = 0

    # ---- recording ----------------------------------------------------------------------------------------------
    def check(self, id: str, title: str, status: str, value: Any = None, criterion: str = "", detail: str = "",
              blocks: bool = False, data: Any = None) -> Check:
        if status not in CHECK_STATUSES:
            raise ValueError(f"unknown check status {status!r}")
        c = Check(id, title, status, value, criterion, str(detail)[:4000], blocks, data)
        with self._lock:
            if not self.closed.is_set():
                self.result.checks.append(c)
        return c

    def ok(self, id: str, title: str, cond: bool | None, *, value: Any = None, criterion: str = "", detail: str = "",
           blocks: bool = False, fail_status: str = FAIL, data: Any = None) -> bool:
        """PASS if ``cond`` else ``fail_status``; ``cond is None`` -> SKIP (could not be evaluated)."""
        st = SKIP if cond is None else PASS if cond else fail_status
        self.check(id, title, st, value, criterion, detail, blocks and st == FAIL, data)
        return bool(cond)

    def number(self, key: str, value: Any) -> None:
        with self._lock:
            if not self.closed.is_set():
                self.result.numbers[key] = value

    def log(self, msg: str) -> None:
        self.runner.log(f"[{self.stage.id}] {msg}")

    def excerpt(self, text: str) -> None:
        with self._lock:
            if not self.closed.is_set() and text:
                self.result.excerpt = (self.result.excerpt + "\n" + text).strip()[-6000:]

    # ---- time box -----------------------------------------------------------------------------------------------
    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def cancelled(self) -> bool:
        return self.closed.is_set() or self.runner.interrupted.is_set()

    # ---- children -----------------------------------------------------------------------------------------------
    def run(self, name: str, cmd: list[str], *, timeout_s: float | None = None, cwd: str | None = None,
            env: dict[str, str] | None = None, watch: Any = None) -> proc.ProcResult:
        """Run a child under the stage's remaining time (or ``timeout_s`` if smaller); log in <out>/logs."""
        t = self.remaining() if timeout_s is None else min(timeout_s, self.remaining())
        log_path = self.runner.log_path(f"{self.stage.id}_{name}")
        with self._lock:
            if log_path not in self.result.logs:
                self.result.logs.append(log_path)
        if self.cancelled() or t <= 0:
            return proc.ProcResult(list(cmd), None, 0.0, log_path, timed_out=t <= 0, interrupted=self.cancelled(),
                                   error="stage time box exhausted" if t <= 0 else "cancelled")
        self._step += 1
        self.log(f"▶ step {self._step}: {name} - {step_purpose(name)}")    # orientation line (coloured in logs)
        self.log(f"run {name}: {' '.join(str(c) for c in cmd)} (time box {t:.0f} s)")
        # the child's own progress lines ("[capture ...] frame 12: seq/idx ...") also go to the main log, so a long
        # capture shows which sequence and frame it is on (the full child output stays in <out>/logs)
        tail = proc.ProgressTail(log_path, lambda line: self.log(f"  {name} | {line}"))

        def _watch(p: Any) -> None:
            tail.poll()
            if watch is not None:
                watch(p)

        r = self.runner.runner_fn(list(cmd), log_path=log_path, timeout_s=t, cwd=cwd,
                                  env=env if env is not None else self.runner.child_env(),
                                  registry=self.runner.registry, watch=_watch, cancelled=self.cancelled)
        tail.poll()
        with self._lock:
            if not self.closed.is_set():
                self.result.processes.append({"name": name, **r.summary()})
        if not r.ok:
            self.excerpt(f"--- {name} (rc={r.returncode}{', timed out' if r.timed_out else ''}) ---\n{r.tail(30)}")
        return r


class Runner:
    """Holds the run configuration and executes stages. ``settings`` is the parsed CLI namespace (or a fake)."""

    def __init__(self, settings: Any, *, out_dir: str, caps: dict[str, Any] | None = None,
                 runner_fn: Callable[..., proc.ProcResult] = proc.run, child_env: Callable[[], dict] | None = None,
                 on_progress: Callable[[Runner], None] | None = None, echo: Callable[[str], None] | None = print,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.s = settings
        self.out_dir = out_dir
        self.caps: dict[str, Any] = dict(caps or {})
        self.shared: dict[str, Any] = {}            # cross-stage results (bundle paths, measured values, ...)
        self.results: list[StageResult] = []
        self.registry = proc.ProcRegistry()
        self.runner_fn = runner_fn
        self._child_env = child_env
        self.on_progress = on_progress
        self.echo = echo
        self.clock = clock
        self.interrupted = threading.Event()
        self.started_wall = time.time()
        self.t0 = clock()
        self.log_lines: list[str] = []
        self.budget_s = float(getattr(settings, "budget_minutes", 0) or 0) * 60.0
        self.grace_s = 10.0       # after a time-out / Ctrl-C: how long the stage thread may take to notice

    # ---- helpers ------------------------------------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        self.log_lines.append(line)
        if self.echo:
            self.echo(line)

    def log_path(self, name: str) -> str:
        import os
        import re

        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        return os.path.join(self.out_dir, "logs", f"{safe}.log")

    def child_env(self) -> dict[str, str]:
        import os

        return self._child_env() if self._child_env else dict(os.environ)

    @property
    def dry_run(self) -> bool:
        return bool(getattr(self.s, "dry_run", False))

    @property
    def quick(self) -> bool:
        return bool(getattr(self.s, "quick", False))

    def missing(self, needs: Iterable[str]) -> list[str]:
        """Requirement names whose capability is falsy (``caps[name]``); unknown names count as missing."""
        return [n for n in needs if not self.caps.get(n)]

    def stage_budget_s(self, st: Stage) -> float:
        m = st.quick_budget_min if (self.quick and st.quick_budget_min is not None) else st.budget_min
        b = float(m) * 60.0
        if self.budget_s > 0 and not st.final:
            b = min(b, max(0.0, self.budget_s - (self.clock() - self.t0)))
        return b

    def budget_left(self) -> float | None:
        return None if self.budget_s <= 0 else self.budget_s - (self.clock() - self.t0)

    # ---- execution ----------------------------------------------------------------------------------------------
    def run_all(self, stages: list[Stage], selected: set[str] | None = None) -> list[StageResult]:
        regular = [s for s in stages if not s.final]
        finals = [s for s in stages if s.final]
        try:
            for st in regular:
                if self.interrupted.is_set():
                    self.results.append(StageResult(st.id, st.title, NOT_RUN, "interrupted (Ctrl-C) before start"))
                    continue
                self.results.append(self.run_stage(st, selected))
                self._progress()
        except KeyboardInterrupt:
            self.interrupted.set()
            self.registry.kill_all()
            done = {r.id for r in self.results}
            for st in regular:
                if st.id not in done:
                    self.results.append(StageResult(st.id, st.title, NOT_RUN, "interrupted (Ctrl-C) before start"))
            self.log("Ctrl-C: children stopped; running the final checks and writing a partial report")
        for st in finals:
            try:
                self.results.append(self.run_stage(st, None, final=True))
            except KeyboardInterrupt:
                self.registry.kill_all()
                self.results.append(StageResult(st.id, st.title, INTERRUPTED, "second Ctrl-C during the final checks"))
            self._progress()
        return self.results

    def _progress(self) -> None:
        if self.on_progress:
            with contextlib.suppress(Exception):
                self.on_progress(self)

    def run_stage(self, st: Stage, selected: set[str] | None, final: bool = False) -> StageResult:
        res = StageResult(st.id, st.title)
        if st.plan is not None:
            try:
                res.plan = list(st.plan(self))
            except Exception as e:
                res.plan = [f"(plan unavailable: {type(e).__name__}: {e})"]
        if selected is not None and st.id not in selected:
            res.status, res.reason = SKIP, "not selected (--stages / --skip)"
            return res
        if self.dry_run and not st.dry_ok:
            miss = self.missing(st.needs)
            res.status = SKIP
            res.reason = "dry-run" + (f"; here also missing: {', '.join(miss)}" if miss else "; would run")
            return res
        miss = [] if self.dry_run else self.missing(st.needs)
        if miss:
            res.status, res.reason = SKIP, "missing: " + ", ".join(f"{m} ({self.caps.get(m + '_why', 'not available')})"
                                                                     for m in miss)
            return res
        budget = self.stage_budget_s(st)
        if budget <= 0:
            res.status, res.reason = SKIP, "--budget-minutes exhausted before this stage"
            return res
        if final and self.interrupted.is_set():
            budget = min(budget, 600.0)
        res.budget_s = round(budget, 1)
        res.started = time.strftime("%Y-%m-%dT%H:%M:%S")
        sc = StageCtx(self, st, res, budget)
        self.log(f"=== {st.id} {st.title} (time box {budget / 60:.1f} min)")
        err: list[BaseException] = []

        def body() -> None:
            try:
                st.fn(sc)
            except BaseException as e:  # failure isolation: the stage fails, the run goes on
                err.append(e)
                sc.check("stage_error", "stage raised an exception", FAIL, f"{type(e).__name__}: {e}",
                         detail=traceback.format_exc()[-3000:], blocks=True)

        t = threading.Thread(target=body, name=f"stage-{st.id}", daemon=True)
        timed_out = False
        try:
            t.start()
            while t.is_alive():
                t.join(timeout=0.25)
                if t.is_alive() and time.monotonic() > sc.deadline:
                    timed_out = True
                    break
        except KeyboardInterrupt:
            self.interrupted.set()
            self.registry.kill_all()
            with contextlib.suppress(KeyboardInterrupt):
                t.join(timeout=self.grace_s)
            with sc._lock:
                sc.closed.set()
            res.duration_s = round(time.monotonic() - sc.t0, 1)
            res.status, res.reason = INTERRUPTED, "Ctrl-C (children stopped)"
            self.log(f"=== {st.id} -> INTERRUPTED")
            return res
        if timed_out:
            sc.check("timeout", "stage finished within its time box", FAIL, f"> {budget:.0f} s",
                     "time box (see --budget-minutes / --quick)", blocks=False)
            self.registry.kill_all()
            t.join(timeout=self.grace_s)
        with sc._lock:
            sc.closed.set()
        res.duration_s = round(time.monotonic() - sc.t0, 1)
        res.status = aggregate(res.checks)
        if timed_out:
            res.reason = f"time box {budget:.0f} s exceeded; children killed"
        elif res.status in (SKIP, MANUAL) and not res.reason and res.checks:
            c = res.checks[0]
            res.reason = f"{c.title}: {c.detail or c.value or c.status}"[:300]
        self.log(f"=== {st.id} -> {res.status} in {res.duration_s:.0f} s")
        return res

"""Job model and manager of the background job layer (W32 item 3); see the package docstring for the contract.

A job computes one :class:`Spec` (kind, run, params) in a daemon thread:

1. wait for a runner slot (``jobs.concurrent``; state ``queued``),
2. load the finished chunks of earlier attempts (derived tier, or the kind's own RAM / disk caches) unless ``force``,
3. compute the missing units in batches of ``Spec.workers()`` units (each batch runs on the process pool through
   ``parallel.map_units`` when the kind is CPU-bound and more than one worker is configured), every batch under a
   guard background-job token (deadline ``jobs.chunk_deadline_s``, ``guard.pace`` pauses it under memory pressure,
   ``cancel`` stops it at the next checkpoint), and persist each finished chunk synchronously (a restart resumes),
4. merge the chunks, persist the result (content key = input hash + params + code version, ``resources/persist.py``)
   and keep it in a small registered RAM LRU (``jobs.results``).

Requests call :meth:`JobManager.serve`: RAM -> disk -> join or start the job, wait at most ``wait_s`` and return the
value, or the running job (the HTTP layer answers 202 with :meth:`Job.public`).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..api.errors import BadRequest, StoreError
from ..resources import persist as PS
from ..resources.registry import MappingCache

STATES = ("queued", "running", "done", "failed", "cancelled")
FINAL = ("done", "failed", "cancelled")
KEEP_JOBS = 64              # finished job records kept for status polls
MAX_RESULTS = 16            # results kept in RAM (the disk tier keeps them all, within its quota)
FORCE_REUSE_S = 60.0
QUEUE_TIMEOUT_S = 3600.0    # a queued job waits at most this long for a runner slot        # a forced request repeated within this time after its job finished reuses the result
OWNER = "backend/gtdebug_backend/jobs (background jobs of sequence-wide results, W32)"
SETTINGS: list[dict] = [   # W25 declarations (settings/registry.py DECLARING_MODULES)
    {"key": "jobs.wait_s", "type": "float", "default": 2.0, "min": 0.0, "max": 600.0, "unit": "s", "group": "server",
     "label": "Job answer wait", "description": "How long a request for a sequence-wide result (summary, tracks, FP "
     "signatures / clusters, studies) waits for its background job before it answers 202 with the job's progress "
     "(a request's wait= overrides it).", "owner": OWNER},
    {"key": "jobs.max_wait_s", "type": "float", "default": 600.0, "min": 0.0, "max": 3600.0, "unit": "s",
     "group": "server", "label": "Job wait limit", "description": "Upper bound of a request's wait= (also bounded by "
     "the request's guard deadline).", "owner": OWNER},
    {"key": "jobs.concurrent", "type": "int", "default": 2, "min": 1, "max": 32, "group": "server",
     "label": "Background jobs", "description": "Background jobs computed at once (others queue).", "owner": OWNER},
    {"key": "jobs.chunk_frames", "type": "int", "default": 120, "min": 1, "max": 100000, "unit": "frames",
     "group": "server", "label": "Job chunk size", "description": "Frames per chunk of a sequence-wide job: the unit "
     "of progress, of the process pool and of resuming after a restart.", "owner": OWNER},
    {"key": "jobs.queue_timeout_s", "type": "float", "default": 3600.0, "min": 1.0, "max": 86400.0, "unit": "s",
     "group": "server", "label": "Job queue limit", "description": "How long a queued job waits for a free job slot "
     "before it fails (the same request later starts it again).", "owner": OWNER},
    {"key": "jobs.chunk_deadline_s", "type": "float", "default": 900.0, "min": 1.0, "max": 86400.0, "unit": "s",
     "group": "server", "label": "Job chunk deadline", "description": "Deadline of one batch of chunks (guard); a "
     "batch over it fails the job (finished chunks stay persisted).", "owner": OWNER},
]
P_CHUNKS = PS.producer("jobs.chunks", "1", ("gtdebug_backend.jobs.core",), ram_caches=(),
                       description="finished chunks of background jobs (a restarted job resumes from them)")


def _setting(key: str, default: Any) -> Any:
    try:
        from ..settings.registry import get
        v = get(key, default)
        return default if v is None else v
    except Exception:
        return default


CHUNK_FRAMES = 120
RUN_SIG_TTL_S = 10.0


def dir_signature(path: str) -> list:
    """(file count, total size, max mtime) over a directory tree (cheap content proxy)."""
    n = size = 0
    mt = 0.0
    if not os.path.isdir(path):
        return [0, 0, 0]
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            n += 1
            size += st.st_size
            mt = max(mt, st.st_mtime)
    return [n, size, round(mt, 3)]


def walk_run_signature(run: Any) -> dict:
    """The content signature of a run bundle (manifest hash + frame / tensor tree proxies); a walk over the bundle files.
    ``studies.runner.run_signature`` is this function. Kinds use the memoised :func:`run_signature`."""
    if getattr(run, "virtual", False):
        raise BadRequest("this run is read from the original data and holds no predictions; the analyses over a whole run need a "
                         "run bundle. Open it in the Sensor Player.")
    with open(os.path.join(run.path, "manifest.json"), "rb") as f:
        msha = hashlib.sha256(f.read()).hexdigest()
    return {"run": run.key, "manifest_sha256": msha, "frames": dir_signature(os.path.join(run.path, "frames")),
            "tensors": dir_signature(os.path.join(run.path, "tensors"))}


_sig_memo: dict[str, tuple[float, dict]] = {}
_sig_lock = threading.Lock()


def run_signature(run: Any) -> dict:
    """:func:`walk_run_signature`, memoised RUN_SIG_TTL_S per bundle: one request computes it once even when several
    kinds need it, and status polls never walk the bundle."""
    now = time.monotonic()
    with _sig_lock:
        hit = _sig_memo.get(run.path)
        if hit is not None and now - hit[0] < RUN_SIG_TTL_S:
            return hit[1]
    sig = walk_run_signature(run)
    with _sig_lock:
        if len(_sig_memo) > 64:
            _sig_memo.clear()
        _sig_memo[run.path] = (now, sig)
    return sig


def chunk_frames() -> int:
    """Frames per chunk of the frame-based kinds (setting ``jobs.chunk_frames``)."""
    try:
        return max(1, int(_setting("jobs.chunk_frames", CHUNK_FRAMES)))
    except (TypeError, ValueError):
        return CHUNK_FRAMES


class JobFailed(StoreError):
    status = 500
    code = "job_failed"


@dataclass(frozen=True)
class Unit:
    """One chunk of a job: ``id`` unique within the job, ``seq`` the sequence it belongs to (progress), ``frames``
    the frame indices of the chunk (None = the whole unit is not frame based, e.g. one study)."""
    id: str
    seq: str | None = None
    frames: tuple[int, ...] | None = None


def frame_units(run: Any, size: int | None = None) -> list[Unit]:
    """Every sequence of the run in chunks of at most ``size`` frames (run order); unit id ``<seq>#<first frame>``."""
    n = size or chunk_frames()
    out = []
    for seq, idxs in run.seq_frames.items():
        for i in range(0, len(idxs), n):
            fr = tuple(int(x) for x in idxs[i:i + n])
            out.append(Unit(f"{seq}#{fr[0]}", seq, fr))
    return out


class Spec:
    """What one job computes. Kinds (jobs/registry.py collects them) set the fields and override ``compute`` / ``merge``.

    ``key`` is the content key of the result under ``producer``; jobs with the same key are the same job."""

    kind = "job"
    persist_chunks = True       # False for single-unit kinds (the result is the only object worth keeping)

    def __init__(self, run: Any, producer: PS.Producer, key: str, units: Sequence[Unit], params: dict | None = None,
                 runs: Sequence[str] = ()) -> None:
        self.run = run
        self.producer = producer
        self.key = key
        self.units = list(units)
        self.params = dict(params or {})
        self.runs = tuple(r for r in (runs or ([run.key] if run is not None else [])) if r)
        self.t_start = time.perf_counter()

    # ---------------------------------------------------------------- chunks
    def chunk_key(self, unit: Unit) -> tuple[str, str]:
        return P_CHUNKS.name, PS.content_key(P_CHUNKS, [self.kind, self.key, unit.id, list(unit.frames or ())])

    def load_chunk(self, unit: Unit, tier: Any) -> tuple[Any, str] | None:
        """(value, "ram" | "disk") of a finished chunk, or None."""
        if tier is None or not self.persist_chunks:
            return None
        name, key = self.chunk_key(unit)
        v = tier.get_json(name, key)
        return None if v is PS.MISS else (v, "disk")

    def persist_chunk(self, value: Any) -> bool:
        return True

    def persist_result(self, value: Any) -> bool:
        """False keeps the merged result out of the persistent tier (it stays in RAM for this process): a result that
        contains per-unit errors must be recomputed later, not served from disk for ever."""
        return True

    # ---------------------------------------------------------------- compute
    def workers(self) -> int:
        """Units per batch (= process-pool workers for CPU-bound kinds; 1 = serial in the job thread)."""
        return 1

    def compute(self, units: list[Unit]) -> list[Any]:   # pragma: no cover - abstract
        raise NotImplementedError

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        """The result from every unit's value (``values[unit.id]``, in ``self.units`` order)."""
        return [values[u.id] for u in self.units]

    # ---------------------------------------------------------------- integration with the existing caches
    def peek(self) -> Any:
        """The result from the kind's own RAM cache (no computation), or ``PS.MISS``."""
        return PS.MISS

    def seed(self, value: Any) -> None:
        """Hand a finished / loaded result to the kind's own RAM cache."""

    def describe(self) -> dict:
        return {"kind": self.kind, "run": self.run.key if self.run is not None else None, "params": self.params}


class Job:
    def __init__(self, spec: Spec, force: bool = False, clock: Callable[[], float] = time.monotonic) -> None:
        self.spec = spec
        self.id = spec.key[:20]
        self.kind = spec.kind
        self.force = force
        self.clock = clock
        self.state = "queued"
        self.created = clock()
        self.created_at = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.total = len(spec.units)
        self.done_ids: set[str] = set()
        self.resumed = 0
        self.computed = 0
        self.error: str | None = None
        self.traceback: str | None = None
        self.cancel_reason: str | None = None
        self.token: Any = None
        self.event = threading.Event()
        self.thread: threading.Thread | None = None
        seqs: dict[str, int] = {}
        for u in spec.units:
            if u.seq is not None:
                seqs[u.seq] = seqs.get(u.seq, 0) + 1
        self._seq_units = seqs

    @property
    def done(self) -> int:
        return len(self.done_ids)

    def cancel(self, reason: str = "cancelled by the user") -> None:
        if self.state in FINAL:
            return
        self.cancel_reason = self.cancel_reason or reason
        tok = self.token
        if tok is not None:
            tok.cancel(self.cancel_reason)

    def _seq_done(self) -> int:
        per: dict[str, int] = {}
        for u in self.spec.units:
            if u.seq is not None and u.id in self.done_ids:
                per[u.seq] = per.get(u.seq, 0) + 1
        return sum(1 for s, n in self._seq_units.items() if per.get(s, 0) >= n)

    def public(self) -> dict:
        now = self.clock()
        run_s = (self.finished or now) - self.started if self.started is not None else 0.0
        eta = None
        left = self.total - self.done
        if self.state == "running" and self.computed > 0 and left > 0:
            eta = round(run_s / self.computed * left, 1)
        return {"id": self.id, "kind": self.kind, **self.spec.describe(), "state": self.state, "force": self.force,
                "progress": {"done": self.done, "total": self.total, "unit": "chunks",
                             "fraction": round(self.done / self.total, 4) if self.total else (1.0 if self.state == "done" else 0.0),
                             "sequences_done": self._seq_done(), "sequences_total": len(self._seq_units),
                             "resumed": self.resumed, "computed": self.computed,
                             "paused": (self.token.progress.get("paused") if self.token is not None else None)},
                "created_at": self.created_at, "elapsed_s": round(now - self.created, 2),
                "running_s": round(run_s, 2), "eta_s": eta, "error": self.error, "cancel_reason": self.cancel_reason,
                "status_url": f"/api/x/jobs/{self.id}", "cancel_url": f"/api/x/jobs/{self.id}/cancel"}


@dataclass
class Outcome:
    done: bool
    value: Any = None
    tier: str | None = None      # ram | disk | job (computed by a job during this request's wait)
    job: Job | None = None


class _Cancelled(Exception):
    pass


class JobManager:
    def __init__(self, concurrent: int | None = None, clock: Callable[[], float] = time.monotonic,
                 register: bool = True) -> None:
        self._concurrent = concurrent
        self.clock = clock
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self.jobs: OrderedDict[str, Job] = OrderedDict()     # id -> job (active and the last KEEP_JOBS finished)
        self.active: dict[str, Job] = {}                     # result key -> running / queued job
        self.results: OrderedDict[str, Any] = OrderedDict()  # result key -> value
        self.reg = MappingCache("jobs.results", self.results, max_items=MAX_RESULTS, lock=self._lock,
                                register=register)
        self.running = 0
        self.stats = {"started": 0, "joined": 0, "done": 0, "failed": 0, "cancelled": 0, "ram_hits": 0,
                      "disk_hits": 0, "chunks_resumed": 0, "chunks_computed": 0}

    # ---------------------------------------------------------------- configuration
    def concurrency(self) -> int:
        if self._concurrent is not None:
            return max(1, int(self._concurrent))
        try:
            return max(1, int(_setting("jobs.concurrent", 2)))
        except (TypeError, ValueError):
            return 2

    @staticmethod
    def chunk_deadline_s() -> float:
        try:
            return max(1.0, float(_setting("jobs.chunk_deadline_s", 900.0)))
        except (TypeError, ValueError):
            return 900.0

    # ---------------------------------------------------------------- results
    def _remember(self, key: str, value: Any) -> None:
        with self._lock:
            self.results[key] = value
            self.results.move_to_end(key)
            while len(self.results) > MAX_RESULTS:
                self.results.popitem(last=False)
        self.reg.added(key)

    def forget(self, key: str) -> None:
        with self._lock:
            self.results.pop(key, None)

    def lookup(self, spec: Spec) -> tuple[Any, str] | None:
        """(value, "ram" | "disk") of a finished result, or None (never computes)."""
        with self._lock:
            if spec.key in self.results:
                self.results.move_to_end(spec.key)
                v = self.results[spec.key]
                hit = True
            else:
                hit, v = False, None
        if hit:
            self.reg.touch(True)
            self.stats["ram_hits"] += 1
            PS.ram_hit(self.reg.name)
            return v, "ram"
        v = spec.peek()
        if v is not PS.MISS:
            self.stats["ram_hits"] += 1
            return v, "ram"
        self.reg.touch(False)
        t = PS.tier()
        if t is not None:
            v = t.get_json(spec.producer, spec.key)
            if v is not PS.MISS:
                self.stats["disk_hits"] += 1
                self._remember(spec.key, v)
                spec.seed(v)
                return v, "disk"
        return None

    # ---------------------------------------------------------------- jobs
    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        with self._lock:
            jobs = list(self.jobs.values())
        return [j.public() for j in reversed(jobs)]

    def cancel(self, job_id: str, reason: str = "cancelled by the user") -> Job | None:
        j = self.get(job_id)
        if j is not None:
            j.cancel(reason)
            with self._cv:
                self._cv.notify_all()
        return j

    def submit(self, spec: Spec, force: bool = False) -> Job:
        """The running / queued job of ``spec.key`` (joined), else a new one started in a daemon thread."""
        with self._lock:
            j = self.active.get(spec.key)
            if j is not None and j.cancel_reason is None:
                self.stats["joined"] += 1
                return j
            if force:
                self.results.pop(spec.key, None)
            j = Job(spec, force=force, clock=self.clock)
            self.active[spec.key] = j
            self.jobs.pop(j.id, None)
            self.jobs[j.id] = j
            self._prune()
            self.stats["started"] += 1
        j.thread = threading.Thread(target=self._run, args=(j,), name=f"job-{spec.kind}-{j.id[:8]}", daemon=True)
        j.thread.start()
        return j

    def _prune(self) -> None:
        done = [k for k, j in self.jobs.items() if j.state in FINAL]
        for k in done[:max(0, len(done) - KEEP_JOBS)]:
            self.jobs.pop(k, None)

    def serve(self, spec: Spec, wait_s: float = 0.0, force: bool = False,
              checkpoint: Callable[[], None] | None = None) -> Outcome:
        """RAM -> disk -> join / start the job and wait at most ``wait_s`` (``checkpoint``: the request's own guard
        check, called while waiting). A job that failed while this request waited raises :class:`JobFailed`."""
        if force:
            # a caller that repeats its forced request after polling the job must get that job's result, not a
            # new computation: a forced job of the same key that finished FORCE_REUSE_S ago or less counts as fresh
            prev = self.get(spec.key[:20])
            if prev is not None and prev.force and prev.state == "done" and prev.finished is not None and \
                    self.clock() - prev.finished <= FORCE_REUSE_S:
                force = False
        if not force:
            got = self.lookup(spec)
            if got is not None:
                return Outcome(True, got[0], got[1], None)
        j = self.submit(spec, force)
        end = self.clock() + max(0.0, float(wait_s))
        while not j.event.is_set():
            left = end - self.clock()
            if left <= 0:
                break
            j.event.wait(min(0.1, left))
            if checkpoint is not None:
                checkpoint()
        if j.state == "done":
            got = self.lookup(spec)
            if got is not None:
                return Outcome(True, got[0], "job", j)
        if j.state == "failed":
            raise JobFailed(f"{spec.kind} job {j.id} failed: {j.error}", j.public())
        return Outcome(False, None, None, j)

    def wait(self, job: Job, timeout: float) -> bool:
        """Tests / tools: wait until the job is final."""
        return job.event.wait(timeout)

    # ---------------------------------------------------------------- runner
    def _acquire(self, j: Job) -> None:
        """Wait for a runner slot, at most ``jobs.queue_timeout_s`` (bounded: the job then fails, retry later)."""
        limit = max(1.0, float(_setting("jobs.queue_timeout_s", QUEUE_TIMEOUT_S)))
        end = self.clock() + limit
        with self._cv:
            while self.running >= self.concurrency():
                if j.cancel_reason:
                    raise _Cancelled()
                if self.clock() >= end:
                    raise RuntimeError(f"no free job slot for {limit:g} s ({self.running} jobs running)")
                self._cv.wait(0.25)
            if j.cancel_reason:
                raise _Cancelled()
            self.running += 1

    def _release(self) -> None:
        with self._cv:
            self.running = max(0, self.running - 1)
            self._cv.notify_all()

    def _run(self, j: Job) -> None:
        from .. import guard as G
        from ..guard import DeadlineExceeded
        spec = j.spec
        acquired = False
        try:
            self._acquire(j)
            acquired = True
            j.state = "running"
            j.started = self.clock()
            spec.t_start = time.perf_counter()
            tier = PS.tier()
            values: dict[str, Any] = {}
            sources: dict[str, str] = {}
            if not j.force:
                for u in spec.units:
                    got = spec.load_chunk(u, tier)
                    if got is not None:
                        values[u.id], sources[u.id] = got
                        j.done_ids.add(u.id)
                j.resumed = len(values)
                self.stats["chunks_resumed"] += j.resumed
            todo = [u for u in spec.units if u.id not in values]
            step = max(1, int(spec.workers()))
            deadline = self.chunk_deadline_s()
            label = f"job {spec.kind} {spec.run.key if spec.run is not None else ''}".strip()
            for i in range(0, len(todo), step):
                batch = todo[i:i + step]
                if j.cancel_reason:
                    raise _Cancelled()
                with G.background_job("background", deadline, f"{label} {batch[0].id}") as tok:
                    j.token = tok
                    if j.cancel_reason:
                        tok.cancel(j.cancel_reason)
                    try:
                        res = spec.compute(batch)
                    finally:
                        j.token = None
                if len(res) != len(batch):
                    raise RuntimeError(f"{spec.kind}: compute returned {len(res)} values for {len(batch)} units")
                for u, v in zip(batch, res, strict=True):
                    values[u.id], sources[u.id] = v, "compute"
                    if tier is not None and spec.persist_chunks and spec.persist_chunk(v):
                        name, key = spec.chunk_key(u)
                        tier.write_now(name, key, "json", v, runs=spec.runs)
                    j.done_ids.add(u.id)
                    j.computed += 1
                    self.stats["chunks_computed"] += 1
            if j.cancel_reason:
                raise _Cancelled()
            with G.background_job("background", deadline, f"{label} merge") as tok:
                j.token = tok
                try:
                    result = spec.merge(values, sources)
                finally:
                    j.token = None
            if tier is not None and spec.persist_result(result):
                tier.write_now(spec.producer.name, spec.key, "json", result, runs=spec.runs)
            self._remember(spec.key, result)
            with contextlib.suppress(Exception):   # seeding a RAM cache is an optimisation
                spec.seed(result)
            j.state = "done"
            self.stats["done"] += 1
        except _Cancelled:
            j.state = "cancelled"
            self.stats["cancelled"] += 1
        except DeadlineExceeded as e:
            if j.cancel_reason:
                j.state = "cancelled"
                self.stats["cancelled"] += 1
            else:
                j.state, j.error = "failed", e.message
                self.stats["failed"] += 1
        except Exception as e:   # a failed job is reported in its status, never raised in a thread
            j.state, j.error = "failed", f"{type(e).__name__}: {e}"
            j.traceback = traceback.format_exc(limit=8)
            self.stats["failed"] += 1
        finally:
            if acquired:
                self._release()
            j.finished = self.clock()
            with self._lock:
                if self.active.get(spec.key) is j:
                    del self.active[spec.key]
            if j.state in FINAL:
                from . import resume
                resume.drop(spec.key)   # nothing to resume after a restart
            j.event.set()

    def status(self) -> dict:
        with self._lock:
            active = [j.public() for j in self.active.values()]
        return {"concurrent": self.concurrency(), "running": self.running, "active": active,
                "results_in_ram": len(self.results), "stats": dict(self.stats)}


_MANAGER: JobManager | None = None
_mlock = threading.Lock()


def manager() -> JobManager:
    """The process-wide job manager."""
    global _MANAGER
    if _MANAGER is None:
        with _mlock:
            if _MANAGER is None:
                _MANAGER = JobManager()
    return _MANAGER


def set_manager(m: JobManager | None) -> JobManager | None:
    """Tests: install a manager (None = a fresh one on next use). Returns the previous one."""
    global _MANAGER
    with _mlock:
        prev, _MANAGER = _MANAGER, m
    return prev

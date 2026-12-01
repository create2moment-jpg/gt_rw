"""Process pool for pure-Python batch work (W31): studies, evidence materialisation, sequence-wide aggregates.

Threads stay for I/O and numpy (the GIL is released there); pure-Python loops (point-in-box counts, per-frame
analysis, explain traces) only scale with processes.

    from gtdebug_backend import parallel
    n = parallel.workers_for("studies.workers")               # settings registry (hardware auto layer), see below
    results = parallel.map_units(fn, units, workers=n, label="sensor stats")   # results in unit order

Rules:
- **Sizing**: ``workers_for(key)`` = min(``server.process_workers``, ``key``) from the settings registry
  (default < hardware < config < user < env < run; env ``GTWB_SERVER_PROCESS_WORKERS`` / ``GTWB_STUDIES_WORKERS`` /
  ``GTWB_EVIDENCE_WORKERS``). On the light tier both are 1 -> **serial in-process** (no pool, same code path).
- **Start method**: explicit, never ``fork`` (the server has threads): ``forkserver`` on Linux, ``spawn`` elsewhere
  (``GTWB_MP_START`` overrides). One pool per worker count, reused across calls, shut down at exit.
- **Work units** are picklable ``(fn, args)``; ``fn`` is a module-level function. Workers keep their own caches
  (``worker_run(path, key)``: one ``store.Run`` per bundle per worker).
- **Determinism**: results come back in unit order; callers merge them in that order, so the output equals the
  serial run (tests/backend/test_parallel.py compares serial and pool outputs byte for byte).
- **Deadlines / cancellation** (guard): the parent waits in 0.25 s steps and calls ``guard.checkpoint()``; a
  cancelled or expired request cancels the queued units (running ones finish in their worker and are dropped).
  The remaining deadline is passed to every unit, which runs under its own guard scope there, so
  ``checkpoint()`` inside the unit stops it too.
- **Memory-aware admission**: ``est_mb`` per worker (peak of one unit + the worker's caches); the worker count is
  lowered so ``workers x est_mb`` fits the guard's headroom (or the available RAM).
- **Stage timing**: every unit runs under ``stages.capture``; the parent merges the unit stages scaled to the wall
  time of the parallel section (stages.py ``merge``).
- **Fallback**: workers <= 1, a single unit, a broken pool or an unpicklable unit -> serial (``last_run["mode"]``
  says which and why).
- **Offload from the server** (W32, on every tier): inside a guarded request or job of the server process (a guard
  deadline token is active) CPU-bound units never run in the server's own threads, because a pure-Python loop there
  holds the GIL and stalls every other request (a 1 ms request becomes ~126 ms). There ``workers_for`` returns at
  least ``OFFLOAD_FANOUT`` (so the callers take their pool path) and ``map_units`` caps the worker processes at
  ``server.process_workers``: on the light tier (1) the units run one after another in ONE worker process, with the
  same results. ``run_in_worker(fn, *args)`` does the same for a single call. Setting ``server.offload_cpu`` (env
  ``GTWB_SERVER_OFFLOAD_CPU=0``) turns it off; outside a request (tests, tools) nothing changes.
"""
from __future__ import annotations

import atexit
import concurrent.futures as cf
import contextlib
import math
import multiprocessing as mp
import os
import pickle
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from . import stages as ST

MB = 1024 ** 2
_pools: dict[tuple[int, str], cf.ProcessPoolExecutor] = {}
_pools_lock = threading.Lock()
last_run: dict[str, Any] = {}


# ------------------------------------------------------------------------------------------------ sizing


def _setting(key: str, default: Any) -> Any:
    try:
        from .settings.registry import get
        return get(key, default)
    except Exception:
        return default


OFFLOAD_FANOUT = 2   # fan-out reported to callers while offloading (their pool path needs workers > 1)


def process_cap() -> int:
    """``server.process_workers`` (>= 1): the most worker processes the server may use."""
    try:
        return max(1, int(_setting("server.process_workers", 1) or 1))
    except (TypeError, ValueError):
        return 1


def offload_wanted() -> bool:
    """True inside a guarded request / job of the server process (not in a pool worker) while
    ``server.offload_cpu`` is on: CPU-bound units must then run in a worker process (module docstring)."""
    if os.environ.get("GTWB_WORKER_PROCESS") == "1":
        return False
    from .guard import deadline as DL
    if DL.current() is None:
        return False
    return bool(_setting("server.offload_cpu", True))


def workers_for(key: str | None = None, explicit: int | None = None) -> int:
    """Worker processes for a feature: ``explicit`` if given, else min(server.process_workers, ``key``); inside a
    server request at least ``OFFLOAD_FANOUT`` so the work leaves the server's threads (``map_units`` then caps the
    processes at ``server.process_workers``)."""
    if explicit is not None:
        return max(1, int(explicit))
    try:
        n = process_cap()
        if key:
            n = min(n, int(_setting(key, n) or n))
    except (TypeError, ValueError):
        n = 1
    n = max(1, n)
    if n < OFFLOAD_FANOUT and offload_wanted():
        return OFFLOAD_FANOUT
    return n


def start_method() -> str:
    m = os.environ.get("GTWB_MP_START", "").strip().lower()
    if m in ("spawn", "forkserver"):
        return m
    return "forkserver" if sys.platform.startswith("linux") else "spawn"


def _admit_workers(workers: int, est_mb: float | None) -> tuple[int, str]:
    """Lower ``workers`` so workers x est_mb fits the memory headroom (guard) / available RAM."""
    if not est_mb or workers <= 1:
        return workers, ""
    room = None
    try:
        from . import guard as G
        g = G._guard
        if g is not None:
            room = g.headroom()
    except Exception:
        room = None
    if room is None:
        try:
            from .hardware import profile
            room = (profile().get("ram") or {}).get("available_bytes")
        except Exception:
            room = None
    if room is None:
        return workers, ""
    fit = max(1, int(room // (est_mb * MB)))
    if fit < workers:
        return fit, f"memory: {room / MB:.0f} MB headroom / {est_mb:.0f} MB per worker -> {fit} workers"
    return workers, ""


# ------------------------------------------------------------------------------------------------ pool


def _pool(workers: int) -> cf.ProcessPoolExecutor:
    meth = start_method()
    key = (workers, meth)
    with _pools_lock:
        p = _pools.get(key)
        if p is None:
            p = cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context(meth),
                                       initializer=_worker_init)
            _pools[key] = p
        return p


def shutdown() -> None:
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for p in pools:
        p.shutdown(wait=False, cancel_futures=True)


atexit.register(shutdown)


def _drop_pool(workers: int) -> None:
    with _pools_lock:
        p = _pools.pop((workers, start_method()), None)
    if p is not None:
        p.shutdown(wait=False, cancel_futures=True)


def _worker_init() -> None:
    os.environ.setdefault("GTWB_GUARD", "0")      # no watchdog thread in a worker
    os.environ["GTWB_WORKER_PROCESS"] = "1"
    _exit_with_parent()


def _exit_with_parent() -> None:
    """A worker must not outlive its server: when the parent process dies (killed, crashed) its sentinel becomes
    ready and the worker exits. Without this an idle spawn worker on Windows stayed alive after its parent was
    killed."""
    from multiprocessing import connection
    try:
        parent = mp.parent_process()
        sentinel = parent.sentinel if parent is not None else None
    except Exception:
        sentinel = None
    if sentinel is None:
        return

    def watch() -> None:
        with contextlib.suppress(Exception):
            connection.wait([sentinel])
        os._exit(0)
    threading.Thread(target=watch, name="gtwb-parent-watch", daemon=True).start()


# ------------------------------------------------------------------------------------------------ worker side


_runs: dict[tuple[str, str], Any] = {}


def worker_run(path: str, key: str) -> Any:
    """``store.Run`` for a bundle, cached per worker process (and reused by serial fallbacks in the parent)."""
    r = _runs.get((path, key))
    if r is None:
        from .store import Run
        r = Run(path, key)
        if len(_runs) > 8:
            _runs.clear()
        _runs[(path, key)] = r
    return r


def _unit(fn: Callable[..., Any], args: tuple, deadline_s: float | None, label: str) -> tuple[Any, list]:
    """Executed in a worker: ``fn(*args)`` under a guard scope with the caller's remaining deadline + a recorder."""
    from .guard import deadline as DL
    with DL.scope("worker", deadline_s, label, kind="job", feature="background"):
        return ST.capture(fn, *args)


# ------------------------------------------------------------------------------------------------ map


def _serial(fn: Callable[..., Any], units: Sequence[tuple], label: str) -> list[Any]:
    from .guard import checkpoint
    out = []
    for i, args in enumerate(units):
        checkpoint(**{label or "units": i})
        out.append(fn(*args))
    return out


def map_units(fn: Callable[..., Any], units: Sequence[tuple], *, workers: int = 1, label: str = "",
              est_mb: float | None = None, min_units: int = 2) -> list[Any]:
    """``[fn(*u) for u in units]`` (in order), on a process pool when ``workers > 1``; see the module docstring."""
    units = list(units)
    t0 = time.perf_counter()
    offload = bool(units) and offload_wanted()     # server request: never in a server thread, <= process_cap()
    want = min(workers, process_cap()) if offload else workers
    w, why = _admit_workers(min(want, max(1, len(units))), est_mb)
    info: dict[str, Any] = {"label": label, "units": len(units), "requested": workers, "workers": w,
                            "start_method": None, "mode": "serial", "reason": why, "offload": offload}
    if not offload and (w <= 1 or len(units) < min_units):
        if not info["reason"]:
            info["reason"] = "1 worker" if w <= 1 else f"{len(units)} unit(s)"
        res = _serial(fn, units, label)
        info["wall_s"] = round(time.perf_counter() - t0, 3)
        last_run.clear()
        last_run.update(info)
        return res
    from .guard import deadline as DL
    DL.checkpoint()   # an expired / cancelled request stops here, before any unit is queued
    if offload and not info["reason"]:
        info["reason"] = f"server request: {w} worker process(es) keep the server threads free"
    tok = DL.current()
    left = None
    if tok is not None and tok.deadline is not None:
        left = max(0.1, tok.deadline - tok.clock())
    info.update(mode="process", start_method=start_method())
    try:
        pickle.dumps((fn, units[0]))   # fail fast (lambdas, local functions): pickling errors surface asynchronously
        pool = _pool(w)
        futs = [pool.submit(_unit, fn, tuple(args), left, f"{label} {i}") for i, args in enumerate(units)]
    except Exception as e:   # unpicklable unit / pool cannot start: serial
        info.update(mode="serial", reason=f"pool unavailable: {type(e).__name__}: {e}"[:300])
        res = _serial(fn, units, label)
        info["wall_s"] = round(time.perf_counter() - t0, 3)
        last_run.clear()
        last_run.update(info)
        return res
    results: list[Any] = [None] * len(futs)
    unit_stages: list[list] = [[] for _ in futs]
    pending = set(range(len(futs)))
    idx = {f: i for i, f in enumerate(futs)}
    try:
        while pending:
            done, _ = cf.wait([futs[i] for i in pending], timeout=0.25, return_when=cf.FIRST_COMPLETED)
            for f in done:
                i = idx[f]
                pending.discard(i)
                results[i], unit_stages[i] = f.result()
            DL.checkpoint(**{label or "units": len(futs) - len(pending)})
    except BaseException as e:
        for f in futs:
            f.cancel()
        if isinstance(e, cf.process.BrokenProcessPool):
            _drop_pool(w)
            info.update(mode="serial", reason=f"broken pool: {e}"[:300])
            res = _serial(fn, units, label)
            info["wall_s"] = round(time.perf_counter() - t0, 3)
            last_run.clear()
            last_run.update(info)
            return res
        raise
    wall = (time.perf_counter() - t0) * 1000.0
    ST.merge(unit_stages, wall_ms=wall, workers=w, label=label)
    info["wall_s"] = round(wall / 1000.0, 3)
    last_run.clear()
    last_run.update(info)
    return results


def run_in_worker(fn: Callable[..., Any], *args: Any, label: str = "", est_mb: float | None = None) -> Any:
    """``fn(*args)`` for one CPU-bound call: in a worker process inside a server request (``offload_wanted``), else
    here. ``fn`` and the arguments must be picklable (a module-level function, plain data, run path + key)."""
    return map_units(fn, [args], workers=1, label=label, est_mb=est_mb, min_units=1)[0]


def burn_unit(seconds: float) -> int:
    """Self-test / benchmark unit: a pure-Python loop of ``seconds`` (holds the GIL like a per-point study loop)."""
    t_end = time.perf_counter() + seconds
    n = 0
    while time.perf_counter() < t_end:
        for j in range(2000):
            n += j * j % 7
    return n


def probe_unit(ms: float) -> int:
    """Self-test / benchmark unit: ``ms`` milliseconds of stage ``compute`` in the worker; returns its pid."""
    with ST.stage("compute", "probe"):
        time.sleep(ms / 1000.0)
    return os.getpid()


def chunks(items: Sequence[Any], workers: int, per_worker: int = 3, min_size: int = 1) -> list[list[Any]]:
    """Split ``items`` (order kept) into about ``workers x per_worker`` contiguous chunks."""
    items = list(items)
    if not items:
        return []
    n = max(1, min(len(items), workers * per_worker))
    size = max(min_size, math.ceil(len(items) / n))
    return [items[i:i + size] for i in range(0, len(items), size)]


def status() -> dict:
    with _pools_lock:
        pools = [{"workers": k[0], "start_method": k[1]} for k in _pools]
    return {"pools": pools, "last_run": dict(last_run), "start_method": start_method(),
            "process_workers": process_cap(), "offload_cpu": bool(_setting("server.offload_cpu", True))}


__all__ = ["OFFLOAD_FANOUT", "burn_unit", "chunks", "last_run", "map_units", "offload_wanted", "probe_unit",
           "process_cap", "run_in_worker", "shutdown", "start_method", "status", "worker_run", "workers_for"]

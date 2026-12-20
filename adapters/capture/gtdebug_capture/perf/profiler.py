"""The L0 profiler: wall-clock spans of the capture's own code (setup phases, per-forward stages, generator phases),
counters and one coarse bundle-write bucket. No CUDA events, no hooks on model modules, no extra synchronisation.

Stage marks (``mark``) end the stage that began at the previous mark, so the capture loop needs one line per stage
and no re-indentation. Every public method is fault-isolated: an error disables the profiler, becomes a note and a
stderr line, and never reaches the capture (``strict=True`` re-raises, for tests).
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import os
import platform
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from .config import LEVEL_NOTE, PerfConfig
from .sink import ProfileSink

SCHEMA_RAW = "gtdebug.perf.raw"
SCHEMA_VERSION = "1.0.0"
NOT_COLLECTED = {
    "cuda_events": "not built (P1b): L0 measures host wall time only",
    "proc": "not collected at L0" + (" (and there is no /proc on this OS)" if not os.path.isdir("/proc") else ""),
    "nvml": "not collected at L0 (needs the L1 sampler)",
    "nvidia_smi": "not collected at L0 (needs the L1 sampler)",
    "cupti": "not collected at L0 (needs the L2 profiler window)",
}


def _safe(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(self: Profiler, *a: Any, **k: Any) -> Any:
        if self._dead:
            return None
        try:
            return fn(self, *a, **k)
        except Exception as e:   # the profiler must never fail the capture
            if self.cfg.strict:
                raise
            self._fail(fn.__name__, e)
            return None
    return wrapper


class _Phase:
    __slots__ = ("_name", "_p", "_t", "_tags")

    def __init__(self, p: Profiler, name: str, tags: dict[str, Any]) -> None:
        self._p, self._name, self._tags, self._t = p, name, tags, 0.0

    def __enter__(self) -> None:
        self._t = self._p._clock()

    def __exit__(self, *exc: object) -> None:
        self._p._phase_done(self._name, self._tags, self._p._clock() - self._t)


class Profiler:
    enabled = True

    def __init__(self, cfg: PerfConfig, *, clock: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep, **info: Any) -> None:
        self.cfg = cfg
        self.mode = cfg.mode
        self._clock, self._sleep = clock, sleep
        self._t0 = self._lap_t = clock()
        self._t0_wall_ns, self._t0_mono_ns = time.time_ns(), time.monotonic_ns()
        self._records: list[dict[str, Any]] = []
        self._counters: dict[str, float] = {}
        self._sink: ProfileSink | None = None
        self._dead = False
        self._notes: list[str] = []
        self._env: dict[str, Any] = dict(info)
        self._cur: dict[str, Any] | None = None
        self._t = self._t_begin = 0.0
        self._data_ms = 0.0
        self._in_iter = False
        self._iter_phase_s = 0.0
        self._iter_skip_s = 0.0   # time of reading that kept nothing, reported by the data generators (skip())
        self._skip_ms = 0.0
        self._io: list[float] = [0, 0, 0.0, 0]   # files, bytes, seconds, retries (cumulative)
        self._io_snap: list[float] = list(self._io)
        self._data_for_wall = 0.0
        self._io_lock = threading.Lock()
        self._marks = 0
        self._flush_s = 0.0
        self._forwards = 0
        self._state = "running"
        self._inj = dict(cfg.inject)
        if cfg.mode != "L0":
            self._notes.append(LEVEL_NOTE)

    # ------------------------------------------------------------------ plumbing
    def _fail(self, where: str, e: BaseException) -> None:
        self._dead = True
        msg = f"profiling stopped: {type(e).__name__} in {where}: {e}"
        self._notes.append(msg)
        print(f"perf: {msg} (the capture continues without it)", file=sys.stderr, flush=True)

    def _rec(self, rec: dict[str, Any]) -> None:
        rec["ts_ns"] = time.monotonic_ns() - self._t0_mono_ns
        self._records.append(rec)

    def _flush(self) -> None:
        if self._sink is not None and self._records:
            t = self._clock()
            self._sink.append(self._records)
            self._records = []
            self._flush_s += self._clock() - t

    def _meta(self, **extra: Any) -> dict[str, Any]:
        return {"schema": SCHEMA_RAW, "schema_version": SCHEMA_VERSION, "run_id": self._env.get("run_id"),
                "part": None, "shard": self._env.get("shard"), "mode": self.cfg.mode, "origin": self.cfg.origin,
                "state": self._state, "t0_wall_ns": self._t0_wall_ns, "t0_mono_ns": self._t0_mono_ns,
                "warmup_forwards": self.cfg.warmup_forwards, "inject": dict(self._inj), "env": self._auto_env(),
                "sources": {k: {"available": False, "reason": v} for k, v in NOT_COLLECTED.items()},
                "notes": list(self._notes), **extra}

    def _auto_env(self) -> dict[str, Any]:
        env: dict[str, Any] = {"python": platform.python_version(), "platform": sys.platform, "pid": os.getpid(),
                               "cpu_count": os.cpu_count(), **self._env}
        torch = sys.modules.get("torch")   # already imported by the capture; never imported here
        if torch is not None:
            try:
                env["torch"] = getattr(torch, "__version__", None)
                if torch.cuda.is_available() and torch.cuda.is_initialized():   # never start CUDA from here
                    env["gpu"] = torch.cuda.get_device_name(0)
            except Exception:   # a broken CUDA install must not matter here
                pass
        return env

    # ------------------------------------------------------------------ setup and generator phases
    @_safe
    def set_env(self, **kv: Any) -> None:
        self._env.update(kv)

    @_safe
    def attach(self, profile_dir: Path | str) -> None:
        """Where the raw files go (known once the first bundle exists). Earlier records are written now."""
        if self._sink is None:
            self._sink = ProfileSink(profile_dir)
            self._sink.write_meta(self._meta())
            self._flush()

    @_safe
    def lap(self, name: str, **tags: Any) -> None:
        """A setup phase: the time since the previous lap (or the start of the profiler)."""
        now = self._clock()
        self._rec({"t": "p", "name": name, "ms": (now - self._lap_t) * 1000.0, "tags": tags})
        self._lap_t = now

    @_safe
    def lap_start(self) -> None:
        """Restart the lap clock (the next ``lap`` measures from here, not from the previous lap)."""
        self._lap_t = self._clock()

    def phase(self, name: str, **tags: Any) -> _Phase:
        return _Phase(self, name, tags)

    @_safe
    def _phase_done(self, name: str, tags: dict[str, Any], dt: float) -> None:
        if self._in_iter:   # inside a generator's next(): not part of the data wait
            self._iter_phase_s += dt
        self._rec({"t": "p", "name": name, "ms": dt * 1000.0, "tags": tags})

    @_safe
    def count(self, key: str, n: float = 1) -> None:
        self._counters[key] = self._counters.get(key, 0.0) + n

    @_safe
    def skip(self, seconds: float) -> None:
        """Time the data generator spent reading batches / frames that keep nothing (tails beyond --max_frames,
        recordings not selected) inside the current ``next()``: recorded as the stage ``skip``, not as ``data``."""
        if self._in_iter and seconds > 0:
            self._iter_skip_s += seconds

    def instrument_iter(self, it: Iterable[Any]) -> Iterator[Any]:
        """Times each ``next()`` of the data generators as the data wait of the coming forward (phases the generator
        reports meanwhile are subtracted). The wait for the end of the data is the phase ``data_tail``."""
        iterator = iter(it)
        while True:
            t0 = self._clock()
            self._in_iter, self._iter_phase_s, self._iter_skip_s = True, 0.0, 0.0
            try:
                item = next(iterator)
            except StopIteration:
                self._in_iter = False
                self._wait_done(t0, True)
                return
            except BaseException:
                self._in_iter = False
                raise
            self._in_iter = False
            self._wait_done(t0, False)
            yield item

    @_safe
    def _wait_done(self, t0: float, last: bool) -> None:
        inj = self._inj.get("data")
        if inj:
            self._sleep(inj / 1000.0)
        wait_ms = max(0.0, (self._clock() - t0 - self._iter_phase_s) * 1000.0)
        if last:
            self._rec({"t": "p", "name": "data_tail", "ms": wait_ms, "tags": {}})
        else:
            skip_ms = min(self._iter_skip_s * 1000.0, wait_ms)
            self._skip_ms = skip_ms
            self._data_ms = wait_ms - skip_ms

    # ------------------------------------------------------------------ per forward
    @_safe
    def begin_forward(self, idx: int, slots: int) -> None:
        self._cur = {"t": "f", "i": int(idx), "slots": int(slots), "ms": {"data": self._data_ms}}
        if self._skip_ms > 0:
            self._cur["ms"]["skip"] = self._skip_ms
        self._data_for_wall = self._data_ms + self._skip_ms
        self._data_ms = self._skip_ms = 0.0
        self._io_snap = list(self._io)
        self._t = self._t_begin = self._clock()

    @_safe
    def mark(self, stage: str) -> None:
        """End of ``stage``: the time since the previous mark (or the start of the forward) belongs to it."""
        cur = self._cur
        if cur is None:
            return
        inj = self._inj.get(stage)
        if inj:
            self._sleep(inj / 1000.0)
        now = self._clock()
        ms = cur["ms"]
        ms[stage] = ms.get(stage, 0.0) + (now - self._t) * 1000.0
        self._t = now
        self._marks += 1

    @_safe
    def end_forward(self) -> None:
        cur = self._cur
        if cur is None:
            return
        now = self._clock()
        other = (now - self._t) * 1000.0
        if other > 0:
            cur["ms"]["other"] = cur["ms"].get("other", 0.0) + other
        cur["wall_ms"] = self._data_for_wall + (now - self._t_begin) * 1000.0
        with self._io_lock:
            s, e = self._io_snap, list(self._io)
        cur["io"] = [int(e[0] - s[0]), int(e[1] - s[1]), round((e[2] - s[2]) * 1000.0, 3), int(e[3] - s[3])]
        self._cur = None
        self._rec(cur)
        self._forwards += 1
        if self._forwards % self.cfg.flush_every == 0:
            self._flush()

    # ------------------------------------------------------------------ bundle writes
    def io_observer(self) -> Callable[[int, float, int], None]:
        return self._on_io

    @_safe
    def _on_io(self, nbytes: int, seconds: float, retries: int) -> None:
        with self._io_lock:
            self._io[0] += 1
            self._io[1] += nbytes
            self._io[2] += seconds
            self._io[3] += retries

    # ------------------------------------------------------------------ the end
    def _overhead(self) -> dict[str, Any]:
        """The profiler's own cost: the per-call price of a mark and of an IO callback, measured now on a scratch
        profiler, times the calls made; plus the time spent writing records."""
        scratch = Profiler(dataclasses.replace(self.cfg, inject={}, strict=True))
        n = 2000
        scratch.begin_forward(0, 1)
        t = time.perf_counter()
        for _ in range(n):
            scratch.mark("x")
        mark_us = (time.perf_counter() - t) / n * 1e6
        t = time.perf_counter()
        for _ in range(n):
            scratch._on_io(1, 0.0, 0)
        io_us = (time.perf_counter() - t) / n * 1e6
        est = (self._marks * mark_us + self._io[0] * io_us) / 1000.0
        return {"mark_us": round(mark_us, 3), "io_us": round(io_us, 3), "marks": self._marks, "io_calls": int(self._io[0]),
                "est_ms": round(est, 3), "flush_ms": round(self._flush_s * 1000.0, 3)}

    def finish(self, failed: bool = False) -> list[str]:
        """Write the raw files and the report (summary.json, report.md, report.html), print the console summary.
        Returns notes for the bundle. Never raises (``strict``: re-raises)."""
        try:
            if self._sink is None:
                self._notes.append("profiling: no bundle folder to write to, nothing saved")
                return list(self._notes)
            self._state = "failed" if failed else "finished"
            wall_ms = (self._clock() - self._t0) * 1000.0
            for k, v in sorted(self._counters.items()):
                self._rec({"t": "c", "k": k, "n": v})
            self._flush()
            self._sink.write_meta(self._meta(wall_ms=wall_ms, io_total=[int(self._io[0]), int(self._io[1]),
                                                                        round(self._io[2] * 1000.0, 3), int(self._io[3])],
                                             overhead=self._overhead()))
            from perfkit import report

            s = report.build(self._sink.dir)
            for line in s["console"]:
                with contextlib.suppress(OSError):   # a dead log pipe must not lose the report
                    print(line, flush=True)
            self._notes.append(f"performance report ({self.cfg.mode}): {self._sink.dir / 'report.html'}; verdict "
                               f"{s['verdict']['class']}")
        except Exception as e:
            if self.cfg.strict:
                raise
            msg = f"performance report failed: {type(e).__name__}: {e}"
            print(f"perf: {msg} (the capture result is not affected)", file=sys.stderr, flush=True)
            self._notes.append(msg)
        return list(self._notes)

"""Probe controller: rank gating, scheduling, failure isolation, index and retention (pure stdlib).

The Lightning callback (``probe.lightning.GtWorkbenchProbe``) only translates hooks into :class:`TrainerFacts` and
calls this class; the torch work is done by a *runner* (``probe.runner.ProbeRunner`` on the GPU machine, a fake in
the unit tests) with this interface::

    run(module, *, training_run_id, step, epoch, trigger, checkpoint_path, root) -> ProbeResult
    begin_batch_snapshot(module, batch, *, step, epoch) -> None        # register hooks on the TRAINING loss
    end_batch_snapshot() -> dict | None                                 # remove hooks, return the snapshot record

Rules (design §W27):
- **Global rank 0 only.** Every other rank returns immediately: no barrier, no collective. Rank 0 runs the probe on
  the unwrapped LightningModule (never through the DDP wrapper), so no DDP hook or reducer is involved; the other
  ranks simply wait inside their next gradient all-reduce for the probe's duration (bounded: ``max_seconds`` is
  logged when exceeded; keep it far below the process-group timeout, 30 min by default).
- **A probe error never reaches training.** Any exception (also ``SystemExit`` raised by config helpers) is logged
  with its traceback, recorded in the index and skipped; after ``disable_after_failures`` failures the probe disables
  itself. A :class:`ProbeIntegrityError` (parameters / gradients changed) disables it at once. ``KeyboardInterrupt``
  is not swallowed.
- **Bounded:** at most ``max_probes`` probe bundles are kept (uniform thinning; first, last and checkpoint probes are
  kept preferentially); every probe records its measured seconds and bytes in the index.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import logging
import os
import re
import socket
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ProbeConfig
from .index import ProbeIndex, resolve_output_root
from .schedule import Due, ProbeScheduler
from .state import ProbeIntegrityError

LOG = logging.getLogger("gtdebug_capture.probe")
PROBE_CODE_VERSION = "gtdebug_capture.probe 1.0.0"


@dataclass
class TrainerFacts:
    is_global_zero: bool
    global_step: int
    epoch: int | None = None
    world_size: int = 1
    run_hint: str | None = None          # e.g. logger name/version, used for a default training_run_id
    checkpoint_path: str | None = None   # newest checkpoint file (checkpoint probes)
    checkpoint_resolver: Any = None      # callable -> path, evaluated only for a checkpoint probe on rank 0


@dataclass
class ProbeResult:
    bundles: dict[str, str]              # task id -> bundle folder name (below the root)
    frames: int = 0
    explain_frames: int = 0
    forwards: int = 0
    seconds: float = 0.0
    seconds_load: float = 0.0
    seconds_forward: float = 0.0
    seconds_write: float = 0.0
    bytes: int = 0
    notes: list[str] = field(default_factory=list)


def default_training_run_id(hint: str | None = None, now: dt.datetime | None = None) -> str:
    stamp = (now or dt.datetime.now()).strftime("%Y%m%dT%H%M%S")
    base = re.sub(r"[^A-Za-z0-9_.\-]", "_", hint or "train").strip("._-")[:60] or "train"
    return f"{base}_{stamp}"


class ProbeController:
    def __init__(self, cfg: ProbeConfig, *, runner: Any = None, runner_factory: Any = None,
                 clock: Any = time.monotonic, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg
        self.sched = ProbeScheduler(cfg.every_n_steps, cfg.on_checkpoint, cfg.at_train_start, cfg.at_train_end)
        self._runner = runner
        self._runner_factory = runner_factory
        self.clock = clock
        self.log = logger or LOG
        self.failures = 0
        self.disabled = not cfg.enabled
        self.disabled_reason: str | None = None if cfg.enabled else "not enabled"
        self.training_run_id: str | None = cfg.training_run_id
        self.root: Path | None = None
        self.root_how: str | None = None
        self.index: ProbeIndex | None = None
        self._snapshot_step: int | None = None
        self._snapshot_active = False
        self.history: list[dict] = []    # per-probe outcome (bounded), for tests and logs

    # ------------------------------------------------------------------------------------------------ plumbing
    @property
    def runner(self) -> Any:
        if self._runner is None:
            if self._runner_factory is not None:
                self._runner = self._runner_factory(self.cfg)
            else:
                from .runner import ProbeRunner

                self._runner = ProbeRunner(self.cfg)
        return self._runner

    def _active(self, facts: TrainerFacts) -> bool:
        return bool(facts.is_global_zero) and not self.disabled

    def _ensure_index(self, facts: TrainerFacts) -> ProbeIndex:
        if self.index is None:
            self.training_run_id = self.training_run_id or default_training_run_id(facts.run_hint)
            self.root, self.root_how = resolve_output_root(self.cfg.output_root, self.training_run_id)
            self.root.mkdir(parents=True, exist_ok=True)
            meta = {"probe_code_version": PROBE_CODE_VERSION, "config": self.cfg.as_dict(), "host": socket.gethostname(),
                    "pid": os.getpid(), "world_size": facts.world_size, "output_root": str(self.root),
                    "output_root_from": self.root_how, "training_log": self.cfg.training_log}
            self.index = ProbeIndex(self.root, self.training_run_id, meta=meta)
            self.index.save()
            self.log.info("training probe: run %s -> %s (%s)", self.training_run_id, self.root, self.root_how)
        return self.index

    def _disable(self, reason: str) -> None:
        self.disabled = True
        self.disabled_reason = reason
        self.log.error("training probe disabled: %s", reason)

    def _guarded(self, what: str, step: int, trigger: str, fn: Any) -> Any:
        """Run ``fn`` so that nothing escapes into training; returns its value or None."""
        try:
            return fn()
        except ProbeIntegrityError as e:
            self._record_failure(step, trigger, f"{what}: integrity: {e}", traceback.format_exc())
            self._disable(f"integrity error at step {step}: {e}")
        except (Exception, SystemExit) as e:
            self._record_failure(step, trigger, f"{what}: {type(e).__name__}: {e}", traceback.format_exc())
            self.failures += 1
            if self.failures >= self.cfg.disable_after_failures:
                self._disable(f"{self.failures} failures (last: {type(e).__name__}: {e})")
        return None

    def _record_failure(self, step: int, trigger: str, msg: str, tb: str) -> None:
        self.log.warning("training probe %s at step %s failed (training continues): %s\n%s", trigger, step, msg, tb)
        self._push({"step": step, "trigger": trigger, "status": "failed", "error": msg})
        if self.index is not None:
            try:
                self.index.add_failure(step, trigger, msg + "\n" + tb[-1500:])
            except Exception:
                self.log.warning("training probe: could not record the failure in the index")

    def _push(self, rec: dict) -> None:
        self.history.append(rec)
        del self.history[:-500]

    # ------------------------------------------------------------------------------------------------ probe
    def probe(self, module: Any, facts: TrainerFacts, due: Due) -> dict | None:
        if not self._active(facts):
            return None
        step = int(due.step)
        ck_path = None
        if due.checkpoint:
            ck_path = facts.checkpoint_path
            if ck_path is None and facts.checkpoint_resolver is not None:
                ck_path = self._guarded("checkpoint_path", step, due.trigger, facts.checkpoint_resolver)
        index = self._guarded("index", step, due.trigger, lambda: self._ensure_index(facts))
        if index is None:
            return None
        if self.sched.already_probed(step):  # e.g. every-N probe and a checkpoint at the same step
            if due.checkpoint:
                self._guarded("index", step, due.trigger, lambda: index.annotate_checkpoint(step, ck_path))
            return None
        self.sched.done(step)  # also on failure: a failing step is not retried
        t0 = self.clock()

        def work() -> dict:
            assert self.root is not None and self.training_run_id is not None
            res: ProbeResult = self.runner.run(module, training_run_id=self.training_run_id, step=step,
                                               epoch=facts.epoch, trigger=due.trigger, checkpoint_path=ck_path,
                                               root=self.root)
            elapsed = self.clock() - t0
            entry = {"step": step, "epoch": facts.epoch, "trigger": due.trigger, "triggers": [due.trigger],
                     "checkpoint_path": ck_path, "status": "ok", "bundles": dict(res.bundles),
                     "frames": res.frames, "explain_frames": res.explain_frames, "forwards": res.forwards,
                     "seconds": round(elapsed, 3), "seconds_load": round(res.seconds_load, 3),
                     "seconds_forward": round(res.seconds_forward, 3), "seconds_write": round(res.seconds_write, 3),
                     "bytes": int(res.bytes), "notes": list(res.notes)[:20],
                     "wall_time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
            index.add_probe(entry)
            removed = index.enforce_retention(self.cfg.max_probes, self.cfg.keep_checkpoint_probes)
            if elapsed > self.cfg.max_seconds:
                self.log.warning("training probe at step %s took %.1fs > max_seconds %.0fs (other ranks wait that "
                                 "long in their next all-reduce)", step, elapsed, self.cfg.max_seconds)
            self.log.info("training probe step %s (%s): %d frames, %.1fs, %.1f MB%s", step, due.trigger, res.frames,
                          elapsed, res.bytes / 1e6, f", thinned {[r['step'] for r in removed]}" if removed else "")
            self._push({"step": step, "trigger": due.trigger, "status": "ok", "removed": [r["step"] for r in removed]})
            return entry

        return self._guarded("probe", step, due.trigger, work)

    # ------------------------------------------------------------------------------------------------ hooks
    def on_train_start(self, module: Any, facts: TrainerFacts) -> None:
        if not self._active(facts):
            return
        due = self.sched.train_start(facts.global_step)
        if due is not None:
            self.probe(module, facts, due)

    def on_train_batch_start(self, module: Any, facts: TrainerFacts, batch: Any = None) -> None:
        if not self._active(facts):
            return
        due = self.sched.batch_start(facts.global_step)
        if due is not None:
            self.probe(module, facts, due)
        n = self.cfg.batch_snapshot_every_n_steps
        step = int(facts.global_step)
        if (n and step % n == 0 and self._snapshot_step != step and not self.disabled
                and not self._snapshot_active):
            self._snapshot_step = step

            def begin() -> bool:
                self._ensure_index(facts)
                self.runner.begin_batch_snapshot(module, batch, step=step, epoch=facts.epoch)
                return True

            self._snapshot_active = bool(self._guarded("batch_snapshot", step, "batch_snapshot", begin))

    def on_train_batch_end(self, module: Any, facts: TrainerFacts) -> None:
        if not self._active(facts):
            return
        if self._snapshot_active:
            self._snapshot_active = False
            step = self._snapshot_step if self._snapshot_step is not None else int(facts.global_step)
            self._guarded("batch_snapshot", step, "batch_snapshot", lambda: self._finish_snapshot(step))
        due = self.sched.batch_end(facts.global_step)
        if due is not None:
            self.probe(module, facts, due)

    def _finish_snapshot(self, step: int) -> None:
        rec = self.runner.end_batch_snapshot()
        if rec is None or self.index is None:
            return
        import json

        rel = f"batch/step_{int(step):09d}.json"
        path = self.index.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(rec, separators=(",", ":"), allow_nan=False).encode("utf-8")
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        self.index.add_batch_snapshot(step, rel, len(data))

    def on_save_checkpoint(self, facts: TrainerFacts) -> None:
        if not self._active(facts):
            return
        self.sched.checkpoint_saved(facts.global_step)

    def on_train_end(self, module: Any, facts: TrainerFacts) -> None:
        if not self._active(facts):
            return
        if self._snapshot_active:  # training stopped between batch start and end
            self._snapshot_active = False
            self._guarded("batch_snapshot", int(facts.global_step), "batch_snapshot",
                          lambda: self.runner.end_batch_snapshot())
        due = self.sched.train_end(facts.global_step)
        if due is not None:
            self.probe(module, facts, due)

    def on_exception(self) -> None:
        """Training crashed: release hooks the probe may still hold (never raises)."""
        if self._snapshot_active and self._runner is not None:
            self._snapshot_active = False
            with contextlib.suppress(Exception):
                self._runner.end_batch_snapshot()

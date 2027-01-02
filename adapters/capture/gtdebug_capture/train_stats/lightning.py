"""The callbacks of a recorded training (the third, ``GtTrainingLedger``, is in ``ledger``). All are off unless the training is started with them (``trainer.callbacks.<Name>.…``).

``GtHeadRecorder``     writes what the head does into ``out`` (see ``files``); never changes the training
``GtStepCheckpoints``  weights at chosen steps inside an epoch; has its own errors, so a broken statistic never costs a
                       checkpoint and the other way round
"""
from __future__ import annotations

import importlib
import os
import shutil
import time
from typing import Any

from .collect import Collector
from .files import Folder
from .ledger import GtTrainingLedger


def _lightning() -> Any:
    try:
        return importlib.import_module("pytorch_lightning")
    except ImportError:
        return importlib.import_module("lightning.pytorch")


_pl = _lightning()
GROUPS = ("matching", "memory", "denoising", "sensors", "start points")


class GtHeadRecorder(_pl.Callback):
    """out: a new folder. every: look at one batch each so many optimizer steps (53: not a multiple of a usual sequence
    length, so that it does not always see the same place in a recording). write: average the every-step values over so
    many steps. points_every: start points. limit: score from which a box counts as detected."""

    def __init__(self, out: str, every: int = 53, write: int = 50, points_every: int = 500, limit: float = 0.3,
                 note: str = "") -> None:
        super().__init__()
        self.out, self.every, self.write = str(out), max(1, int(every)), max(1, int(write))
        self.points_every, self.limit, self.note = max(1, int(points_every)), float(limit), str(note)
        self.c: Any = None                      # the running Collector
        self.folder: Any = None
        self.batches = self.updates = self.looks = 0
        self.seconds, self.started = 0.0, 0.0
        self._looking = self._want = False
        self._last_write = 0

    # ------------------------------------------------------------------ helpers
    def _safe(self, work: Any) -> None:
        """An error outside the groups (disk full, no folder) ends the recording, never the training."""
        if self.c is None:
            return
        t = time.perf_counter()
        try:
            work()
        except Exception as e:
            print(f"[recorder] stopped, the training goes on: {type(e).__name__}: {e}", flush=True)
            c, self.c = self.c, None
            c.close()
            try:
                if self.folder is not None:
                    self.folder.meta["problems"].append(f"recorder stopped: {type(e).__name__}: {e}"[:400])
                    self.folder.meta["status"] = "recorder stopped"
                    self.folder.save_meta()
            except OSError:
                pass
        self.seconds += time.perf_counter() - t

    def _clip(self, module: Any, trainer: Any) -> float | None:
        v = getattr(module, "_gradient_clip_val", None)          # the temporal training moves it away from the trainer
        v = getattr(trainer, "gradient_clip_val", None) if v is None else v
        return float(v) if v else None

    # ------------------------------------------------------------------ Lightning hooks
    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        if not getattr(trainer, "is_global_zero", True):
            return
        self.c, self.started = Collector(pl_module, limit=self.limit), time.perf_counter()

        def work() -> None:
            c = self.c
            self.folder = Folder(self.out)
            self.clip = self._clip(pl_module, trainer)
            self.scaled = getattr(getattr(trainer, "precision_plugin", None), "scaler", None) is not None
            parts: dict[str, list[int]] = {}
            from .collect import part_of
            for n, p in pl_module.named_parameters():
                row = parts.setdefault(part_of(n, c.head_path), [0, 0])
                row[0] += p.numel()
                row[1] += p.numel() if p.requires_grad else 0
            layers = getattr(getattr(c.head, "_transformer_decoder", None), "_layers", [])
            self.folder.meta |= {
                "note": self.note, "every": self.every, "write": self.write, "limit": self.limit, "clip": self.clip,
                "clip_rule": str(getattr(trainer, "gradient_clip_algorithm", None) or "norm"),
                "precision": str(getattr(trainer, "precision", "?")), "layers": len(layers),
                "learned": None if c.start_points is None else int(c.start_points.shape[0]),
                "memory": int(getattr(c.head, "_num_memory_tokens", 0) or 0),
                "memory_advantage": float(getattr(c.loss, "_memory_query_cost_bias", 0.0) or 0.0),
                "range": None if c.head is None else [t.tolist() for t in c.range_of()],
                "parts": {k: {"weights": a, "trained": b} for k, (a, b) in parts.items()},
                "first_step": int(trainer.global_step)}
            c.open()
            self._points(trainer)
            self._last_write = int(trainer.global_step)
            self._say(trainer)
            print(f"[recorder] writes to {self.out}", flush=True)
        self._safe(work)

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        def work() -> None:
            self.batches += 1
            step = int(trainer.global_step)
            if self._looking or (step % self.every and self.looks):
                return
            if step != getattr(self, "_looked", None):
                self._looking, self._looked = True, step
                self.c.begin_look()
        self._safe(work)

    def on_after_backward(self, trainer: Any, pl_module: Any) -> None:
        self._safe(lambda: self.c.gradients(self.clip, self.scaled))

    def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
        def work() -> None:
            self.updates += 1
            self.c.commit_gradients()
            if self._looking:
                self.c.before_update()
                self._want = True
        self._safe(work)

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        def work() -> None:
            step = int(trainer.global_step)
            if self._want:                               # the update of this look has happened
                opt = trainer.optimizers[0]
                self.c.after_update(getattr(opt, "optimizer", opt))
                values = self.c.finish_look()
                self._looking = self._want = False
                self.looks += 1
                self.folder.add("head_stats.jsonl", {"kind": "look", "step": step, "values": {
                    k: [float(f"{a:.6g}"), float(f"{b:.6g}")] for k, (a, b) in values.items() if a - a == 0 and b - b == 0}})
                if self.looks == 1:
                    self._say(trainer)
            if step - self._last_write >= self.write:
                self._average(trainer, step)
                self._say(trainer)
            if step and step % self.points_every == 0 and step != self._points_at:
                self._points(trainer)
        self._safe(work)

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        def work() -> None:
            self._average(trainer, int(trainer.global_step))
            if self._points_at != int(trainer.global_step):
                self._points(trainer)
            self.folder.meta["status"] = "finished"
            self._say(trainer)
            for s in self.folder.meta["said"]:
                print(f"[recorder] {s}", flush=True)
            self.c.close()
        self._safe(work)
        self.c = None

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        def work() -> None:
            self._average(trainer, int(trainer.global_step))
            self.folder.meta["status"] = "training stopped"
            self.folder.meta["problems"].append(f"the training stopped with {type(exception).__name__}")
            self._say(trainer)
            self.c.close()
        self._safe(work)
        self.c = None

    # ------------------------------------------------------------------ writing
    def _average(self, trainer: Any, step: int) -> None:
        values = self.c.every.take()
        if values:
            opt = trainer.optimizers[0]
            values["lr"] = [float(getattr(opt, "optimizer", opt).param_groups[0]["lr"]), 0.0, 1]
            self.folder.add("head_stats.jsonl", {"kind": "all", "step": step, "steps": step - self._last_write, "values": {
                k: [float(f"{m:.6g}"), float(f"{s:.4g}"), n] for k, (m, s, n) in values.items()}})
        self._last_write = step

    def _points(self, trainer: Any) -> None:
        self._points_at = int(trainer.global_step)
        p = self.c.points_m()
        if p is not None:
            self.folder.add("points.jsonl", {"step": self._points_at, "points": p})

    def _say(self, trainer: Any) -> None:
        """What works and what does not, in sentences: the smoke test is read from here."""
        c, m = self.c, self.folder.meta
        opts = [getattr(o, "optimizer", o) for o in trainer.optimizers]
        m["groups"] = [{"lr": float(g.get("lr", 0)), "weight_decay": float(g.get("weight_decay", 0)), "weights": sum(p.numel() for p in g["params"])}
                       for o in opts for g in o.param_groups]
        m["problems"] = [p for p in m["problems"] if not p.startswith("group ")] + [f"group {k}: {v}" for k, v in c.problems.items()]
        total = time.perf_counter() - self.started
        m |= {"step": int(trainer.global_step), "looks": self.looks, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "seconds": round(total, 1), "recorder_seconds": round(self.seconds, 2)}
        said = [f"{self.updates} weight updates seen in {self.batches} batches.",
                f"Clip value {self.clip:g}." if self.clip else "No gradient clipping found in this training.",
                f"Precision {m['precision']}" + (": gradients cannot be read, use bf16-mixed." if self.scaled else "."),
                f"{m['layers']} decoder layers, {m['learned']} learned queries, {m['memory']} memory slots."
                if c.head is not None else "No detection head found in this model: only losses and gradients are recorded."]
        if self.looks:
            again = {n for n in getattr(c, "calls", {}).values() if n > 1}
            said += [f"{g[0].upper()}{g[1:]}: " + ("recorded." if g in c.filled else
                     f"switched off, {c.problems[g]}" if g in c.problems else "nothing to record in the batches so far.") for g in GROUPS]
            if again:
                said.append("Warning: a decoder layer was read more than once per step; the sensor values are not reliable.")
            said.append(f"The recorder took {self.seconds:.1f} s of {total:.0f} s ({100 * self.seconds / max(total, 1e-9):.1f} %).")
        elif self.batches:
            said.append("No batch looked at yet: that happens with the first weight update.")
        m["said"] = said
        self.folder.save_meta()


class GtStepCheckpoints(_pl.Callback):
    """Weights only, at chosen optimizer steps, at the start (0) and at the end. ``steps``: "0,100,300,1000,3000"."""

    def __init__(self, folder: str, steps: str = "0,100,300,1000,3000", at_end: bool = True, min_free_gb: float = 20.0) -> None:
        super().__init__()
        self.folder, self.at_end, self.min_free = str(folder), bool(at_end), float(min_free_gb)
        self.steps = sorted({int(s) for s in str(steps).replace(";", ",").split(",") if s.strip()})
        self.done: set[int] = set()

    def _save(self, trainer: Any, step: int) -> None:
        if step in self.done:
            return
        self.done.add(step)
        if int(getattr(trainer, "world_size", 1) or 1) > 1:
            print("[checkpoints] only for a training on one GPU: nothing saved", flush=True)
            return
        t = time.perf_counter()
        path = os.path.join(self.folder, f"step_{step:07d}.ckpt")
        try:
            os.makedirs(self.folder, exist_ok=True)
            free = shutil.disk_usage(self.folder).free / 1e9
            if free < self.min_free:
                print(f"[checkpoints] step {step} NOT saved: {free:.0f} GB free, {self.min_free:g} GB must stay free", flush=True)
                return
            trainer.save_checkpoint(path, weights_only=True)
            print(f"[checkpoints] {path}: {os.path.getsize(path) / 1e6:.0f} MB in {time.perf_counter() - t:.1f} s", flush=True)
        except Exception as e:
            print(f"[checkpoints] step {step} NOT saved, the training goes on: {type(e).__name__}: {e}", flush=True)

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        if 0 in self.steps and int(trainer.global_step) == 0:
            self._save(trainer, 0)

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        if int(trainer.global_step) in self.steps:
            self._save(trainer, int(trainer.global_step))

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        if self.at_end:
            self._save(trainer, int(trainer.global_step))


def register() -> None:
    """Make the callbacks known to the config-driven callback table of the training (idempotent)."""
    from ..callback_names import register_short

    register_short(GtHeadRecorder, GtStepCheckpoints, GtTrainingLedger)

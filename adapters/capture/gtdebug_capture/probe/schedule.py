"""When to probe (pure stdlib; driven by the Lightning hooks in ``probe.lightning``).

Lightning order per optimizer step (automatic optimisation): ``on_train_batch_start`` -> forward/backward ->
optimizer step (``trainer.global_step`` += 1) -> ``on_train_batch_end``. With gradient accumulation the step only
advances on the last micro-batch, so a probe is due only at an ``on_train_batch_end`` where ``global_step`` changed
since the previous one (i.e. right after an optimizer step), never between micro-batches.

Checkpoint probes: ``on_save_checkpoint`` runs while the checkpoint dict is assembled (file not written yet, path
unknown). The probe is therefore *deferred* to the next ``on_train_batch_start`` (or ``on_train_end``): no optimizer
step happens in between, so the probed weights are exactly the checkpointed ones, and the file path is known.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Due:
    step: int
    trigger: str
    checkpoint: bool = False


class ProbeScheduler:
    def __init__(self, every_n_steps: int = 0, on_checkpoint: bool = True, at_train_start: bool = False,
                 at_train_end: bool = True) -> None:
        self.every_n_steps = max(0, int(every_n_steps))
        self.on_checkpoint = bool(on_checkpoint)
        self.at_train_start = bool(at_train_start)
        self.at_train_end = bool(at_train_end)
        self.last_seen_step: int | None = None     # global_step at the previous on_train_batch_end
        self.probed_steps: set[int] = set()
        self.pending_checkpoint: int | None = None  # step of a checkpoint whose probe is deferred
        self.started = False

    # ------------------------------------------------------------------------------------------------ events
    def train_start(self, step: int) -> Due | None:
        self.last_seen_step = int(step)
        self.started = True
        if self.at_train_start and step not in self.probed_steps:
            return Due(int(step), "train_start")
        return None

    def batch_end(self, step: int) -> Due | None:
        """After a training batch. Due only right after an optimizer step that lands on the every-N grid."""
        step = int(step)
        prev, self.last_seen_step = self.last_seen_step, step
        if prev is not None and step == prev:
            return None  # gradient accumulation: no optimizer step on this micro-batch
        if self.every_n_steps and step > 0 and step % self.every_n_steps == 0 and step not in self.probed_steps:
            return Due(step, "every_n_steps")
        return None

    def checkpoint_saved(self, step: int) -> None:
        if self.on_checkpoint:
            self.pending_checkpoint = int(step)

    def batch_start(self, step: int) -> Due | None:
        """Before a training batch: a deferred checkpoint probe runs here (weights == checkpoint weights)."""
        return self._take_checkpoint(int(step))

    def train_end(self, step: int) -> Due | None:
        due = self._take_checkpoint(int(step))
        if due is not None:
            return due
        if self.at_train_end and int(step) not in self.probed_steps:
            return Due(int(step), "train_end")
        return None

    def _take_checkpoint(self, step: int) -> Due | None:
        if self.pending_checkpoint is None:
            return None
        ck, self.pending_checkpoint = self.pending_checkpoint, None
        if ck != step:  # an optimizer step happened since the save: the weights are no longer the checkpoint's
            return Due(step, "checkpoint", checkpoint=False)
        return Due(step, "checkpoint", checkpoint=True)

    def done(self, step: int) -> None:
        self.probed_steps.add(int(step))

    def already_probed(self, step: int) -> bool:
        return int(step) in self.probed_steps

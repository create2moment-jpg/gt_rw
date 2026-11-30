"""Bundle writer for probe bundles: a normal schema-1.x bundle plus ``manifest.training`` (pure stdlib).

``manifest.training`` = ``{training_run_id, step, epoch, checkpoint_path, wall_time, trigger, probe_set,
explain_frames, index}``. Every other part of the bundle is exactly what ``run_capture`` writes, so a probe bundle
opens in every workbench tab; the Training timeline tab groups them by ``training_run_id``.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from ..bundle_writer import BundleWriter

TRAINING_KEYS = ("training_run_id", "step", "epoch", "checkpoint_path", "wall_time", "trigger")


def training_block(training_run_id: str, step: int, epoch: int | None, *, checkpoint_path: str | None = None,
                   trigger: str = "every_n_steps", wall_time: str | None = None, **extra: Any) -> dict:
    return {"training_run_id": training_run_id, "step": int(step), "epoch": None if epoch is None else int(epoch),
            "checkpoint_path": checkpoint_path, "trigger": trigger,
            "wall_time": wall_time or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **extra}


class TrainingBundleWriter(BundleWriter):
    def __init__(self, *args: Any, training: dict, **kwargs: Any) -> None:
        missing = [k for k in TRAINING_KEYS if k not in training]
        if missing:
            raise ValueError(f"manifest.training is missing {missing}")
        self.training = dict(training)
        super().__init__(*args, **kwargs)

    def manifest(self) -> dict:
        m = super().manifest()
        m["training"] = self.training
        return m

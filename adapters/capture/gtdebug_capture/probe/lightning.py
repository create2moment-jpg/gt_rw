"""``GtWorkbenchProbe``: the Lightning callback (imports pytorch_lightning; everything else stays lazy).

Enable it in a training run without editing any reference file (integration change set ``training_probe``)::

    python -B -m gt_workbench_train_probe --config_name <cfg> ... \\
        --overrides trainer.callbacks.GtWorkbenchProbe.config_file=/abs/path/training_probe.toml

``trainer.callbacks`` is the reference's config-driven callback table (``xtorch/training/trainer_config.py``:
instantiated by ``CallbackConfigParser`` in ``to_kwargs``); :func:`register` puts this class into
``CallbackRegistry`` first. Keyword arguments override the TOML; ``enabled`` defaults to False in both.

Hook -> controller mapping (rank gating, scheduling and failure isolation live in ``controller.py``):
``on_train_start``, ``on_train_batch_start`` (deferred checkpoint probe, batch-snapshot hooks on),
``on_train_batch_end`` (every-N probe after the optimizer step, snapshot hooks off), ``on_save_checkpoint``
(mark only), ``on_train_end``, ``on_exception`` (release hooks).
"""
from __future__ import annotations

import importlib
from typing import Any

from .config import load_probe_config
from .controller import ProbeController, TrainerFacts


def _lightning() -> Any:
    try:
        return importlib.import_module("pytorch_lightning")
    except ImportError:
        return importlib.import_module("lightning.pytorch")


_pl = _lightning()


def checkpoint_path_of(trainer: Any) -> str | None:
    """Newest checkpoint file known to the trainer's ModelCheckpoint callbacks (None if none was written)."""
    import os

    cands = []
    for cb in getattr(trainer, "checkpoint_callbacks", None) or []:
        for attr in ("_last_checkpoint_saved", "last_model_path", "best_model_path"):
            p = getattr(cb, attr, None)
            if p and os.path.isfile(str(p)):
                cands.append(str(p))
    if not cands:
        return None
    return max(cands, key=lambda p: os.path.getmtime(p))


def facts_of(trainer: Any, with_checkpoint: bool = False) -> TrainerFacts:
    logger = getattr(trainer, "logger", None)
    hint = None
    if logger is not None:
        try:
            hint = f"{logger.name}_v{logger.version}"
        except Exception:
            hint = None
    return TrainerFacts(is_global_zero=bool(getattr(trainer, "is_global_zero", True)),
                        global_step=int(getattr(trainer, "global_step", 0)),
                        epoch=getattr(trainer, "current_epoch", None),
                        world_size=int(getattr(trainer, "world_size", 1) or 1), run_hint=hint,
                        checkpoint_resolver=(lambda: checkpoint_path_of(trainer)) if with_checkpoint else None)


class GtWorkbenchProbe(_pl.Callback):
    def __init__(self, config_file: str | None = None, **overrides: Any) -> None:
        super().__init__()
        self.cfg = load_probe_config(config_file, **overrides)
        self.controller = ProbeController(self.cfg)

    # Lightning hooks ------------------------------------------------------------------------------------------
    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        self.controller.on_train_start(pl_module, facts_of(trainer))

    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        self.controller.on_train_batch_start(pl_module, facts_of(trainer, with_checkpoint=True), batch)

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        self.controller.on_train_batch_end(pl_module, facts_of(trainer))

    def on_save_checkpoint(self, trainer: Any, pl_module: Any, checkpoint: dict) -> None:
        self.controller.on_save_checkpoint(facts_of(trainer))

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        self.controller.on_train_end(pl_module, facts_of(trainer, with_checkpoint=True))

    def on_exception(self, trainer: Any, pl_module: Any, exception: BaseException) -> None:
        self.controller.on_exception()


def register() -> type:
    """Register :class:`GtWorkbenchProbe` with the reference's ``CallbackRegistry`` (idempotent)."""
    from xtorch.config.registry.callback_registry import CallbackRegistry

    try:
        CallbackRegistry.get("GtWorkbenchProbe")
    except Exception:
        CallbackRegistry.register_class(GtWorkbenchProbe)
    return GtWorkbenchProbe

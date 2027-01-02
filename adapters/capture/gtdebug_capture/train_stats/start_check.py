"""Once, at the start of a training: what it is set to, and how much of the checkpoint arrived in the model."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from typing import Any

from .collect import part_of
from .ledger_data import clean


def _try(work: Callable[[], Any]) -> Any:
    """A setting that cannot be read here is ``null`` in the file, never a guess and never an error."""
    try:
        return work()
    except Exception:
        return None


def _finite_int(v: Any) -> int | None:
    return int(v) if isinstance(v, (int, float)) and v == v and abs(v) != float("inf") else None


def warmup_steps(scheduler: Any) -> int | None:
    """Steps in which the learning rate rises; 0 for a plan without a rise; None if the kind of plan is not known."""
    if scheduler is None:
        return None
    for name in ("warmup_steps", "_warmup_steps"):          # the project's cosine plan keeps the second
        own = getattr(scheduler, name, None)
        if own is not None:
            return int(own)
    kind = type(scheduler).__name__
    if kind == "LinearLR":
        return int(scheduler.total_iters) if scheduler.end_factor > scheduler.start_factor else 0
    if kind == "SequentialLR":
        first = scheduler._schedulers[0]
        rising = type(first).__name__ == "LinearLR" and first.end_factor > first.start_factor
        return int(scheduler._milestones[0]) if rising else warmup_steps(first)
    return 0 if kind in ("CosineAnnealingLR", "CosineAnnealingWarmRestarts") else None       # torch's: no rise


def clip_value(module: Any, trainer: Any) -> float | None:
    v = getattr(module, "_gradient_clip_val", None)          # the temporal training moves it away from the trainer
    v = getattr(trainer, "gradient_clip_val", None) if v is None else v
    return float(v) if v else None


def settings(trainer: Any, module: Any, *, head_path: str | None, checkpoint: str, config: str) -> dict[str, Any]:
    own: Any = getattr(module, "_config", None)
    plan: Any = getattr(own, "lr_scheduler_config", None)
    data: Any = getattr(getattr(trainer, "datamodule", None), "_config", None)
    groups = _try(lambda: [g for o in trainer.optimizers for g in getattr(o, "optimizer", o).param_groups]) or []

    def seed() -> int | None:
        v = getattr(own, "seed", None)
        v = os.environ.get("PL_GLOBAL_SEED") if v is None else v
        return None if v is None else int(v)

    def planned() -> int | None:
        steps, epochs = getattr(trainer, "max_steps", -1), _finite_int(getattr(trainer, "max_epochs", None))
        if steps and steps > 0:
            return int(steps)
        each = epoch_steps()
        return epochs * each if epochs and epochs > 0 and each else None

    def epoch_steps() -> int | None:
        n = _finite_int(trainer.num_training_batches)
        every = max(int(getattr(module, "_update_every_n_steps", 1) or 1), int(trainer.accumulate_grad_batches))
        return None if n is None else n // every

    def frozen() -> list[str]:
        trained: dict[str, bool] = {}
        for n, p in module.named_parameters():
            part = part_of(n, head_path)
            trained[part] = trained.get(part, False) or p.requires_grad
        return [k for k, v in trained.items() if not v]

    return {
        "seed": _try(seed),
        "lr_now": _try(lambda: float(groups[0]["lr"])),
        "lr_peak": _try(lambda: float(plan.learning_rate) if plan is not None else max(float(g.get("initial_lr", g["lr"])) for g in groups)),
        "warmup_steps": _try(lambda: warmup_steps(trainer.lr_scheduler_configs[0].scheduler)),
        "planned_steps": _try(planned),
        # Lightning turns ``max_time`` into a Timer callback: a run cut by the clock did not end early
        "time_limit": _try(lambda: any(type(c).__name__ == "Timer" for c in trainer.callbacks)),
        "epoch_steps": _try(epoch_steps),                                     # weight updates
        "epoch_batches": _try(lambda: _finite_int(trainer.num_training_batches)),
        "batch": _try(lambda: int(data.batch_size_train)),
        "workers": _try(lambda: int(data.num_workers_train)),
        "precision": _try(lambda: str(trainer.precision)),
        "clip": _try(lambda: clip_value(module, trainer)),
        "nan_limit": _try(lambda: int(module._tolerated_nan_gradients_per_epoch)),
        "weight_decay": _try(lambda: max(float(g["weight_decay"]) for g in groups)),
        "checkpoint": os.path.basename(checkpoint) or None,       # no folder of this machine goes into the file
        "config": config or None,
        "validation": _try(lambda: bool(trainer.limit_val_batches)),
        "frozen": _try(frozen) or [],
    }


def load_checkpoint(path: str) -> dict[str, Any]:
    """The weights of a checkpoint on the CPU, read as the training itself reads them."""
    from xtorch.training.checkpoint.loading import load

    state = load(path, map_location="cpu")["state_dict"]
    try:
        from xtorch_usecases.multimodal.common.checkpoint_loading import migrate_legacy_encoder_keys
    except ImportError:
        return state
    return migrate_legacy_encoder_keys(state)


def fingerprint(module: Any, *, head_path: str | None) -> dict[str, str]:
    """{part: first 16 of the sha256 over names, types, shapes and bytes of its start weights}, parts as in ``weights``.
    Same fingerprint = the same weights bit for bit."""
    import torch

    parts: dict[str, Any] = {}
    for name, value in sorted(module.state_dict().items()):
        if not torch.is_tensor(value):
            continue
        h = parts.setdefault(part_of(name, head_path), hashlib.sha256())
        h.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode())
        h.update(memoryview(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return {part: h.hexdigest()[:16] for part, h in sorted(parts.items())}


def weights(module: Any, checkpoint: str, *, head_path: str | None) -> dict[str, Any]:
    """Per part: how many numbers of the model equal the checkpoint, differ, are missing there or have another shape.
    The checkpoint stays on the CPU; the model's tensors are brought over one at a time and nothing is kept."""
    if not checkpoint:
        return {"compared": False, "why": "no checkpoint was given: new weights, or what the config loads by itself", "parts": {}}
    try:
        state = dict(load_checkpoint(checkpoint))
        parts: dict[str, dict[str, int]] = {}
        for name, mine in module.state_dict().items():
            row = parts.setdefault(part_of(name, head_path), {"weights": 0, "same": 0, "changed": 0, "missing": 0, "shape": 0})
            n = mine.numel()
            row["weights"] += n
            other = state.pop(name, None)
            if other is None:
                row["missing"] += n
            elif other.shape != mine.shape:
                row["shape"] += n
            else:
                here = mine.detach().cpu()
                row["same" if bool((here == other.to(here.dtype)).all()) else "changed"] += n
    except Exception as e:
        return {"compared": False, "why": clean(f"the checkpoint could not be compared: {type(e).__name__}: {e}")[:400], "parts": {}}
    return {"compared": True, "why": None, "parts": parts}

"""Training probe (W27, docs/architecture/SETTINGS_DIAGNOSTICS_TRAINING_PROBE_DESIGN.md §W27): see the learning
process of a (huge, multi-GPU) training run without recording every step.

A Lightning callback, :class:`GtWorkbenchProbe`, evaluates a small fixed probe set (20-50 frames, warm-up frames for
the temporal memory) in eval mode on global rank 0 every N steps and/or at each checkpoint, writes one standard
capture bundle per probe step (explain tensors on a few frames) with ``manifest.training``, keeps an index per
training run and at most ``max_probes`` bundles; optionally it records what the loss saw for one training batch
(Hungarian assignment per layer, DN queries) without an extra forward.

Modules (stdlib unless noted; torch / lightning / the reference are imported lazily):
  config          ProbeConfig, TOML loading, frame selection and warm-up windows
  schedule        when a probe is due (every-N after the optimizer step, deferred checkpoint probes)
  controller      rank-0 gating, failure isolation, index updates, retention, cost bookkeeping
  index           bundle naming, the per-run index, uniform thinning, output root (W24 cache resolver)
  state           TrainingStateGuard: RNG / modes / buffers / temporal attributes / flags save + restore + verify
  writer          TrainingBundleWriter (manifest.training)
  cost            bytes / seconds model of a probe, calibration from the index
  source          probe batches from the eval data module (torch + reference)
  runner          the eval-mode capture on the training module (torch + reference)
  batch_snapshot  training-batch snapshot hooks on FusionHeadLoss (torch glue; pure formatting helpers)
  lightning       GtWorkbenchProbe + register() for the reference CallbackRegistry (imports pytorch_lightning)
  equivalence     GPU-machine checks: probe on/off gives bit-identical training (toy model + real-run compare)

``from gtdebug_capture.probe import GtWorkbenchProbe`` imports Lightning only at that moment.
"""
from __future__ import annotations

from typing import Any

PROBE_VERSION = "1.0.0"

__all__ = ["PROBE_VERSION", "GtWorkbenchProbe", "register"]


def __getattr__(name: str) -> Any:
    if name in ("GtWorkbenchProbe", "register"):
        from . import lightning

        return getattr(lightning, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Run the reference's own detection evaluator on the captured frames (W38 phase C, ``run_capture --reference-metrics``).

The workbench scores detections with its own matcher (``backend/gtdebug_backend/matching.py``, a mirror of
``SD/metrics/detection_matcher.py``). The reference reports ``DetectionMetric`` (nuScenes protocol: AP over
0.5 / 1 / 2 / 4 m, per-class true-positive errors, a metric per FOV sector). This module feeds the **same model
outputs and batches** to the task's own metric objects (``task.metrics``, built by ``SparseDetectionTask._build_metrics``
at ``SD/task.py:1354-1400``: ``..._nuscenes_detection`` for the full circle and one ``..._nuscenes_detection_fov_<name>``
per sector of ``fov_metric_ranges_deg``) exactly as the reference's inference module does
(``InferenceMetricContainer.update``: ``metric.update(predictions_access_function(preds), targets_access_function(batch))``),
and writes the computed numbers to ``manifest.reference_metrics``. Off by default; the workbench shows them labelled
"reference evaluator" next to its own numbers.

Safety: the reference metric would write parquet files and plots to the task's storage / plot folders; both are switched
off on the metric objects of this process (``storage_folder`` / ``plot_folder`` = None), nothing is written outside the
bundle. Without ground truth (raw recordings, ``--source scene``) the evaluator is skipped with a note.
No torch import: the objects are duck-typed, so the logic is testable with fakes.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

EVALUATOR = "DetectionMetric (nuScenes detection protocol, SD/metrics/detection_metric.py)"
DETECTION_ID = "nuscenes_detection"
MAX_KEYS_PER_SUBSET = 600
MAX_ERRORS = 3          # an evaluator that failed this many updates is dropped for the rest of the run


def skip_reason(args: Any, *, has_gt: bool = True) -> str | None:
    """Why the reference evaluator cannot run for these capture options (None = it can)."""
    if getattr(args, "no_model", False):
        return "--no-model: there are no detections to evaluate"
    if getattr(args, "source", "loomy") == "scene":
        return "--source scene: a raw recording has no ground truth, the evaluator needs labels"
    if not has_gt:
        return "the run has no ground truth"
    return None


def sector_of(metric_identifier: str) -> str | None:
    """``"all"`` for ``<task>_nuscenes_detection``, the sector name for ``..._nuscenes_detection_fov_<name>``, else None
    (tracking, elliptic and other metrics are not run)."""
    i = metric_identifier.find(DETECTION_ID)
    if i <= 0 or metric_identifier[i - 1] != "_":
        return None
    tail = metric_identifier[i + len(DETECTION_ID):]
    if tail == "":
        return "all"
    return tail[5:] if tail.startswith("_fov_") and len(tail) > 5 else None


def select_registries(registries: Iterable[Any]) -> dict[str, Any]:
    """``{sector: registry}`` of the detection metrics of a task (duck-typed ``MetricRegistry``)."""
    out: dict[str, Any] = {}
    for reg in registries:
        sec = sector_of(str(getattr(reg, "metric_identifier", "")))
        if sec is not None and sec not in out:
            out[sec] = reg
    return out


def clean(value: Any, depth: int = 0) -> Any:
    """JSON-safe copy of a metric value: numbers (NaN / inf -> None), strings, bools, dicts and short lists; torch / numpy
    scalars through ``.item()``, arrays through ``.tolist()`` when small; anything else is dropped (None)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if depth > 6:
        return None
    if isinstance(value, dict):
        # the ``all.*`` headline keys (all.mAP, all.m<ERR>, all.num_samples) are never cut by the key cap
        items = sorted(value.items(), key=lambda kv: not str(kv[0]).startswith("all."))
        return {str(k): clean(v, depth + 1) for k, v in items[:MAX_KEYS_PER_SUBSET]}
    if isinstance(value, (list, tuple)):
        return [clean(v, depth + 1) for v in value[:200]]
    item, tolist, numel = getattr(value, "item", None), getattr(value, "tolist", None), getattr(value, "numel", None)
    n = numel() if callable(numel) else getattr(value, "size", None)
    try:
        if callable(item) and n == 1:
            return clean(item(), depth + 1)
        if callable(tolist) and isinstance(n, int) and n <= 200:
            return clean(tolist(), depth + 1)
    except (ValueError, TypeError, RuntimeError):
        return None
    return None


class ReferenceMetrics:
    """The reference's detection metrics of one task, fed frame by frame and computed at the end."""

    def __init__(self, registries: dict[str, Any], *, score_threshold: float | None = None) -> None:
        self.registries = dict(registries)
        self.score_threshold = score_threshold
        self.updates = 0
        self.errors: dict[str, str] = {}
        self._failures: dict[str, int] = {}
        for reg in self.registries.values():
            m = reg.metric
            for attr in ("storage_folder", "plot_folder", "_class_confusion_metric"):
                if hasattr(m, attr):   # nothing is written outside the bundle (module docstring)
                    setattr(m, attr, None)

    def update(self, predictions: Any, batch: Any) -> None:
        """One forward's model output and dataset batch, as ``InferenceMetricContainer.update`` does."""
        self.updates += 1
        for sec, reg in self.registries.items():
            if self._failures.get(sec, 0) >= MAX_ERRORS:
                continue
            try:
                reg.metric.update(reg.predictions_access_function(predictions), reg.targets_access_function(batch))
            except Exception as e:  # the evaluator must never stop the capture
                self._failures[sec] = self._failures.get(sec, 0) + 1
                self.errors[sec] = f"update failed: {type(e).__name__}: {e}"[:300]

    def finish(self, compute: Callable[[Any], Any] | None = None,
               context: Callable[[], AbstractContextManager[Any]] | None = None) -> dict[str, Any]:
        """``manifest.reference_metrics``: ``{evaluator, forwards, score_threshold, sectors: {name: {subset:
        {metric: value}}}, errors, notes}``.

        ``context`` makes the grad context of ``update`` (``torch.inference_mode()``, or ``no_grad`` with attribution)
        wrap the compute as well: the metric states were fed under it and are inference tensors, which a plain
        ``no_grad`` compute may not modify in place. ``_class_confusion_metric`` is set to None (nothing is written
        outside the bundle), so the reference's subclass confusion output is not part of the numbers."""
        sectors: dict[str, Any] = {}
        errors = dict(self.errors)
        for sec, reg in self.registries.items():
            if self._failures.get(sec, 0) >= MAX_ERRORS:
                continue
            try:
                with (context() if context is not None else nullcontext()):
                    res = (compute or (lambda m: m.compute()))(reg.metric)
                sectors[sec] = clean(res)
            except Exception as e:
                errors[sec] = f"compute failed: {type(e).__name__}: {e}"[:300]
        out: dict[str, Any] = {"evaluator": EVALUATOR, "forwards": self.updates, "score_threshold": self.score_threshold,
                               "sectors": sectors,
                               "notes": ["numbers of the reference's own evaluator on the captured frames; the workbench's "
                                         "matcher is a separate implementation (precision / recall at one score threshold)"]}
        if errors:
            out["errors"] = errors
        return out


def attach(caps: dict[str, dict], args: Any, *, notes: Callable[[str], None]) -> dict[str, ReferenceMetrics]:
    """One :class:`ReferenceMetrics` per captured task whose task object has detection metrics; the reasons for skipping
    go to ``notes`` (``caps[tid]`` holds ``"task"``, the ``SparseDetectionTask``)."""
    why = skip_reason(args)
    if why:
        notes(f"reference metrics skipped: {why}")
        return {}
    out: dict[str, ReferenceMetrics] = {}
    for tid, c in caps.items():
        task = c["task"]
        regs = select_registries(getattr(task, "metrics", None) or [])
        if not regs:
            notes(f"reference metrics skipped for task {tid}: the task has no detection metric (metric_configs is None)")
            continue
        cfg = getattr(task, "_config", None)
        thr = getattr(cfg, "eval_objectness_threshold", None)
        out[tid] = ReferenceMetrics(regs, score_threshold=float(thr) if isinstance(thr, (int, float)) else None)
        notes(f"reference metrics on: {', '.join(sorted(regs))} (task {tid}); storage and plot folders of the evaluator "
              "are switched off")
    return out

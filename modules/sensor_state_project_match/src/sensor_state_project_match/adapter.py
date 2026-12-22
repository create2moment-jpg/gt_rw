"""The adapter: our boxes in, the project's function called, our pairs out.

The function is NOT imported when the plug-in is loaded. Its place is given by the user, as ``module.path:function`` in the
environment variable :data:`ENV`; it is resolved on the first call. If it cannot be loaded (missing project, or a library of
it such as numba), :class:`Unavailable` is raised with the reason, and nothing else in ``sensor_state`` is affected.

How the function is fed (``function(distances, sortind, pred_scores, pred_box_ids, gt_box_ids, dist_threshold)`` returns
``(tp, fp, pred_ids, gt_ids, confidences)``): per class, a (labels x predictions) matrix of centre distances on the ground;
``sortind`` is OUR order (highest score first, equal scores by x, then y, then row), because the project's own
``np.argsort(...)[::-1]`` does not define the order of equal scores; labels go in with ascending row, so equal distances go to
the smaller row. Ignore regions are not given to the function (the project has none).
"""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from sensor_state.matching.port import Boxes, MatchRule, Pairs, tie_order

ENV = "SENSOR_STATE_PROJECT_MATCH_FUNCTION"
_SPEC = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")

NAME = "project_detection_metric"
VERSION = "1"


class Unavailable(RuntimeError):
    """The project's function cannot be used here; the text says why."""


def _resolve() -> Callable[..., Any]:
    spec = os.environ.get(ENV, "")
    if not spec:
        raise Unavailable(f"set {ENV}=module.path:function to say where the project's matching function is")
    if not _SPEC.match(spec):
        raise Unavailable(f"{ENV} must look like module.path:function")
    module, _, name = spec.partition(":")
    try:
        fn = getattr(importlib.import_module(module), name)
    except Exception as exc:  # a missing library of the project (for example the jit compiler) is a reason, not a crash
        raise Unavailable(f"the function cannot be loaded: {type(exc).__name__}: {exc}") from exc
    if not callable(fn):
        raise Unavailable(f"{spec} is not a function")
    return fn


class ProjectDetectionMetric:
    name = NAME
    version = VERSION

    def __init__(self, function: Callable[..., Any] | None = None) -> None:
        self._function = function

    def available(self) -> str | None:
        """None when the function can be used, else the reason."""
        try:
            self._get()
        except Unavailable as exc:
            return str(exc)
        return None

    def _get(self) -> Callable[..., Any]:
        if self._function is None:
            self._function = _resolve()
        return self._function

    def match(self, labels: Boxes, predictions: Boxes, rule: MatchRule) -> Pairs:
        fn = self._get()
        li = np.flatnonzero(~labels.ignore)
        li = li[np.argsort(labels.row[li], kind="stable")]
        pi = np.flatnonzero(~predictions.ignore)
        if li.size == 0 or pi.size == 0:
            return Pairs()
        lab, pred = labels.take(li), predictions.take(pi)
        groups = [(np.arange(lab.n), np.arange(pred.n))]
        if rule.same_class:
            groups = [(np.flatnonzero(lab.class_id == c), np.flatnonzero(pred.class_id == c)) for c in np.unique(lab.class_id)]
        out_l: list[int] = []
        out_p: list[int] = []
        out_d: list[float] = []
        for lg, pg in groups:
            if lg.size == 0 or pg.size == 0:
                continue
            ls, ps = lab.take(lg), pred.take(pg)
            dist = np.hypot(ls.x_m[:, None] - ps.x_m[None, :], ls.y_m[:, None] - ps.y_m[None, :])
            dist = np.where(np.isnan(dist), np.inf, dist)
            _, _, pred_ids, gt_ids, _ = fn(dist, tie_order(ps), ps.score, ps.row, ls.row, rule.distance_m)
            row_at = {int(r): i for i, r in enumerate(ls.row)}
            col_at = {int(r): j for j, r in enumerate(ps.row)}
            for g, p in zip(gt_ids, pred_ids, strict=True):
                out_l.append(int(g))
                out_p.append(int(p))
                out_d.append(float(dist[row_at[int(g)], col_at[int(p)]]))
        return Pairs(np.asarray(out_l, dtype=np.int64), np.asarray(out_p, dtype=np.int64), np.asarray(out_d, dtype=np.float64))

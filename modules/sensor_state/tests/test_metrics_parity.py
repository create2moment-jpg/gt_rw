"""P2: AP of ``metrics`` against the project's own accumulation (``_calculate_metrics``), without the project's environment.

The function is pure numpy under ``@jit`` in the same file as ``_match_boxes``. Its SOURCE is read from the read-only reference
(the path is in the variable below; without it the tests are skipped), run as plain Python with small stand-ins for its helpers
and compared on random detections. The interpolation and AP step is the nuScenes ``calc_ap`` (min recall 0.1, min precision 0.1).
Nothing of the project is copied into this repository.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sensor_state.metrics import numbers as nb

ENV = "SENSOR_STATE_PROJECT_MATCHER_SOURCE"
MIN_RECALL, MIN_PRECISION = 0.1, 0.1


class _MetricData:
    nelem = 101

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def _zeros(a: Any, b: Any) -> np.ndarray:
    return np.zeros(len(a))


def _cummean(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def _load_reference():
    path = os.environ.get(ENV)
    if not path or not Path(path).is_file():
        pytest.skip(f"set {ENV} to the reference file that defines _calculate_metrics (read-only) to run the AP parity test")
    node = next((n for n in ast.parse(Path(path).read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "_calculate_metrics"), None)
    if node is None:
        pytest.skip(f"{ENV} points to a file without _calculate_metrics")
    node.decorator_list = []
    node.returns = None
    for a in [*node.args.args, *node.args.kwonlyargs]:
        a.annotation = None
    scope: dict[str, Any] = {
        "np": np, "l2_distance": _zeros, "scale_iou": lambda a, b: np.ones(len(a)), "yaw_diff": _zeros, "cummean": _cummean,
        "DetectionMetricDataExtended": _MetricData, "_calc_light_sub_error": lambda *a: np.zeros(len(a[0])),
    }
    for name in ("TRANS_ERR", "VEL_ERR", "SCALE_ERR", "ORIENT_ERR", "MOTION_STATE_ERR", "ACCEL_ERR", "TURN_SIGNAL_LEFT_FN_ERR", "TURN_SIGNAL_LEFT_FP_ERR",
                 "TURN_SIGNAL_RIGHT_FN_ERR", "TURN_SIGNAL_RIGHT_FP_ERR", "BRAKE_LIGHT_FN_ERR", "BRAKE_LIGHT_FP_ERR"):
        scope[name] = name
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "<_calculate_metrics>", "exec"), scope)
    return scope["_calculate_metrics"]


@pytest.fixture(scope="module")
def reference():
    return _load_reference()


def project_ap(fn, is_tp: np.ndarray, scores: np.ndarray, n_labels: int) -> tuple[float, np.ndarray]:
    """Detections already sorted by score (the project sorts before it calls ``_calculate_metrics``)."""
    n = int(is_tp.sum())
    boxes = SimpleNamespace(centers_xy=np.zeros((n, 2)), velocities=np.zeros((n, 2)), dimensions=np.zeros((n, 3)), orientations=np.zeros(n),
                            motion_states=np.zeros(n), accelerations=np.zeros((n, 2)), vehicle_light_classes=np.zeros((n, 3)),
                            vehicle_light_probs=np.zeros((n, 9)))
    data, _ = fn(is_tp.astype(int), (~is_tp).astype(int), scores, scores[is_tp], boxes, boxes, n_labels)
    prec = np.asarray(data.precision)
    first = round(100 * MIN_RECALL) + 1  # calc_ap of the nuScenes devkit
    ap = float(np.mean(np.clip(prec[first:] - MIN_PRECISION, 0.0, None)) / (1.0 - MIN_PRECISION))
    return ap, prec


def draw(rng: np.random.Generator, ties: bool) -> tuple[np.ndarray, np.ndarray, int]:
    n = int(rng.integers(5, 200))
    scores = np.round(rng.uniform(0.05, 1.0, n), 1 if ties else 6)
    is_tp = rng.random(n) < rng.uniform(0.2, 0.95)
    if not is_tp.any():
        is_tp[0] = True
    n_labels = int(is_tp.sum() + rng.integers(0, 60))
    order = np.argsort(scores)[::-1]  # the project: argsort(...)[::-1], equal scores last first
    return scores[order], is_tp[order], n_labels


@pytest.mark.parametrize("ties", [False, True], ids=["no_ties", "ties"])
def test_ap_is_the_project_ap_on_random_detections(reference, ties: bool):
    rng = np.random.default_rng(11)
    for _ in range(300):
        scores, is_tp, n_labels = draw(rng, ties)
        expected, _ = project_ap(reference, is_tp, scores, n_labels)
        got = nb.average_precision(scores, is_tp, n_labels, np.arange(scores.size))  # the project's order of equal scores is the given one
        assert got == pytest.approx(expected, abs=1e-9)


def test_ap_of_the_design_example_is_the_project_ap(reference):
    scores, is_tp = np.array([0.9, 0.8]), np.array([True, True])
    ap, prec = project_ap(reference, is_tp, scores, 4)
    assert ap == pytest.approx(40 / 90) and nb.average_precision(scores, is_tp, 4) == pytest.approx(ap)
    assert prec[:51].min() == pytest.approx(1.0) and prec[51:].max() == 0.0

"""What the core decides for every matcher: the result of every label and prediction, and the errors of every pair.

The pairs come from one matching pass at the lowest score stored. The score limit of a rule only sets the result
(IMPROVEMENTS.md B): a pair with score >= limit is a hit; a label whose pair is under the limit is ``below_score``; a
label without a pair is a ``miss``. A prediction without a label is ``false`` when its score reaches the limit, and
``below_score`` (no label) when it does not. Labels or predictions outside the supported range are ``not_supported``;
predictions taken by an ignore region are ``ignored``. Inside the supported range but outside the evaluated one (DR-45): ``outside_range``.
"""

from __future__ import annotations

import numpy as np

HIT, MISS, FALSE, BELOW_SCORE, IGNORED, NOT_SUPPORTED, PAIRED, OUTSIDE_RANGE = range(8)
RESULT_NAMES = ("hit", "miss", "false", "below_score", "ignored", "not_supported", "paired", "outside_range")


def wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    """Angle in degrees wrapped to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def classify_labels(n_labels: int, label_supported: np.ndarray, pair_label: np.ndarray, pair_pred: np.ndarray,
                    pred_score: np.ndarray, pred_limit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Result code of every label and the prediction index of its pair (-1 without). ``pred_limit``: the score limit
    that applies to each prediction (by its class). Indices are positions in the arrays the caller gave."""
    partner = np.full(n_labels, -1, dtype=np.int64)
    partner[pair_label] = pair_pred
    code = np.full(n_labels, MISS, dtype=np.int8)
    paired = partner >= 0
    reach = np.zeros(n_labels, dtype=bool)
    reach[paired] = pred_score[partner[paired]] >= pred_limit[partner[paired]]
    code[paired] = np.where(reach[paired], HIT, BELOW_SCORE)
    code[~label_supported] = NOT_SUPPORTED
    return code, partner


def classify_predictions(n_preds: int, pred_supported: np.ndarray, pair_pred: np.ndarray, absorbed: np.ndarray,
                         pred_score: np.ndarray, pred_limit: np.ndarray) -> np.ndarray:
    """Result code of every prediction: ``PAIRED`` for those that belong to a label (their row is the label's)."""
    code = np.where(pred_score >= pred_limit, FALSE, BELOW_SCORE).astype(np.int8)
    code[absorbed] = np.where(pred_score[absorbed] >= pred_limit[absorbed], IGNORED, BELOW_SCORE)
    code[~pred_supported] = NOT_SUPPORTED
    code[pair_pred] = PAIRED
    return code


def pair_errors(label: dict[str, np.ndarray], pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Errors of aligned pairs, prediction minus label. Keys of both dicts: x, y, length, yaw_deg, vx, vy (vx, vy may be
    NaN = unknown). ``speed_error`` is the difference of the absolute speeds; ``yaw_error_deg`` is signed in [-180, 180).
    An error with an unknown side is NaN (unknown, never 0)."""
    return {
        "x_error_m": pred["x"] - label["x"],
        "y_error_m": pred["y"] - label["y"],
        "speed_error_m_s": np.hypot(pred["vx"], pred["vy"]) - np.hypot(label["vx"], label["vy"]),
        "vx_error_m_s": pred["vx"] - label["vx"],
        "vy_error_m_s": pred["vy"] - label["vy"],
        "yaw_error_deg": np.asarray(wrap_deg(pred["yaw_deg"] - label["yaw_deg"])),
        "length_error_m": pred["length"] - label["length"],
    }

"""Difference of the detections of two runs in one frame, without ground truth.

Only detections with score >= ``score_thr`` take part. Pairs come from the workbench matcher (``matching.match_frame``, greedy by
centre distance, strict ``<`` ``dist_thr``) with run A's detections in the role of the ground truth, so it is the same rule as everywhere
else (highest score first, nearest free object), not a second matcher. Two passes: same class, then the objects left over with any
class (a pair there is a class change). Per frame:

- ``only_a`` / ``only_b``: detections without a partner in the other run;
- ``moved``: same-class pairs whose centres are more than ``MOVED_EPS`` apart, ``moved_mean`` their mean distance (m);
- ``class_changed``: pairs of different classes;
- ``score = only_a + only_b + class_changed + sum over same-class pairs of distance / dist_thr``: every object adds between 0 and 1
  (a class change counts a full 1). 0 means identical detections.
"""
from __future__ import annotations

from typing import Any

from ..matching import FP, TP, match_frame

MOVED_EPS = 0.05     # m: smaller centre differences do not count as moved (the tolerance of compare_bundles); the score still adds them


def _objs(dets: list[dict], score_thr: float) -> list[dict]:
    return [{"id": k, "cls": d["cls"], "center": d["center"], "score": d["score"]}
            for k, d in enumerate(d for d in dets if d["score"] >= score_thr)]


def _pairs(a: list[dict], b: list[dict], dist_thr: float, score_thr: float) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """((index in a, index in b, distance) pairs, unpaired indices of a, unpaired indices of b); a and b hold objects above the threshold."""
    m = match_frame(a, b, dist_thr, score_thr)
    pairs = [(m.det_gt[j], j, float(m.det_dist[j] or 0.0)) for j in range(len(b)) if m.det_status[j] == TP]
    free_a = {i for i, s in enumerate(m.gt_status) if s != TP}
    free_b = {j for j, s in enumerate(m.det_status) if s == FP}
    return pairs, free_a, free_b


def frame_diff(dets_a: list[dict], dets_b: list[dict], dist_thr: float, score_thr: float) -> dict[str, Any]:
    """Counts and score of one frame (see the module docstring); ``dets_*`` are the ``detections`` of a stored frame."""
    a, b = _objs(dets_a, score_thr), _objs(dets_b, score_thr)
    same, free_a, free_b = _pairs(a, b, dist_thr, score_thr)
    cls_pairs: list[tuple[int, int, float]] = []
    if free_a and free_b:
        la, lb = sorted(free_a), sorted(free_b)
        sub, _fa, _fb = _pairs([{**a[i], "id": n, "cls": 0} for n, i in enumerate(la)],
                               [{**b[j], "id": n, "cls": 0} for n, j in enumerate(lb)], dist_thr, score_thr)
        cls_pairs = [(la[i], lb[j], d) for i, j, d in sub]
        free_a -= {i for i, _j, _d in cls_pairs}
        free_b -= {j for _i, j, _d in cls_pairs}
    moved = [d for _i, _j, d in same if d > MOVED_EPS]
    score = len(free_a) + len(free_b) + len(cls_pairs) + sum(d / dist_thr for _i, _j, d in same)
    return {"only_a": len(free_a), "only_b": len(free_b), "matched": len(same), "moved": len(moved),
            "moved_mean": round(sum(moved) / len(moved), 3) if moved else 0.0, "class_changed": len(cls_pairs),
            "score": round(score, 4)}

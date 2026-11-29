"""Greedy centre-distance matching mirroring the reference `_match_boxes`
(SD/metrics/detection_matcher.py:242-294, called per class like the nuScenes accumulate).

Per class:
- detections with score >= score_thr are processed in descending score order (ties: lower
  detection id first);
- each takes the nearest not-yet-taken GT of the same class by BEV (x, y) Euclidean centre
  distance (strict '<' scan, so equal distances keep the lower GT list position);
- it is a TP iff a GT was found and min_dist < dist_thr (strict), otherwise FP.
Detections below score_thr are BELOW (not matched). GT boxes with `ignore` are IGNORED and
never matched (FPs inside them get the `ignore_region` hypothesis). Unmatched GT -> FN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

TP, FP, BELOW, FN, IGNORED = "TP", "FP", "BELOW", "FN", "IGNORED"


@dataclass
class MatchResult:
    det_status: list[str]
    det_gt: list[int]          # index into gts of the matched GT, -1 if none
    det_dist: list[float | None]
    gt_status: list[str]
    gt_det: list[int]          # index into dets, -1 if none
    dist_thr: float
    score_thr: float
    counts: dict = field(default_factory=dict)


def match_frame(gts: list[dict], dets: list[dict], dist_thr: float = 2.0, score_thr: float = 0.3) -> MatchResult:
    nd, ng = len(dets), len(gts)
    det_status = [BELOW] * nd
    det_gt = [-1] * nd
    det_dist: list[float | None] = [None] * nd
    gt_status = [IGNORED if g.get("ignore") else FN for g in gts]
    gt_det = [-1] * ng

    gt_by_cls: dict[int, list[int]] = {}
    for gi, g in enumerate(gts):
        if not g.get("ignore"):
            gt_by_cls.setdefault(g["cls"], []).append(gi)
    order = sorted((di for di in range(nd) if dets[di]["score"] >= score_thr),
                   key=lambda di: (-dets[di]["score"], dets[di]["id"]))
    taken: set[int] = set()
    hypot = math.hypot
    for di in order:
        d = dets[di]
        dx, dy = d["center"][0], d["center"][1]
        best, best_gi = math.inf, -1
        for gi in gt_by_cls.get(d["cls"], ()):
            if gi in taken:
                continue
            c = gts[gi]["center"]
            dist = hypot(c[0] - dx, c[1] - dy)
            if dist < best:
                best, best_gi = dist, gi
        if best_gi != -1 and best < dist_thr:
            taken.add(best_gi)
            det_status[di] = TP
            det_gt[di] = best_gi
            det_dist[di] = best
            gt_status[best_gi] = TP
            gt_det[best_gi] = di
        else:
            det_status[di] = FP
    counts = {
        "tp": det_status.count(TP), "fp": det_status.count(FP), "below": det_status.count(BELOW),
        "fn": gt_status.count(FN), "ignored": gt_status.count(IGNORED),
    }
    return MatchResult(det_status, det_gt, det_dist, gt_status, gt_det, dist_thr, score_thr, counts)


def find_duplicates(dets: list[dict], score_thr: float, dup_dist: float = 1.0) -> list[list]:
    """Pairs [det_a_id, det_b_id, dist] of same-class detections above score_thr closer than dup_dist.

    det_a is the higher-scoring one. Sorted by distance.
    """
    above = [d for d in dets if d["score"] >= score_thr]
    above.sort(key=lambda d: (-d["score"], d["id"]))
    out = []
    for i in range(len(above)):
        a = above[i]
        ax, ay = a["center"][0], a["center"][1]
        for j in range(i + 1, len(above)):
            b = above[j]
            if b["cls"] != a["cls"]:
                continue
            dd = math.hypot(b["center"][0] - ax, b["center"][1] - ay)
            if dd < dup_dist:
                out.append([a["id"], b["id"], round(dd, 4)])
    out.sort(key=lambda p: (p[2], p[0], p[1]))
    return out

"""`greedy_center_bev`: the rule of the project's detection metric, numpy only.

Highest score first; each prediction takes the NEAREST FREE label (centre distance on the ground, strict ``<``, first of
equal distances); it is a pair when that distance is below the limit; per class when the rule says so. This is the
same rule as the project's ``_match_boxes`` (parity test: ``tests/test_matching_parity.py``). Ignore regions are not
used (the project does not use them), so ``absorbed`` stays empty.
"""

from __future__ import annotations

import numpy as np

from sensor_state.matching.port import Boxes, MatchRule, Pairs, tie_order

NAME = "greedy_center_bev"
VERSION = "1"


class GreedyCenterBev:
    name = NAME
    version = VERSION

    def match(self, labels: Boxes, predictions: Boxes, rule: MatchRule) -> Pairs:
        li = np.flatnonzero(~labels.ignore)
        li = li[np.argsort(labels.row[li], kind="stable")]  # equal distances go to the smaller row
        pi = np.flatnonzero(~predictions.ignore)
        if li.size == 0 or pi.size == 0:
            return Pairs()
        lab, pred = labels.take(li), predictions.take(pi)
        # distances (labels x predictions); NaN never wins (as in the project: NaN < x is false)
        dist = np.hypot(lab.x_m[:, None] - pred.x_m[None, :], lab.y_m[:, None] - pred.y_m[None, :])
        if rule.same_class:
            dist = np.where(lab.class_id[:, None] == pred.class_id[None, :], dist, np.inf)
        dist = np.where(np.isnan(dist), np.inf, dist)
        limit = rule.distance_m
        has_candidate = (dist < limit).any(axis=0)
        free = np.ones(lab.n, dtype=bool)
        out_l: list[int] = []
        out_p: list[int] = []
        out_d: list[float] = []
        for j in tie_order(pred):
            if not has_candidate[j]:
                continue
            col = np.where(free, dist[:, j], np.inf)
            i = int(col.argmin())  # first of equal distances
            if col[i] < limit:
                free[i] = False
                out_l.append(int(lab.row[i]))
                out_p.append(int(pred.row[j]))
                out_d.append(float(col[i]))
        return Pairs(np.asarray(out_l, dtype=np.int64), np.asarray(out_p, dtype=np.int64),
                     np.asarray(out_d, dtype=np.float64))


MATCHER = GreedyCenterBev()

"""Versioned GT-to-prediction matching (brief §6). Frame-level detection matching only; temporal track
association (ID switches, continuity) is derived from the persisted matches in evaluation.py.

Strategies reuse the core matcher (`gtdebug_backend.matching.match_frame`, which mirrors the reference
`_match_boxes`): per class, predictions with score >= score_thr in descending score order take the nearest
untaken GT by BEV centre distance; TP iff distance < dist_thr (strict). Class-agnostic configs run the same
greedy matcher with every class collapsed into one.
"""
from __future__ import annotations

import math
from typing import Callable

from ..matching import MatchResult, match_frame
from .domain import MatchConfig


def _core_boxes(rows: list[dict], kind: str, class_aware: bool) -> list[dict]:
    out = []
    for r in rows:
        d = {"id": r["gt_id"] if kind == "gt" else r["det_id"],
             "cls": (r["class_id"] if class_aware else 0),
             "center": [r["x_m"], r["y_m"], r["z_m"]]}
        if kind == "gt":
            d["ignore"] = bool(r["ignore"])
        else:
            d["score"] = r["score"]
        out.append(d)
    return out


def greedy_center_bev(gts: list[dict], preds: list[dict], cfg: MatchConfig) -> MatchResult:
    return match_frame(_core_boxes(gts, "gt", cfg.class_aware), _core_boxes(preds, "pred", cfg.class_aware),
                       cfg.dist_thr_m, cfg.score_thr)


STRATEGIES: dict[str, Callable[[list[dict], list[dict], MatchConfig], MatchResult]] = {
    "greedy_center_bev": greedy_center_bev,
}


class FrameMatchingEngine:
    """MatchingEngine: one MatchConfig, rows in, persisted `match` rows out."""

    def __init__(self, config: MatchConfig):
        self.config = config.validated()
        self._fn = STRATEGIES[config.strategy]

    def match(self, gts: list[dict], preds: list[dict]) -> MatchResult:
        """gts: object_state rows of one frame; preds: prediction rows of the same frame (same order as given)."""
        return self._fn(gts, preds, self.config)

    def match_rows(self, model_id: str, seq: str, index: int, gts: list[dict], preds: list[dict],
                   m: MatchResult) -> list[dict]:
        cfg = self.config
        real = [g for g in gts if not g["ignore"]]
        rows = []
        for di, p in enumerate(preds):
            st = m.det_status[di]
            row = {"match_config_id": cfg.id, "model_id": model_id, "seq_id": seq, "frame_index": index,
                   "pred_key": p["pred_key"], "obj_key": None, "status": st, "dist_m": None,
                   "nearest_obj_key": None, "nearest_dist_m": None}
            if st == "TP":
                row["obj_key"] = gts[m.det_gt[di]]["obj_key"]
                row["dist_m"] = round(m.det_dist[di], 4)
            else:
                best = None
                for g in real:
                    d = math.hypot(g["x_m"] - p["x_m"], g["y_m"] - p["y_m"])
                    if best is None or d < best[0]:
                        best = (d, g)
                if best is not None:
                    row["nearest_obj_key"], row["nearest_dist_m"] = best[1]["obj_key"], round(best[0], 4)
            rows.append(row)
        for gi, g in enumerate(gts):
            st = m.gt_status[gi]
            if st in ("FN", "IGNORED"):
                rows.append({"match_config_id": cfg.id, "model_id": model_id, "seq_id": seq, "frame_index": index,
                             "pred_key": None, "obj_key": g["obj_key"], "status": st, "dist_m": None,
                             "nearest_obj_key": None, "nearest_dist_m": None})
        return rows

"""Canonical evaluation records (brief §3 `evaluation_record`): one row per TP pair, FP prediction and FN GT.

Error definitions mirror the in-process DetectionMetric TP errors (DD-07 §5.1): loc = BEV L2 of the centre
(mATE), vel = L2 of the velocity (mAVE), yaw = |wrapped yaw difference| (mAOE), size = 1 - aligned 3D IoU
(mASE). ID switches follow tracks.py: for a GT track, a TP whose predicted track id differs from the one that
matched this GT track most recently.
"""
from __future__ import annotations

import math
from typing import Iterable

from ..geometry import iou_bev, wrap_angle
from ..matching import MatchResult
from . import EVALUATOR_VERSION
from .domain import MatchConfig

RAD = math.pi / 180.0


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


def _box(r: dict) -> dict:
    return {"center": [r["x_m"], r["y_m"], r["z_m"]], "size": [r["length_m"], r["width_m"], r["height_m"]],
            "yaw": (r["yaw_deg"] or 0.0) * RAD}


def aligned_iou_3d(g: dict, p: dict) -> float:
    a = [g["length_m"], g["width_m"], g["height_m"]]
    b = [p["length_m"], p["width_m"], p["height_m"]]
    if min(a) <= 0 or min(b) <= 0:
        return 0.0
    inter = 1.0
    for x, y in zip(a, b):
        inter *= min(x, y)
    return inter / (a[0] * a[1] * a[2] + b[0] * b[1] * b[2] - inter)


class RecordEvaluationEngine:
    """EvaluationEngine: frames of one (model, match config, sequence) in order -> evaluation_record rows."""
    version = EVALUATOR_VERSION

    def __init__(self, config: MatchConfig, model_id: str):
        self.cfg = config
        self.model_id = model_id
        self._last_pred_for_gt: dict[tuple[str, int], int] = {}

    def evaluate_frame(self, seq: str, index: int, ts: float, gts: list[dict], preds: list[dict],
                       m: MatchResult, start_key: int) -> list[dict]:
        cfg, out, key = self.cfg, [], start_key - 1
        base = {"match_config_id": cfg.id, "model_id": self.model_id, "seq_id": seq, "frame_index": index,
                "timestamp_s": ts}
        real = [g for g in gts if not g["ignore"]]
        for di, p in enumerate(preds):
            st = m.det_status[di]
            if st not in ("TP", "FP"):
                continue
            key += 1
            row = {**base, "eval_key": key, "status": st, "pred_key": p["pred_key"], "det_id": p["det_id"],
                   "pred_track_id": p["track_id"], "pred_class": p["class"], "score": p["score"]}
            if st == "TP":
                g = gts[m.det_gt[di]]
                dvx = (p["vx_m_s"] or 0.0) - (g["vx_m_s"] or 0.0)
                dvy = (p["vy_m_s"] or 0.0) - (g["vy_m_s"] or 0.0)
                id_switch = 0
                gtid = g["track_id"]
                if gtid is not None and gtid >= 0 and p["track_id"] is not None and p["track_id"] >= 0:
                    prev = self._last_pred_for_gt.get((seq, gtid))
                    id_switch = int(prev is not None and prev != p["track_id"])
                    self._last_pred_for_gt[(seq, gtid)] = p["track_id"]
                row.update({"obj_key": g["obj_key"], "gt_id": g["gt_id"], "gt_track_id": gtid, "class": g["class"],
                            "distance_m": g["distance_m"],
                            "loc_err_m": _r(math.hypot(p["x_m"] - g["x_m"], p["y_m"] - g["y_m"])),
                            "loc_err_3d_m": _r(math.sqrt((p["x_m"] - g["x_m"]) ** 2 + (p["y_m"] - g["y_m"]) ** 2
                                                         + (p["z_m"] - g["z_m"]) ** 2)),
                            "vel_err_m_s": _r(math.hypot(dvx, dvy)) if g["vx_m_s"] is not None else None,
                            "yaw_err_deg": _r(abs(wrap_angle(((p["yaw_deg"] or 0.0) - (g["yaw_deg"] or 0.0)) * RAD)) / RAD),
                            "size_err": _r(1.0 - aligned_iou_3d(g, p)), "iou_bev": _r(iou_bev(_box(p), _box(g))),
                            "id_switch": id_switch})
            else:
                best = None
                for g in real:
                    d = math.hypot(g["x_m"] - p["x_m"], g["y_m"] - p["y_m"])
                    if best is None or d < best[0]:
                        best = (d, g)
                row.update({"class": p["class"], "distance_m": p["distance_m"],
                            "nearest_gt_dist_m": _r(best[0]) if best else None,
                            "nearest_gt_class": best[1]["class"] if best else None,
                            "in_ignore_region": p["in_ignore_region"]})
            out.append(row)
        for gi, g in enumerate(gts):
            if m.gt_status[gi] != "FN":
                continue
            key += 1
            out.append({**base, "eval_key": key, "status": "FN", "obj_key": g["obj_key"], "gt_id": g["gt_id"],
                        "gt_track_id": g["track_id"], "class": g["class"], "distance_m": g["distance_m"]})
        return out

    @staticmethod
    def counts(records: Iterable[dict]) -> dict:
        c = {"TP": 0, "FP": 0, "FN": 0}
        for r in records:
            c[r["status"]] += 1
        return c

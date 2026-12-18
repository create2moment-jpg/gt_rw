"""FP hypothesis rules (schemas/README.md, "FP hypothesis codes").

These are *hypotheses* (suggested explanations), not causal claims. Each rule returns an
evidence dict when it fires for a false-positive detection, or None. Rules that need data
which is not captured (tensors, previous frame) silently do not fire.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .fov import DEFAULT_EDGE_MARGIN_DEG, azimuth_deg, border_zone
from .geometry import point_in_box_bev
from .matching import TP

CODES = ["duplicate", "localization", "class_confusion", "background",
         "temporal_carryover", "fov_border", "late_layer_rise", "ignore_region"]

LABELS = {
    "duplicate": "Duplicate of a TP detection",
    "localization": "Localisation error (same-class GT nearby)",
    "class_confusion": "Class confusion (other-class GT at this position)",
    "background": "Background (no GT nearby)",
    "temporal_carryover": "Temporal carry-over (memory track unmatched last frame)",
    "fov_border": "Camera FOV border / out of view",
    "late_layer_rise": "Score rose only in later decoder layers",
    "ignore_region": "Inside an ignore region",
}


@dataclass(frozen=True)
class Params:
    dist_thr: float = 2.0
    score_thr: float = 0.3
    dup_dist: float = 1.0       # duplicate: other TP within this distance
    loc_max: float = 4.0        # localization: nearest same-class GT in (dist_thr, loc_max]
    bg_dist: float = 4.0        # background: no GT within this distance
    fov_max_valid: int = 1      # fov_border: valid in at most this many cameras (last layer; several cameras)
    fov_edge_margin_deg: float = DEFAULT_EDGE_MARGIN_DEG   # fov_border with ONE camera: within this of a FOV edge

    def key(self) -> tuple:
        return (self.dist_thr, self.score_thr, self.dup_dist, self.loc_max, self.bg_dist, self.fov_max_valid,
                self.fov_edge_margin_deg)


class FrameContext:
    """Everything the rules need about one analysed frame.

    layer_scores(slot) -> list[L] or None; cam_valid_last(slot) -> list[C] or None;
    prev: dict(index, sel=list|None, status_by_slot=dict slot->(det_id, status)) or None.
    """

    def __init__(self, frame: dict, match, params: Params, num_learned: int,
                 camera_ids: list[str] | None = None,
                 layer_scores: Callable[[int], list | None] | None = None,
                 cam_valid_last: Callable[[int], list | None] | None = None,
                 prev: dict | None = None, *, memory_start: int | None = None,
                 memory_size: int | None = None, temporal: bool = True, fov_edges_deg: list[float] | None = None):
        # Memory slots are [memory_start, memory_start + memory_size) from the run's slot groups; the old
        # positional `num_learned` (memory = everything from num_learned on) is used when they are not given.
        self.memory_start = num_learned if memory_start is None else memory_start
        self.memory_size = memory_size
        self.temporal = temporal
        self.frame = frame
        self.dets = frame["detections"]
        self.gts = frame["gt"]
        self.match = match
        self.p = params
        self.num_learned = num_learned
        self.camera_ids = camera_ids or []
        self.fov_edges_deg = list(fov_edges_deg or [])   # camera FOV edge azimuths (fov.camera_edges)
        self.layer_scores = layer_scores
        self.cam_valid_last = cam_valid_last
        self.prev = prev
        self.real_gts = [g for g in self.gts if not g.get("ignore")]
        self.ignore_gts = [g for g in self.gts if g.get("ignore")]
        self.tp_dets = [d for i, d in enumerate(self.dets) if match.det_status[i] == TP]


def _d(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _r(x: float) -> float:
    return round(float(x), 4)


def h_duplicate(ctx: FrameContext, di: int):
    d = ctx.dets[di]
    best = None
    for o in ctx.tp_dets:
        if o["id"] == d["id"] or o["cls"] != d["cls"] or o["score"] < ctx.p.score_thr:
            continue
        dist = _d(o["center"], d["center"])
        if dist <= ctx.p.dup_dist and (best is None or dist < best[0]):
            best = (dist, o)
    if best is None:
        return None
    return {"det_id": best[1]["id"], "dist": _r(best[0]), "score": _r(best[1]["score"]), "query": best[1]["query"]}


def h_localization(ctx: FrameContext, di: int):
    d = ctx.dets[di]
    best = None
    for gi, g in enumerate(ctx.gts):
        if g["cls"] != d["cls"] or g.get("ignore"):
            continue
        dist = _d(g["center"], d["center"])
        if best is None or dist < best[0]:
            best = (dist, gi)
    if best is None or not (ctx.p.dist_thr < best[0] <= ctx.p.loc_max):
        return None
    gi = best[1]
    return {"gt_id": ctx.gts[gi]["id"], "dist": _r(best[0]), "gt_status": ctx.match.gt_status[gi]}


def h_class_confusion(ctx: FrameContext, di: int):
    d = ctx.dets[di]
    best = None
    for g in ctx.real_gts:
        if g["cls"] == d["cls"]:
            continue
        dist = _d(g["center"], d["center"])
        if dist < ctx.p.dist_thr and (best is None or dist < best[0]):
            best = (dist, g)
    if best is None:
        return None
    return {"gt_id": best[1]["id"], "gt_cls": best[1]["cls"], "det_cls": d["cls"], "dist": _r(best[0])}


def h_background(ctx: FrameContext, di: int):
    d = ctx.dets[di]
    best = None
    for g in ctx.real_gts:
        dist = _d(g["center"], d["center"])
        if best is None or dist < best[0]:
            best = (dist, g)
    if best is not None and best[0] <= ctx.p.bg_dist:
        return None
    return {"nearest_gt_id": best[1]["id"] if best else None,
            "nearest_gt_dist": _r(best[0]) if best else None, "radius": ctx.p.bg_dist}


def h_temporal_carryover(ctx: FrameContext, di: int):
    d = ctx.dets[di]
    slot = d["query"]
    if not ctx.temporal or ctx.prev is None or ctx.prev.get("sel") is None:
        return None
    j = slot - ctx.memory_start
    if j < 0 or (ctx.memory_size is not None and j >= ctx.memory_size):
        return None
    sel = ctx.prev["sel"]
    if j >= len(sel):
        return None
    parent = sel[j]
    det_id, status = ctx.prev["status_by_slot"].get(parent, (None, None))
    if status == TP:
        return None
    return {"prev_index": ctx.prev["index"], "prev_slot": parent, "prev_det_id": det_id,
            "prev_status": status or "NOT_DETECTED", "track_id": d.get("track_id", -1)}


def h_fov_border(ctx: FrameContext, di: int):
    if ctx.cam_valid_last is None:
        return None
    valid = ctx.cam_valid_last(ctx.dets[di]["query"])
    if valid is None:
        return None
    n = sum(1 for v in valid if v)
    c = ctx.dets[di]["center"]
    az = azimuth_deg(c[0], c[1])
    n_cams = len(ctx.camera_ids) or len(valid)
    zone = border_zone(n, n_cams, az, ctx.fov_edges_deg, ctx.p.fov_max_valid, ctx.p.fov_edge_margin_deg)
    if zone is None:
        return None
    cams = [ctx.camera_ids[i] if i < len(ctx.camera_ids) else i for i, v in enumerate(valid) if v]
    return {"num_valid": n, "valid_cameras": cams, "layer": "last", "zone": zone, "azimuth_deg": _r(az),
            "num_cameras": n_cams}


def h_late_layer_rise(ctx: FrameContext, di: int):
    if ctx.layer_scores is None:
        return None
    s = ctx.layer_scores(ctx.dets[di]["query"])
    if not s:
        return None
    if s[0] < ctx.p.score_thr <= s[-1]:
        return {"layer_scores": [_r(v) for v in s]}
    return None


def h_ignore_region(ctx: FrameContext, di: int):
    d = ctx.dets[di]
    for g in ctx.ignore_gts:
        if point_in_box_bev(d["center"][0], d["center"][1], g["center"], g["size"], g["yaw"]):
            return {"gt_id": g["id"]}
    return None


RULES = [
    ("duplicate", h_duplicate),
    ("localization", h_localization),
    ("class_confusion", h_class_confusion),
    ("background", h_background),
    ("temporal_carryover", h_temporal_carryover),
    ("fov_border", h_fov_border),
    ("late_layer_rise", h_late_layer_rise),
    ("ignore_region", h_ignore_region),
]


def evaluate(ctx: FrameContext, di: int) -> list[dict]:
    """All hypotheses that fire for detection index `di` (callers pass FPs only)."""
    out = []
    for code, fn in RULES:
        ev = fn(ctx, di)
        if ev is not None:
            out.append({"code": code, "label": LABELS[code], "evidence": ev})
    return out

"""Per-frame analysis: matching + nearest neighbours + IoU + FP hypotheses (cached per run)."""
from __future__ import annotations

import math

from .fov import camera_edges
from .geometry import iou_bev
from .hypotheses import FrameContext, Params, evaluate
from .matching import FP, TP, find_duplicates, match_frame
from .store import BadRequest, Run


def _float_param(q: dict, name: str, default: float, lo: float, hi: float) -> float:
    v = q.get(name)
    if v is None or v == "":
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise BadRequest(f"query parameter {name}={v!r} is not a number")
    if not math.isfinite(f) or not lo <= f <= hi:
        raise BadRequest(f"query parameter {name}={v!r} out of range [{lo}, {hi}]")
    return f


# Settings registry (W25): defaults of the analysis parameters when a request does not send them (the frontend sends
# score_thr / dist_thr from the store; the URL overrides the setting). scope=run: may be set per run.
_EVAL = {  # query param -> (setting key, label, default, lo, hi, unit, description)
    "score_thr": ("eval.score_thr", "Score threshold", 0.3, 0.0, 1.0, "",
                  "Detections below are BELOW (not TP / FP). URL: score=."),
    "dist_thr": ("eval.match_dist", "Match distance", 2.0, 0.01, 100.0, "m",
                 "Centre-distance matching threshold. URL: dist=."),
    "dup_dist": ("eval.dup_dist", "Duplicate distance", 1.0, 0.0, 100.0, "m", "FP hypothesis duplicate: another TP "
                 "within this distance."),
    "loc_max": ("eval.loc_max", "Localization max", 4.0, 0.0, 100.0, "m", "FP hypothesis localization: nearest "
                "same-class GT within (match distance, this]."),
    "bg_dist": ("eval.bg_dist", "Background distance", 4.0, 0.0, 1000.0, "m", "FP hypothesis background: no GT "
                "within this distance."),
    "fov_max_valid": ("eval.fov_max_valid", "FOV border cameras", 1, 0, 64, "cameras", "FP hypothesis fov_border: "
                      "valid in at most this many cameras (runs with several cameras)."),
    "fov_margin": ("eval.fov_edge_margin_deg", "FOV edge margin", 5.0, 0.0, 90.0, "deg", "FP hypothesis fov_border "
                   "on a single-camera run: the detection is within this many degrees of the camera FOV edge "
                   "(0 valid cameras = out of view)."),
}
SETTINGS: list[dict] = [
    {"key": key, "type": "int" if isinstance(d, int) else "float", "default": d, "min": lo, "max": hi, "unit": unit,
     "label": lab, "description": desc, "scope": "run", "owner": "backend/gtdebug_backend/analysis.py"}
    for key, lab, d, lo, hi, unit, desc in _EVAL.values()
]


def params_from_query(q: dict, run: str | None = None) -> Params:
    """Analysis parameters of a request; missing ones come from the settings (per-run override when ``run``)."""
    from .settings.registry import get as setting

    def dflt(name: str):
        key, _lab, d, lo, hi, *_ = _EVAL[name]
        v = setting(key, d, run)
        return v if isinstance(v, (int, float)) and lo <= v <= hi else d

    return Params(
        dist_thr=_float_param(q, "dist_thr", dflt("dist_thr"), 0.01, 100.0),
        score_thr=_float_param(q, "score_thr", dflt("score_thr"), 0.0, 1.0),
        dup_dist=_float_param(q, "dup_dist", dflt("dup_dist"), 0.0, 100.0),
        loc_max=_float_param(q, "loc_max", dflt("loc_max"), 0.0, 100.0),
        bg_dist=_float_param(q, "bg_dist", dflt("bg_dist"), 0.0, 1000.0),
        fov_max_valid=int(_float_param(q, "fov_max_valid", dflt("fov_max_valid"), 0, 64)),
        fov_edge_margin_deg=_float_param(q, "fov_margin", dflt("fov_margin"), 0.0, 90.0),
    )


def match_cached(run: Run, seq: str, index: int, dist_thr: float, score_thr: float):
    def compute():
        fr = run.frame(seq, index)
        return match_frame(fr["gt"], fr["detections"], dist_thr, score_thr)
    return run.analysis_cache.get(("match", seq, index, dist_thr, score_thr), compute)


def layer_scores_fn(run: Run, seq: str, index: int):
    t = run.tensor(seq, index, "q.layer.score")
    if t is None or len(t.shape) != 2:
        return None
    L, N = t.shape
    data = t.data
    return lambda slot: [data[l * N + slot] for l in range(L)] if 0 <= slot < N else None


def cam_valid_last_fn(run: Run, seq: str, index: int):
    """slot -> [C] validity at the last layer. With P > 1 sampling points ([L,N,P,C]) a camera counts as valid
    when any of the slot's points is valid in it."""
    t, P = run.point_tensor(seq, index, "q.layer.cam_valid")
    if t is None:
        return None
    data = t.data
    if len(t.shape) == 3:
        L, N, C = t.shape
        base = (L - 1) * N * C
        return lambda slot: list(data[base + slot * C: base + slot * C + C]) if 0 <= slot < N else None
    L, N, P, C = t.shape
    base = (L - 1) * N * P * C

    def fn(slot):
        if not 0 <= slot < N:
            return None
        o = base + slot * P * C
        return [1 if any(data[o + p * C + c] for p in range(P)) else 0 for c in range(C)]
    return fn


def unavailable_hypotheses(run: Run) -> list[str]:
    """Hypothesis codes that can never fire for this run's model (capabilities)."""
    return [] if run.temporal else ["temporal_carryover"]


def _status_by_slot(run: Run, seq: str, index: int, p: Params) -> dict:
    fr = run.frame(seq, index)
    m = match_cached(run, seq, index, p.dist_thr, p.score_thr)
    out = {}
    for di, d in enumerate(fr["detections"]):
        out.setdefault(d["query"], (d["id"], m.det_status[di]))
    return out


def _r(x):
    return None if x is None else round(float(x), 4)


def _run_labelled(run: Run) -> bool:
    from .explain.common import run_has_gt  # lazy: explain imports this module

    return run_has_gt(run)


def run_labelled(run: Run) -> bool:
    """False for runs without labels (online recordings, no-GT captures): TP / FP status is not evidence there."""
    return _run_labelled(run)


def analyze_frame(run: Run, seq: str, index: int, p: Params) -> dict:
    return run.analysis_cache.get(("analysis", seq, index) + p.key(), lambda: _analyze(run, seq, index, p))


def _analyze(run: Run, seq: str, index: int, p: Params) -> dict:
    fr = run.frame(seq, index)
    dets, gts = fr["detections"], fr["gt"]
    m = match_cached(run, seq, index, p.dist_thr, p.score_thr)
    prev = None
    pi = run.prev_index(seq, index)
    if pi is not None:
        pf = run.frame(seq, pi)
        prev = {"index": pi, "sel": pf.get("memory_selected_slots"),
                "status_by_slot": _status_by_slot(run, seq, pi, p)}
    ctx = FrameContext(fr, m, p, run.num_learned, run.camera_ids,
                       layer_scores_fn(run, seq, index), cam_valid_last_fn(run, seq, index), prev,
                       memory_start=run.memory_start, memory_size=run.num_memory, temporal=run.temporal,
                       fov_edges_deg=camera_edges(run.fov_sectors, run.camera_ids, run.fov_sector_cameras))

    real = [(gi, g["center"][0], g["center"][1]) for gi, g in enumerate(gts) if not g.get("ignore")]
    hypot = math.hypot
    det_out = []
    for di, d in enumerate(dets):
        st = m.det_status[di]
        cx, cy = d["center"][0], d["center"][1]
        if st == TP:
            gi, dist, matched = m.det_gt[di], m.det_dist[di], True
        else:
            gi, dist, matched = -1, None, False
            for gj, gx, gy in real:
                dd = hypot(gx - cx, gy - cy)
                if dist is None or dd < dist:
                    gi, dist = gj, dd
        iou = iou_bev(d, gts[gi]) if gi >= 0 else None
        det_out.append({
            "id": d["id"], "status": st, "gt_id": gts[gi]["id"] if gi >= 0 else None, "matched": matched,
            "dist": _r(dist), "iou_bev": _r(iou),
            "hypotheses": evaluate(ctx, di) if st == FP else [],
        })

    above = [(di, d) for di, d in enumerate(dets) if d["score"] >= p.score_thr]
    gt_out = []
    for gi, g in enumerate(gts):
        gx, gy = g["center"][0], g["center"][1]
        nd, nid = None, None
        for di, d in above:
            if d["cls"] != g["cls"]:
                continue
            dd = hypot(d["center"][0] - gx, d["center"][1] - gy)
            if nd is None or dd < nd:
                nd, nid = dd, d["id"]
        ad, aid, ascore = None, None, None
        for d in dets:
            dd = hypot(d["center"][0] - gx, d["center"][1] - gy)
            if ad is None or dd < ad:
                ad, aid, ascore = dd, d["id"], d["score"]
        dj = m.gt_det[gi]
        gt_out.append({
            "id": g["id"], "status": m.gt_status[gi], "det_id": dets[dj]["id"] if dj >= 0 else None,
            "nearest_det_dist": _r(nd), "nearest_det_id": nid,
            "nearest_any_det_id": aid, "nearest_any_det_dist": _r(ad), "nearest_any_det_score": _r(ascore),
        })
    return {
        "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr, "dup_dist": p.dup_dist,
                   "loc_max": p.loc_max, "bg_dist": p.bg_dist, "fov_max_valid": p.fov_max_valid,
                   "fov_edge_margin_deg": p.fov_edge_margin_deg},
        "counts": dict(m.counts),
        "det": det_out,
        "gt": gt_out,
        "duplicates": find_duplicates(dets, p.score_thr, p.dup_dist),
        "has_tensors": ctx.layer_scores is not None,
        # False on runs without labels (e.g. online 1v5r recordings): det statuses are then not TP/FP evidence
        "labelled": _run_labelled(run),
        "unavailable_hypotheses": unavailable_hypotheses(run),
        "note": "hypotheses are suggested explanations, not causal findings",
    }


def frame_with_analysis(run: Run, seq: str, index: int, p: Params) -> dict:
    out = dict(run.frame(seq, index))
    out["analysis"] = analyze_frame(run, seq, index, p)
    return out

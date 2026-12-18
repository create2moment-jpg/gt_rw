"""Parametrised breakdown templates: one metric x one dimension x one filter = one concrete study.

    bd.<metric>.by_<dim>[.<filter>]      e.g. bd.recall.by_range, bd.precision.by_azimuth.per_class,
                                          bd.dup_share.by_slot_kind.far

A breakdown groups the metric's population (GT boxes or detections) by the dimension's bins and flags the bins
whose value differs significantly from the run-wide value (Wilson interval for rates, a normal interval for means)
in the bad direction. Findings are *correlations*: a bin being worse does not say why.
The registry grows by data (the METRICS / DIMS tables), not code. Comparison templates (rc.bd.*) live here too.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..fov import border_zone, camera_edges
from ..matching import FN, FP, TP
from .core import Skip, Study, finding, register
from .stats import mean_ci, rnd, wilson

MIN_N = 8


@dataclass(frozen=True)
class Metric:
    id: str
    title: str
    pop: str                 # gt | fn | det | fp | tp | det_all
    kind: str                # rate | mean
    fn: Callable
    better: str | None       # higher | lower | None
    requires: tuple = ()
    unit: str = ""
    refs: tuple = ()
    how: str = ""
    next: str = ""
    filters: tuple = ("all",)
    skip_dims: tuple = ()
    bad_example: Callable | None = None   # row -> bool, rows shown as examples of a bad bin


@dataclass(frozen=True)
class Dim:
    id: str
    title: str
    bases: tuple             # "gt", "det"
    fn: Callable             # (row, ctx) -> label | None
    order: tuple | None = None
    requires: tuple = ()
    how: str = ""
    refs: tuple = field(default_factory=tuple)


def _range_bin(r, ctx):
    v = r["range"]
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 120), (120, 160)):
        if v < hi:
            return f"{lo}-{hi} m"
    return ">=160 m"


RANGE_ORDER = ("0-20 m", "20-40 m", "40-60 m", "60-80 m", "80-120 m", "120-160 m", ">=160 m")


def _az_bin(r, ctx):
    a = r["az"]
    if -30 <= a <= 30:
        return "front"
    if 30 < a <= 90:
        return "front-left"
    if 90 < a <= 150:
        return "rear-left"
    if a > 150 or a < -150:
        return "rear"
    if -150 <= a < -90:
        return "rear-right"
    return "front-right"


def _fov_sector(r, ctx):
    """The manifest's metric FOV sector (fov_metric_ranges_deg) of the box centre; None without declared sectors."""
    return r.get("fov_sector")


def _speed_bin(r, ctx):
    v = r.get("speed")
    if v is None:
        return None
    if v < 0.5:
        return "static <0.5 m/s"
    if v < 3:
        return "slow 0.5-3"
    if v < 10:
        return "medium 3-10"
    return "fast >=10"


def _size_bin(r, ctx):
    v = r.get("l")
    if v is None:
        return None
    if v < 2:
        return "small <2 m"
    if v < 6:
        return "medium 2-6 m"
    return "large >=6 m"


def _pos_bin(r, ctx):
    k = r["pos"]
    if k == 0:
        return "frame 0"
    if k <= 2:
        return "frames 1-2"
    if k <= 9:
        return "frames 3-9"
    return "frames >=10"


def _ego_speed_bin(r, ctx):
    fr = ctx.frame_row(r["seq"], r["index"])
    v = fr.get("ego_speed") if fr else None
    if v is None:
        return None
    if v < 1:
        return "stopped <1 m/s"
    if v < 8:
        return "slow 1-8"
    if v < 20:
        return "medium 8-20"
    return "fast >=20"


def _count_bin(v):
    if v < 10:
        return "<10"
    if v < 25:
        return "10-24"
    if v < 50:
        return "25-49"
    return ">=50"


def _score_bin(r, ctx):
    s = r["score"]
    edges = [ctx.p.score_thr] + [e for e in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9) if e > ctx.p.score_thr] + [1.0001]
    for lo, hi in zip(edges, edges[1:]):
        if s < hi:
            return f"{lo:.2f}-{min(hi, 1.0):.2f}"
    return None


def _cams_bin(r, ctx):
    c = r.get("cams")
    if c is None:
        return None
    return str(c) if c < 3 else "3+"


def _track_age_bin(r, ctx):
    tid = r.get("track_id", -1)
    if tid is None or tid < 0:
        return "no track"
    b = ctx.track_birth_pos().get((r["seq"], tid))
    if b is None:
        return None
    age = r["pos"] - b
    if age <= 0:
        return "age 0 (newborn)"
    if age <= 2:
        return "age 1-2"
    if age <= 9:
        return "age 3-9"
    return "age >=10"


def _slot_kind(r, ctx):
    return r.get("kind")


DIMS = [
    Dim("range", "range (BEV distance from ego)", ("gt", "det"), _range_bin, RANGE_ORDER,
        how="Range bins in metres from the ego origin; far bins are where lidar sparsity (FM-S02) and the ±10 m "
            "reach (F-13) bite.", refs=("FM-S02", "F-13", "F-170")),
    Dim("azimuth", "azimuth sector", ("gt", "det"), _az_bin,
        ("front", "front-left", "rear-left", "rear", "rear-right", "front-right"),
        how="Six azimuth sectors; camera seams and FOV borders (F-10, F-115) show up as sector differences.",
        refs=("F-10", "F-115")),
    Dim("fov_sector", "metric FOV sector (manifest)", ("gt", "det"), _fov_sector, None, requires=("fov_sectors",),
        how="The reference's per-sector metric ranges (fov_metric_ranges_deg), e.g. fc1 [-55.8, 55.8] and the "
            "radar-only rear arc [55.8, -55.8] on 1v5r; precision / recall per sector show where the camera helps "
            "and where only radar sees the object (F-10).", refs=("F-10",)),
    Dim("side", "left / right side", ("gt", "det"), lambda r, c: "left" if r["y"] >= 0 else "right", ("left", "right"),
        how="Left (y >= 0) vs right. An asymmetry hints at a calibration or sensor-layout issue (inference)."),
    Dim("class", "class", ("gt", "det"), lambda r, c: c.cls_name(r["cls"]),
        how="Per class (run classes from the manifest)."),
    Dim("slot_kind", "slot kind (learned / memory / radar)", ("det",), _slot_kind,
        ("learned", "memory", "radar", "other"),
        how="Which query group produced the detection (slot groups from the run profile).", refs=("F-46", "FM-T05")),
    Dim("score_bin", "score bin", ("det",), _score_bin,
        how="Objectness bins above the score threshold; a precision breakdown by score is a reliability curve."),
    Dim("speed", "object speed", ("gt", "det"), _speed_bin,
        ("static <0.5 m/s", "slow 0.5-3", "medium 3-10", "fast >=10"),
        how="Box speed (GT velocity for GT rows, predicted velocity for detections).", refs=("FM-T08", "FM-T09")),
    Dim("size", "object length", ("gt", "det"), _size_bin, ("small <2 m", "medium 2-6 m", "large >=6 m"),
        how="Box length bins; large vehicles stress one-point sampling (F-12, FM-Q03).", refs=("F-12", "FM-Q03")),
    Dim("frame_pos", "position in the sequence", ("gt", "det"), _pos_bin,
        ("frame 0", "frames 1-2", "frames 3-9", "frames >=10"),
        how="Frame index within the sequence: frame 0 has empty memory (FM-T04); training sequences are 10 frames "
            "long, so frames >= 10 are beyond the trained horizon (FM-T12).", refs=("FM-T04", "FM-T12", "F-28")),
    Dim("ego_speed", "ego speed", ("gt", "det"), _ego_speed_bin,
        ("stopped <1 m/s", "slow 1-8", "medium 8-20", "fast >=20"), requires=("ego_pose", "multi_frame"),
        how="Ego speed from consecutive poses and timestamps.", refs=("F-99", "FM-T10")),
    Dim("density", "GT objects per frame", ("gt",), lambda r, c: _count_bin(r["n_gt_frame"]),
        ("<10", "10-24", "25-49", ">=50"), requires=("gt",),
        how="Scene density (non-ignored GT per frame); dense scenes stress top-K decoding (F-01) and memory (F-32).",
        refs=("F-01", "F-32", "F-98")),
    Dim("crowding", "detections above threshold per frame", ("det",), lambda r, c: _count_bin(r["n_above_frame"]),
        ("<10", "10-24", "25-49", ">=50"),
        how="Output crowding (GT-free density proxy).", refs=("F-01", "F-32")),
    Dim("cams", "cameras seeing the box centre", ("gt", "det"), _cams_bin, ("0", "1", "2", "3+"),
        requires=("cameras",),
        how="Number of cameras whose projection of the box centre is valid (cylindrical model, schemas/README.md).",
        refs=("F-10", "F-115")),
    Dim("track_age", "track age", ("det",), _track_age_bin,
        ("no track", "age 0 (newborn)", "age 1-2", "age 3-9", "age >=10"), requires=("tracks",),
        how="Frames since the track's birth; newborns carry the birth-velocity gap (FM-T09), old tracks are beyond "
            "the trained horizon (FM-T12).", refs=("FM-T09", "FM-T12")),
]
DIM_BY_ID = {d.id: d for d in DIMS}


def _dt(ctx, r):
    return ctx.det_tensor().get((r["seq"], r["index"], r["id"])) or {}


def _fov_single(r, ctx):
    n = _dt(ctx, r).get("n_valid_last")
    if n is None:
        return None
    edges = ctx.cached("fov_edges", lambda: camera_edges(ctx.run.fov_sectors, ctx.run.camera_ids, ctx.run.fov_sector_cameras))
    zone = border_zone(n, len(ctx.run.camera_ids), r["az"], edges, ctx.p.fov_max_valid, ctx.p.fov_edge_margin_deg)
    return 0 if zone is None else 1


def _leak(r, ctx):
    return _dt(ctx, r).get("leak_share")


def _late(r, ctx):
    ls = _dt(ctx, r).get("layer_scores")
    if not ls:
        return None
    return 1 if ls[0] < ctx.p.score_thr <= ls[-1] else 0


def _shift(r, ctx):
    t = _dt(ctx, r)
    ref = t.get("ref")
    lc = t.get("layer_centers")
    if not ref or not lc:
        return None
    c = lc[-1]
    return ((c[0] - ref[0]) ** 2 + (c[1] - ref[1]) ** 2) ** 0.5


CORE = ("all", "per_class", "near", "far")
HYP_HOW = {
    "duplicate": ("a TP of the same class within the duplicate distance", ("F-46", "FM-T05", "FM-L01"),
                  "Open the pair in Self-attention: do the two slots attend to each other?"),
    "localization": ("the nearest same-class GT lies just beyond the match distance", ("FM-Q01", "F-13", "F-54"),
                     "Check the decoder-layer evolution: does the centre saturate at the ±10 m clip?"),
    "class_confusion": ("an other-class GT sits at the position", ("FM-L09",),
                        "Compare per-class score traces over the layers; look at the class confusion matrix study."),
    "background": ("no GT within the background radius", ("FM-D02", "FM-S04", "FM-S05", "FM-S15", "FM-Q04"),
                   "Look at the sensor support of these FPs (Microscope, Sensor player)."),
    "temporal_carryover": ("a memory slot whose parent was not TP in the previous frame", ("FM-T03", "FM-Q06"),
                           "Follow the lineage in the Tracking tab; check the coasting band."),
    "fov_border": ("valid in at most fov_max_valid cameras at the last layer", ("F-10", "F-115", "FM-Q04"),
                   "Inspect the out-of-view leak studies (sm.oov_leak*)."),
    "late_layer_rise": ("the score crossed the threshold only in later layers", ("FM-Q01",),
                        "Compare layer-0 vs last-layer score for these slots (Microscope)."),
    "ignore_region": ("the centre is inside an ignore box", ("F-85", "FM-L07"),
                      "These FPs are usually excluded by the evaluation; check the ignore tolerance (F-85)."),
}
HYP_REQ = {"temporal_carryover": ("temporal",), "fov_border": ("sampling_tensors",),
           "late_layer_rise": ("layer_tensors",), "ignore_region": ("ignore_boxes",)}

METRICS: list[Metric] = [
    Metric("recall", "recall", "gt", "rate", lambda r, c: 1 if r["status"] == TP else 0, "higher", ("gt",),
           refs=("FM-S02", "F-01"), filters=CORE, bad_example=lambda r: r["status"] == FN,
           how="Share of non-ignored GT boxes matched by a detection at the current score/distance thresholds.",
           next="Open the FN examples in FP/FN Investigation; check whether a below-threshold candidate exists "
                "(bd.fn_below_thr.*) or nothing at all (bd.fn_no_candidate.*)."),
    Metric("fn_no_candidate", "FN without any candidate", "fn", "rate",
           lambda r, c: 1 if (r["nearest_any_det_dist"] is None or r["nearest_any_det_dist"] >= c.p.dist_thr) else 0,
           "lower", ("gt",), refs=("FM-Q02", "FM-S02", "F-01"), bad_example=lambda r: True,
           how="Among misses: no decoded detection of any class or score within the match distance (the model "
               "never produced a candidate).",
           next="Check learned-query coverage (qs.learned_coverage_holes) and sensor support."),
    Metric("fn_below_thr", "FN with a below-threshold candidate", "fn", "rate",
           lambda r, c: 1 if (r["nearest_any_det_dist"] is not None and r["nearest_any_det_dist"] < c.p.dist_thr
                              and (r["nearest_any_det_score"] or 0) < c.p.score_thr) else 0,
           "lower", ("gt",), refs=("FM-D02", "FM-T13"), bad_example=lambda r: True,
           how="Among misses: a candidate exists nearby but scores below the threshold (a calibration or threshold "
               "problem rather than a missing query).",
           next="Run sc.best_threshold; look at the score trace of the candidate."),
    Metric("precision", "precision", "det", "rate", lambda r, c: 1 if r["status"] == TP else 0, "higher", ("gt",),
           refs=("FM-D02",), filters=CORE, bad_example=lambda r: r["status"] == FP, skip_dims=("score_bin",),
           how="Share of above-threshold detections that are TP.",
           next="Open the FP examples; the FP hypothesis breakdowns (bd.hyp_*) say which explanation dominates."),
]
for _code, (_txt, _refs, _next) in HYP_HOW.items():
    METRICS.append(Metric(
        f"hyp_{_code}", f"FP share with hypothesis '{_code}'", "fp", "rate",
        (lambda code: (lambda r, c: 1 if code in r["hyps"] else 0))(_code), "lower", ("gt",) + HYP_REQ.get(_code, ()),
        refs=_refs, bad_example=(lambda code: (lambda r: code in r["hyps"]))(_code),
        skip_dims=("cams",) if _code == "fov_border" else (),
        how=f"Among FPs: share whose rule-based hypothesis is '{_code}' ({_txt}). Hypotheses are suggestions, "
            f"not causes.", next=_next))
METRICS += [
    Metric("fp_unexplained", "FP share without any hypothesis", "fp", "rate",
           lambda r, c: 1 if not r["hyps"] else 0, "lower", ("gt",), bad_example=lambda r: not r["hyps"],
           how="Among FPs: no rule fired. These are the least understood errors.",
           next="Inspect a few examples by hand and propose a new hypothesis rule."),
    Metric("loc_err", "centre error of TPs", "tp", "mean", lambda r, c: r["dist"], "lower", ("gt",), unit="m",
           refs=("FM-Q01", "FM-Q03", "FM-T08"), filters=("all", "per_class"),
           how="Mean BEV centre distance of matched detections.",
           next="Split lateral/longitudinal (de.loc_lat_long); compare memory vs learned slots."),
    Metric("iou", "BEV IoU of TPs", "tp", "mean", lambda r, c: r["iou"], "higher", ("gt",),
           refs=("FM-L11",), how="Mean rotated BEV IoU of matched detections.",
           next="Look at size and yaw residuals of the worst bin."),
    Metric("size_err", "relative length error of TPs", "tp", "mean",
           lambda r, c: abs(r["dl"]) if "dl" in r else None, "lower", ("gt",), refs=("FM-L11", "FM-Q03", "F-12"),
           how="Mean |l_pred - l_gt| / l_gt of matched detections.",
           next="Check de.size_bias for the sign of the error per class."),
    Metric("yaw_err", "yaw error of TPs", "tp", "mean", lambda r, c: r.get("dyaw"), "lower", ("gt",), unit="deg",
           refs=("FM-L11", "FM-T10"), how="Mean absolute heading error (degrees) of matched detections.",
           next="Check the 180° flip share (bd.yaw_flip.*)."),
    Metric("yaw_flip", "180° yaw flips of TPs", "tp", "rate",
           lambda r, c: (1 if r["dyaw"] > 150 else 0) if "dyaw" in r else None, "lower", ("gt",),
           refs=("FM-L11",), bad_example=lambda r: r.get("dyaw", 0) > 150,
           how="Share of matched detections whose heading is off by more than 150°.",
           next="Flips concentrate on symmetric objects; an IoU or direction-aware loss is the usual fix (DC-T-07)."),
    Metric("vel_err", "velocity error of TPs", "tp", "mean", lambda r, c: r.get("dvel"), "lower", ("gt",),
           unit="m/s", refs=("FM-T09", "FM-S03", "F-107"),
           how="Mean |v_pred - v_gt| of matched detections.",
           next="Split by track age: newborn tracks carry the birth-velocity gap (F-107)."),
    Metric("score_tp", "mean score of TPs", "tp", "mean", lambda r, c: r["score"], "higher", ("gt",),
           refs=("FM-L10",), skip_dims=("score_bin",), how="Mean objectness of matched detections.",
           next="A bin with low TP scores loses recall first when the threshold rises."),
    Metric("score_fp", "mean score of FPs", "fp", "mean", lambda r, c: r["score"], "lower", ("gt",),
           refs=("FM-L10", "FM-D02"), skip_dims=("score_bin",), how="Mean objectness of false positives.",
           next="High-scoring FP bins are the most harmful; open the examples."),
    Metric("dup_share", "duplicate share", "det", "rate", lambda r, c: 1 if r["dup"] else 0, "lower", (),
           refs=("FM-T05", "FM-T06", "F-46"), filters=CORE, bad_example=lambda r: r["dup"],
           how="Share of above-threshold detections that have a same-class partner within the duplicate distance "
               "(GT-free).",
           next="Look at du.slot_pairs: learned+memory pairs point at FM-T05, memory+memory at FM-T06."),
    Metric("mean_score", "mean score", "det", "mean", lambda r, c: r["score"], None, (),
           skip_dims=("score_bin",), how="Mean objectness of above-threshold detections (GT-free).",
           next="Bins with unusual mean score are worth a look with GT."),
    Metric("below_share", "share below the score threshold", "det_all", "rate",
           lambda r, c: 0 if r["above"] else 1, None, (), skip_dims=("score_bin",),
           how="Share of the decoded top-K that falls below the score threshold (GT-free).",
           next="A bin where almost everything is below threshold has few candidates; compare with recall."),
    Metric("no_track", "detections without a track id", "det", "rate",
           lambda r, c: 1 if r["track_id"] < 0 else 0, "lower", ("tracks",), skip_dims=("track_age", "score_bin"),
           refs=("FM-T13", "F-102"), bad_example=lambda r: r["track_id"] < 0,
           how="Share of above-threshold detections with track id -1 (not born, e.g. score in [0.3, 0.35) or "
               "killed).", next="These count as FN in the tracking metric (FM-T13)."),
    Metric("fov_single", "detections seen by at most fov_max_valid cameras", "det", "rate", _fov_single, "lower",
           ("sampling_tensors",), refs=("F-10", "F-115", "FM-Q04"), bad_example=lambda r: True, skip_dims=("cams",),
           how="Share of above-threshold detections whose last-layer sample point is valid in <= fov_max_valid "
               "cameras (GT-free).", next="Compare with precision in the same bins."),
    Metric("oov_leak", "out-of-view norm share (F-10)", "det", "mean", _leak, "lower", ("sampling_tensors",),
           refs=("F-10", "F-114", "OPP-08"),
           how="Mean share of the summed sensor norm that comes from cameras where the sample point is NOT valid "
               "(the ReLU6(calib_embed) leak, F-10).",
           next="High-leak bins add a constant per-camera bias; OPP-08 masks invalid samples after embedding."),
    Metric("late_rise", "late layer rise", "det", "rate", _late, "lower", ("layer_tensors",), refs=("FM-Q01",),
           bad_example=lambda r: True,
           how="Share of above-threshold detections whose layer-0 score was below the threshold.",
           next="Late rises are often FPs (FP/FN hypothesis late_layer_rise)."),
    Metric("centre_shift", "centre shift from the reference point", "det", "mean", _shift, None, ("layer_tensors",),
           unit="m", refs=("F-13", "FM-Q01"),
           how="Mean BEV distance between the query reference point and the last-layer centre (GT-free).",
           next="Shifts close to 10 m hit the delta clip (F-13)."),
]
METRIC_BY_ID = {m.id: m for m in METRICS}


def population(ctx, pop: str) -> list[dict]:
    def build():
        if pop == "gt":
            return ctx.real_gt()
        if pop == "fn":
            return [g for g in ctx.real_gt() if g["status"] == FN]
        if pop == "det":
            return ctx.above()
        if pop == "fp":
            return [r for r in ctx.above() if r["status"] == FP]
        if pop == "tp":
            return [r for r in ctx.above() if r["status"] == TP]
        if pop == "det_all":
            return ctx.det_rows()
        raise ValueError(pop)
    return ctx.cached(("pop", pop), build)


def base_of(pop: str) -> str:
    return "gt" if pop in ("gt", "fn") else "det"


def _filter_rows(rows, filt):
    if filt == "near":
        return [r for r in rows if r["range"] < 40]
    if filt == "far":
        return [r for r in rows if r["range"] >= 80]
    return rows


def bin_stats(metric: Metric, dim: Dim, rows, ctx, min_n: int):
    """[{bin, n, value, lo, hi}] (ordered) and the overall value (and n)."""
    bins: dict = {}
    allv = []
    rows_by_bin: dict = {}
    for r in rows:
        v = metric.fn(r, ctx)
        if v is None:
            continue
        b = dim.fn(r, ctx)
        if b is None:
            continue
        allv.append(v)
        bins.setdefault(b, []).append(v)
        rows_by_bin.setdefault(b, []).append(r)
    order = list(dim.order or sorted(bins))
    for b in bins:
        if b not in order:
            order.append(b)
    table = []
    for b in order:
        vs = bins.get(b)
        if not vs:
            continue
        if metric.kind == "rate":
            k = sum(vs)
            lo, hi = wilson(int(k), len(vs))
            val = k / len(vs)
        else:
            val, lo, hi = mean_ci(vs)
        table.append({"bin": b, "n": len(vs), "value": rnd(val), "lo": rnd(lo), "hi": rnd(hi),
                      "enough": len(vs) >= min_n})
    if metric.kind == "rate":
        overall = sum(allv) / len(allv) if allv else None
    else:
        overall = sum(allv) / len(allv) if allv else None
    return table, overall, len(allv), rows_by_bin


def _flag(metric: Metric, table, overall):
    """Bins significantly worse (or, without a direction, different) than overall, with a gap measure."""
    out = []
    if overall is None:
        return out
    for t in table:
        if not t["enough"] or t["value"] is None:
            continue
        lo, hi, v = t["lo"], t["hi"], t["value"]
        if metric.better == "higher":
            bad = hi < overall
        elif metric.better == "lower":
            bad = lo > overall
        else:
            bad = hi < overall or lo > overall
        if not bad:
            continue
        if metric.kind == "rate":
            gap = abs(v - overall)
        else:
            gap = abs(v - overall) / max(abs(overall), 1e-6)
        out.append((gap, t))
    out.sort(key=lambda x: -x[0])
    return out


def _severity(metric: Metric, gap: float, n: int = 1000) -> str:
    """Severity from the gap, capped by the bin size (small bins never rank high)."""
    if metric.better is None:
        return "info"
    if metric.kind == "rate":
        s = "high" if gap >= 0.25 else "medium" if gap >= 0.12 else "low"
    else:
        s = "high" if gap >= 0.5 else "medium" if gap >= 0.25 else "low"
    if n < 20:
        return "low"
    if n < 50 and s == "high":
        return "medium"
    return s


def _fmt(metric: Metric, v):
    if v is None:
        return "n/a"
    if metric.kind == "rate":
        return f"{100 * v:.0f}%"
    return f"{v:.2f}{(' ' + metric.unit) if metric.unit else ''}"


def make_breakdown_fn(metric: Metric, dim: Dim, filt: str):
    def fn(ctx, params):
        min_n = int(params.get("min_n", MIN_N))
        rows = _filter_rows(population(ctx, metric.pop), filt)
        subsets = [(None, rows)]
        if filt == "per_class":
            subsets = [(c, [r for r in rows if r["cls"] == c]) for c in range(len(ctx.classes))]
        findings = []
        tables = {}
        total_n = 0
        for c, sub in subsets:
            table, overall, n, rows_by_bin = bin_stats(metric, dim, sub, ctx, min_n)
            total_n += n
            label = ctx.cls_name(c) if c is not None else "all"
            if n:
                tables[label] = {"overall": rnd(overall), "n": n, "bins": table}
            if n < min_n:
                continue
            for gap, t in _flag(metric, table, overall)[:3]:
                exs = []
                brows = rows_by_bin.get(t["bin"], [])
                if metric.bad_example is not None:
                    brows = [r for r in brows if metric.bad_example(r)]
                elif metric.kind == "mean":
                    brows = sorted(brows, key=lambda r: -(metric.fn(r, ctx) or 0)
                                   if metric.better != "higher" else (metric.fn(r, ctx) or 0))
                for r in brows[:5]:
                    exs.append(ctx.gt_example(r) if base_of(metric.pop) == "gt" else ctx.det_example(r))
                scope = f" ({label})" if c is not None else ""
                scope += {"near": " [<40 m]", "far": " [>=80 m]"}.get(filt, "")
                title = (f"{metric.title[0].upper() + metric.title[1:]} {_fmt(metric, t['value'])} in "
                         f"{dim.title} '{t['bin']}' vs {_fmt(metric, overall)} overall{scope}")
                findings.append(finding(
                    _severity(metric, gap, t["n"]), title, "correlation",
                    metrics={"bin": t["bin"], "value": t["value"], "overall": rnd(overall), "n": t["n"],
                             "ci": [t["lo"], t["hi"]], "gap": rnd(gap)},
                    evidence={"class": label, "filter": filt, "bins": table}, examples=exs, score=gap * min(1.0, t["n"] / 50.0)))
        if total_n < min_n:
            raise Skip(f"too few samples (n={total_n} < {min_n})")
        if not findings:
            findings.append(finding(
                "info", f"No {dim.title} bin deviates significantly in {metric.title}"
                        f"{'' if filt == 'all' else ' (' + filt.replace('_', ' ') + ')'}", "observation",
                metrics={"n": total_n}, evidence={"tables": tables}))
        else:
            findings[0]["evidence"]["tables"] = tables
        findings.sort(key=lambda f: -(f.get("score") or 0))
        return findings[:6]
    return fn


def _requires(metric: Metric, dim: Dim) -> tuple:
    req = list(metric.requires)
    for r in dim.requires:
        if r not in req:
            req.append(r)
    return tuple(req)


def register_breakdowns() -> int:
    n = 0
    for m in METRICS:
        base = base_of(m.pop)
        for d in DIMS:
            if base not in d.bases or d.id in m.skip_dims:
                continue
            for filt in m.filters:
                if filt == "per_class" and d.id == "class":
                    continue
                if filt in ("near", "far") and d.id == "range":
                    continue
                sid = f"bd.{m.id}.by_{d.id}" + ("" if filt == "all" else f".{filt}")
                ftxt = {"all": "", "per_class": ", per class", "near": ", near range (<40 m)",
                        "far": ", far range (>=80 m)"}[filt]
                register(Study(
                    id=sid, title=f"{m.title[0].upper() + m.title[1:]} by {d.title}{ftxt}", category="breakdowns",
                    description=f"{m.how} Grouped by {d.title}{ftxt}; bins worse than the run-wide value "
                                f"(95% interval) are flagged.",
                    fn=make_breakdown_fn(m, d, filt), requires=_requires(m, d), params={"min_n": MIN_N},
                    how_to_read=f"{d.how} Each flagged bin is a correlation between the {d.title} and the "
                                f"{m.title}; check the bin size n and the interval before acting.",
                    next_steps=m.next, refs=tuple(dict.fromkeys(m.refs + d.refs)),
                    template=f"breakdown:{m.id}x{d.id}x{filt}", tags=(m.id, d.id, filt)))
                n += 1
    return n


# ----------------------------------------------------------------------------- comparison breakdowns (run B)

COMPARE_METRICS = ("recall", "precision", "dup_share", "loc_err", "mean_score")
COMPARE_DIMS = ("range", "azimuth", "class", "slot_kind", "speed", "frame_pos")


def make_compare_fn(metric: Metric, dim: Dim):
    def fn(ctx, params):
        from .context import RunContext
        if ctx.run_b is None:
            raise Skip("needs run B")
        cb = ctx.cached(("ctx_b", ctx.run_b.key), lambda: RunContext(ctx.run_b, ctx.p))
        min_n = int(params.get("min_n", MIN_N))
        ta, oa, na, _ = bin_stats(metric, dim, population(ctx, metric.pop), ctx, min_n)
        tb, ob, nb, _ = bin_stats(metric, dim, population(cb, metric.pop), cb, min_n)
        if na < min_n or nb < min_n:
            raise Skip(f"too few samples (A n={na}, B n={nb})")
        bmap = {t["bin"]: t for t in tb}
        rows = []
        flagged = []
        for t in ta:
            u = bmap.get(t["bin"])
            if u is None:
                continue
            d = None if (t["value"] is None or u["value"] is None) else u["value"] - t["value"]
            rows.append({"bin": t["bin"], "a": t["value"], "b": u["value"], "delta": rnd(d), "n_a": t["n"],
                         "n_b": u["n"]})
            if d is None or not (t["enough"] and u["enough"]) or metric.better is None:
                continue
            disjoint = u["lo"] > t["hi"] or u["hi"] < t["lo"]
            if not disjoint:
                continue
            worse = d < 0 if metric.better == "higher" else d > 0
            gap = abs(d) if metric.kind == "rate" else abs(d) / max(abs(t["value"]), 1e-6)
            flagged.append((gap, worse, t["bin"], d))
        flagged.sort(key=lambda x: -x[0])
        out = []
        for gap, worse, b, d in flagged[:4]:
            sev = _severity(metric, gap, min(t["n"], bmap[b]["n"])) if worse else "info"
            out.append(finding(sev, f"{metric.title[0].upper() + metric.title[1:]} in {dim.title} '{b}': "
                                    f"B {'regressed' if worse else 'improved'} by "
                                    f"{_fmt(metric, abs(d)) if metric.kind == 'rate' else f'{abs(d):.3f}'}",
                               "correlation", metrics={"bin": b, "delta": rnd(d), "gap": rnd(gap)},
                               evidence={"bins": rows, "overall_a": rnd(oa), "overall_b": rnd(ob)},
                               examples=[{"label": f"compare {ctx.run.key} vs {ctx.run_b.key}",
                                          "link": ctx.link("compare", run_b=ctx.run_b.key)}],
                               score=gap if worse else gap / 10))
        if not out:
            out.append(finding("info", f"No significant per-bin change in {metric.title} by {dim.title}",
                               "observation", metrics={"overall_a": rnd(oa), "overall_b": rnd(ob)},
                               evidence={"bins": rows}))
        return out
    return fn


def register_compare_breakdowns() -> int:
    n = 0
    for mid in COMPARE_METRICS:
        m = METRIC_BY_ID[mid]
        for did in COMPARE_DIMS:
            d = DIM_BY_ID[did]
            if base_of(m.pop) not in d.bases:
                continue
            register(Study(
                id=f"rc.bd.{m.id}.by_{d.id}", title=f"Run B vs A: {m.title} by {d.title}", category="comparison",
                description=f"{m.how} Computed for run A and run B and compared bin by bin (bins whose 95% intervals "
                            f"do not overlap are flagged).",
                fn=make_compare_fn(m, d), requires=("run_b",) + _requires(m, d), params={"min_n": MIN_N},
                how_to_read="A regressed bin with disjoint intervals is a real change on these frames; small n "
                            "gives wide intervals and no flag.",
                next_steps="Open the Compare tab on frames of the regressed bin; check that both runs see the same "
                           "scenes (rc.same_scene).",
                refs=m.refs, template=f"compare:{m.id}x{d.id}", tags=(m.id, d.id)))
            n += 1
    return n

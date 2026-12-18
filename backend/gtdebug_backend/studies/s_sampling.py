"""Sampling and sensor-contribution studies (q.layer.cam_valid / sensor_norm / xattn_w / sample_point)."""
from __future__ import annotations

import math

from ..fov import border_zone, camera_edges
from ..geometry import point_in_box_bev
from ..matching import FP, TP
from .core import Skip, Study, finding, register, sev_from, study
from .stats import describe, entropy, mean, ratio, rnd, std

C = "sampling"
REQ = ("sampling_tensors",)


def _rows(ctx, status=None, key="norms_last"):
    dt = ctx.det_tensor()
    out = []
    for r in ctx.above():
        if status and r["status"] != status:
            continue
        t = dt.get((r["seq"], r["index"], r["id"]))
        if t and t.get(key) is not None:
            out.append((r, t))
    return out


def _cam_maps(ctx):
    """[(map_index, camera_index, map_id)] for camera feature maps."""
    cams = ctx.run.camera_ids
    out = []
    for m, f in enumerate(ctx.run.model.get("feature_maps") or []):
        if f.get("kind") == "camera" and f.get("sensor") in cams:
            out.append((m, cams.index(f["sensor"]), f.get("id")))
    return out


@study("sm.oov_leak", "Out-of-view camera leak (F-10 signature)", C, requires=REQ + ("cameras",),
       how="For every kept detection: the sensor norms of camera maps where the sample point is NOT valid. The F-10 "
           "mechanism adds ReLU6(calib_embed) for out-of-view cameras, i.e. a constant, non-zero floor. A floor that "
           "is > 0 and nearly constant (small std) across queries is that signature; its share of the summed norm "
           "is the leak.",
       next="OPP-08 (validity-mask samples after embedding). Compare FP vs TP leak in sm.oov_leak_fp_vs_tp.",
       refs=("F-10", "F-114", "FM-Q04", "OPP-08", "DC-F-02"))
def oov_leak(ctx, p):
    """Invalid-camera norm floor and leak share."""
    rows = [(r, t) for r, t in _rows(ctx) if t.get("invalid_cam_norms") is not None]
    if not rows:
        raise Skip("no detections with sampling tensors")
    inv = [v for _, t in rows for v in t["invalid_cam_norms"]]
    val = [v for _, t in rows for v in t["valid_cam_norms"]]
    leaks = [t["leak_share"] for _, t in rows if t.get("leak_share") is not None]
    if not inv:
        return [finding("info", "Every kept detection is valid in every camera; no out-of-view samples")]
    mi, si = mean(inv), std(inv) or 0.0
    floor = min(inv)
    mv = mean(val) if val else None
    cv = si / mi if mi else None
    ml = mean(leaks) if leaks else 0.0
    constant = mi > 1e-3 and cv is not None and cv < 0.35
    sev = sev_from(ml, 0.3, 0.15, 0.05) if mi > 1e-3 else "info"
    title = (f"Out-of-view cameras contribute a {'constant ' if constant else ''}norm floor "
             f"{mi:.2f} ± {si:.2f} (valid cameras {mv:.2f})" if mv is not None else
             f"Out-of-view cameras contribute norm {mi:.2f} ± {si:.2f}") + f"; mean leak share {100 * ml:.0f}%"
    worst = sorted(rows, key=lambda x: -(x[1].get("leak_share") or 0))[:5]
    return [finding(sev, title, "observation" if not constant else "correlation",
                    metrics={"invalid_mean": rnd(mi), "invalid_std": rnd(si), "invalid_min": rnd(floor),
                             "valid_mean": rnd(mv), "leak_share": rnd(ml), "constant_floor": constant},
                    evidence={"invalid": describe(inv), "valid": describe(val), "leak_share": describe(leaks)},
                    examples=[ctx.det_example(r, "microscope") for r, _ in worst], score=ml)]


@study("sm.oov_leak_fp_vs_tp", "Out-of-view leak in FPs vs TPs", C, requires=REQ + ("gt", "cameras"),
       how="Mean leak share (norm from invalid cameras / total) for FPs and TPs. A higher leak among FPs supports "
           "the hypothesis that the constant out-of-view bias produces FPs (F-10) — correlation, not proof.",
       next="Ablate with masked invalid samples (OPP-08) and compare FP counts.", refs=("F-10", "OPP-08"))
def leak_fp_tp(ctx, p):
    """Leak share by status."""
    tp = [t["leak_share"] for r, t in _rows(ctx, TP) if t.get("leak_share") is not None]
    fp = [t["leak_share"] for r, t in _rows(ctx, FP) if t.get("leak_share") is not None]
    if len(tp) < 5 or len(fp) < 5:
        raise Skip("too few TPs/FPs with sampling tensors")
    mt, mf = mean(tp), mean(fp)
    gap = mf - mt
    return [finding(sev_from(gap, 0.15, 0.07, 0.03) if gap > 0 else "info",
                    f"Leak share FP {100 * mf:.0f}% vs TP {100 * mt:.0f}%", "hypothesis" if gap > 0.03 else "correlation",
                    metrics={"fp": rnd(mf), "tp": rnd(mt), "gap": rnd(gap)}, score=gap)]


@study("sm.fov_border_share", "Detections at a camera FOV border", C, requires=REQ,
       how="Share of kept detections valid in at most fov_max_valid cameras at the last layer; with GT, their "
           "precision vs the rest. With one camera: out of view, or near the metric sector edge (+-55.8 deg on 1v5r; "
           "this is the metric sector, not the physical FOV, the loader masks at +-60 deg, CF-R-9).", next="FP/FN hypothesis fov_border; check F-115 (validity is only z_cam > 0.5).",
       refs=("F-10", "F-115", "FM-Q04"))
def fov_border(ctx, p):
    """Few-camera detections and their precision."""
    rows = [(r, t) for r, t in _rows(ctx, key="n_valid_last")]
    if not rows:
        raise Skip("no camera validity")
    k = ctx.p.fov_max_valid
    n_cams = len(ctx.run.camera_ids)
    edges = camera_edges(ctx.run.fov_sectors, ctx.run.camera_ids, ctx.run.fov_sector_cameras)
    zone = {id(r): border_zone(t["n_valid_last"], n_cams, r["az"], edges, k, ctx.p.fov_edge_margin_deg)
            for r, t in rows}
    border = [(r, t) for r, t in rows if zone[id(r)] is not None]
    share = len(border) / len(rows)
    if n_cams == 1:   # one camera: "valid in <= 1 camera" is every detection; count out-of-view + near-edge instead
        n_oov = sum(1 for r, _ in border if zone[id(r)] == "out_of_view")
        title = (f"{100 * share:.0f}% of kept detections are out of the camera view ({n_oov}) or within "
                 f"{ctx.p.fov_edge_margin_deg:g} deg of its metric FOV sector edge ({len(border) - n_oov})")
        if not edges:
            title += ("; no manifest FOV sector maps to a camera of this run (fov_metric_ranges_deg / "
                      "fov_sector_cameras), so only out-of-view detections are counted")
    else:
        title = f"{100 * share:.0f}% of kept detections are valid in <= {k} cameras"
    out = [finding("info", title, metrics={"share": rnd(share), "n": len(border), "cameras": n_cams})]
    if ctx.has_gt() and len(border) >= 5:
        pb = ratio(sum(1 for r, _ in border if r["status"] == TP), len(border))
        rest = [(r, t) for r, t in rows if zone[id(r)] is None]
        pr = ratio(sum(1 for r, _ in rest if r["status"] == TP), len(rest))
        if pb is not None and pr is not None and pr - pb > 0.1:
            out.append(finding(sev_from(pr - pb, 0.35, 0.2, 0.1), f"Precision at the FOV border {100 * pb:.0f}% vs "
                               f"{100 * pr:.0f}% elsewhere", "correlation", metrics={"border": pb, "rest": pr},
                               examples=[ctx.det_example(r, "microscope") for r, _ in border if r["status"] == FP][:5],
                               score=pr - pb))
    return out


@study("sm.zero_valid_cams", "Detections seen by no camera", C, requires=REQ,
       how="Kept detections whose sample point is valid in no camera: only BEV (lidar/radar) features plus the "
           "out-of-view constants enter the sum. Their range distribution tells where cameras do not help.",
       next="Compare their precision by range (bd.precision.by_cams).", refs=("F-10", "F-115"))
def zero_valid(ctx, p):
    """Camera-blind detections."""
    rows = [(r, t) for r, t in _rows(ctx, key="n_valid_last") if t["n_valid_last"] == 0]
    n = len(_rows(ctx, key="n_valid_last"))
    share = ratio(len(rows), n) or 0
    return [finding("info", f"{len(rows)} kept detections ({100 * share:.0f}%) are valid in no camera",
                    metrics={"n": len(rows), "share": rnd(share)},
                    evidence={"range": describe([r["range"] for r, _ in rows])},
                    examples=[ctx.det_example(r, "microscope") for r, _ in rows[:4]])]


def _group_share(ctx, group, status=None):
    """Per kept detection: share of the summed sensor norm carried by the maps of one sensor group (explain
    ``map_groups``: camera | lidar | radar | other). A 'bev' feature map is lidar OR radar; the sensor decides."""
    return [t["group_share"].get(group) for _, t in _rows(ctx, status) if t.get("group_share") and
            t["group_share"].get(group) is not None]


@study("sm.lidar_share", "Lidar share of the sensor sum", C, requires=REQ,
       how="Share of the summed sensor norm that comes from the lidar BEV maps (GT). If lidar barely contributes, "
           "check the lidar input first (FM-S01: NaN delta_t invalidates every point). Radar BEV maps are counted by "
           "sm.radar_share, not here (on 1v5r the only BEV map is radar).",
       next="Sensor player: lidar point counts; DD-08 row 'Everything weak, lidar seems unused'.",
       refs=("FM-S01", "F-58", "F-12"))
def lidar_share(ctx, p):
    """Lidar map norm share."""
    v = _group_share(ctx, "lidar")
    if not v:
        raise Skip("no lidar feature maps in this model (camera + radar, e.g. 1v5r)")
    m = mean(v) or 0.0
    return [finding(sev_from(m, 0.05, 0.15, 0.25, reverse=True), f"Lidar maps carry {100 * m:.0f}% of the sensor sum "
                    f"(median over kept detections)", metrics={"mean": rnd(m)}, evidence={"share": describe(v)},
                    score=1 - m)]


@study("sm.radar_share", "Radar share of the sensor sum", C, requires=REQ,
       how="Share of the summed sensor norm that comes from the radar BEV maps. On 1v5r the radar is the only sensor "
           "that sees outside the camera sector (69% of the azimuth, F-10): a low share there means the radar "
           "features hardly shape the box.",
       next="Compare with sm.fov_border_share and the per-sector precision (bd.precision.by_fov_sector).",
       refs=("F-10", "F-114"))
def radar_share(ctx, p):
    """Radar map norm share."""
    v = _group_share(ctx, "radar")
    if not v:
        raise Skip("no radar feature maps in this model")
    m = mean(v) or 0.0
    return [finding(sev_from(m, 0.05, 0.15, 0.25, reverse=True), f"Radar maps carry {100 * m:.0f}% of the sensor sum "
                    f"(median over kept detections)", metrics={"mean": rnd(m)}, evidence={"share": describe(v)},
                    score=1 - m)]


@study("sm.sensor_share_by_status", "Feature-map norm shares: TP vs FP", C, requires=REQ + ("gt",),
       how="Per feature map, the mean share of the summed norm for TPs and FPs. A map whose share is much higher "
           "for FPs is a candidate FP source (correlation).", next="Inspect FP examples in the Microscope.",
       refs=("F-12", "F-10"))
def share_by_status(ctx, p):
    """Map shares per status."""
    fm = [f.get("id") for f in ctx.run.model.get("feature_maps") or []]

    def shares(status):
        acc = [[] for _ in fm]
        for _, t in _rows(ctx, status):
            nl = t["norms_last"]
            tot = sum(max(0, v) for v in nl)
            if tot <= 0 or len(nl) != len(fm):
                continue
            for m, v in enumerate(nl):
                acc[m].append(max(0, v) / tot)
        return [mean(a) for a in acc]
    st, sf = shares(TP), shares(FP)
    if not fm or st[0] is None or sf[0] is None:
        raise Skip("too few TPs/FPs with sensor norms")
    rows = [{"map": fm[m], "tp": rnd(st[m]), "fp": rnd(sf[m]), "delta": rnd(sf[m] - st[m])} for m in range(len(fm))]
    worst = max(rows, key=lambda x: x["delta"])
    return [finding(sev_from(worst["delta"], 0.15, 0.07, 0.03) if worst["delta"] > 0 else "info",
                    f"Largest FP-over-TP share: {worst['map']} (+{100 * worst['delta']:.1f} points)", "correlation",
                    metrics={"map": worst["map"], "delta": worst["delta"]}, evidence={"maps": rows},
                    score=worst["delta"])]


@study("sm.sample_point_inside_box", "Last-layer sample point inside the predicted box", C,
       requires=("tensors",),
       how="Share of kept detections whose last-layer sample point(s) fall inside their own predicted BEV box. With "
           "one point at the reference + clipped delta (F-12, F-13), the point can lie outside a box that moved.",
       next="Multi-point sampling (OPP-14) and iterative refinement (OPP-09).", refs=("F-12", "F-13", "OPP-14"))
def sample_inside(ctx, p):
    """Sample point inside the own box."""
    rows = _rows(ctx, key="sample_last")
    if not rows:
        raise Skip("no sample points")
    inside = 0
    out_rows = []
    for r, t in rows:
        pts = t["sample_last"]
        k = sum(1 for q in pts if point_in_box_bev(q[0], q[1], [r["x"], r["y"]], [r["l"], r["w"]], r["yaw"]))
        if k:
            inside += 1
        else:
            out_rows.append(r)
    share = inside / len(rows)
    return [finding(sev_from(share, 0.5, 0.7, 0.85, reverse=True), f"{100 * share:.0f}% of kept detections sample "
                    f"inside their own box at the last layer", metrics={"share": rnd(share)},
                    examples=[ctx.det_example(r, "microscope") for r in out_rows[:5]], score=1 - share)]


@study("sm.sample_point_vs_gt", "Sample point distance to the matched GT", C, requires=("tensors", "gt"),
       how="BEV distance from the last-layer sample point (mean over P points) to the matched GT centre for TPs, by "
           "object length. Large objects sampled far from their centre lose evidence (FM-Q03).",
       next="Multi-point keypoint sampling (OPP-14).", refs=("FM-Q03", "OPP-14"))
def sample_vs_gt(ctx, p):
    """Sample point to GT distance by size."""
    gts = {(g["seq"], g["index"], g["id"]): g for g in ctx.gt_rows()}
    by = {"small <2 m": [], "medium 2-6 m": [], "large >=6 m": []}
    for r, t in _rows(ctx, TP, key="sample_last"):
        g = gts.get((r["seq"], r["index"], r["gt_id"]))
        if not g:
            continue
        pts = t["sample_last"]
        sx, sy = sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)
        d = math.hypot(sx - g["x"], sy - g["y"])
        k = "small <2 m" if g["l"] < 2 else "medium 2-6 m" if g["l"] < 6 else "large >=6 m"
        by[k].append(d)
    ev = {k: describe(v) for k, v in by.items() if v}
    if not ev:
        raise Skip("no TPs with sample points")
    return [finding("info", "Sample-point distance to GT centre by length: " +
                    ", ".join(f"{k} {v['median']:.2f} m" for k, v in ev.items()), evidence=ev)]


@study("sm.xattn_entropy", "Cross-attention weight entropy", C, requires=("xattn",),
       how="Entropy of the head-averaged cross-attention weights over feature maps (and points). Low entropy = the "
           "query relies on one map; near-maximal entropy = weights are uninformative.",
       next="Compare per class and range; see the release design records (DC-R).", refs=("DC-F-05", "DC-F-06"))
def xattn_entropy(ctx, p):
    """Entropy of xattn weights."""
    rows = _rows(ctx, key="xattn_last")
    if not rows:
        raise Skip("no xattn weights")
    ents = [entropy(t["xattn_last"]) for _, t in rows]
    ents = [e for e in ents if e is not None]
    if not ents:
        raise Skip("all-zero weights")
    M = len(rows[0][1]["xattn_last"])
    mx = math.log(M) if M > 1 else 1
    rel = mean(ents) / mx
    return [finding("info", f"Mean xattn entropy {mean(ents):.2f} nats ({100 * rel:.0f}% of the maximum log {M})",
                    metrics={"relative": rnd(rel)}, evidence={"entropy": describe(ents)})]


@study("sm.multi_point_spread", "Spread of the P sampling points", C, requires=("multi_point", "tensors"),
       how="BEV spread (max pairwise distance) of the P sampling points per query vs the predicted box size. "
           "Points much tighter than the box do not cover large objects.", next="OPP-14.", refs=("OPP-14", "FM-Q03"))
def multi_point_spread(ctx, p):
    """Point spread vs box diagonal."""
    rows = _rows(ctx, key="sample_last")
    ratios = []
    for r, t in rows:
        pts = t["sample_last"]
        if len(pts) < 2:
            continue
        sp = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in pts)
        ratios.append(sp / max(1e-3, math.hypot(r["l"], r["w"])))
    if not ratios:
        raise Skip("single-point sampling")
    return [finding("info", f"Median point spread / box diagonal {describe(ratios)['median']:.2f}",
                    evidence={"ratio": describe(ratios)})]


@study("sm.norm_floor_per_camera", "Out-of-view norm floor per camera", C, requires=REQ + ("cameras",),
       how="Per camera: mean and std of its map norm when the sample point is NOT valid in it. A per-camera constant "
           "(std ≈ 0) is the learned ReLU6(calib_embed) of F-10 / F-114; different cameras have different floors.",
       next="Compare with the valid-sample norm of the same camera.", refs=("F-10", "F-114"))
def norm_floor_per_camera(ctx, p):
    """Invalid-sample norm per camera."""
    cm = _cam_maps(ctx)
    if not cm:
        raise Skip("no camera feature maps")
    acc = {mid: {"invalid": [], "valid": []} for _, _, mid in cm}
    for _, t in _rows(ctx):
        vl = t.get("valid_last")
        nl = t["norms_last"]
        if vl is None:
            continue
        for m, ci, mid in cm:
            if m < len(nl) and ci < len(vl):
                acc[mid]["valid" if vl[ci] else "invalid"].append(nl[m])
    rows = []
    for mid, a in acc.items():
        rows.append({"map": mid, "invalid_mean": rnd(mean(a["invalid"])), "invalid_std": rnd(std(a["invalid"])),
                     "valid_mean": rnd(mean(a["valid"])), "n_invalid": len(a["invalid"]), "n_valid": len(a["valid"])})
    const = [r for r in rows if r["n_invalid"] >= 10 and (r["invalid_mean"] or 0) > 1e-3
             and (r["invalid_std"] or 0) / (r["invalid_mean"] or 1) < 0.35]
    return [finding("medium" if const else "info",
                    f"{len(const)} of {len(rows)} camera maps show a near-constant out-of-view floor",
                    "correlation" if const else "observation", metrics={"constant_maps": len(const)},
                    evidence={"maps": rows})]


@study("sm.cam_uv_edge", "Projections near the image edge", C, requires=REQ + ("gt",),
       how="FPs vs TPs valid in exactly one camera (the projection hits the image only near its border). "
           "Uses cam_valid only (no pixel threshold).", next="See sm.fov_border_share.", refs=("F-115", "F-11"))
def cam_edge(ctx, p):
    """Single-camera detections by status."""
    rows = _rows(ctx, key="n_valid_last")
    one = [(r, t) for r, t in rows if t["n_valid_last"] == 1]
    if len(one) < 5:
        raise Skip("too few single-camera detections")
    fp = sum(1 for r, _ in one if r["status"] == FP)
    return [finding("info", f"{len(one)} kept detections are valid in exactly one camera; {fp} of them FP",
                    metrics={"n": len(one), "fp": fp})]


# ---------------------------------------------------------------- template: map group x quantity x slot kind

GROUPS = ("camera", "bev", "radar")
QTYS = ("share", "norm")
KINDS = ("learned", "memory", "radar", "all")


def _make_group_fn(group, qty, kind):
    def run(ctx, p):
        fm = ctx.run.model.get("feature_maps") or []
        idx = [m for m, f in enumerate(fm) if (f.get("kind") or "other") == group
               or (group == "radar" and "radar" in str(f.get("sensor", "")).lower())]
        if not idx:
            raise Skip(f"no {group} feature maps in this model")
        vals = {"all": [], "TP": [], "FP": []}
        for r, t in _rows(ctx):
            if kind != "all" and r["kind"] != kind:
                continue
            nl = t["norms_last"]
            if len(nl) != len(fm):
                continue
            g = sum(max(0, nl[m]) for m in idx)
            v = g / (sum(max(0, x) for x in nl) or 1) if qty == "share" else g / len(idx)
            vals["all"].append(v)
            if r["status"] in vals and ctx.has_gt():
                vals[r["status"]].append(v)
        if len(vals["all"]) < 5:
            raise Skip(f"too few {kind} detections with sensor norms")
        out = [finding("info", f"{group} map {qty} for {kind} slots: mean {mean(vals['all']):.3f}",
                       metrics={"mean": rnd(mean(vals["all"]))}, evidence={k: describe(v) for k, v in vals.items() if v})]
        if len(vals["TP"]) >= 5 and len(vals["FP"]) >= 5:
            mt, mf = mean(vals["TP"]), mean(vals["FP"])
            rel = abs(mt - mf) / max(abs(mt), abs(mf), 1e-6)
            if rel > 0.2:
                out.append(finding("low", f"{group} map {qty} differs TP {mt:.3f} vs FP {mf:.3f} ({kind} slots)",
                                   "correlation", metrics={"tp": rnd(mt), "fp": rnd(mf)}, score=rel))
        return out
    return run


def register_sampling_templates() -> int:
    n = 0
    for g in GROUPS:
        for q in QTYS:
            for k in KINDS:
                req = REQ + (("radar_slots",) if k == "radar" else ("temporal",) if k == "memory" else ())
                register(Study(id=f"sm.t.{g}_{q}.{k}", title=f"{g.upper() if g == 'bev' else g.capitalize()} map "
                                                             f"{'norm share' if q == 'share' else 'mean norm'}: {k} slots",
                               category=C, description=f"The {q} of {g} feature maps in the last-layer sensor sum for "
                                                       f"kept detections of {k} slots (TP vs FP with GT).",
                               fn=_make_group_fn(g, q, k), requires=req,
                               how_to_read="Sensor norms are L2 norms of the sampled vectors that enter the fixed "
                                           "unweighted sum (F-12); a share is that map group's fraction of the sum.",
                               next_steps="Microscope norm shares for individual queries.",
                               refs=("F-12", "F-10"), template=f"sampling:{g}x{q}x{k}", tags=(g, q, k)))
                n += 1
    return n

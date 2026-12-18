"""Run-comparison studies (run A vs run B) and data / label sanity studies."""
from __future__ import annotations

import math

from ..compare import compare_frame
from ..hypotheses import CODES
from ..matching import FN, FP, TP
from ..summary import run_summary
from . import labels
from .core import Skip, finding, sev_from, study
from .stats import describe, mean, ratio, rnd

C = "comparison"
S = "data_sanity"


def _ctx_b(ctx):
    from .context import RunContext
    if ctx.run_b is None:
        raise Skip("needs run B")
    return ctx.cached(("ctx_b", ctx.run_b.key), lambda: RunContext(ctx.run_b, ctx.p))


def _common_frames(ctx):
    b = ctx.run_b
    return [(s, i) for s, i in ctx.frames if s in b.seq_frames and i in set(b.seq_frames[s])]


@study("rc.same_scene", "Are the two runs comparable?", C, requires=("run_b",),
       how="Common sequences/frames and whether GT ids agree frame by frame. Comparisons are only meaningful on the "
           "same frames with the same labels.", next="If GT differs, compare cohorts instead (evidence platform).",
       refs=("FM-D06",))
def same_scene(ctx, p):
    """Frame and GT overlap."""
    common = _common_frames(ctx)
    diff_gt = 0
    for s, i in common:
        a = [g["id"] for g in ctx.run.frame(s, i)["gt"]]
        b = [g["id"] for g in ctx.run_b.frame(s, i)["gt"]]
        if a != b:
            diff_gt += 1
    na, nb = ctx.run.num_frames(), ctx.run_b.num_frames()
    sev = "high" if not common else ("medium" if diff_gt else "info")
    return [finding(sev, f"{len(common)} common frames (A {na}, B {nb}); GT ids differ in {diff_gt} of them",
                    metrics={"common": len(common), "gt_differs": diff_gt},
                    evidence={"config_a": ctx.run.profile["config_name"], "config_b": ctx.run_b.profile["config_name"]})]


def _totals(run, p):
    return run_summary(run, p)


@study("rc.totals_delta", "TP / FP / FN, precision and recall: B vs A", C, requires=("run_b", "gt"),
       how="Run-level totals of both runs at the same thresholds (on each run's own frames).",
       next="Per-class and per-bin deltas: rc.per_class_delta, rc.bd.*.", refs=())
def totals_delta(ctx, p):
    """Totals."""
    a, b = _totals(ctx.run, ctx.p)["totals"], _totals(ctx.run_b, ctx.p)["totals"]
    dp = (b["precision"] or 0) - (a["precision"] or 0)
    dr = (b["recall"] or 0) - (a["recall"] or 0)
    worst = min(dp, dr)
    sev = sev_from(-worst, 0.1, 0.03, 0.01) if worst < 0 else "info"
    return [finding(sev, f"B vs A: precision {100 * dp:+.1f} pts, recall {100 * dr:+.1f} pts, FP {b['fp'] - a['fp']:+d}, "
                         f"FN {b['fn'] - a['fn']:+d}", metrics={"d_precision": rnd(dp), "d_recall": rnd(dr)},
                    evidence={"a": a, "b": b},
                    examples=[{"label": "Overview with run B", "link": ctx.link("overview", run_b=ctx.run_b.key)}],
                    score=-worst)]


@study("rc.per_class_delta", "Per-class precision / recall: B vs A", C, requires=("run_b", "gt"),
       how="Per-class deltas; a class that regresses while the total improves is hidden by the average.",
       next="rc.bd.recall.by_class for intervals.", refs=())
def per_class_delta(ctx, p):
    """Per class."""
    a = {r["cls"]: r for r in _totals(ctx.run, ctx.p)["per_class"]}
    b = {r["cls"]: r for r in _totals(ctx.run_b, ctx.p)["per_class"]}
    rows = []
    for c in a:
        if c in b:
            rows.append({"class": ctx.cls_name(c), "d_precision": rnd((b[c]["precision"] or 0) - (a[c]["precision"] or 0)),
                         "d_recall": rnd((b[c]["recall"] or 0) - (a[c]["recall"] or 0))})
    if not rows:
        raise Skip("no common classes")
    worst = min(rows, key=lambda r: min(r["d_precision"], r["d_recall"]))
    w = min(worst["d_precision"], worst["d_recall"])
    return [finding(sev_from(-w, 0.1, 0.03, 0.01) if w < 0 else "info", f"Worst class change: {worst['class']} "
                    f"(precision {100 * worst['d_precision']:+.1f}, recall {100 * worst['d_recall']:+.1f} pts)",
                    evidence={"classes": rows}, score=-w)]


@study("rc.per_sector_delta", "Per FOV sector precision / recall: B vs A", C, requires=("run_b", "gt", "fov_sectors"),
       how="Per metric FOV sector (manifest fov_metric_ranges_deg, e.g. fc1 and the radar-only rear arc on 1v5r): "
           "precision and recall deltas of the workbench's matcher (one global matching, each detection / GT box "
           "bucketed by its azimuth; the reference matches inside each sector, so its per-sector numbers differ). A change that helps the camera sector can hide a regression where only radar "
           "sees the object.", next="Overview > Per FOV sector; bd.recall.by_fov_sector for intervals.", refs=("F-10",))
def per_sector_delta(ctx, p):
    """Per sector."""
    a = {r["sector"]: r for r in _totals(ctx.run, ctx.p)["per_sector"]}
    b = {r["sector"]: r for r in _totals(ctx.run_b, ctx.p)["per_sector"]}
    def delta(x, y):   # None precision / recall (no detections / no GT in the sector) is missing, not 0
        return None if x is None or y is None else rnd(y - x)

    rows = [{"sector": s, "a": a[s], "b": b[s], "d_precision": delta(a[s]["precision"], b[s]["precision"]),
             "d_recall": delta(a[s]["recall"], b[s]["recall"])} for s in a if s in b]
    if not rows:
        raise Skip("the runs share no FOV sector")

    scored = [(min(v), r) for r in rows if (v := [d for d in (r["d_precision"], r["d_recall"]) if d is not None])]
    if not scored:
        raise Skip("no sector has a precision or recall in both runs")
    w, worst = min(scored, key=lambda t: t[0])

    def pts(d):
        return "n/a" if d is None else f"{100 * d:+.1f}"

    return [finding(sev_from(-w, 0.1, 0.03, 0.01) if w < 0 else "info", f"Worst sector change: {worst['sector']} "
                    f"(precision {pts(worst['d_precision'])}, recall {pts(worst['d_recall'])} pts)",
                    evidence={"sectors": rows}, score=-w)]


@study("rc.fp_hypothesis_delta", "FP hypothesis counts: B vs A", C, requires=("run_b", "gt"),
       how="Change in FP hypothesis counts. Tells which error mode an improvement removed.", next="", refs=())
def hyp_delta(ctx, p):
    """Hypothesis deltas."""
    a, b = _totals(ctx.run, ctx.p)["fp_hypotheses"], _totals(ctx.run_b, ctx.p)["fp_hypotheses"]
    d = {c: b.get(c, 0) - a.get(c, 0) for c in CODES}
    worst = max(d, key=d.get)
    return [finding("low" if d[worst] > 0 else "info",
                    "FP hypotheses B - A: " + ", ".join(f"{c} {v:+d}" for c, v in d.items() if v), "correlation",
                    evidence={"a": a, "b": b, "delta": d})]


@study("rc.changes", "Detection changes frame by frame", C, requires=("run_b", "gt"), params={"max_frames": 200},
       how="Uses the Compare route logic on every common frame: improved (FP->TP), regressed (TP->FP), moved, and "
           "GT status changes. Frames with the most regressions are listed.", next="Open them in Compare.", refs=())
def changes(ctx, p):
    """Aggregated compare_frame."""
    common = _common_frames(ctx)[:int(p["max_frames"])]
    if not common:
        raise Skip("no common frames")
    tot = {}
    worst = []
    for s, i in common:
        try:
            c = compare_frame(ctx.run, ctx.run_b, s, i, ctx.p)
        except Exception as e:  # noqa: BLE001 - incompatible frames are reported, not fatal
            raise Skip(f"frames not comparable: {e}")
        reg = 0
        for pr in c["pairs"]:
            tot[pr["change"]] = tot.get(pr["change"], 0) + 1
            if pr["change"] == "regressed":
                reg += 1
        gt_lost = sum(1 for g in c["gt_changes"] if g["a_status"] == TP and g["b_status"] == FN)
        gt_won = sum(1 for g in c["gt_changes"] if g["a_status"] == FN and g["b_status"] == TP)
        tot["gt_lost"] = tot.get("gt_lost", 0) + gt_lost
        tot["gt_won"] = tot.get("gt_won", 0) + gt_won
        worst.append((reg + gt_lost, s, i))
    worst.sort(key=lambda x: -x[0])
    sev = sev_from(tot.get("gt_lost", 0) - tot.get("gt_won", 0), 20, 5, 1)
    return [finding(sev, f"GT won {tot.get('gt_won', 0)}, lost {tot.get('gt_lost', 0)}; pairs improved "
                         f"{tot.get('improved', 0)}, regressed {tot.get('regressed', 0)}", metrics=tot,
                    examples=[{"label": f"{s}#{i}: {n} regressions", "link": ctx.link("compare", s, i, run_b=ctx.run_b.key)}
                              for n, s, i in worst[:6] if n > 0])]


@study("rc.end_reason_delta", "Track end reasons: B vs A", C, requires=("run_b", "temporal"),
       how="Evictions and explicit deaths in both runs (F-32).", next="", refs=("F-32",))
def end_reason_delta(ctx, p):
    """End reason counts."""
    cb = _ctx_b(ctx)
    if not cb.run.temporal:
        raise Skip("run B has no temporal memory")

    def cnt(c):
        out = {}
        for t in c.all_tracks():
            out[t["end_reason"]] = out.get(t["end_reason"], 0) + 1
        return out
    a, b = cnt(ctx), cnt(cb)
    d = b.get("evicted", 0) - a.get("evicted", 0)
    return [finding("low" if d > 0 else "info", f"Evictions B - A: {d:+d} (A {a.get('evicted', 0)}, B {b.get('evicted', 0)})",
                    evidence={"a": a, "b": b})]


@study("rc.calibration_delta", "Calibration: B vs A", C, requires=("run_b", "gt"),
       how="ECE of both runs over all decoded detections.", next="", refs=("FM-L10",))
def cal_delta(ctx, p):
    """ECE delta."""
    from .s_scores import _cal_pairs
    from .stats import ece
    cb = _ctx_b(ctx)
    ea, _ = ece([(s, y) for s, y, *_ in _cal_pairs(ctx)])
    eb, _ = ece([(s, y) for s, y, *_ in _cal_pairs(cb)])
    if ea is None or eb is None:
        raise Skip("no detections")
    return [finding("low" if eb > ea + 0.02 else "info", f"ECE A {ea:.3f} vs B {eb:.3f}",
                    metrics={"a": rnd(ea), "b": rnd(eb)})]


@study("rc.duplicates_delta", "Duplicates: B vs A", C, requires=("run_b",),
       how="Duplicate pairs per 100 kept detections in both runs (GT-free).", next="", refs=("FM-T05",))
def dup_delta(ctx, p):
    """Dup rate delta."""
    cb = _ctx_b(ctx)

    def rate(c):
        return 100 * sum(r["dup"] for r in c.frame_rows()) / max(1, len(c.above()))
    a, b = rate(ctx), rate(cb)
    return [finding("low" if b > a + 1 else "info", f"Duplicates per 100 kept: A {a:.1f}, B {b:.1f}",
                    metrics={"a": rnd(a), "b": rnd(b)})]


@study("rc.score_shift", "Score distribution shift: B vs A", C, requires=("run_b",),
       how="Mean and quantiles of kept-detection scores (GT-free). A global shift changes the meaning of the "
           "threshold between runs.", next="Compare at matched precision instead of a fixed threshold.", refs=())
def score_shift(ctx, p):
    """Score quantiles."""
    cb = _ctx_b(ctx)
    a = describe([r["score"] for r in ctx.above()])
    b = describe([r["score"] for r in cb.above()])
    return [finding("info", f"Kept-score median A {a.get('median')} vs B {b.get('median')}", evidence={"a": a, "b": b})]


# ------------------------------------------------------------------------------------------- data sanity

@study("ds.box_cap", "Frames over the label box cap (F-98)", S, requires=("gt",), params={"cap": 250},
       how="Frames whose in-range GT box count (incl. ignore) exceeds the training label cap. The 250-box cap drops "
           "surplus boxes without ignore and every ignore box of that frame (F-98): dense scenes teach suppression.",
       next="Count over one training epoch at loader level (runtime check in 11_findings Triage).",
       refs=("F-98", "F-61", "SC-09"))
def box_cap(ctx, p):
    """In-range boxes per frame vs cap."""
    rows = ctx.frame_rows()
    counts = [r["n_gt_in_bev"] + r["n_ignore"] for r in rows]
    over = [r for r in rows if r["n_gt_in_bev"] + r["n_ignore"] > p["cap"]]
    mx = max(counts) if counts else 0
    return [finding("high" if over else ("low" if mx > 0.8 * p["cap"] else "info"),
                    f"{len(over)} frames exceed {p['cap']} in-range boxes (max {mx})",
                    metrics={"over": len(over), "max": mx, "cap": p["cap"]}, evidence={"counts": describe(counts)},
                    examples=[ctx.frame_example(r["seq"], r["index"]) for r in over[:5]], score=len(over))]


@study("ds.ignore_boxes", "Ignore boxes", S, requires=("gt",),
       how="Ignore boxes per frame, frames without any, and ignore boxes at the ego origin. Zero-padded ignore rows "
           "act as an ignore box at the origin in training (F-24, FM-L06).", next="", refs=("F-24", "F-85", "FM-L06"))
def ignore_boxes(ctx, p):
    """Ignore box statistics."""
    rows = ctx.frame_rows()
    n = [r["n_ignore"] for r in rows]
    origin = [g for g in ctx.gt_rows() if g["ignore"] and g["range"] < 1.0]
    return [finding("medium" if origin else "info", f"{sum(n)} ignore boxes ({sum(1 for x in n if x == 0)} frames "
                    f"without); {len(origin)} at the ego origin", metrics={"total": sum(n), "origin": len(origin)},
                    examples=[ctx.gt_example(g) for g in origin[:5]])]


@study("ds.gt_outside_bev", "GT centres outside the BEV range (F-171)", S, requires=("gt",),
       how="GT boxes whose centre is outside the model's BEV range. In training they are skipped without ignore "
           "(F-171), so objects straddling the edge are background.", next="", refs=("F-171",))
def gt_outside(ctx, p):
    """Out-of-range GT."""
    out = [g for g in ctx.real_gt() if not g["in_bev"]]
    share = ratio(len(out), len(ctx.real_gt())) or 0
    return [finding(sev_from(share, 0.1, 0.02, 0.001) if out else "info", f"{len(out)} GT boxes "
                    f"({100 * share:.1f}%) have their centre outside the BEV range", metrics={"n": len(out)},
                    examples=[ctx.gt_example(g) for g in out[:5]])]


@study("ds.gt_z_range", "GT boxes beyond the z bounds (F-174, F-175)", S, requires=("gt",),
       how="GT boxes extending beyond the BEV z range (±5 m by default): points above/below are cut (F-174) while "
           "the target is kept by centre xy only.", next="", refs=("F-174", "F-175", "SC-14"))
def gt_z(ctx, p):
    """z extent vs bounds."""
    bad = [g for g in ctx.real_gt() if g["z_lo"] < g["z_bounds"][0] or g["z_hi"] > g["z_bounds"][1]]
    return [finding("low" if bad else "info", f"{len(bad)} GT boxes extend beyond z {g_bounds(ctx)}",
                    metrics={"n": len(bad)}, examples=[ctx.gt_example(g) for g in bad[:5]])]


def g_bounds(ctx):
    z = ctx.bev.get("z") or ["?", "?"]
    return f"[{z[0]}, {z[1]}] m"


@study("ds.box_size_outliers", "Implausible GT box sizes", S, requires=("gt",), params={"z": 4.0},
       how="GT boxes whose length, width or height is more than z robust standard deviations (MAD) from the class "
           "median, or non-positive.", next="Check the label source.", refs=("FM-L09",))
def size_outliers(ctx, p):
    """Per-class size outliers."""
    uniq = labels.size_outliers(ctx, p["z"])
    return [finding("low" if uniq else "info", f"{len(uniq)} GT boxes with an outlying size",
                    metrics={"n": len(uniq)}, examples=[ctx.gt_example(g, label=f"{g['seq']}#{g['index']} GT {g['id']} "
                                                                                 f"{ctx.cls_name(g['cls'])} {k}={g[k]:.2f}")
                                                        for g, k in uniq[:5]])]


@study("ds.duplicate_gt", "Overlapping GT boxes of the same class", S, requires=("gt",), params={"iou": 0.5},
       how="Pairs of non-ignored GT boxes of the same class with BEV IoU above the threshold: double labels.",
       next="They make one detection look like TP + FN.", refs=("F-25",))
def duplicate_gt(ctx, p):
    """Double labels."""
    pairs = [a for a, _b, _iou in labels.duplicate_pairs(ctx, p["iou"])]
    return [finding("medium" if pairs else "info", f"{len(pairs)} same-class GT pairs overlap with IoU > {p['iou']}",
                    metrics={"n": len(pairs)}, examples=[ctx.gt_example(g) for g in pairs[:5]])]


@study("ds.track_id_gaps", "GT tracks that disappear and reappear", S, requires=("gt", "multi_frame"),
       how="GT track ids with gaps (frames missing between first and last appearance): occlusion handling in the "
           "labels or id reuse.", next="Gaps change what 'fragmentation' means in tracking studies.", refs=("FM-S13",))
def track_gaps(ctx, p):
    """Gaps in GT tracks."""
    gaps = [rows[0] for rows, _after in labels.track_gaps(ctx)]
    return [finding("info", f"{len(gaps)} GT tracks have gaps", metrics={"n": len(gaps)},
                    examples=[ctx.gt_example(g, "tracking") for g in gaps[:5]])]


@study("ds.gt_track_id_missing", "GT boxes without a track id", S, requires=("gt",),
       how="Non-ignored GT boxes with track_id -1. Tracking metrics and GT-track studies cannot use them.", next="",
       refs=())
def gt_no_tid(ctx, p):
    """track_id -1 GT."""
    n = sum(1 for g in ctx.real_gt() if g["track_id"] < 0)
    share = ratio(n, len(ctx.real_gt())) or 0
    return [finding("low" if share > 0.1 else "info", f"{n} GT boxes ({100 * share:.0f}%) have no track id",
                    metrics={"n": n})]


@study("ds.timestamps", "Timestamps", S, requires=("multi_frame",),
       how="Missing, duplicate or decreasing timestamps within a sequence. Frame-counted temporal rules (F-102) and "
           "dt-scaled propagation both depend on them.", next="", refs=("F-103", "F-99"))
def timestamps(ctx, p):
    """Timestamp monotonicity."""
    bad = []
    missing = 0
    for r in ctx.frame_rows():
        if r["ts"] is None:
            missing += 1
        elif r["dt"] is not None and r["dt"] <= 0:
            bad.append(r)
    return [finding("high" if bad else ("medium" if missing else "info"), f"{len(bad)} non-increasing and {missing} "
                    f"missing timestamps", metrics={"bad": len(bad), "missing": missing},
                    examples=[ctx.frame_example(r["seq"], r["index"]) for r in bad[:5]])]


@study("ds.ego_pose", "Ego poses", S,
       how="Frames without a valid 4x4 ego pose. Ego motion, world-fixed clustering and turn studies need it.",
       next="", refs=())
def ego_pose(ctx, p):
    """Pose presence."""
    miss = [r for r in ctx.frame_rows() if not r["has_pose"]]
    return [finding("low" if miss else "info", f"{len(miss)} of {len(ctx.frame_rows())} frames have no ego pose",
                    metrics={"missing": len(miss)})]


@study("ds.manual_share", "Manual vs auto labels", S, requires=("gt",),
       how="Share of GT boxes flagged manual. Most GT training data is auto-labelled (DC-T-15).", next="",
       refs=("DC-T-15", "FM-L09"))
def manual_share(ctx, p):
    """Manual label share."""
    g = ctx.real_gt()
    n = sum(1 for x in g if x["manual"])
    return [finding("info", f"{n} of {len(g)} GT boxes ({100 * (ratio(n, len(g)) or 0):.0f}%) are manual",
                    metrics={"manual": n, "total": len(g)})]


@study("ds.class_balance", "Class balance", S, requires=("gt",),
       how="GT boxes per class. Rare classes give wide intervals in every breakdown.", next="", refs=("F-121",))
def class_balance(ctx, p):
    """GT per class."""
    cnt = {}
    for g in ctx.real_gt():
        cnt[ctx.cls_name(g["cls"])] = cnt.get(ctx.cls_name(g["cls"]), 0) + 1
    rare = [k for k, v in cnt.items() if v < 0.02 * sum(cnt.values())]
    return [finding("low" if rare else "info", "GT per class: " + ", ".join(f"{k} {v}" for k, v in cnt.items()),
                    evidence={"classes": cnt, "rare": rare})]


@study("ds.gt_velocity_consistency", "GT velocity vs position change", S, requires=("gt", "ego_pose", "multi_frame"),
       params={"tol_m_s": 3.0},
       how="For GT tracks in consecutive frames: speed from the world-frame position change vs the labelled speed. "
           "Large disagreements are label errors or frame-time problems (F-104).", next="", refs=("F-104", "F-99"))
def gt_velocity(ctx, p):
    """Finite-difference speed vs labelled speed."""
    bad_v, n = labels.velocity_mismatches(ctx, p["tol_m_s"])
    bad = [b for b, _v in bad_v]
    if not n:
        raise Skip("no consecutive GT track pairs")
    share = len(bad) / n
    return [finding(sev_from(share, 0.2, 0.05, 0.01), f"{len(bad)} of {n} consecutive GT pairs disagree with their "
                    f"labelled speed by > {p['tol_m_s']} m/s", metrics={"share": rnd(share)},
                    examples=[ctx.gt_example(g, "tracking") for g in bad[:5]], score=share)]


@study("ds.detections_schema", "Detection field sanity", S,
       how="Detections with non-finite values, non-positive sizes or scores outside [0, 1].", next="", refs=())
def det_schema(ctx, p):
    """Detection sanity."""
    bad = []
    for r in ctx.det_rows():
        vals = [r["x"], r["y"], r["z"], r["l"], r["w"], r["h"], r["yaw"], r["score"]]
        if any(v != v or v in (math.inf, -math.inf) for v in vals) or min(r["l"], r["w"], r["h"]) <= 0 \
                or not 0 <= r["score"] <= 1:
            bad.append(r)
    return [finding("high" if bad else "info", f"{len(bad)} decoded detections with invalid fields",
                    metrics={"n": len(bad)}, examples=[ctx.det_example(r) for r in bad[:5]])]


@study("ds.empty_frames", "Frames without GT or detections", S,
       how="Frames with no detection at all, and (with GT elsewhere in the run) frames with no GT.", next="", refs=())
def empty_frames(ctx, p):
    """Empty frames."""
    rows = ctx.frame_rows()
    nodet = [r for r in rows if r["n_det"] == 0]
    nogt = [r for r in rows if r["n_gt"] == 0] if ctx.has_gt() else []
    return [finding("low" if nodet else "info", f"{len(nodet)} frames without detections, {len(nogt)} without GT",
                    metrics={"no_det": len(nodet), "no_gt": len(nogt)},
                    examples=[ctx.frame_example(r["seq"], r["index"]) for r in (nodet + nogt)[:5]])]


@study("ds.gt_near_ego", "GT boxes at the ego origin", S, requires=("gt",), params={"radius_m": 2.0},
       how="Non-ignored GT boxes within radius_m of the origin: padding rows or the ego vehicle labelled as object.",
       next="", refs=("F-24", "F-167"))
def gt_near_ego(ctx, p):
    """GT near origin."""
    near = [g for g in ctx.real_gt() if g["range"] < p["radius_m"]]
    return [finding("medium" if near else "info", f"{len(near)} GT boxes within {p['radius_m']} m of the ego",
                    metrics={"n": len(near)}, examples=[ctx.gt_example(g) for g in near[:5]])]


@study("ds.memory_selection", "Memory selection sanity", S, requires=("temporal",),
       how="memory_selected_slots must have memory_size entries, refer to existing slots and be unique.", next="",
       refs=("F-32",))
def memory_selection(ctx, p):
    """memory_selected_slots checks."""
    size = ctx.run.num_memory
    bad = []
    for s, i in ctx.frames:
        sel = ctx.run.frame(s, i).get("memory_selected_slots")
        if sel is None:
            bad.append((s, i, "missing"))
        elif len(sel) != size or len(set(sel)) != len(sel) or any(not 0 <= x < ctx.run.num_slots for x in sel):
            bad.append((s, i, "invalid"))
    return [finding("high" if bad else "info", f"{len(bad)} frames with a missing or invalid memory selection",
                    metrics={"n": len(bad)}, examples=[ctx.frame_example(s, i, f"{s}#{i} {k}") for s, i, k in bad[:5]])]


@study("ds.class_ids", "Class ids within the manifest classes", S,
       how="GT and detection class ids outside [0, num_classes). Unknown-class labels become background in training "
           "(F-121).", next="", refs=("F-121",))
def class_ids(ctx, p):
    """Class id range."""
    nc = len(ctx.classes)
    bad_d = sum(1 for r in ctx.det_rows() if not 0 <= r["cls"] < nc)
    bad_g = sum(1 for g in ctx.gt_rows() if not 0 <= g["cls"] < nc)
    return [finding("high" if bad_d or bad_g else "info", f"{bad_g} GT and {bad_d} detections with an unknown class id",
                    metrics={"gt": bad_g, "det": bad_d})]


# --------------------------------------------------------------------------------------- label review (W8 step 1)

def _need_tracks(ctx):
    if not ctx.gt_tracks():
        raise Skip("no GT track ids (every non-ignored GT box has track_id -1)")


@study("ds.track_class_flips", "GT tracks whose class changes", S, requires=("gt", "multi_frame"),
       how="GT tracks of 3 or more frames whose boxes do not all carry the same class. The rows in the minority "
           "class are the suspects: one object cannot be a car and a pedestrian. Tracks without a unique majority "
           "class are not listed.", next="Label review in Insights (every check in one table).", refs=("FM-L09",))
def track_class_flips(ctx, p):
    """Class flips inside a GT track."""
    _need_tracks(ctx)
    flips = labels.class_flips(ctx)
    n_box = sum(len(odd) for _rows, _maj, odd in flips)
    coll = labels.track_id_collisions(ctx)
    return [finding("medium" if flips else "info", f"{len(flips)} GT tracks change class ({n_box} boxes in a minority "
                    f"class); {len(coll)} track ids are shared by two boxes of one frame and were not judged",
                    metrics={"tracks": len(flips), "boxes": n_box, "id_collisions": len(coll)},
                    examples=[ctx.gt_example(odd[0], label=f"{odd[0]['seq']}#{odd[0]['index']} GT {odd[0]['id']} "
                                                           f"track {odd[0]['track_id']}: {ctx.cls_name(odd[0]['cls'])} vs "
                                                           f"{ctx.cls_name(maj)}")
                              for _rows, maj, odd in flips[:5]], score=n_box)]


@study("ds.track_size_jumps", "GT box size jumps within a track", S, requires=("gt", "multi_frame"),
       params={"rel": 0.3},
       how="Consecutive frames of one GT track where the length or the width changes by more than rel (relative). A "
           "real object keeps its size; a jump is a re-labelled or mis-fitted box. The box farther from the track's "
           "median size is the suspect.", next="Label review in Insights.", refs=("FM-L09",))
def track_size_jumps(ctx, p):
    """Size changes between consecutive frames of a GT track."""
    _need_tracks(ctx)
    jumps = {labels.key_of(bad): bad for _rows, bad, _other in labels.size_jumps(ctx, p["rel"])}
    return [finding("medium" if jumps else "info", f"{len(jumps)} GT boxes jump in size by more than "
                    f"{100 * p['rel']:.0f}% against the adjacent frame", metrics={"n": len(jumps)},
                    examples=[ctx.gt_example(g, "tracking") for g in list(jumps.values())[:5]], score=len(jumps))]


@study("ds.gt_track_breaks", "GT track ids that change while the object continues", S, requires=("gt", "multi_frame"),
       params={"dist_m": 1.5, "frames": 1},
       how="A GT track ends and a track of the same class starts within dist_m of its last position (world frame "
           "when poses exist) at most `frames` frames later: one object with two ids. Tracking metrics count an ID "
           "switch the model cannot avoid.", next="Label review in Insights.", refs=("FM-S13",))
def gt_track_breaks(ctx, p):
    """Relabelled tracks."""
    _need_tracks(ctx)
    brk = labels.track_breaks(ctx, p["dist_m"], int(p["frames"]))
    n = len({labels.key_of(b) for _a, b, _d in brk})
    return [finding("medium" if brk else "info", f"{n} GT tracks start where another track of the same class "
                    f"just ended", metrics={"n": n},
                    examples=[ctx.gt_example(b, "tracking", label=f"{b['seq']}#{b['index']} track {a['track_id']} -> "
                                                                  f"{b['track_id']} ({d:.1f} m)") for a, b, d in brk[:5]],
                    score=n)]


@study("ds.suspicious_labels", "Suspicious GT labels (combined review table)", S, requires=("gt",),
       params={"iou": 0.5, "z": 4.0, "rel": 0.3, "tol_m_s": 3.0, "range_m": 60.0, "max_frames": 120, "max_points": 0},
       how="Every label check on every non-ignored GT box (double labels, class flips, size jumps, track breaks and "
           "gaps, size outliers, labelled velocity, outside the BEV, no sensor point inside the box), scored by the "
           "sum of the reason weights. Severity follows the boxes with a reason of weight 2 or more; boxes with only "
           "weak reasons (size outlier, track gap, ...) are counted as context. The examples are the 5 highest scores; the evidence holds the table (up to "
           f"{labels.MAX_TABLE_ROWS} rows; the Label review view and /api/x/insights/labels/<run> have all of it). "
           "Flagged boxes are candidates to review, not proven errors.",
       next="Open the Label review view in Insights and step through the rows.", refs=("FM-L09", "F-25"))
def suspicious_labels(ctx, p):
    """Combined label review."""
    res = labels.suspicious_labels(ctx, p)
    rows = res["rows"]
    share = res["share"]
    strong = res["share_strong"]
    ex = [{"label": f"{r['seq']}#{r['index']} GT {r['gt_id']} {r['cls_name']} (score {r['score']}): "
                    + "; ".join(x["code"] for x in r["reasons"]), "link": r["link"]} for r in rows[:5]]
    # severity follows the boxes with a strong reason (weight >= 2): size outliers alone are common and weak
    return [finding(sev_from(strong, 0.05, 0.01, 0.0) if res["n_strong"] else "info",
                    f"{res['n_strong']} of {res['n_gt']} GT boxes ({100 * strong:.1f}%) fail a strong label check "
                    f"(double label, no sensor point, class flip, size jump); {res['n_flagged'] - res['n_strong']} more "
                    f"carry only weak reasons ({res['n_flagged']} flagged in {res['frames_affected']} frames)",
                    metrics={"n_flagged": res["n_flagged"], "n_strong": res["n_strong"], "n_gt": res["n_gt"],
                             "share": share, "share_strong": strong,
                             **{f"n_{c}": n for c, n in res["by_reason"].items()}},
                    evidence={"by_reason": res["by_reason"], "unavailable": res["unavailable"],
                              "rows": rows[:labels.MAX_TABLE_ROWS], "n_rows": len(rows)},
                    examples=ex, score=strong)]

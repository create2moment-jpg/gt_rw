"""Detection-error studies (need GT) and duplicate studies."""
from __future__ import annotations

import math

from ..geometry import point_in_box_bev
from ..hypotheses import CODES
from ..matching import FN, FP, TP, match_frame
from .core import Skip, finding, sev_from, study
from .stats import describe, mean, ratio, rnd

C = "errors"
D = "duplicates"


def _fps(ctx):
    return [r for r in ctx.above() if r["status"] == FP]


@study("de.fp_hypothesis_mix", "FP hypothesis mix", C, requires=("gt",),
       how="Share of FPs carrying each rule-based hypothesis (one FP can carry several) and the share with none. "
           "Hypotheses are suggestions, not causes; the dominant one tells where to look first.",
       next="Open bd.hyp_<code>.* breakdowns for the dominant code; DD-08 §7 maps symptoms to mechanisms.",
       refs=("DD-08",))
def fp_mix(ctx, p):
    """Hypothesis counts over FPs."""
    fps = _fps(ctx)
    if not fps:
        return [finding("info", "No FP in this run")]
    cnt = {c: 0 for c in CODES}
    none = 0
    for r in fps:
        for h in r["hyps"]:
            cnt[h] = cnt.get(h, 0) + 1
        if not r["hyps"]:
            none += 1
    top = max(cnt, key=cnt.get)
    share = cnt[top] / len(fps)
    return [finding("medium" if share >= 0.4 else "low" if share >= 0.2 else "info",
                    f"Dominant FP hypothesis: {top} ({100 * share:.0f}% of {len(fps)} FPs); "
                    f"{100 * none / len(fps):.0f}% unexplained", "hypothesis",
                    metrics={"top": top, "share": rnd(share), "unexplained": none, "fp": len(fps)},
                    evidence={"counts": cnt}, examples=[ctx.det_example(r) for r in fps if top in r["hyps"]][:5],
                    score=share)]


@study("de.unexplained_fp", "FPs without any hypothesis", C, requires=("gt",),
       how="FPs for which no rule fired. They are the least understood errors; the examples are the best place for "
           "manual inspection.", next="Propose a new rule from what the examples share.", refs=("F-55",))
def unexplained(ctx, p):
    """Unexplained FPs."""
    fps = _fps(ctx)
    un = sorted([r for r in fps if not r["hyps"]], key=lambda r: -r["score"])
    share = ratio(len(un), len(fps)) or 0
    return [finding(sev_from(share, 0.4, 0.2, 0.05) if un else "info", f"{len(un)} unexplained FPs "
                    f"({100 * share:.0f}% of FPs)", metrics={"n": len(un), "share": rnd(share)},
                    evidence={"range": describe([r["range"] for r in un]), "score": describe([r["score"] for r in un])},
                    examples=[ctx.det_example(r) for r in un[:6]], score=share)]


@study("de.fn_far", "Missed objects at long range", C, requires=("gt",), params={"far_m": 80.0},
       how="Recall beyond far_m vs within. Lidar points fall with 1/R² (FM-S02); evaluation headlines use <= 120 m "
           "(F-131).", next="Sensor player: points in box vs range; DC-E-06.", refs=("FM-S02", "F-131", "SC-12"))
def fn_far(ctx, p):
    """Near vs far recall."""
    g = ctx.real_gt()
    far = [x for x in g if x["range"] >= p["far_m"]]
    near = [x for x in g if x["range"] < p["far_m"]]
    rf = ratio(sum(1 for x in far if x["status"] == TP), len(far))
    rn = ratio(sum(1 for x in near if x["status"] == TP), len(near))
    if rf is None or rn is None:
        return [finding("info", f"Recall near {rn}, far {rf} (one side has no GT)")]
    gap = rn - rf
    return [finding(sev_from(gap, 0.3, 0.15, 0.05) if gap > 0 else "info",
                    f"Recall {100 * rn:.0f}% < {p['far_m']:.0f} m vs {100 * rf:.0f}% beyond", "correlation",
                    metrics={"near": rn, "far": rf, "gap": rnd(gap), "n_far": len(far)},
                    examples=[ctx.gt_example(x) for x in far if x["status"] == FN][:5], score=gap)]


@study("de.fn_causes", "Why objects are missed: no candidate vs below threshold vs taken", C, requires=("gt",),
       how="Each FN is classified: (a) a same-class candidate above threshold exists but was taken by another GT or "
           "is just too far, (b) a candidate of any class/score within dist_thr but below the threshold, "
           "(c) nothing within dist_thr at all.",
       next="(b) dominant: threshold/calibration; (c): coverage and sensors; (a): matching gate (F-54).",
       refs=("F-54", "FM-D02", "FM-Q02"))
def fn_causes(ctx, p):
    """FN classification."""
    fns = [g for g in ctx.real_gt() if g["status"] == FN]
    if not fns:
        return [finding("info", "No FN in this run")]
    a = b = c = 0
    ex = {"a": [], "b": [], "c": []}
    for g in fns:
        if g["nearest_any_det_dist"] is None or g["nearest_any_det_dist"] >= ctx.p.dist_thr:
            c += 1
            ex["c"].append(g)
        elif (g["nearest_any_det_score"] or 0) < ctx.p.score_thr:
            b += 1
            ex["b"].append(g)
        else:
            a += 1
            ex["a"].append(g)
    n = len(fns)
    return [finding("info", f"FN causes: no candidate {100 * c / n:.0f}%, below threshold {100 * b / n:.0f}%, "
                            f"candidate taken/other class {100 * a / n:.0f}% (n={n})", "correlation",
                    metrics={"no_candidate": c, "below_thr": b, "taken_or_other": a},
                    examples=[ctx.gt_example(g) for g in (ex["c"][:2] + ex["b"][:2] + ex["a"][:2])])]


@study("de.class_confusion_matrix", "Class confusion between detections and GT", C, requires=("gt",),
       how="For FPs whose nearest GT (any class) is within dist_thr: predicted class vs that GT's class.",
       next="Strong off-diagonal pairs (e.g. car/truck) suggest per-class size priors or more training data.",
       refs=("FM-L09",))
def confusion(ctx, p):
    """Confusion counts."""
    mat = {}
    for r in _fps(ctx):
        if r["gt_cls"] is not None and r["dist"] is not None and r["dist"] < ctx.p.dist_thr and r["gt_cls"] != r["cls"]:
            k = f"{ctx.cls_name(r['cls'])} <- {ctx.cls_name(r['gt_cls'])}"
            mat[k] = mat.get(k, 0) + 1
    if not mat:
        return [finding("info", "No class confusions within the match distance")]
    top = max(mat, key=mat.get)
    return [finding("low" if mat[top] >= 5 else "info", f"Most frequent confusion: predicted {top} ({mat[top]}x)",
                    metrics={"top": top, "count": mat[top]}, evidence={"pairs": mat})]


@study("de.loc_lat_long", "Localisation error: lateral vs longitudinal", C, requires=("gt",),
       how="Signed TP centre residual in the GT box frame (longitudinal along the heading, lateral across). A "
           "non-zero mean is a bias (e.g. along-motion smearing FM-S17, time offset FM-S07).",
       next="Split by speed: a bias growing with speed points at timing.", refs=("FM-S07", "FM-S17", "FM-T08"))
def loc_lat_long(ctx, p):
    """Residual bias."""
    tps = [r for r in ctx.above() if r["status"] == TP and "dlon" in r]
    if len(tps) < 5:
        raise Skip("too few TPs")
    lon = [r["dlon"] for r in tps]
    lat = [r["dlat"] for r in tps]
    ml, mt = mean(lon), mean(lat)
    sev = sev_from(max(abs(ml), abs(mt)), 0.5, 0.25, 0.1)
    return [finding(sev, f"Mean TP residual longitudinal {ml:+.2f} m, lateral {mt:+.2f} m", "observation",
                    metrics={"lon_mean": rnd(ml), "lat_mean": rnd(mt)},
                    evidence={"lon": describe(lon), "lat": describe(lat)}, score=max(abs(ml), abs(mt)))]


@study("de.size_bias", "Size bias per class", C, requires=("gt",),
       how="Mean signed relative length/width/height residual of TPs per class. L1 on log size without an IoU loss "
           "tends to bias large vehicles (FM-L11).", next="IoU auxiliary loss, range-aware weights (DC-T-07).",
       refs=("FM-L11", "DC-T-07", "SC-13"))
def size_bias(ctx, p):
    """Signed size residuals."""
    res = {}
    for r in ctx.above():
        if r["status"] == TP and "dl" in r:
            res.setdefault(ctx.cls_name(r["cls"]), []).append((r["dl"], r["dw"], r["dh"]))
    table = {k: {"dl": rnd(mean([x[0] for x in v])), "dw": rnd(mean([x[1] for x in v])),
                 "dh": rnd(mean([x[2] for x in v])), "n": len(v)} for k, v in res.items() if len(v) >= 3}
    if not table:
        raise Skip("too few TPs")
    worst = max(table, key=lambda k: abs(table[k]["dl"] or 0))
    v = abs(table[worst]["dl"] or 0)
    return [finding(sev_from(v, 0.2, 0.1, 0.05), f"Largest length bias: {worst} {100 * (table[worst]['dl'] or 0):+.0f}%",
                    metrics={"class": worst, "dl": table[worst]["dl"]}, evidence={"classes": table}, score=v)]


@study("de.yaw_flip", "180° heading flips", C, requires=("gt",), params={"flip_deg": 150.0},
       how="TPs whose heading is off by more than flip_deg. Flips come from sin/cos regression on symmetric shapes "
           "(FM-L11).", next="Direction-aware heading loss.", refs=("FM-L11",))
def yaw_flip(ctx, p):
    """Heading flips."""
    tps = [r for r in ctx.above() if r["status"] == TP and "dyaw" in r]
    fl = [r for r in tps if r["dyaw"] > p["flip_deg"]]
    share = ratio(len(fl), len(tps)) or 0
    return [finding(sev_from(share, 0.1, 0.03, 0.01), f"{len(fl)} TPs ({100 * share:.1f}%) have flipped heading",
                    metrics={"n": len(fl), "share": rnd(share)}, examples=[ctx.det_example(r) for r in fl[:5]],
                    score=share)]


@study("de.velocity_error", "Velocity error of TPs", C, requires=("gt",),
       how="|v_pred - v_gt| of TPs, for moving (GT speed >= 1 m/s) and static objects.",
       next="By track age: bd.vel_err.by_track_age (birth-velocity gap F-107).", refs=("F-107", "FM-T09", "FM-L04"))
def velocity_error(ctx, p):
    """Velocity residuals."""
    tps = [r for r in ctx.above() if r["status"] == TP and "dvel" in r]
    if len(tps) < 5:
        raise Skip("too few TPs")
    mv = [r["dvel"] for r in tps if (r.get("gt_speed") or 0) >= 1]
    st = [r["dvel"] for r in tps if (r.get("gt_speed") or 0) < 1]
    m = mean(mv) if mv else 0
    return [finding(sev_from(m, 2.0, 1.0, 0.5), f"Velocity error moving {m:.2f} m/s (n={len(mv)}), static "
                    f"{mean(st) if st else 0:.2f} m/s (n={len(st)})", metrics={"moving": rnd(m),
                                                                               "static": rnd(mean(st) if st else None)},
                    evidence={"moving": describe(mv), "static": describe(st)}, score=m / 2)]


@study("de.dist_threshold_sensitivity", "Sensitivity to the match distance (F-54)", C, requires=("gt",),
       params={"grid": [0.5, 1.0, 2.0, 4.0, 10.0]},
       how="TP/FP/FN at several centre-distance gates. Tracking uses 2 m, evil 10 m (F-54, FM-D03): numbers from "
           "different tools are not comparable. A big jump from 2 to 4 m means many boxes are 2-4 m off.",
       next="Report LOC separately from detection (FM-D04).", refs=("F-54", "FM-D03", "FM-D04", "F-137"))
def dist_sensitivity(ctx, p):
    """Gate sweep."""
    rows = []
    for thr in p["grid"]:
        tp = fp = fn = 0
        for s, i in ctx.frames:
            fr = ctx.run.frame(s, i)
            m = match_frame(fr["gt"], fr["detections"], float(thr), ctx.p.score_thr)
            tp += m.counts["tp"]
            fp += m.counts["fp"]
            fn += m.counts["fn"]
        rows.append({"dist_thr": thr, "tp": tp, "fp": fp, "fn": fn, "recall": ratio(tp, tp + fn),
                     "precision": ratio(tp, tp + fp)})
    base = min(rows, key=lambda r: abs(r["dist_thr"] - ctx.p.dist_thr))
    wide = rows[-1]
    gain = (wide["recall"] or 0) - (base["recall"] or 0)
    return [finding(sev_from(gain, 0.15, 0.07, 0.02), f"Recall {base['recall']} at {base['dist_thr']} m vs "
                    f"{wide['recall']} at {wide['dist_thr']} m", metrics={"gain": rnd(gain)},
                    evidence={"sweep": rows}, score=gain)]


@study("de.worst_frames", "Frames with the most errors", C, requires=("gt",), params={"top": 8},
       how="Frames ranked by FP + FN. Start an investigation here.", next="Open each frame in Detections.",
       refs=())
def worst_frames(ctx, p):
    """Top frames by FP+FN."""
    rows = sorted(ctx.frame_rows(), key=lambda r: -(r["fp"] + r["fn"]))[:p["top"]]
    return [finding("info", f"Worst frame {rows[0]['seq']}#{rows[0]['index']}: {rows[0]['fp']} FP, {rows[0]['fn']} FN",
                    evidence={"frames": [{"seq": r["seq"], "index": r["index"], "fp": r["fp"], "fn": r["fn"]}
                                         for r in rows]},
                    examples=[ctx.frame_example(r["seq"], r["index"], f"{r['seq']}#{r['index']} FP {r['fp']} FN {r['fn']}")
                              for r in rows])]


@study("de.fp_near_ego", "FPs close to the ego", C, requires=("gt",), params={"radius_m": 3.0},
       how="FPs within radius_m of the ego origin: ego returns (FM-S06), frame-0 memory stack (FM-T04) or the "
           "zero-padded ignore rows at the origin (FM-L06, F-24).", next="Check frame position and slot kind.",
       refs=("FM-S06", "FM-T04", "FM-L06", "F-24", "F-167"))
def fp_near_ego(ctx, p):
    """FPs within a small radius."""
    fps = [r for r in _fps(ctx) if r["range"] < p["radius_m"]]
    return [finding(sev_from(len(fps), 10, 3, 1), f"{len(fps)} FPs within {p['radius_m']} m of the ego",
                    metrics={"n": len(fps), "frame0": sum(1 for r in fps if r["pos"] == 0)},
                    examples=[ctx.det_example(r) for r in fps[:5]], score=len(fps) / 10)]


@study("de.fp_near_ignore", "FPs just outside ignore boxes", C, requires=("gt", "ignore_boxes"), params={"margin_m": 5.0},
       how="FPs within margin_m of an ignore box but not inside it. The training ignore tolerance is radial and "
           "large at range (F-85, FM-L07), the evaluation box test is not: the model may not be penalised for them.",
       next="Consumer-specific ignore tolerance (OPP-19).", refs=("F-85", "FM-L07", "OPP-19"))
def fp_near_ignore(ctx, p):
    """FPs around ignore boxes."""
    ign = {}
    for g in ctx.gt_rows():
        if g["ignore"]:
            ign.setdefault((g["seq"], g["index"]), []).append(g)
    hits = []
    for r in _fps(ctx):
        for g in ign.get((r["seq"], r["index"]), []):
            if "ignore_region" in r["hyps"]:
                continue
            d = math.hypot(r["x"] - g["x"], r["y"] - g["y"]) - 0.5 * math.hypot(g["l"], g["w"])
            if d < p["margin_m"]:
                hits.append(r)
                break
    return [finding(sev_from(len(hits), 10, 3, 1), f"{len(hits)} FPs within {p['margin_m']} m outside an ignore box",
                    metrics={"n": len(hits)}, examples=[ctx.det_example(r) for r in hits[:5]], score=len(hits) / 10)]


@study("de.fn_low_objects", "Missed low or flat objects", C, requires=("gt",), params={"max_height_m": 1.0},
       how="Recall of GT boxes lower than max_height_m vs the rest. One z layer mixes ground into object pillars "
           "(FM-S08).", next="Height-above-ground feature (I-23).", refs=("FM-S08", "F-176"))
def fn_low(ctx, p):
    """Recall by height."""
    g = ctx.real_gt()
    low = [x for x in g if x["h"] < p["max_height_m"]]
    rest = [x for x in g if x["h"] >= p["max_height_m"]]
    rl = ratio(sum(1 for x in low if x["status"] == TP), len(low))
    rr = ratio(sum(1 for x in rest if x["status"] == TP), len(rest))
    if rl is None or rr is None or len(low) < 5:
        return [finding("info", f"Too few low objects (n={len(low)}) to compare")]
    gap = rr - rl
    return [finding(sev_from(gap, 0.3, 0.15, 0.05) if gap > 0 else "info", f"Recall of objects < {p['max_height_m']} m "
                    f"tall {100 * rl:.0f}% vs {100 * rr:.0f}%", "correlation", metrics={"low": rl, "rest": rr},
                    score=gap)]


@study("de.recall_manual_vs_auto", "Recall on manual vs auto labels", C, requires=("gt",),
       how="Recall on GT boxes flagged manual vs auto-labelled ones. 95% of GT training labels are auto labels with "
           "no noise model (FM-L09, DC-T-15).", next="Evaluate on alliance_manual_labels only.",
       refs=("FM-L09", "DC-T-15", "OPP-20"))
def manual_auto(ctx, p):
    """Recall by label source."""
    g = ctx.real_gt()
    man = [x for x in g if x["manual"]]
    auto = [x for x in g if not x["manual"]]
    rm = ratio(sum(1 for x in man if x["status"] == TP), len(man))
    ra = ratio(sum(1 for x in auto if x["status"] == TP), len(auto))
    return [finding("info", f"Recall manual {rm} (n={len(man)}) vs auto {ra} (n={len(auto)})",
                    metrics={"manual": rm, "auto": ra, "n_manual": len(man), "n_auto": len(auto)})]


@study("de.persistent_fp", "FPs that persist at the same world position", C, requires=("gt", "ego_pose"),
       params={"radius_m": 2.0, "min_frames": 3},
       how="FPs re-occurring within radius_m (in world coordinates, via ego poses) for at least min_frames frames: "
           "static structures (signs, guardrails, FM-S04/FM-S15) or ghost tracks.",
       next="Sensor player at those positions: what do lidar/radar see there?", refs=("FM-S04", "FM-S15", "SC-04"))
def persistent_fp(ctx, p):
    """World-fixed FP clusters."""
    clusters = []
    for s in ctx.run.seq_frames:
        pts = []
        for r in _fps(ctx):
            if r["seq"] != s:
                continue
            fr = ctx.frame_row(s, r["index"])
            if not fr or fr["ex"] is None:
                continue
            c, sn = math.cos(fr["eyaw"]), math.sin(fr["eyaw"])
            wx = fr["ex"] + c * r["x"] - sn * r["y"]
            wy = fr["ey"] + sn * r["x"] + c * r["y"]
            pts.append((wx, wy, r))
        used = [False] * len(pts)
        for i, (x, y, r) in enumerate(pts):
            if used[i]:
                continue
            grp = [j for j, (x2, y2, _) in enumerate(pts) if not used[j] and math.hypot(x2 - x, y2 - y) <= p["radius_m"]]
            frames = {pts[j][2]["index"] for j in grp}
            if len(frames) >= p["min_frames"]:
                for j in grp:
                    used[j] = True
                clusters.append((len(frames), r, s))
    clusters.sort(key=lambda c: -c[0])
    return [finding(sev_from(len(clusters), 10, 3, 1), f"{len(clusters)} world-fixed FP clusters seen in >= "
                    f"{p['min_frames']} frames", metrics={"clusters": len(clusters)},
                    examples=[ctx.det_example(r, label=f"{s}: FP cluster over {n} frames near det {r['id']}#{r['index']}")
                              for n, r, s in clusters[:6]], score=len(clusters) / 10)]


@study("de.fp_velocity_near_moving_gt", "FPs carrying velocity next to moving objects (FM-L04)", C, requires=("gt",),
       params={"radius_m": 6.0, "min_speed": 2.0},
       how="FPs within radius_m of a moving GT (speed >= min_speed) whose own predicted speed is also >= min_speed. "
           "Negative DN queries are still trained toward the GT's motion (F-49), so background near moving objects "
           "learns that motion and is propagated with it (inference).",
       next="Fix the DN motion mask (F-49, OPP-06).", refs=("F-49", "FM-L04", "OPP-06"))
def fp_velocity(ctx, p):
    """Moving FPs near moving GT."""
    by = {}
    for g in ctx.real_gt():
        if g["speed"] >= p["min_speed"]:
            by.setdefault((g["seq"], g["index"]), []).append(g)
    hits = []
    near = 0
    for r in _fps(ctx):
        gs = by.get((r["seq"], r["index"]), [])
        if any(math.hypot(r["x"] - g["x"], r["y"] - g["y"]) < p["radius_m"] for g in gs):
            near += 1
            if r["speed"] >= p["min_speed"]:
                hits.append(r)
    share = ratio(len(hits), near) or 0
    return [finding(sev_from(share, 0.6, 0.3, 0.1) if near >= 5 else "info", f"{len(hits)} of {near} FPs near moving GT "
                    f"also move (>= {p['min_speed']} m/s)", "hypothesis" if share > 0.3 else "correlation",
                    metrics={"moving": len(hits), "near": near, "share": rnd(share)},
                    examples=[ctx.det_example(r) for r in hits[:5]], score=share)]


# ------------------------------------------------------------------------------------------- duplicates

@study("du.rate", "Duplicate rate (GT-free)", D,
       how="Same-class pairs of kept detections within the duplicate distance, per frame and per 100 kept "
           "detections. The forward has no NMS (FM-D02), so duplicates must be suppressed by self-attention or the "
           "tracker.", next="du.slot_pairs; sa.dup_mutual_attention.", refs=("FM-D02", "FM-T05", "FM-T06", "FM-L01"))
def du_rate(ctx, p):
    """Duplicate pairs overall."""
    n = sum(r["dup"] for r in ctx.frame_rows())
    k = len(ctx.above())
    rate = 100 * n / max(1, k)
    ex = [r for r in ctx.above() if r["dup"]][:5]
    return [finding(sev_from(rate, 10, 4, 1), f"{n} duplicate pairs ({rate:.1f} per 100 kept detections, "
                    f"{n / max(1, len(ctx.frames)):.2f} per frame)", metrics={"pairs": n, "per_100": rnd(rate)},
                    examples=[ctx.det_example(r, "attention") for r in ex], score=rate / 10)]


def _pairs(ctx):
    def build():
        by = {(r["seq"], r["index"], r["id"]): r for r in ctx.above()}
        out = []
        seen = set()
        for r in ctx.above():
            for o in r["dup_with"]:
                key = (r["seq"], r["index"], min(r["id"], o), max(r["id"], o))
                if key in seen:
                    continue
                seen.add(key)
                ro = by.get((r["seq"], r["index"], o))
                if ro:
                    out.append((r, ro) if r["score"] >= ro["score"] else (ro, r))
        return out
    return ctx.cached("dup_pairs", build)


@study("du.slot_pairs", "Duplicate pairs by slot kinds", D,
       how="Slot kinds of the two members of each duplicate pair. learned+memory points at a newborn copy of a "
           "tracked object (FM-T05, no spatial gate at birth); memory+memory at two tokens converging (FM-T06).",
       next="OPP-17 (duplicate gating at birth); FM-Q05 (memory type embedding, F-46).",
       refs=("FM-T05", "FM-T06", "F-46", "OPP-17"))
def du_slot_pairs(ctx, p):
    """Pair kinds."""
    pairs = _pairs(ctx)
    if not pairs:
        return [finding("info", "No duplicate pairs")]
    cnt = {}
    for a, b in pairs:
        k = "+".join(sorted((a["kind"], b["kind"])))
        cnt[k] = cnt.get(k, 0) + 1
    top = max(cnt, key=cnt.get)
    return [finding("low" if cnt[top] >= 5 else "info", f"Most duplicate pairs are {top} ({cnt[top]} of {len(pairs)})",
                    "correlation", metrics={"top": top}, evidence={"kinds": cnt},
                    examples=[ctx.det_example(a, "attention") for a, b in pairs if "+".join(sorted((a["kind"], b["kind"]))) == top][:5])]


@study("du.score_gap", "Score gap inside duplicate pairs", D,
       how="Score difference between the higher and lower member. Small gaps mean neither copy is suppressed; a "
           "threshold cannot remove one without the other.", next="Duplicate suppression must be geometric.",
       refs=("FM-D02",))
def du_gap(ctx, p):
    """Score gaps."""
    pairs = _pairs(ctx)
    if not pairs:
        return [finding("info", "No duplicate pairs")]
    gaps = [a["score"] - b["score"] for a, b in pairs]
    small = sum(1 for g in gaps if g < 0.1) / len(gaps)
    return [finding(sev_from(small, 0.6, 0.3, 0.1), f"{100 * small:.0f}% of duplicate pairs differ by < 0.1 in score",
                    metrics={"small_gap_share": rnd(small)}, evidence={"gap": describe(gaps)}, score=small)]


@study("du.dist_sweep", "Duplicates at several pair distances", D, params={"grid": [0.5, 1.0, 2.0, 3.0]},
       how="Same-class pairs of kept detections closer than each distance. A steep increase from 1 to 2 m means "
           "many near-duplicates just outside the default dup_dist.", next="Adjust dup_dist for the class mix.",
       refs=("FM-D02",))
def du_sweep(ctx, p):
    """Pair counts by distance."""
    from . import kernels
    grid = [float(d) for d in p["grid"]]
    cut = max((d for d in grid if d == d), default=None)
    # one pass over the frames: the same-class pair distances below the largest grid distance (computed as
    # matching.find_duplicates does), then counted per grid distance; same counts as one find_duplicates per distance
    dists: list = []
    if cut is not None:
        for s, i in ctx.frames:
            dists.extend(kernels.same_class_pair_dists(ctx.run.frame(s, i)["detections"], ctx.p.score_thr, cut))
    rows = []
    for d, fd in zip(p["grid"], grid, strict=True):
        rows.append({"dup_dist": d, "pairs": sum(1 for x in dists if x < fd)})
    return [finding("info", "Duplicate pairs by distance: " + ", ".join(f"<{r['dup_dist']} m: {r['pairs']}" for r in rows),
                    evidence={"sweep": rows})]


@study("du.track_ids", "Duplicates where both members carry a track id", D, requires=("tracks",),
       how="Duplicate pairs whose two members both have active (different) track ids: the duplicate is persistent "
           "and will produce a second track (FM-T05, FM-T06).", next="tt.duplicate_ids_same_gt.",
       refs=("FM-T05", "FM-T06"))
def du_tracks(ctx, p):
    """Both-tracked duplicate pairs."""
    pairs = _pairs(ctx)
    both = [(a, b) for a, b in pairs if a["track_id"] >= 0 and b["track_id"] >= 0 and a["track_id"] != b["track_id"]]
    share = ratio(len(both), len(pairs)) or 0
    return [finding(sev_from(share, 0.5, 0.25, 0.1) if both else "info", f"{len(both)} of {len(pairs)} duplicate pairs "
                    f"have two different track ids", metrics={"n": len(both), "share": rnd(share)},
                    examples=[ctx.det_example(a, "tracking") for a, _ in both[:5]], score=share)]


@study("du.with_gt", "Duplicates of true positives", D, requires=("gt",),
       how="Duplicate pairs where one member is TP (the other is then an FP with the duplicate hypothesis). "
           "Share of all FPs that are such duplicates.", next="bd.hyp_duplicate.* breakdowns.", refs=("FM-T05",))
def du_with_gt(ctx, p):
    """Duplicate FPs."""
    fps = _fps(ctx)
    d = [r for r in fps if "duplicate" in r["hyps"]]
    share = ratio(len(d), len(fps)) or 0
    return [finding(sev_from(share, 0.3, 0.15, 0.05), f"{len(d)} FPs ({100 * share:.0f}%) are duplicates of a TP",
                    metrics={"n": len(d), "share": rnd(share)}, examples=[ctx.det_example(r, "attention") for r in d[:5]],
                    score=share)]


@study("du.cross_class", "Cross-class overlaps", D, params={"dist_m": 1.0},
       how="Pairs of kept detections of DIFFERENT classes within dist_m: one object reported as two classes "
           "(GT-free).", next="Class-agnostic suppression or class-confusion analysis.", refs=("FM-L09",))
def du_cross(ctx, p):
    """Different-class pairs."""
    n = 0
    ex = []
    by = {}
    for r in ctx.above():
        by.setdefault((r["seq"], r["index"]), []).append(r)
    for rows in by.values():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["cls"] != b["cls"] and math.hypot(a["x"] - b["x"], a["y"] - b["y"]) < p["dist_m"]:
                    n += 1
                    if len(ex) < 5:
                        ex.append(a)
    return [finding(sev_from(n, 30, 10, 3), f"{n} cross-class pairs within {p['dist_m']} m", metrics={"n": n},
                    examples=[ctx.det_example(r) for r in ex], score=n / 30)]

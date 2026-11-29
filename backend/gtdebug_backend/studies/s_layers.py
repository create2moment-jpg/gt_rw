"""Decoder-layer dynamics studies (q.layer.* tensors)."""
from __future__ import annotations

import math

from ..matching import FP, TP
from .core import Skip, Study, finding, register, sev_from, study
from .stats import auroc, describe, mean, ratio, rnd, wrap_deg

C = "layers"
REQ = ("layer_tensors",)


def _rows_with(ctx, key, status=None):
    dt = ctx.det_tensor()
    out = []
    for r in ctx.above():
        if status and r["status"] != status:
            continue
        t = dt.get((r["seq"], r["index"], r["id"]))
        if t and t.get(key):
            out.append((r, t))
    return out


@study("ld.late_layer_rise", "Scores that rise only in later layers", C, requires=REQ,
       how="Share of kept detections whose layer-0 score is below the threshold. With GT, compare the share among "
           "FPs and TPs: if late risers are mostly FPs, the last layers hallucinate (inference).",
       next="Inspect the examples in the Microscope at each layer.", refs=("FM-Q01",))
def late_rise(ctx, p):
    """Late layer rise share by status."""
    rows = _rows_with(ctx, "layer_scores")
    if not rows:
        raise Skip("no layer scores for detections")
    thr = ctx.p.score_thr
    late = [(r, t) for r, t in rows if t["layer_scores"][0] < thr]
    share = len(late) / len(rows)
    out = [finding("info", f"{100 * share:.0f}% of kept detections rise above the threshold after layer 0",
                   metrics={"share": rnd(share), "n": len(rows)},
                   examples=[ctx.det_example(r, "microscope") for r, _ in late[:4]])]
    if ctx.has_gt():
        fp = [x for x in late if x[0]["status"] == FP]
        fp_share = ratio(len(fp), len(late))
        base = ratio(sum(1 for r, _ in rows if r["status"] == FP), len(rows))
        if fp_share is not None and base is not None and len(late) >= 10 and fp_share > base + 0.15:
            out.append(finding(sev_from(fp_share - base, 0.4, 0.25, 0.15),
                               f"Late risers are FP in {100 * fp_share:.0f}% of cases vs {100 * base:.0f}% overall",
                               "correlation", metrics={"fp_share_late": fp_share, "fp_share_all": base},
                               examples=[ctx.det_example(r, "microscope") for r, _ in fp[:5]],
                               score=fp_share - base))
    return out


@study("ld.score_monotonic", "Non-monotonic layer scores", C, requires=REQ, params={"drop": 0.1},
       how="Detections whose score drops by more than `drop` between consecutive layers and recovers or not. "
           "Oscillation suggests layers disagree about the object.", next="Look at the layer trace in the Microscope.",
       refs=("FM-Q01",))
def score_monotonic(ctx, p):
    """Score drops between layers."""
    rows = _rows_with(ctx, "layer_scores")
    if not rows:
        raise Skip("no layer scores")
    bad = [(r, t) for r, t in rows if any(a - b > p["drop"] for a, b in zip(t["layer_scores"], t["layer_scores"][1:]))]
    share = len(bad) / len(rows)
    return [finding(sev_from(share, 0.3, 0.15, 0.05), f"{100 * share:.0f}% of kept detections drop by > {p['drop']} "
                    f"between two layers", metrics={"share": rnd(share)},
                    examples=[ctx.det_example(r, "microscope") for r, _ in bad[:5]], score=share)]


@study("ld.centre_displacement", "Centre displacement and the ±10 m clip (F-13)", C, requires=REQ + ("tensors",),
       params={"clip_m": 10.0},
       how="BEV distance between the reference point and the last-layer centre. All layers sample at the same "
           "reference + clipped delta (F-13); a pile-up just below the clip means queries want to move further.",
       next="Iterative reference refinement (OPP-09) removes the single-anchor limit.", refs=("F-13", "FM-Q01", "OPP-09"))
def centre_displacement(ctx, p):
    """Displacement from reference point."""
    rows = [(r, t) for r, t in _rows_with(ctx, "layer_centers") if t.get("ref")]
    if not rows:
        raise Skip("no reference points")
    clip = float(p["clip_m"])
    d = []
    near_clip = []
    for r, t in rows:
        c = t["layer_centers"][-1]
        dx, dy = abs(c[0] - t["ref"][0]), abs(c[1] - t["ref"][1])
        d.append(math.hypot(dx, dy))
        if max(dx, dy) >= 0.9 * clip:
            near_clip.append(r)
    share = len(near_clip) / len(rows)
    return [finding(sev_from(share, 0.1, 0.03, 0.01), f"{100 * share:.1f}% of kept detections move >= 90% of the "
                    f"±{clip:.0f} m clip from their reference point", metrics={"share": rnd(share)},
                    evidence={"displacement": describe(d)}, examples=[ctx.det_example(r, "microscope") for r in near_clip[:5]],
                    score=share)]


@study("ld.layer_class_flips", "Class changes across layers", C, requires=REQ,
       how="Detections whose argmax class changes between layers. With GT, flips concentrated on FPs point at class "
           "confusion that the decoder does not resolve.", next="See bd.hyp_class_confusion.* breakdowns.",
       refs=("FM-L09",))
def class_flips(ctx, p):
    """Argmax class flips."""
    rows = _rows_with(ctx, "layer_cls")
    if not rows:
        raise Skip("no layer classes")
    flips = [(r, t) for r, t in rows if len(set(t["layer_cls"])) > 1]
    share = len(flips) / len(rows)
    ev = {}
    if ctx.has_gt():
        ev["fp_share_among_flips"] = ratio(sum(1 for r, _ in flips if r["status"] == FP), len(flips))
        ev["fp_share_all"] = ratio(sum(1 for r, _ in rows if r["status"] == FP), len(rows))
    return [finding(sev_from(share, 0.25, 0.1, 0.03), f"{100 * share:.0f}% of kept detections change class across "
                    f"layers", metrics={"share": rnd(share)}, evidence=ev,
                    examples=[ctx.det_example(r, "microscope") for r, _ in flips[:5]], score=share)]


@study("ld.layer_convergence", "Per-layer distance to the matched GT", C, requires=REQ + ("gt",),
       how="For TPs: BEV distance from each layer's centre to the matched GT centre. Error should shrink layer by "
           "layer; flat curves mean later layers add little localisation (no iterative refinement, F-13).",
       next="OPP-09 (iterative refinement); per-layer error per range bin.", refs=("F-13", "OPP-09", "FM-Q01"))
def layer_convergence(ctx, p):
    """Localisation error per layer."""
    rows = _rows_with(ctx, "layer_centers", TP)
    if not rows:
        raise Skip("no TPs with layer centres")
    gts = {}
    for g in ctx.gt_rows():
        gts[(g["seq"], g["index"], g["id"])] = g
    L = len(rows[0][1]["layer_centers"])
    err = [[] for _ in range(L)]
    for r, t in rows:
        g = gts.get((r["seq"], r["index"], r["gt_id"]))
        if g is None:
            continue
        for l, c in enumerate(t["layer_centers"]):
            err[l].append(math.hypot(c[0] - g["x"], c[1] - g["y"]))
    curve = [rnd(mean(e)) for e in err]
    if not err[0] or curve[0] is None:
        raise Skip("no matched GT")
    gain = (curve[0] - curve[-1]) / curve[0] if curve[0] else 0
    return [finding(sev_from(gain, 0.05, 0.15, 0.3, reverse=True) if gain < 0.3 else "info",
                    f"Mean TP centre error per layer: {' -> '.join(f'{c:.2f}' for c in curve)} m "
                    f"({100 * gain:.0f}% reduction)", metrics={"curve": curve, "reduction": rnd(gain)},
                    score=1 - gain)]


@study("ld.size_change", "Size change across layers", C, requires=REQ,
       how="Relative change of the predicted length from layer 0 to the last layer. Large changes on many boxes mean "
           "the first layers' size is not informative.", next="Compare with bd.size_err.* breakdowns.",
       refs=("FM-L11", "FM-Q03"))
def size_change(ctx, p):
    """Length change from first to last layer."""
    rows = _rows_with(ctx, "layer_sizes")
    if not rows:
        raise Skip("no layer sizes")
    ch = [abs(t["layer_sizes"][-1][0] - t["layer_sizes"][0][0]) / max(1e-3, t["layer_sizes"][0][0]) for _, t in rows]
    big = sum(1 for c in ch if c > 0.3) / len(ch)
    return [finding("info", f"Median relative length change {describe(ch)['median']:.2f}; {100 * big:.0f}% change "
                            f"by > 30%", metrics={"big_share": rnd(big)}, evidence={"change": describe(ch)})]


@study("ld.first_layer_informativeness", "Does the last layer separate TP and FP better than layer 0?", C,
       requires=REQ + ("gt",),
       how="AUROC of TP vs FP using the layer-0 score and the last-layer score. If layer 0 is already as good, the "
           "remaining layers mostly refine geometry, not classification.", next="Per-layer ablation in training.",
       refs=("FM-Q01",))
def first_layer_info(ctx, p):
    """AUROC per layer."""
    rows = _rows_with(ctx, "layer_scores")
    tp = [t["layer_scores"] for r, t in rows if r["status"] == TP]
    fp = [t["layer_scores"] for r, t in rows if r["status"] == FP]
    if not tp or not fp:
        raise Skip("needs TPs and FPs with layer scores")
    L = len(tp[0])
    curve = [rnd(auroc([s[l] for s in tp], [s[l] for s in fp])) for l in range(L)]
    return [finding("info", "AUROC TP vs FP per layer: " + " -> ".join(f"{a:.3f}" for a in curve),
                    metrics={"auroc_per_layer": curve})]


@study("ld.yaw_flips_layers", "Heading flips across layers", C, requires=REQ,
       how="Detections whose yaw changes by more than 90° between two layers. Sudden flips between layers often end "
           "as 180° heading errors (FM-L11).", next="See bd.yaw_flip.*.", refs=("FM-L11",))
def yaw_flips_layers(ctx, p):
    """Yaw jumps between layers."""
    rows = _rows_with(ctx, "layer_yaws")
    if not rows:
        raise Skip("no layer yaws")
    flips = [(r, t) for r, t in rows if any(abs(wrap_deg(math.degrees(b - a))) > 90
                                            for a, b in zip(t["layer_yaws"], t["layer_yaws"][1:]))]
    share = len(flips) / len(rows)
    return [finding(sev_from(share, 0.1, 0.04, 0.01), f"{100 * share:.1f}% of kept detections flip heading by > 90° "
                    f"between layers", metrics={"share": rnd(share)},
                    examples=[ctx.det_example(r, "microscope") for r, _ in flips[:5]], score=share)]


# ---------------------------------------------------------------- template: layer quantity x slot kind

def _qty_score(t):
    s = t.get("layer_scores")
    return None if not s else s[-1] - s[0]


def _qty_shift(t):
    c = t.get("layer_centers")
    return None if not c else math.hypot(c[-1][0] - c[0][0], c[-1][1] - c[0][1])


def _qty_size(t):
    s = t.get("layer_sizes")
    return None if not s else (s[-1][0] - s[0][0]) / max(1e-3, s[0][0])


def _qty_yaw(t):
    y = t.get("layer_yaws")
    return None if not y else abs(wrap_deg(math.degrees(y[-1] - y[0])))


def _qty_cls(t):
    c = t.get("layer_cls")
    return None if not c else (1.0 if len(set(c)) > 1 else 0.0)


LAYER_QTYS = [
    ("score_gain", "score gain layer 0 -> last", _qty_score, ""),
    ("centre_shift", "centre shift layer 0 -> last", _qty_shift, "m"),
    ("length_change", "relative length change layer 0 -> last", _qty_size, ""),
    ("yaw_change", "yaw change layer 0 -> last", _qty_yaw, "deg"),
    ("class_flip", "class flip share across layers", _qty_cls, ""),
]
LAYER_KINDS = ("learned", "memory", "radar", "all")


def _make_layer_fn(qid, title, fn, unit, kind):
    def run(ctx, p):
        dt = ctx.det_tensor()
        vals = {"TP": [], "FP": [], "all": []}
        for r in ctx.above():
            if kind != "all" and r["kind"] != kind:
                continue
            t = dt.get((r["seq"], r["index"], r["id"]))
            if not t:
                continue
            v = fn(t)
            if v is None:
                continue
            vals["all"].append(v)
            if r["status"] in ("TP", "FP") and ctx.has_gt():
                vals[r["status"]].append(v)
        if len(vals["all"]) < 5:
            raise Skip(f"too few {kind} detections with layer tensors")
        ev = {k: describe(v) for k, v in vals.items() if v}
        out = [finding("info", f"{title} ({kind} slots): mean {mean(vals['all']):.3f}{unit and ' ' + unit}",
                       metrics={"mean": rnd(mean(vals["all"])), "n": len(vals["all"])}, evidence=ev)]
        if len(vals["TP"]) >= 5 and len(vals["FP"]) >= 5:
            mt, mf = mean(vals["TP"]), mean(vals["FP"])
            denom = max(abs(mt), abs(mf), 1e-6)
            rel = abs(mt - mf) / denom
            if rel > 0.3:
                out.append(finding("low", f"{title} differs between TP ({mt:.3f}) and FP ({mf:.3f}) for {kind} slots",
                                   "correlation", metrics={"tp": rnd(mt), "fp": rnd(mf), "rel_gap": rnd(rel)},
                                   score=rel))
        return out
    return run


def register_layer_templates() -> int:
    n = 0
    for qid, title, fn, unit in LAYER_QTYS:
        for kind in LAYER_KINDS:
            req = REQ + (("radar_slots",) if kind == "radar" else ("temporal",) if kind == "memory" else ())
            register(Study(id=f"ld.t.{qid}.{kind}", title=f"{title[0].upper() + title[1:]}: {kind} slots",
                           category=C, description=f"Distribution of the {title} for kept detections of {kind} "
                                                   f"slots, split TP/FP when GT exists.",
                           fn=_make_layer_fn(qid, title, fn, unit, kind), requires=req,
                           how_to_read="Compare the TP and FP distributions: a quantity that differs strongly is "
                                       "a usable signal for FP rejection (inference).",
                           next_steps="Open the Microscope on examples from the FP side.",
                           refs=("FM-Q01", "F-13"), template=f"layer:{qid}x{kind}", tags=(qid, kind)))
            n += 1
    return n

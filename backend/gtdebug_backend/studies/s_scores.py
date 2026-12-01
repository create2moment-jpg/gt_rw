"""Score and calibration studies."""
from __future__ import annotations

from ..matching import BELOW, FP, TP, match_frame
from .core import Skip, finding, sev_from, study
from .stats import auroc, describe, ece, histogram, pearson, ratio, rnd

C = "scores"


def _cal_pairs(ctx, filt=None):
    """(score, is_tp) over all decoded detections, matched without a score threshold (as summary.py)."""
    def build():
        out = []
        from ..analysis import match_cached
        for s, i in ctx.frames:
            fr = ctx.run.frame(s, i)
            m0 = match_cached(ctx.run, s, i, ctx.p.dist_thr, 0.0)
            for di, d in enumerate(fr["detections"]):
                out.append((float(d["score"]), 1 if m0.det_status[di] == TP else 0, d, s, i))
        return out
    pairs = ctx.cached("cal_pairs", build)
    return [x for x in pairs if filt is None or filt(x)]


@study("sc.ece", "Expected calibration error", C, requires=("gt",),
       how="ECE over all decoded detections (un-thresholded match at dist_thr, as the Overview calibration). "
           "0 is perfect; > 0.1 means the objectness is a poor probability of being TP.",
       next="Quality-aware classification (OPP-15) and aligned focal parameters (F-21) improve calibration.",
       refs=("FM-L10", "FM-L02", "F-21", "OPP-15"))
def sc_ece(ctx, p):
    """Calibration error of the objectness."""
    pairs = [(s, y) for s, y, *_ in _cal_pairs(ctx)]
    e, table = ece(pairs)
    if e is None:
        raise Skip("no detections")
    over = [t for t in table if t["n"] >= 20 and t["mean_score"] - t["precision"] > 0.15]
    return [finding(sev_from(e, 0.15, 0.08, 0.04), f"ECE {e:.3f} over {len(pairs)} decoded detections"
                    + (f"; over-confident bins: {', '.join(str(t['bin']) for t in over)}" if over else ""),
                    metrics={"ece": rnd(e), "n": len(pairs)}, evidence={"bins": table}, score=e)]


@study("sc.ece_per_class", "Calibration error per class", C, requires=("gt",),
       how="ECE per class. A class with much worse calibration needs a per-class threshold or reweighting.",
       next="Compare per-class thresholds with sc.best_threshold.", refs=("FM-L10",))
def sc_ece_class(ctx, p):
    """ECE by class."""
    res = {}
    for c in range(len(ctx.classes)):
        pairs = [(s, y) for s, y, d, *_ in _cal_pairs(ctx) if d["cls"] == c]
        e, _ = ece(pairs)
        if e is not None and len(pairs) >= 20:
            res[ctx.cls_name(c)] = {"ece": rnd(e), "n": len(pairs)}
    if not res:
        raise Skip("too few detections per class")
    worst = max(res, key=lambda k: res[k]["ece"])
    return [finding(sev_from(res[worst]["ece"], 0.2, 0.1, 0.05), f"Worst-calibrated class: {worst} "
                    f"(ECE {res[worst]['ece']:.3f})", metrics={"worst": worst, "ece": res[worst]["ece"]},
                    evidence={"classes": res}, score=res[worst]["ece"])]


@study("sc.ece_per_slot_kind", "Calibration error per slot kind", C, requires=("gt",),
       how="ECE per slot kind. Memory slots are written in train mode during training (FM-T18) and may be "
           "calibrated differently from learned slots.", next="See also the L-vs-T tab score distributions.",
       refs=("FM-T18", "F-110"))
def sc_ece_kind(ctx, p):
    """ECE by slot kind."""
    res = {}
    for kind in ("learned", "memory", "radar", "other"):
        pairs = [(s, y) for s, y, d, seq, i in _cal_pairs(ctx) if ctx.run.slot_kind(int(d["query"])) == kind]
        e, _ = ece(pairs)
        if e is not None and len(pairs) >= 20:
            res[kind] = {"ece": rnd(e), "n": len(pairs)}
    if len(res) < 1:
        raise Skip("too few detections")
    vals = sorted(res.items(), key=lambda kv: kv[1]["ece"])
    gap = vals[-1][1]["ece"] - vals[0][1]["ece"]
    return [finding(sev_from(gap, 0.15, 0.07, 0.03) if len(vals) > 1 else "info",
                    "ECE by slot kind: " + ", ".join(f"{k} {v['ece']:.3f}" for k, v in vals), "correlation",
                    metrics={"gap": rnd(gap)}, evidence={"kinds": res}, score=gap)]


@study("sc.overconfident_fp", "High-scoring false positives", C, requires=("gt",), params={"min_score": 0.8},
       how="FPs with a score above min_score. These pass any reasonable threshold and are the most harmful.",
       next="Open the examples in FP/FN Investigation; read their hypotheses.", refs=("FM-D02", "FM-L10"))
def overconfident_fp(ctx, p):
    """FPs above a high score."""
    rows = [r for r in ctx.above() if r["status"] == FP and r["score"] >= p["min_score"]]
    rows.sort(key=lambda r: -r["score"])
    nfp = sum(1 for r in ctx.above() if r["status"] == FP)
    share = ratio(len(rows), nfp) or 0
    hyp = {}
    for r in rows:
        for h in r["hyps"] or ["(none)"]:
            hyp[h] = hyp.get(h, 0) + 1
    return [finding(sev_from(share, 0.3, 0.1, 0.02) if rows else "info",
                    f"{len(rows)} FPs score >= {p['min_score']} ({100 * share:.0f}% of all FPs)",
                    metrics={"n": len(rows), "share": rnd(share)}, evidence={"hypotheses": hyp},
                    examples=[ctx.det_example(r) for r in rows[:6]], score=share)]


@study("sc.auroc_tp_fp", "Score separability of TP and FP", C, requires=("gt",),
       how="AUROC of the score for TP vs FP above the threshold. 1.0 = a threshold separates them perfectly; "
           "0.5 = the score carries no information about correctness among the kept boxes.",
       next="Low AUROC with many FPs: improve the classification target (OPP-15).", refs=("FM-L10", "OPP-15"))
def auroc_study(ctx, p):
    """AUROC of TP vs FP scores."""
    tp = [r["score"] for r in ctx.above() if r["status"] == TP]
    fp = [r["score"] for r in ctx.above() if r["status"] == FP]
    a = auroc(tp, fp)
    if a is None:
        raise Skip("needs both TPs and FPs")
    return [finding(sev_from(a, 0.6, 0.75, 0.85, reverse=True), f"AUROC TP vs FP {a:.3f} (TP {len(tp)}, FP {len(fp)})",
                    metrics={"auroc": rnd(a)}, evidence={"tp": describe(tp), "fp": describe(fp)}, score=1 - a)]


@study("sc.best_threshold", "F1-optimal score threshold", C, requires=("gt",),
       params={"grid": [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]},
       how="Re-matches every frame at each score threshold of the grid and reports precision, recall and F1. "
           "A best threshold far from the one in use means operating-point loss.",
       next="Use the best threshold in the workbench filter and compare FP/FN lists.", refs=("FM-D02",))
def best_threshold(ctx, p):
    """Threshold sweep."""
    rows = []
    best = None
    # match_frame is greedy in (-score, id) order and the detections kept at a threshold are a prefix of that order,
    # so one match at the lowest threshold of the grid gives the match at every threshold: a detection with
    # score >= thr keeps its TP / FP status, and FN = real GT - TP. One match per frame instead of one per frame and
    # threshold, same counts (tests/backend/test_study_kernels.py compares with re-matching).
    finite = [t for t in (float(x) for x in p["grid"]) if t == t]
    t0 = min(finite) if finite else 0.0
    per_frame = []
    for s, i in ctx.frames:
        fr = ctx.run.frame(s, i)
        dets = fr["detections"]
        m = match_frame(fr["gt"], dets, ctx.p.dist_thr, t0)
        kept = [(dets[di]["score"], m.det_status[di] == TP) for di in range(len(dets)) if m.det_status[di] != BELOW]
        per_frame.append((kept, m.counts["tp"] + m.counts["fn"]))
    for thr in p["grid"]:
        fthr = float(thr)
        tp = fp = fn = 0
        for kept, n_real in per_frame:
            ftp = ffp = 0
            for score, is_tp in kept:
                if score >= fthr:
                    if is_tp:
                        ftp += 1
                    else:
                        ffp += 1
            tp += ftp
            fp += ffp
            fn += n_real - ftp
        prec = ratio(tp, tp + fp)
        rec = ratio(tp, tp + fn)
        f1 = ratio(2 * tp, 2 * tp + fp + fn)
        rows.append({"score_thr": thr, "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1})
        if f1 is not None and (best is None or f1 > best["f1"]):
            best = rows[-1]
    cur = min(rows, key=lambda r: abs(r["score_thr"] - ctx.p.score_thr))
    gain = (best["f1"] - (cur["f1"] or 0)) if best else 0
    return [finding(sev_from(gain, 0.05, 0.02, 0.005), f"Best F1 {best['f1']:.3f} at score >= {best['score_thr']} "
                    f"(current {ctx.p.score_thr}: F1 {cur['f1']})", metrics={"best_thr": best["score_thr"],
                                                                             "best_f1": best["f1"], "gain": rnd(gain)},
                    evidence={"sweep": rows}, score=gain)]


@study("sc.score_histogram", "Score distribution (GT-free)", C,
       how="Histogram of all decoded scores. Without NMS (FM-D02) most of the top-K is background with low score; "
           "a fat middle (0.2-0.5) means the model is unsure on many boxes.",
       next="Compare with a second run in Compare; with GT, see sc.ece.", refs=("FM-D02",))
def score_histogram(ctx, p):
    """Decoded score histogram."""
    scores = [r["score"] for r in ctx.det_rows()]
    if not scores:
        raise Skip("no detections")
    edges = [i / 10 for i in range(11)]
    hist = histogram(scores, edges)
    mid = sum(1 for s in scores if 0.2 <= s < 0.5) / len(scores)
    return [finding("info", f"{len(scores)} decoded scores; {100 * mid:.0f}% in [0.2, 0.5)",
                    metrics={"mid_share": rnd(mid)}, evidence={"edges": edges, "counts": hist,
                                                               "summary": describe(scores)})]


@study("sc.tracking_band", "Detections in the birth gap [0.30, 0.35)", C, requires=("tracks",),
       params={"lo": 0.30, "hi": 0.35},
       how="Detections above the detection threshold but below the birth threshold get no track id. They count as "
           "TP in detection metrics but as FN in tracking metrics (FM-T13).",
       next="Align the birth and metric thresholds.", refs=("FM-T13", "F-102"))
def tracking_band(ctx, p):
    """Detections between the detection and birth thresholds without track id."""
    band = [r for r in ctx.det_rows() if p["lo"] <= r["score"] < p["hi"]]
    no_id = [r for r in band if r["track_id"] < 0]
    tp = [r for r in no_id if r["status"] == TP]
    share = ratio(len(no_id), len(ctx.above())) or 0
    return [finding(sev_from(share, 0.1, 0.04, 0.01), f"{len(no_id)} detections in [{p['lo']}, {p['hi']}) without a "
                    f"track id ({len(tp)} of them TP)", metrics={"no_id": len(no_id), "tp": len(tp), "share": rnd(share)},
                    examples=[ctx.det_example(r) for r in (tp or no_id)[:5]], score=share)]


@study("sc.score_vs_iou", "Score vs IoU of TPs", C, requires=("gt",),
       how="Correlation between objectness and BEV IoU of matched detections. With a hard one-hot target the score "
           "does not know about localisation quality (FM-L10): correlation near 0.",
       next="Quality-aware focal / varifocal (OPP-15).", refs=("FM-L10", "OPP-15", "DC-T-06"))
def score_vs_iou(ctx, p):
    """Pearson correlation of score and IoU."""
    rows = [r for r in ctx.above() if r["status"] == TP and r["iou"] is not None]
    rho = pearson([r["score"] for r in rows], [r["iou"] for r in rows])
    if rho is None:
        raise Skip("too few TPs")
    return [finding(sev_from(rho, 0.1, 0.3, 0.5, reverse=True), f"Pearson(score, IoU) = {rho:.2f} over {len(rows)} TPs",
                    "correlation", metrics={"pearson": rnd(rho), "n": len(rows)}, score=1 - rho)]


@study("sc.class_score_gap", "Mean TP score per class", C, requires=("gt",),
       how="Mean score of TPs per class. A class whose TPs score much lower loses recall first when the threshold "
           "rises; a shared threshold is then unfair to it.", next="Consider per-class thresholds.",
       refs=("FM-L10",))
def class_score_gap(ctx, p):
    """Per-class TP score."""
    by = {}
    for r in ctx.above():
        if r["status"] == TP:
            by.setdefault(ctx.cls_name(r["cls"]), []).append(r["score"])
    res = {k: {"mean": rnd(sum(v) / len(v)), "n": len(v)} for k, v in by.items() if len(v) >= 5}
    if len(res) < 2:
        raise Skip("needs TPs of at least 2 classes")
    lo = min(res, key=lambda k: res[k]["mean"])
    hi = max(res, key=lambda k: res[k]["mean"])
    gap = res[hi]["mean"] - res[lo]["mean"]
    return [finding(sev_from(gap, 0.3, 0.15, 0.08), f"TP score gap {gap:.2f}: {lo} {res[lo]['mean']:.2f} vs "
                    f"{hi} {res[hi]['mean']:.2f}", "correlation", metrics={"gap": rnd(gap)}, evidence={"classes": res},
                    score=gap)]


@study("sc.threshold_sensitivity", "Detections close to the threshold (GT-free)", C, params={"band": 0.05},
       how="Share of above-threshold detections within `band` of the score threshold. A large share means the "
           "operating point is fragile: small calibration changes flip many boxes.",
       next="Check the score histogram and, with GT, the threshold sweep.", refs=("FM-D02",))
def threshold_sensitivity(ctx, p):
    """Mass near the threshold."""
    thr = ctx.p.score_thr
    rows = ctx.above()
    if not rows:
        raise Skip("no detection above threshold")
    near = [r for r in rows if r["score"] < thr + p["band"]]
    share = len(near) / len(rows)
    return [finding(sev_from(share, 0.3, 0.15, 0.08), f"{100 * share:.0f}% of kept detections score within "
                    f"{p['band']} of the threshold {thr}", metrics={"share": rnd(share)}, score=share)]

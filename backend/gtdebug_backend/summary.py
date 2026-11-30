"""Run-level summary: per-class TP/FP/FN, calibration, FP hypothesis counts, worst frames.

Calibration uses an *un-thresholded* match (score_thr = 0, same dist_thr) so every decoded
detection gets TP/FP; bins are [k/10, (k+1)/10) with the last bin closed at 1.0, and
`precision` is the TP fraction in the bin (null when empty).
"""
from __future__ import annotations

import time

from .analysis import analyze_frame, match_cached, unavailable_hypotheses
from .hypotheses import CODES, Params
from .matching import FN, FP, TP
from .store import Run

NUM_BINS = 10


def _ratio(a, b):
    return round(a / b, 4) if b else None


def run_summary(run: Run, p: Params, worst_n: int = 10) -> dict:
    return run.derived_cache.get(("summary", worst_n) + p.key(), lambda: _summary(run, p, worst_n))


def _summary(run: Run, p: Params, worst_n: int) -> dict:
    t0 = time.perf_counter()
    nc = len(run.classes)
    tp, fp, fn = [0] * nc, [0] * nc, [0] * nc
    below = ignored = n_gt = 0
    hyp = {c: 0 for c in CODES}
    unexplained = 0
    cal_n = [0] * NUM_BINS
    cal_tp = [0] * NUM_BINS
    cal_sum = [0.0] * NUM_BINS
    frames = []
    from .guard import pace
    for seq, idxs in run.seq_frames.items():
        for index in idxs:
            pace(frames=f"{seq}#{index}")   # W31: deadline / cancel / pause between frames
            fr = run.frame(seq, index)
            a = analyze_frame(run, seq, index, p)
            ffp = ffn = 0
            for d, s in zip(fr["detections"], a["det"]):
                st = s["status"]
                if st == TP:
                    tp[d["cls"]] += 1
                elif st == FP:
                    fp[d["cls"]] += 1
                    ffp += 1
                    if s["hypotheses"]:
                        for h in s["hypotheses"]:
                            hyp[h["code"]] = hyp.get(h["code"], 0) + 1
                    else:
                        unexplained += 1
                else:
                    below += 1
            for g, s in zip(fr["gt"], a["gt"]):
                if s["status"] == FN:
                    fn[g["cls"]] += 1
                    ffn += 1
                if s["status"] == "IGNORED":
                    ignored += 1
                else:
                    n_gt += 1
            frames.append({"seq_id": seq, "index": index, "fp": ffp, "fn": ffn})
            m0 = match_cached(run, seq, index, p.dist_thr, 0.0)
            for di, d in enumerate(fr["detections"]):
                b = min(NUM_BINS - 1, max(0, int(d["score"] * NUM_BINS)))
                cal_n[b] += 1
                cal_sum[b] += d["score"]
                if m0.det_status[di] == TP:
                    cal_tp[b] += 1
    per_class = []
    for c in range(nc):
        per_class.append({"cls": c, "name": run.classes[c], "tp": tp[c], "fp": fp[c], "fn": fn[c],
                          "precision": _ratio(tp[c], tp[c] + fp[c]), "recall": _ratio(tp[c], tp[c] + fn[c])})
    T, F, N = sum(tp), sum(fp), sum(fn)
    calibration = [{"bin_lo": round(k / NUM_BINS, 2), "bin_hi": round((k + 1) / NUM_BINS, 2), "count": cal_n[k],
                    "precision": _ratio(cal_tp[k], cal_n[k]),
                    "mean_score": round(cal_sum[k] / cal_n[k], 4) if cal_n[k] else None}
                   for k in range(NUM_BINS)]
    frames.sort(key=lambda f: (-(f["fp"] + f["fn"]), f["seq_id"], f["index"]))
    return {
        "run_id": run.key,
        "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr},
        "per_class": per_class,
        "totals": {"tp": T, "fp": F, "fn": N, "below": below, "ignored": ignored, "gt": n_gt,
                   "precision": _ratio(T, T + F), "recall": _ratio(T, T + N),
                   "frames": len(frames), "fp_unexplained": unexplained},
        "calibration": calibration,
        "calibration_note": "un-thresholded match (score_thr=0) at dist_thr",
        "fp_hypotheses": hyp,
        "unavailable_hypotheses": unavailable_hypotheses(run),
        "worst_frames": frames[:worst_n],
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }

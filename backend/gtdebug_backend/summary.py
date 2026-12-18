"""Run-level summary: per-class TP/FP/FN, calibration, FP hypothesis counts, worst frames.

Calibration uses an *un-thresholded* match (score_thr = 0, same dist_thr) so every decoded
detection gets TP/FP; bins are [k/10, (k+1)/10) with the last bin closed at 1.0, and
`precision` is the TP fraction in the bin (null when empty).

W32: the summary is the merge of per-chunk partials (``summary_partial`` over any list of frames, ``summary_merge``
in run order), so the background job layer (jobs/kinds.py) can compute it per sequence chunk, persist the chunks and
resume. ``run_summary`` computes all chunks in one go and gives the same document.
"""
from __future__ import annotations

import time

from .analysis import analyze_frame, match_cached, unavailable_hypotheses
from .fov import azimuth_deg, sector_of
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
    frames = [(seq, index) for seq, idxs in run.seq_frames.items() for index in idxs]
    return summary_merge(run, p, [summary_partial(run, p, frames)], worst_n, t0)


def summary_partial(run: Run, p: Params, frames: list[tuple[str, int]]) -> dict:
    """Counters of the given frames (JSON-able; partials of disjoint frame sets add up in ``summary_merge``)."""
    nc = len(run.classes)
    tp, fp, fn = [0] * nc, [0] * nc, [0] * nc
    below = ignored = n_gt = 0
    hyp: dict[str, int] = {}
    unexplained = 0
    cal_n = [0] * NUM_BINS
    cal_tp = [0] * NUM_BINS
    cal_sum = [0.0] * NUM_BINS
    rows = []
    sectors = run.fov_sectors
    sec: dict[str, list[int]] = {}   # fov sector -> [tp, fp, fn] (the reference's per-sector metrics, fov.py)

    def sector_row(center) -> list[int]:
        return sec.setdefault(sector_of(azimuth_deg(center[0], center[1]), sectors), [0, 0, 0])
    from .guard import pace
    for seq, index in frames:
        pace(frames=f"{seq}#{index}")   # W31: deadline / cancel / pause between frames
        fr = run.frame(seq, index)
        a = analyze_frame(run, seq, index, p)
        ffp = ffn = 0
        for d, s in zip(fr["detections"], a["det"]):
            st = s["status"]
            if st == TP:
                tp[d["cls"]] += 1
                if sectors:
                    sector_row(d["center"])[0] += 1
            elif st == FP:
                fp[d["cls"]] += 1
                ffp += 1
                if sectors:
                    sector_row(d["center"])[1] += 1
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
                if sectors:
                    sector_row(g["center"])[2] += 1
            if s["status"] == "IGNORED":
                ignored += 1
            else:
                n_gt += 1
        rows.append({"seq_id": seq, "index": index, "fp": ffp, "fn": ffn})
        m0 = match_cached(run, seq, index, p.dist_thr, 0.0)
        for di, d in enumerate(fr["detections"]):
            b = min(NUM_BINS - 1, max(0, int(d["score"] * NUM_BINS)))
            cal_n[b] += 1
            cal_sum[b] += d["score"]
            if m0.det_status[di] == TP:
                cal_tp[b] += 1
    return {"tp": tp, "fp": fp, "fn": fn, "below": below, "ignored": ignored, "n_gt": n_gt, "hyp": hyp,
            "unexplained": unexplained, "cal_n": cal_n, "cal_tp": cal_tp, "cal_sum": cal_sum, "frames": rows,
            "sectors": sec}


def summary_merge(run: Run, p: Params, partials: list[dict], worst_n: int = 10, t0: float | None = None) -> dict:
    """The summary document from partials in run order (identical to one partial over all frames)."""
    t0 = time.perf_counter() if t0 is None else t0
    nc = len(run.classes)
    tp, fp, fn = [0] * nc, [0] * nc, [0] * nc
    below = ignored = n_gt = unexplained = 0
    hyp = {c: 0 for c in CODES}
    cal_n = [0] * NUM_BINS
    cal_tp = [0] * NUM_BINS
    cal_sum = [0.0] * NUM_BINS
    frames: list[dict] = []
    sec: dict[str, list[int]] = {}
    for part in partials:
        for name, v in (part.get("sectors") or {}).items():
            acc = sec.setdefault(name, [0, 0, 0])
            for k in range(3):
                acc[k] += v[k]
        for c in range(nc):
            tp[c] += part["tp"][c]
            fp[c] += part["fp"][c]
            fn[c] += part["fn"][c]
        below += part["below"]
        ignored += part["ignored"]
        n_gt += part["n_gt"]
        unexplained += part["unexplained"]
        for code, n in part["hyp"].items():
            hyp[code] = hyp.get(code, 0) + n
        for k in range(NUM_BINS):
            cal_n[k] += part["cal_n"][k]
            cal_tp[k] += part["cal_tp"][k]
            cal_sum[k] += part["cal_sum"][k]
        frames.extend(part["frames"])
    per_class = []
    for c in range(nc):
        per_class.append({"cls": c, "name": run.classes[c], "tp": tp[c], "fp": fp[c], "fn": fn[c],
                          "detections": tp[c] + fp[c],
                          "precision": _ratio(tp[c], tp[c] + fp[c]), "recall": _ratio(tp[c], tp[c] + fn[c])})
    T, F, N = sum(tp), sum(fp), sum(fn)
    from .explain.common import NO_GT_LABEL, declares_no_gt  # lazy: explain imports this module

    no_gt = declares_no_gt(run.manifest)
    n_frames = len(frames)
    # per FOV sector (manifest fov_metric_ranges_deg), declared order then "outside"; the rows add up to the totals
    order = [*run.fov_sectors, "outside"]
    per_sector = [{"sector": n, "tp": v[0], "fp": v[1], "fn": v[2], "precision": _ratio(v[0], v[0] + v[1]),
                   "recall": _ratio(v[0], v[0] + v[2])}
                  for n in order if (v := sec.get(n)) is not None]
    if no_gt:   # a recording without labels: every detection would count as an FP; nothing about matching is known
        for row in per_class:
            row["tp"] = row["fp"] = row["fn"] = row["precision"] = row["recall"] = None
        hyp = {}
        frames = []
        per_sector = []
    calibration = [{"bin_lo": round(k / NUM_BINS, 2), "bin_hi": round((k + 1) / NUM_BINS, 2), "count": cal_n[k],
                    "precision": None if no_gt else _ratio(cal_tp[k], cal_n[k]),
                    "mean_score": round(cal_sum[k] / cal_n[k], 4) if cal_n[k] else None}
                   for k in range(NUM_BINS)]
    frames.sort(key=lambda f: (-(f["fp"] + f["fn"]), f["seq_id"], f["index"]))
    return {
        "run_id": run.key,
        "params": {"dist_thr": p.dist_thr, "score_thr": p.score_thr},
        "per_class": per_class,
        "per_sector": per_sector,
        "fov_sectors": {k: list(v) for k, v in run.fov_sectors.items()},
        "totals": {"tp": None if no_gt else T, "fp": None if no_gt else F, "fn": None if no_gt else N,
                   "detections": T + F, "below": below, "ignored": ignored, "gt": n_gt,
                   "precision": None if no_gt else _ratio(T, T + F), "recall": None if no_gt else _ratio(T, T + N),
                   "frames": n_frames, "fp_unexplained": None if no_gt else unexplained},
        "has_gt": not no_gt,
        "no_gt_label": NO_GT_LABEL if no_gt else None,
        "calibration": calibration,
        "calibration_note": "un-thresholded match (score_thr=0) at dist_thr",
        "fp_hypotheses": hyp,
        "unavailable_hypotheses": [] if no_gt else unavailable_hypotheses(run),
        "worst_frames": frames[:worst_n],
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }

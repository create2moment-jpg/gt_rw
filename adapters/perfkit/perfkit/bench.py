"""Batch-size bench: per-repeat metrics from a capture's profile, the aggregation over repeats and cells, and the
recommendation (stdlib only; the runner that starts the captures is ``tools/bench/capture_bench.py``).

Definitions (all from the steady state: the warm-up forwards and the setup phases are left out):
  frames           the slots of the steady forwards (one slot = one frame; ``--batch B`` puts up to B in a forward)
  fps              frames / steady wall seconds
  ms_per_frame     steady wall ms / frames (the amortised cost of one frame: what batching improves)
  ms_per_forward   steady wall ms / forwards (what one sample waits for its result: grows with the batch; with
                   data workers it is the steady interval between results, not a single request's latency)
  stage_ms_per_frame  per stage, steady ms / frames; their sum is the amortised cost of one frame
  stage_ms_per_forward  per stage, steady ms / forwards: the latency view (what one forward spends where)
  fill             frames / (forwards x batch): how many batch slots held a kept frame (information: a partly filled
                   last wave, short recordings and tails lower it for any batch > 1). Only a cell with fewer sequences
                   than its batch (``underfilled``, certain) is left out of the recommendation. The achievable fill
                   for n sequences is n / (batch x ceil(n / batch))
  skip             a stage of the capture for time spent reading batches that have no kept frame (tails beyond
                   --max_frames, recordings that are not selected). When present it is left out of the cost per frame,
                   the latency view and ``fps`` ("fps excl. skip"); ``fps_incl_skip`` keeps it. A capture without it
                   (older, or ``--skip-stage no``) charges that time to the next forward's ``data``: such forwards (data wait > 3x the median)
                   are counted as outliers and noted
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .classify import classify
from .raw import load_raw
from .summary import DEFAULT_WARMUP, summarize

SCHEMA_BENCH = "gtdebug.bench.capture"
SCHEMA_VERSION = "1.0.0"
STAGE_ORDER = ("data", "transfer", "forward", "decode", "extract", "frame_record", "explain", "cameras", "sink",
               "manifest_flush", "other")
NOISY_SPREAD_PCT = 10.0      # repeats whose (max - min) / median is above this are called noisy
MIN_BAND_PCT = 3.0           # the smallest difference between two cells that counts as real (of the best fps)
OUTLIER_X = 3.0              # without a skip stage: a forward whose data wait is more than this x the median is an outlier
MIN_STEADY_FORWARDS = 5      # cells with fewer steady forwards (after the warm-up) are left out of the recommendation


def run_metrics(profile_dir: Path | str, warmup: int = DEFAULT_WARMUP, batch: int | None = None,
                skip_support: bool = False) -> dict[str, Any]:
    """Metrics of one capture run from its ``profile/`` folder. ``batch``: the run's ``--batch`` (default: the largest
    forward seen) for the slot fill. Raises ValueError for a run that cannot be used (not finished, no forward, a
    parallel run). ``skip_support``: the capture that wrote the profile records the ``skip`` stage (it only writes it for
    forwards that followed skipped reads, so a missing stage then means 0, not "unknown")."""
    raw = load_raw(profile_dir)
    if raw.parts:
        raise ValueError("a parallel (merged) profile is not a bench cell: the bench runs one process per cell")
    s = summarize(raw, warmup)
    if s["incomplete"]:
        raise ValueError(f"the profile is incomplete (state {s['state']!r})")
    fs = [r for r in raw.records if r.get("t") == "f"]
    warm = int(s["warmup"])
    steady = fs[warm:] if len(fs) > warm else fs
    frames = sum(int(r.get("slots", 1)) for r in steady)
    wall = float(s["steady_wall_ms"])
    if not steady or frames <= 0 or wall <= 0:
        raise ValueError("no forward recorded in the profile")
    has_skip = skip_support or "skip" in s["stages"]
    skip_ms = float(s["stages"]["skip"]["steady_ms"]) if "skip" in s["stages"] else 0.0
    wall_incl = wall
    wall = wall - skip_ms          # every stage sums to the forward's wall time, so the skip stage is part of it
    if wall <= 0:
        raise ValueError("the steady time is all skip (no kept frame was processed)")
    stage_pf = {n: float(st["steady_ms"]) / frames for n, st in s["stages"].items() if n != "skip"}
    stage_fw = {n: float(st["steady_ms"]) / len(steady) for n, st in s["stages"].items() if n != "skip"}
    data = [float((r.get("ms") or {}).get("data", 0.0)) for r in steady]
    dmed = statistics.median(data)
    outliers = [d for d in data if d > OUTLIER_X * dmed and d > 1.0] if not has_skip else []
    width = int(batch) if batch else max(int(r.get("slots", 1)) for r in steady)
    delay = sum(stage_pf.values())
    counters = s.get("counters") or {}
    verdict = classify(s)
    closure = s["closure"].get("pct")
    return {
        "forwards": len(steady), "frames": frames, "slots_per_forward": frames / len(steady), "warmup": warm,
        "fps": frames / (wall / 1000.0), "fps_incl_skip": frames / (wall_incl / 1000.0), "has_skip": has_skip,
        "skip_ms_per_frame": skip_ms / frames if has_skip else None, "data_outliers": len(outliers),
        "data_outlier_ms_per_frame": sum(d - dmed for d in outliers) / frames, "ms_per_frame": wall / frames, "ms_per_forward": wall / len(steady),
        "steady_forwards": len(steady), "fill": frames / (len(steady) * width) if width > 0 else None,
        "not_kept": sum(counters.get(k, 0.0) for k in ("frames.discarded.not_kept", "frames.discarded.sequence_not_selected",
                                                       "frames.discarded.over_max_frames")), "frames_read": counters.get("frames.read", 0.0),
        "stage_ms_per_frame": stage_pf, "stage_ms_per_forward": stage_fw, "cost_ms_per_frame": delay,
        "forward_share": stage_pf.get("forward", 0.0) / delay if delay > 0 else 0.0,
        "closure_pct": closure, "verdict": verdict.get("class"), "wall_s": float(s["wall_ms"]) / 1000.0,
        "env": s.get("env") or {}, "inject": s.get("inject") or {},
    }


def _stat(values: Sequence[float]) -> dict[str, Any]:
    med = statistics.median(values)
    lo, hi = min(values), max(values)
    spread = 100.0 * (hi - lo) / med if len(values) > 1 and med else None
    return {"median": med, "min": lo, "max": hi, "n": len(values), "spread_pct": spread}


def aggregate_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """Set ``cell["status"]`` (ok | partial | failed; skipped cells are left alone) and ``cell["agg"]`` (median and
    spread over the repeats that worked). A repeat is a dict with ``status`` ("ok" | "failed"), ``elapsed_s`` and,
    when it ran with a profile, ``metrics`` (``run_metrics``)."""
    if cell.get("status") == "skipped":
        cell["agg"] = {}
        return cell
    reps = cell.get("repeats") or []
    ok = [r for r in reps if r.get("status") == "ok"]
    cell["status"] = "failed" if not ok else ("ok" if len(ok) == len(reps) else "partial")
    agg: dict[str, Any] = {}
    cell["flags"] = []
    cell["notes"] = []
    if ok:
        agg["elapsed_s"] = _stat([float(r["elapsed_s"]) for r in ok])
    met = [r["metrics"] for r in ok if r.get("metrics")]
    if met:
        for key in ("fps", "fps_incl_skip", "ms_per_frame", "ms_per_forward", "cost_ms_per_frame", "forward_share",
                    "wall_s", "fill"):
            agg[key] = _stat([m[key] for m in met])
        agg["has_skip"] = all(m["has_skip"] for m in met)
        if agg["has_skip"]:
            agg["skip_ms_per_frame"] = _stat([m["skip_ms_per_frame"] for m in met])
        pct = [m["closure_pct"] for m in met if m.get("closure_pct") is not None]
        agg["closure_pct"] = _stat(pct) if pct else None
        names = [n for n in STAGE_ORDER if any(n in m["stage_ms_per_frame"] for m in met)]
        names += sorted({n for m in met for n in m["stage_ms_per_frame"]} - set(names))
        agg["stages"] = {n: statistics.median([m["stage_ms_per_frame"].get(n, 0.0) for m in met]) for n in names}
        agg["stages_per_forward"] = {n: statistics.median([m["stage_ms_per_forward"].get(n, 0.0) for m in met])
                                     for n in names}
        agg["verdicts"] = dict(Counter(str(m["verdict"]) for m in met).most_common())
        agg["verdict"] = next(iter(agg["verdicts"]))
        agg["slots_per_forward"] = statistics.median([m["slots_per_forward"] for m in met])
        agg["forwards"] = int(statistics.median([m["forwards"] for m in met]))
        agg["steady_forwards"] = min(int(m["steady_forwards"]) for m in met)
        agg["not_kept"] = statistics.median([m["not_kept"] for m in met])
        n_seq, bt = cell.get("n_sequences"), int(cell.get("batch") or 0)
        if n_seq and bt > 1:
            agg["fill_achievable"] = n_seq / (bt * math.ceil(n_seq / bt))
            if n_seq < bt:
                cell["flags"].append(f"{n_seq} sequence(s) for a batch of {bt}: slots without a kept frame (fill "
                                     f"{agg['fill']['median']:.0%})")
            elif n_seq % bt:
                cell["notes"].append(f"{n_seq} sequences are not a multiple of batch {bt}: the last wave is partly filled "
                                     f"(best possible fill {agg['fill_achievable']:.0%}; information, not a flaw)")
        if not agg["has_skip"]:
            out_n = max(int(m["data_outliers"]) for m in met)
            if out_n:
                cell["notes"].append(f"{out_n} steady forward(s) with a data wait over {OUTLIER_X:g}x the median: this capture "
                                     f"has no skip stage, so reading not-kept frames (tails, other recordings) is charged "
                                     f"to data and small batches look slower than they are")
        if agg["steady_forwards"] < MIN_STEADY_FORWARDS:
            cell["flags"].append(f"only {agg['steady_forwards']} steady forward(s) after the warm-up (< {MIN_STEADY_FORWARDS}): "
                                 f"too few frames for this batch")
    if cell["status"] == "partial":
        cell["flags"].append("some repeats failed")
    cell["agg"] = agg
    return cell


def _fps_band(a: Mapping[str, Any]) -> float:
    """Noise band of a cell's fps (absolute): its repeat range, at least MIN_BAND_PCT of the median."""
    fps = a["fps"]
    return max(fps["max"] - fps["min"], fps["median"] * MIN_BAND_PCT / 100.0)


def label(cell: Mapping[str, Any]) -> str:
    return f"batch {cell['batch']}, workers {cell['workers']}"


def recommend(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One recommendation per capture level, from the complete (status ok) cells with a profile (``profile`` is not
    "off") that are not flagged: not underfilled (fewer sequences than the batch) and >= 5 steady forwards. Excluded cells are listed with the reason.
    Cells that are within the noise band of the best fps are treated as equal, and among those the suggestion is the one with the
    lowest per-forward latency (then the fewest workers)."""
    out: list[dict[str, Any]] = []
    notes: list[str] = []
    levels = list(dict.fromkeys(str(c.get("level")) for c in cells))
    for level in levels:
        mine = [c for c in cells if str(c.get("level")) == level and c.get("profile") != "off"
                and c.get("status") in ("ok", "partial") and (c.get("agg") or {}).get("fps")]
        pool = [c for c in mine if c.get("status") == "ok" and not c.get("flags")]
        excluded = [{"cell": c["id"], "reason": "; ".join(c.get("flags") or ["not all repeats worked"])}
                    for c in mine if c not in pool]
        if not pool:
            if mine:
                notes.append(f"level {level}: every measured cell is flagged ({'; '.join(e['cell'] for e in excluded)}): "
                             f"no recommendation")
            continue
        best = max(pool, key=lambda c: c["agg"]["fps"]["median"])
        lat = min(pool, key=lambda c: c["agg"]["ms_per_forward"]["median"])
        bfps = best["agg"]["fps"]["median"]
        ties = [c for c in pool if c is not best and abs(c["agg"]["fps"]["median"] - bfps)
                <= max(_fps_band(c["agg"]), _fps_band(best["agg"]))]
        group = [best, *ties]
        suggest = min(group, key=lambda c: (c["agg"]["ms_per_forward"]["median"], c["workers"], c["batch"]))
        n_rep = min(c["agg"]["fps"]["n"] for c in pool)
        lvl_notes: list[str] = [f"not recommended: {e['cell']} ({e['reason']})" for e in excluded]
        if n_rep < 3:
            lvl_notes.append(f"only {n_rep} repeat(s) in some cell: the noise band is a guess, use >= 3")
        for c in pool:
            sp = c["agg"]["fps"]["spread_pct"]
            if sp is not None and sp > NOISY_SPREAD_PCT:
                lvl_notes.append(f"{label(c)}: repeats differ by {sp:.0f}% (> {NOISY_SPREAD_PCT:.0f}%): noisy, rerun it "
                                 f"(contention, remote data, or a cold cache?)")
        if ties:
            lvl_notes.append("within the noise band of the best fps: " + "; ".join(label(c) for c in ties)
                             + " - the data cannot tell them apart from the best")
        if len(pool) > 1 and suggest is not best:
            lvl_notes.append(f"suggested {label(suggest)} because it is as fast as the best within noise and has the "
                             f"lower latency")
        out.append({
            "level": level,
            "best_throughput": {"cell": best["id"], "label": label(best), "fps": bfps,
                                "ms_per_frame": best["agg"]["ms_per_frame"]["median"]},
            "best_latency": {"cell": lat["id"], "label": label(lat),
                             "ms_per_forward": lat["agg"]["ms_per_forward"]["median"]},
            "equivalent_to_best": [c["id"] for c in ties],
            "suggested": {"cell": suggest["id"], "label": label(suggest), "fps": suggest["agg"]["fps"]["median"],
                          "ms_per_forward": suggest["agg"]["ms_per_forward"]["median"]},
            "excluded": excluded, "notes": lvl_notes,
        })
    if not out:
        notes.append("no cell produced a profile: nothing to recommend")
    return {"levels": out, "notes": notes}


def profile_overhead(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Elapsed process time of profiled cells against the same cell with ``--profile off`` (both medians; a rough
    cross-check of the L0 overhead, it includes start-up and setup)."""
    off = {(c["batch"], c["workers"], c["level"]): c for c in cells
           if c.get("profile") == "off" and (c.get("agg") or {}).get("elapsed_s")}
    rows = []
    for c in cells:
        key = (c["batch"], c["workers"], c["level"])
        if c.get("profile") in (None, "off") or key not in off or not (c.get("agg") or {}).get("elapsed_s"):
            continue
        base = off[key]["agg"]["elapsed_s"]["median"]
        prof = c["agg"]["elapsed_s"]["median"]
        rows.append({"label": label(c), "level": c["level"], "off_s": base, "profiled_s": prof,
                     "overhead_pct": 100.0 * (prof - base) / base if base > 0 else None})
    return rows


def build_result(tag: str, cells: list[dict[str, Any]], env: Mapping[str, Any], settings: Mapping[str, Any],
                 created_at: str) -> dict[str, Any]:
    """The ``results/capture_<tag>.json`` content: environment, settings, every cell (aggregated) and the
    recommendation."""
    for c in cells:
        aggregate_cell(c)
    run_env: Mapping[str, Any] = {}
    for c in cells:
        for r in c.get("repeats") or []:
            if r.get("metrics") and r["metrics"].get("env"):
                run_env = r["metrics"]["env"]
                break
        if run_env:
            break
    merged_env = {**{k: run_env[k] for k in ("gpu", "torch", "cpu_count", "python", "platform") if run_env.get(k)},
                  **{k: v for k, v in env.items() if v not in (None, "")}}
    return {"schema": SCHEMA_BENCH, "schema_version": SCHEMA_VERSION, "tag": tag, "created_at": created_at,
            "env": merged_env, "settings": dict(settings), "cells": cells, "recommendation": recommend(cells),
            "profile_overhead": profile_overhead(cells)}

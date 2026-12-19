"""Provisional hypotheses: ``where`` filters over the per-box feature table that describe what vegetation or water spray
looks like in the radar. They are HYPOTHESES, not classifiers: thresholds are settings, SNR conditions are relative to the
run's true-positive boxes (never a fixed dB value), and every result shows the hit rate on real objects next to the hit rate
on false positives (the trap: a pedestrian standing near a hedge looks like the hedge).

The ``where`` syntax is the player's (sensors.stats.parse_where): ``field:min:max;field:min:max``, empty bound = open,
a non-finite value never passes.
"""
from __future__ import annotations

import re
from typing import Any

from ..sensors.stats import parse_where

LABEL = "hypothesis (provisional thresholds, not a classifier)"
_SNR = re.compile(r"(^|_)(snr|signal_to_noise(_ratio)?)($|_)")


def snr_field(fields: list[str]) -> str | None:
    return next((f for f in fields if _SNR.search(f.lower())), None)


def hit_mask(np: Any, table: dict, where: str) -> Any | None:
    """Boolean mask of the boxes passing every condition; None when a named column is not in the table."""
    n = int(table["seq"].size)
    keep = np.ones(n, dtype=bool)
    for name, lo, hi in parse_where(where):
        col = table["cols"].get(name)
        if col is None:
            return None
        keep &= np.isfinite(col) & (col >= lo) & (col <= hi)
    return keep


def _pct(np: Any, table: dict | None, field: str | None, p: float) -> float | None:
    if table is None or field is None or field not in table["cols"]:
        return None
    v = table["cols"][field]
    v = v[np.isfinite(v)]
    return float(np.percentile(v, p)) if v.size >= 5 else None


def _reference(np: Any, tables: dict[str, dict], prefer: str) -> dict | None:
    """The true-positive boxes of a class if there are enough, else every true positive (``TP:<class>`` / ``TP``)."""
    for sel in (prefer, "TP"):
        parts = [t for g, t in tables.items() if g == sel or g.startswith(sel + ":")]
        if parts and sum(t["seq"].size for t in parts) >= 5:
            names = set.intersection(*(set(t["cols"]) for t in parts))
            return {"cols": {k: np.concatenate([t["cols"][k] for t in parts]) for k in names},
                    "seq": np.concatenate([t["seq"] for t in parts])}
    return None


def build(np: Any, tables: dict[str, dict], fields: list[str], s: dict, has_gt: bool) -> list[dict]:
    """The presets with their ``where`` strings for this run (``s`` = the radar_attrs settings), each with the groups it
    compares: ``target`` (what it should catch) and ``control`` (what it must not flag)."""
    snr = snr_field(fields)
    ref_ped = _reference(np, tables, "TP:pedestrian") if has_gt else None
    ref_all = _reference(np, tables, "TP") if has_gt else None
    t_target, t_control = ("FP:pedestrian", "TP:pedestrian") if has_gt else ("selection", "other")
    notes_v: list[str] = []
    veg = [f"static_share:{s['veg_static_share']:g}:", f"doppler_spread:{s['veg_doppler_min']:g}:{s['veg_doppler_max']:g}",
           f"n_pts:{s['veg_min_points']}:", f"count_cv:{s['veg_count_cv']:g}:", "corridor:0:0.5"]
    thr = _pct(np, ref_ped or ref_all, snr, s["veg_snr_pct"])
    if thr is not None and snr is not None:
        veg.append(f"{snr}::{thr:.4g}")
    else:
        notes_v.append("no SNR condition (no field named like SNR, or no true-positive reference boxes)")
    notes_v.append("poor angle quality is not used: the quality fields' meaning is not known yet (docs/sensors/radar.md 3.14)")
    gap = s["spray_lead_gap_m"]
    lane = ["corridor:0.5:", "in_fov:0.5:", f"lead_gap_m::{gap:g}"]
    thr_s = _pct(np, ref_all, snr, s["spray_snr_pct"])
    out = [
        {"id": "vegetation_like", "label": "Vegetation-like", "target": t_target, "control": t_control,
         "where": ";".join(veg), "notes": notes_v,
         "hypothesis": "mostly static points with a small Doppler spread, few points that flicker from frame to frame, weak "
                       "SNR, beside the ego lane: roadside vegetation reported as a pedestrian"},
        {"id": "spray_few_points", "label": "Spray-like: few points", "target": "FP" if has_gt else "selection",
         "control": "TP" if has_gt else "other", "where": ";".join([f"n_pts::{s['spray_max_points']}", *lane]), "notes": [],
         "hypothesis": "in the ego corridor and the camera view, at most a couple of radar points, close behind another "
                       "detection: spray thrown up by the vehicle ahead"},
    ]
    if thr_s is not None and snr is not None:
        out.append({"id": "spray_weak", "label": "Spray-like: weak SNR", "target": "FP" if has_gt else "selection",
                    "control": "TP" if has_gt else "other", "where": ";".join([*lane, f"{snr}::{thr_s:.4g}"]), "notes": [],
                    "hypothesis": "as above, with a median SNR below the true-positive boxes' low percentile instead of a "
                                  "point count limit"})
    return out


def evaluate(np: Any, tables: dict[str, dict], presets: list[dict]) -> list[dict]:
    """Hit counts per group for each preset; ``headline`` = target vs control rate (the pair to read together)."""
    res = []
    for p in presets:
        hits: dict[str, dict] = {}
        applicable = True
        for g, t in tables.items():
            m = hit_mask(np, t, p["where"])
            if m is None:
                applicable = False
                break
            hits[g] = {"n": int(m.size), "hit": int(m.sum()), "rate": round(float(m.mean()), 4) if m.size else None}
        entry = {**p, "label_note": LABEL, "applicable": applicable, "hits": hits if applicable else {}}
        if applicable:
            def agg(sel: str, hits: dict = hits) -> dict:
                parts = [h for g, h in hits.items() if g == sel or g.startswith(sel + ":")]
                n, k = sum(h["n"] for h in parts), sum(h["hit"] for h in parts)
                return {"group": sel, "n": n, "hit": k, "rate": round(k / n, 4) if n else None}
            entry["headline"] = {"target": agg(p["target"]), "control": agg(p["control"])}
        else:
            entry["notes"] = [*p["notes"], "not applicable: the box table lacks a column the filter names"]
        res.append(entry)
    return res

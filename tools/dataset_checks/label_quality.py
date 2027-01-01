"""Count labels that contradict themselves over time: jumps, turn-arounds, changing class or size, broken tracks, double boxes. No model, no lidar.

The rules and their limits are those of the page "GT quality" (``sensor_state.metrics.label_rules``). A rule that fires is a suspicion, not a proven error: look at cases
before anything is filtered. ``worst.csv`` beside the report names the recordings with the most suspicions. Labels without lidar points are counted by "Counts".
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from typing import Any

import numpy as np
from _labels import label_rules as R
from _labels import read

TITLE = "Labels that contradict themselves"
VERSION = 1
RULES_FILE = R.__file__  # the limits; its digest stands in the settings of a run
RULES = ("jump", "turn_around", "class_change", "size_change", "hole", "broken", "double", "frame_fault", "frame_gap")
WORDS = {"jump": "jumps beside its path", "turn_around": "turns around between two frames", "class_change": "class changes in the track", "size_change": "length changes in the track", "hole": "track has a hole",
         "broken": "track ends, a new one goes on", "double": "two boxes on one place", "frame_fault": "all tracks of a frame jump", "frame_gap": "frames missing in between"}
TOO_FEW = 200


def measure(reader: Any, key: str) -> dict[str, Any]:
    got = read(reader, key)
    if got is None:
        return {"why": "no labelled frames"}
    a, fr, _, _ = got
    if not a.frame.size:
        return {"why": "no labelled objects"}
    out: dict[str, Any] = {"count": int(a.frame.size), "without_track": int((a.track == "").sum()), "rules": {}}
    for name, (rows, f) in R.judge(a, fr).items():
        if name not in RULES:
            continue
        band = R.bands(rows.distance, R.DISTANCES) if isinstance(rows, R.Labels) else np.zeros(f.checked.size, int)
        out["rules"][name] = [[int((f.checked & (band == i)).sum()), int((f.fired & (band == i)).sum())] for i in range(len(R.DISTANCES) - 1)]
    return out


def worst(r: dict[str, Any]) -> float | None:
    """Suspicions per label."""
    return sum(f for rule in r["rules"].values() for _, f in rule) / r["count"] if r.get("count") else None


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in results if "why" not in r]
    out: dict[str, Any] = {"recordings_read": len(results), "not_measurable": dict(Counter(r["why"] for r in results if "why" in r)), "labels": sum(r["count"] for r in good),
                           "without_track": sum(r["without_track"] for r in good), "rules": {}}
    for name in RULES if good else ():
        n = np.sum([r["rules"][name] for r in good], 0)
        bands = [f"{lo:g}-{hi:g} m" if np.isfinite(hi) else f"above {lo:g} m" for lo, hi in pairwise(R.DISTANCES)]
        out["rules"][name] = {"checked": int(n[:, 0].sum()), "fired": int(n[:, 1].sum()), "share": round(float(n[:, 1].sum() / n[:, 0].sum()), 5) if n[:, 0].sum() else None,
                              "recordings": sum(sum(f for _, f in r["rules"][name]) > 0 for r in good),
                              **({} if name.startswith("frame") else {"by_distance": {b: {"checked": int(c), "share": round(float(f / c), 5) if c >= TOO_FEW else None} for b, (c, f) in zip(bands, n, strict=True)}})}
    return out


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = sorted({r.get("labels", "manual") for r in results}, key=lambda k: (k != "manual", k))
    return {k: _summary([r for r in results if r.get("labels", "manual") == k]) for k in kinds}


def lines(s: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for kind, b in s.items():
        out.append(f"{kind} labels: {b['recordings_read']} recordings, {b['labels']} labels, {b['without_track']} without a track")
        out += [f"  not measurable: {n} x {why}" for why, n in b["not_measurable"].items()]
        for name, r in b["rules"].items():
            share = "not measurable" if r["share"] is None else f"{100 * r['share']:.2f}%"
            far = "  ".join(f"{band}: {'too few' if x['share'] is None else format(100 * x['share'], '.2f') + '%'}" for band, x in r.get("by_distance", {}).items())
            out.append(f"  {WORDS[name]:<34}{r['fired']:>9} of {r['checked']:>9} {share:>9}  in {r['recordings']} recordings   {far}".rstrip())
    return out


def verdict(s: dict[str, Any]) -> str:
    """Says what was seen; how much is too much is decided on the page of the check."""
    def one(b: dict[str, Any]) -> str:
        top = sorted(((r["share"], WORDS[n]) for n, r in b["rules"].items() if r["share"]), reverse=True)[:3]
        if not b["labels"]:
            return "NOTHING MEASURED."
        return "SUSPICIONS, most often: " + "; ".join(f"{w} ({100 * v:.2f}%)" for v, w in top) + "." if top else f"NO CONTRADICTION FOUND by these rules in {b['labels']} labels."
    return " | ".join(f"{kind} labels: {one(b)}" for kind, b in s.items()) or "NOTHING READ"

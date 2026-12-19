"""Scan summary of the radar points inside one box (Sensor Player box card, FP table, hints). Pure Python over the box's points."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from . import LABEL
from .kernel import ScanResult
from .params import ScanParams


def box_scan_summary(idxs: Sequence[int], scan_age: Any, model_used: Any, role: Any, info: ScanResult | None, p: ScanParams,
                     fresh_max_age: int = 1, old_min_age: int = 3) -> dict:
    """Used / unused point counts per (scan age, sensor role) of the points ``idxs`` and the shares derived from them.

    ``available`` is False when the columns cannot be read or the filter could not be evaluated (``status`` says why); the shares
    are then None. ``used_share`` is over points with a model_used value, ``fresh_share`` / ``old_share`` over points with a
    scan_age (fresh: age <= ``fresh_max_age``, old: age >= ``old_min_age``).
    """
    out: dict[str, Any] = {"available": False, "label": LABEL, "k": p.frames_per_sensor, "k_source": p.k_source,
                           "k_label": p.k_label, "k_note": p.note, "status": None, "gen": None, "latency_s": None,
                           "window_s": [p.window_min, p.window_max], "points": len(idxs), "used": None, "unused": None,
                           "used_share": None, "fresh_share": None, "old_share": None, "fresh_max_age": fresh_max_age,
                           "old_min_age": old_min_age, "rows": [], "scans_per_role": {}, "eligible_per_role": {}}
    if info is not None:
        out.update({"status": info.status, "gen": info.gen, "latency_s": info.latency_s,
                    "scans_per_role": {str(r): n for r, n in sorted(info.scans_per_role.items())},
                    "eligible_per_role": {str(r): n for r, n in sorted(info.eligible_per_role.items())}})
    if scan_age is None:
        out["status"] = out["status"] or "scan_age unavailable"
        return out
    cells: dict[tuple[int, int], list[int]] = {}
    used = unused = aged = fresh = old = 0
    for i in idxs:
        a = float(scan_age[i])
        u = float(model_used[i]) if model_used is not None else math.nan
        r = float(role[i]) if role is not None else math.nan
        if math.isfinite(u):
            used += u >= 0.5
            unused += u < 0.5
        if math.isfinite(a):
            aged += 1
            fresh += a <= fresh_max_age
            old += a >= old_min_age
            if math.isfinite(r):
                cell = cells.setdefault((int(a), int(r)), [0, 0])
                if math.isfinite(u):
                    cell[0 if u >= 0.5 else 1] += 1
    judged = used + unused
    out["available"] = bool(aged) or bool(judged)
    out["rows"] = [{"scan_age": a, "role": r, "used": c[0], "unused": c[1]} for (a, r), c in sorted(cells.items())]
    if judged:
        out.update({"used": used, "unused": unused, "used_share": used / judged})
    if aged:
        out.update({"fresh_share": fresh / aged, "old_share": old / aged})
    return out

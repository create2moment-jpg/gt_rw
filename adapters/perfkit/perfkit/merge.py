"""Merging the summaries of the parts of a parallel run (frame-weighted; a failed or empty part is listed, not hidden)."""
from __future__ import annotations

from typing import Any

from . import SCHEMA_SUMMARY, SCHEMA_VERSION


def _wavg(pairs: list[tuple[float, float]]) -> float:
    w = sum(n for _v, n in pairs)
    return sum(v * n for v, n in pairs) / w if w > 0 else 0.0


def merge(parts: list[dict[str, Any]], orchestrator: dict[str, Any] | None = None) -> dict[str, Any]:
    """One summary for all parts. Totals add up, means are weighted by the parts' steady frame counts; percentiles
    are the frame-weighted mean of the parts' percentiles (an approximation, stated in ``percentiles``). ``wall_ms``
    is the summed work time, ``elapsed_ms`` the longest part. Parts without forwards are listed in ``parts`` only."""
    listing = [{"part": p.get("part"), "state": p.get("state"), "incomplete": bool(p.get("incomplete")),
                "frames": p.get("frames", 0), "wall_ms": p.get("wall_ms"), "fps": p.get("fps")} for p in parts]
    used = [p for p in parts if p.get("frames", 0) > 0]
    first = used[0] if used else (parts[0] if parts else {})
    stage_names: list[str] = []
    for p in used:
        for s in p.get("stages") or {}:
            if s not in stage_names:
                stage_names.append(s)
    steady_wall = sum(float(p.get("steady_wall_ms", 0.0)) for p in used)
    wall = sum(float(p.get("wall_ms") or 0.0) for p in used)
    stages: dict[str, dict[str, float]] = {}
    for s in stage_names:
        rows = [(p["stages"][s], float(p.get("steady_frames", 0))) for p in used if s in p["stages"]]
        steady_ms = sum(r["steady_ms"] for r, _n in rows)
        stages[s] = {"n": sum(r["n"] for r, _n in rows), "total_ms": sum(r["total_ms"] for r, _n in rows),
                     "steady_ms": steady_ms, "mean_ms": _wavg([(r["mean_ms"], n) for r, n in rows]),
                     "p50_ms": _wavg([(r["p50_ms"], n) for r, n in rows]),
                     "p95_ms": _wavg([(r["p95_ms"], n) for r, n in rows]),
                     "share": steady_ms / steady_wall if steady_wall > 0 else 0.0}
    phases: dict[str, dict[str, Any]] = {}
    for p in used:
        for ph in p.get("phases") or []:
            e = phases.setdefault(ph["name"], {"name": ph["name"], "ms": 0.0, "n": 0, "tags": ph.get("tags") or {}})
            e["ms"] += ph["ms"]
            e["n"] += ph["n"]
    for s in stages.values():
        s["wall_share"] = s["total_ms"] / wall if wall > 0 else 0.0
    for e in phases.values():
        e["wall_share"] = e["ms"] / wall if wall > 0 else 0.0
    counters: dict[str, float] = {}
    for p in used:
        for k, v in (p.get("counters") or {}).items():
            counters[k] = counters.get(k, 0.0) + v
    io = {k: sum((p.get("io") or {}).get(k, 0) for p in used) for k in ("files", "bytes", "ms", "retries")}
    attributed = sum(float((p.get("closure") or {}).get("attributed_ms") or 0.0) for p in used)
    complete = [p for p in used if (p.get("closure") or {}).get("wall_ms")]
    ov_total = sum(float((p.get("overhead") or {}).get("total_ms") or 0.0) for p in used)
    elapsed = float((orchestrator or {}).get("wall_ms") or 0.0) or max((float(p.get("wall_ms") or 0.0) for p in used),
                                                                         default=0.0)
    frames = sum(int(p.get("frames", 0)) for p in used)
    notes = [n for p in used for n in p.get("notes") or []]
    bad = [str(x["part"]) for x in listing if x["incomplete"] or x["frames"] == 0]
    if bad:
        notes.append("incomplete or failed part(s): " + ", ".join(bad) + " (numbers cover what was recorded)")
    if len(parts) > 1:
        notes.append("parts ran side by side on one machine: times are contended (they share GPU, disk, CPU)")
    out: dict[str, Any] = {
        "schema": SCHEMA_SUMMARY, "schema_version": SCHEMA_VERSION,
        "run_id": (orchestrator or {}).get("run_id") or first.get("run_id"), "part": None,
        "mode": first.get("mode"), "origin": first.get("origin"),
        "state": "finished" if used and not bad else "incomplete", "incomplete": bool(bad),
        "frames": frames, "slots": sum(int(p.get("slots", 0)) for p in used), "warmup": first.get("warmup"),
        "steady_frames": sum(int(p.get("steady_frames", 0)) for p in used), "steady_wall_ms": steady_wall,
        "wall_ms": wall, "elapsed_ms": elapsed, "fps": frames / (elapsed / 1000.0) if elapsed > 0 else None,
        "stages": stages, "phases": sorted(phases.values(), key=lambda e: -e["ms"]), "io": io, "counters": counters,
        "closure": {"attributed_ms": attributed, "wall_ms": sum(p["closure"]["wall_ms"] for p in complete) or None,
                    "pct": round(100.0 * attributed / wall, 2) if wall > 0 and len(complete) == len(used) else None,
                    "unattributed_ms": None},
        "overhead": {"total_ms": ov_total, "share": ov_total / wall if wall > 0 else None},
        "env": first.get("env") or {}, "sources": first.get("sources") or {}, "inject": first.get("inject") or {},
        "parts": listing, "percentiles": "frame-weighted mean of the parts' percentiles", "notes": notes,
    }
    if out["closure"]["pct"] is not None:
        out["closure"]["unattributed_ms"] = wall - attributed
    return out

"""Raw records -> ``summary.json`` content (stage statistics, phases, IO, counters, closure, overhead, verdict)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from . import SCHEMA_SUMMARY, SCHEMA_VERSION
from .raw import RawProfile

DEFAULT_WARMUP = 3


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100) of ``values``; 0.0 for an empty list."""
    if not values:
        return 0.0
    v = sorted(values)
    pos = (len(v) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _phases(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("t") != "p":
            continue
        e = acc.setdefault(str(r.get("name")), {"name": str(r.get("name")), "ms": 0.0, "n": 0, "tags": {}})
        e["ms"] += float(r.get("ms", 0.0))
        e["n"] += 1
        if r.get("tags"):
            e["tags"] = r["tags"]
    return sorted(acc.values(), key=lambda e: -e["ms"])


def _counters(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for r in records:
        if r.get("t") == "c":
            out[str(r.get("k"))] += float(r.get("n", 0))
    return dict(sorted(out.items()))


def summarize(raw: RawProfile, warmup: int | None = None) -> dict[str, Any]:
    """Summarise one process, or a parallel run (``raw.parts``: every part summarised, then merged frame-weighted).
    ``warmup``: forwards left out of the steady-state statistics (default: the run's own setting, else 3)."""
    if raw.parts:
        from .merge import merge
        return merge([summarize(p, warmup) for p in raw.parts], raw.meta)
    meta = raw.meta
    warm = int(warmup if warmup is not None else meta.get("warmup_forwards", DEFAULT_WARMUP))
    fs = [r for r in raw.records if r.get("t") == "f"]
    steady = fs[warm:] if len(fs) > warm else fs
    stage_names: list[str] = []
    for r in fs:
        for name in r.get("ms") or {}:
            if name not in stage_names:
                stage_names.append(name)
    steady_wall = sum(float(r.get("wall_ms", 0.0)) for r in steady)
    wall_total_fw = sum(float(r.get("wall_ms", 0.0)) for r in fs)
    stages: dict[str, dict[str, float]] = {}
    for name in stage_names:
        all_v = [float((r.get("ms") or {}).get(name, 0.0)) for r in fs]
        st_v = [float((r.get("ms") or {}).get(name, 0.0)) for r in steady]
        stages[name] = {"n": len(fs), "total_ms": sum(all_v), "steady_ms": sum(st_v),
                     "mean_ms": sum(st_v) / len(st_v) if st_v else 0.0,
                     "p50_ms": percentile(st_v, 50), "p95_ms": percentile(st_v, 95),
                     "share": sum(st_v) / steady_wall if steady_wall > 0 else 0.0}
    phases = _phases(raw.records)
    phase_ms = sum(p["ms"] for p in phases)
    wall = meta.get("wall_ms")
    attributed = phase_ms + wall_total_fw
    wall_ms = float(wall) if isinstance(wall, (int, float)) and wall > 0 else None
    for st_row in stages.values():
        st_row["wall_share"] = st_row["total_ms"] / (wall_ms or attributed) if (wall_ms or attributed) else 0.0
    for p in phases:
        p["wall_share"] = p["ms"] / (wall_ms or attributed) if (wall_ms or attributed) else 0.0
    io_total = meta.get("io_total")
    if not isinstance(io_total, list) or len(io_total) != 4:
        io_total = [sum(float((r.get("io") or [0, 0, 0, 0])[i]) for r in fs) for i in range(4)]
    io = {"files": int(io_total[0]), "bytes": int(io_total[1]), "ms": float(io_total[2]), "retries": int(io_total[3])}
    ov = meta.get("overhead") if isinstance(meta.get("overhead"), dict) else {}
    est = float(ov.get("est_ms", 0.0)) + float(ov.get("flush_ms", 0.0))
    state = str(meta.get("state", "missing"))
    s: dict[str, Any] = {
        "schema": SCHEMA_SUMMARY, "schema_version": SCHEMA_VERSION,
        "run_id": meta.get("run_id"), "part": meta.get("part"), "mode": meta.get("mode"), "origin": meta.get("origin"),
        "state": state, "incomplete": state != "finished" or wall_ms is None,
        "frames": len(fs), "slots": sum(int(r.get("slots", 1)) for r in fs), "warmup": warm,
        "steady_frames": len(steady), "steady_wall_ms": steady_wall,
        "wall_ms": wall_ms if wall_ms is not None else attributed,
        "fps": (len(fs) / (wall_ms / 1000.0)) if wall_ms else None,
        "stages": stages, "phases": phases, "io": io, "counters": _counters(raw.records),
        "closure": {"attributed_ms": attributed, "wall_ms": wall_ms,
                    "pct": round(100.0 * attributed / wall_ms, 2) if wall_ms else None,
                    "unattributed_ms": (wall_ms - attributed) if wall_ms else None},
        "overhead": {**ov, "total_ms": est, "share": est / wall_ms if wall_ms else None},
        "env": meta.get("env") or {}, "sources": meta.get("sources") or {}, "inject": meta.get("inject") or {},
        "notes": list(meta.get("notes") or []),
    }
    if raw.bad_lines:
        s["notes"].append(f"{raw.bad_lines} undecodable record line(s) skipped (a crashed writer)")
    if len(fs) <= warm and fs:
        s["notes"].append(f"only {len(fs)} forward(s), not more than the warm-up of {warm}: all of them count")
    if not fs:
        s["notes"].append("no forward was recorded")
    return s

"""Count what training would do with the data: labels lost at the box limit, unknown classes, gaps in time, labels without lidar points.

Everything is a count, no threshold is fitted. Labels are read in every frame, lidar points in ``POINT_FRAMES`` frames per recording.

1. BOX LIMIT: the loader keeps ``BOX_LIMIT`` boxes per frame inside the grid; it takes the objects first and the ignore regions last and drops the rest
   without a word. A dropped object is trained as background. The same rule is replayed here (centre inside ``GRID``).
2. CLASSES: objects with a class the model does not have; the loader leaves them out, so they are background too. And how rare each class is, by distance.
3. TIME: the distance between frames; the tracker counts frames, not seconds.
4. MOTION AND MOMENT: labels without a velocity (the loader trains speed only for objects that have one), and how far the lidar sample is from the frame time.
5. LIDAR: objects with no or few points in the box, points close to the sensor ("no return", or our own car), points that are not finite,
   scans with more points than the loader keeps (it cuts at the end of the file, so one sector is lost). The box is made ``MARGIN`` m wider on
   every side; points of fast objects can still lie outside it (check "Lidar point time"), so parked and slow objects are the clean number.

Started by ``run.py`` in this folder (one recording at a time, no GPU, no torch, no detector).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from typing import Any

import numpy as np

TITLE = "Counts: label limit, classes, gaps, labels without points"
VERSION = 2
BOX_LIMIT = 250  # MAX_BOX_COUNT of the task
GRID = (-96.0, 192.0, -48.0, 48.0)  # m, x and y of the grid of the model
CLASSES = ("PassengerCar", "LargeVehicle", "RidableVehicle", "Pedestrian")
RANGES = (0, 50, 100, 150, 200)  # m
POINT_FRAMES = 3
POINT_LIMIT = 460_800  # ALLIANCE_MAX_NUM_LIDAR_POINTS
POINT_REACH = 304.0  # m, |x| and |y| that the loader keeps before it counts
FEW_POINTS = 5
MARGIN = 0.2  # m
GAP_MS = (400.0, 600.0)  # a frame step outside is not the usual 467 ms


def _band(b: Any) -> str:
    d = math.hypot(b.center[0], b.center[1])
    return next((f"{lo}-{hi} m" for lo, hi in pairwise(RANGES) if lo <= d < hi), f"above {RANGES[-1]} m")


def _inside(b: Any) -> bool:
    x, y = b.center[:2]
    return GRID[0] <= x < GRID[1] and GRID[2] <= y < GRID[3]


def _touches(b: Any) -> bool:
    """The box, turned or not, reaches into the grid although its centre can be outside."""
    c, s = abs(math.cos(b.yaw_rad)), abs(math.sin(b.yaw_rad))
    hx, hy = (b.size[0] * c + b.size[1] * s) / 2, (b.size[0] * s + b.size[1] * c) / 2
    x, y = b.center[:2]
    return x + hx > GRID[0] and x - hx < GRID[1] and y + hy > GRID[2] and y - hy < GRID[3]


def lost_at_limit(objects: int, ignores: int, limit: int = BOX_LIMIT) -> tuple[int, int]:
    """How many objects and ignore regions of one frame do not fit (objects are taken first)."""
    return max(0, objects - limit), max(0, ignores - max(0, limit - objects))


def points_in_box(p: np.ndarray, b: Any) -> int:
    d = p - np.array(b.center)
    co, si = math.cos(b.yaw_rad), math.sin(b.yaw_rad)
    along, side = d[:, 0] * co + d[:, 1] * si, -d[:, 0] * si + d[:, 1] * co
    half = np.array(b.size) / 2 + MARGIN
    return int(((np.abs(along) < half[0]) & (np.abs(side) < half[1]) & (np.abs(d[:, 2]) < half[2])).sum())


def measure(reader: Any, key: str) -> dict[str, Any]:
    """One recording. ``{"why": ...}`` when it has no frames."""
    frames = [f for f in reader.frames(key) if f.labelled]
    if not frames:
        return {"why": "no labelled frames"}
    n: Counter[str] = Counter(frames=len(frames))
    classes: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    empty: dict[str, list[int]] = {}  # band -> objects, without points, with few points
    look = set(np.linspace(0, len(frames) - 1, min(POINT_FRAMES, len(frames))).astype(int).tolist())
    most = 0
    for i, f in enumerate(frames):
        every = reader.labels(key, f.index)
        boxes = [b for b in every if _inside(b)]
        edge = Counter(b.kind for b in every if not _inside(b) and _touches(b))
        known = [b for b in boxes if b.kind == "object" and b.label_class in CLASSES]
        ignores = sum(b.kind == "ignore" for b in boxes)
        for b in boxes:
            if b.kind == "object" and b.label_class not in CLASSES:
                unknown[str(b.label_class)] += 1
        for b in known:
            classes[f"{b.label_class}|{_band(b)}"] += 1
        lost, lost_ignores = lost_at_limit(len(known), ignores)
        most = max(most, len(known) + ignores)
        n.update(objects=len(known), ignores=ignores, lost_objects=lost, lost_ignores=lost_ignores, full_frames=int(lost + lost_ignores > 0), edge_objects=edge["object"], edge_ignores=edge["ignore"],
                 without_velocity=sum(b.velocity is None for b in known),
                 frames_without_objects=int(not known), frames_without_pose=int(f.ego is None))
        if i not in look:
            continue
        cloud = reader.points(key, f.index, "lidar")
        n.update(point_frames=1, point_frames_without_lidar=int(cloud is None))
        if cloud is None:
            continue
        p = np.stack([cloud.columns[c] for c in ("x_m", "y_m", "z_m")], 1)
        finite = np.isfinite(p).all(1)
        near = (np.abs(p[:, 1]) < 0.35) & (np.abs(p[:, 0]) < 4.0) & (p[:, 2] > 0.8) & (p[:, 2] < 3.2)  # as in lidar_clock.scan_clock
        kept = finite & (np.abs(p[:, 0]) < POINT_REACH) & (np.abs(p[:, 1]) < POINT_REACH)
        n.update(scans_over_limit=int(kept.sum() > POINT_LIMIT), points=len(p), points_not_finite=int((~finite).sum()), points_near_sensor=int(near.sum()))
        p = p[finite & ~near]
        for b in known:
            row = empty.setdefault(_band(b), [0, 0, 0])
            k = points_in_box(p, b)
            row[0] += 1
            row[1] += k == 0
            row[2] += 0 < k < FEW_POINTS
    moments = [abs(v) for f in frames if (v := f.offsets_ms.get("lidar")) is not None]
    gaps = np.diff([f.frame_time_ns for f in frames]) / 1e6
    n.update(steps=len(gaps), odd_steps=int(((gaps < GAP_MS[0]) | (gaps > GAP_MS[1])).sum()))
    return {"n": dict(n), "most": most, "lidar_ms": [round(float(np.percentile(moments, q)), 1) for q in (50, 95)] if moments else None,
            "step_ms": round(float(np.median(gaps)), 1) if len(gaps) else None, "classes": dict(classes), "unknown": dict(unknown),
            "empty": empty, "issues": sorted({code for code, _ in reader.data_issues(key)})}


def _add(rows: Iterable[dict[str, int]]) -> Counter[str]:
    out: Counter[str] = Counter()
    for r in rows:
        out.update(r)
    return out


def _share(a: int, b: int) -> float | None:
    return round(a / b, 5) if b else None


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in results if "why" not in r]
    out: dict[str, Any] = {"recordings_read": len(results), "not_measurable": dict(Counter(r["why"] for r in results if "why" in r))}
    if not good:
        return out
    n = _add(r["n"] for r in good)
    out["box_limit"] = {"limit": BOX_LIMIT, "frames": n["frames"], "frames_over_limit": n["full_frames"], "share_of_frames": _share(n["full_frames"], n["frames"]),
                        "recordings_over_limit": sum(r["n"]["full_frames"] > 0 for r in good), "objects": n["objects"], "objects_lost": n["lost_objects"],
                        "ignore_regions": n["ignores"], "ignore_regions_lost": n["lost_ignores"], "most_boxes_in_a_frame": max(r["most"] for r in good)}
    out["edge_of_grid"] = {"objects": n["edge_objects"], "ignore_regions": n["edge_ignores"]}
    lidar_ms = [r["lidar_ms"] for r in good if r["lidar_ms"]]
    out["moment"] = {"lidar_from_frame_ms_median": float(np.median([m[0] for m in lidar_ms])) if lidar_ms else None,
                     "lidar_from_frame_ms_95": float(np.median([m[1] for m in lidar_ms])) if lidar_ms else None,
                     "labels_without_velocity": _share(n["without_velocity"], n["objects"])}
    classes, total = _add(r["classes"] for r in good), n["objects"]
    bands = [*(f"{lo}-{hi} m" for lo, hi in pairwise(RANGES)), f"above {RANGES[-1]} m"]
    out["classes"] = {c: {"objects": (k := sum(classes[f"{c}|{b}"] for b in bands)), "share": _share(k, total),
                          "by_distance": {b: classes[f"{c}|{b}"] for b in bands}} for c in CLASSES}
    unknown = _add(r["unknown"] for r in good)
    out["unknown_classes"] = {"objects": sum(unknown.values()), "share": _share(sum(unknown.values()), total + sum(unknown.values())), "names": dict(unknown.most_common(20))}
    out["time"] = {"step_ms_median": float(np.median([r["step_ms"] for r in good if r["step_ms"] is not None] or [math.nan])), "steps": n["steps"],
                   "odd_steps": n["odd_steps"], "share": _share(n["odd_steps"], n["steps"]), "recordings_with_odd_steps": sum(r["n"]["odd_steps"] > 0 for r in good)}
    out["frames"] = {"without_objects": _share(n["frames_without_objects"], n["frames"]), "without_pose": _share(n["frames_without_pose"], n["frames"]),
                     "without_lidar": _share(n["point_frames_without_lidar"], n["point_frames"])}
    out["lidar"] = {"points_near_sensor": _share(n["points_near_sensor"], n["points"]), "points_not_finite": _share(n["points_not_finite"], n["points"]),
                    "scans_over_limit": _share(n["scans_over_limit"], n["point_frames"] - n["point_frames_without_lidar"])}
    out["labels_and_points"] = {b: {"objects": int(s[0]), "no_points": _share(int(s[1]), int(s[0])), f"below_{FEW_POINTS}_points": _share(int(s[2]), int(s[0]))}
                                for b in bands if (s := np.sum([r["empty"].get(b, [0, 0, 0]) for r in good], 0))[0]}
    out["label_problems"] = dict(Counter(code for r in good for code in r["issues"]))
    return out


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """One block per kind of label."""
    kinds = sorted({r.get("labels", "manual") for r in results}, key=lambda k: (k != "manual", k))
    return {k: _summary([r for r in results if r.get("labels", "manual") == k]) for k in kinds}


def _pct(v: float | None, digits: int = 1) -> str:
    return "not known" if v is None else f"{100 * v:.{digits}f}%"


def lines(s: dict[str, Any]) -> list[str]:
    """The summary as a small table for the log."""
    out: list[str] = []
    for kind, b in s.items():
        out.append(f"{kind} labels: {b['recordings_read']} recordings")
        out += [f"  not measurable: {n} x {why}" for why, n in b["not_measurable"].items()]
        if "box_limit" not in b:
            continue
        x = b["box_limit"]
        out += [f"  box limit {x['limit']}: exceeded in {x['frames_over_limit']} of {x['frames']} frames ({_pct(x['share_of_frames'], 2)}), {x['recordings_over_limit']} recordings; "
                f"most in one frame: {x['most_boxes_in_a_frame']}",
                f"    objects lost {x['objects_lost']} of {x['objects']}, ignore regions lost {x['ignore_regions_lost']} of {x['ignore_regions']}",
                f"    dropped at the edge of the grid (centre outside, box reaches in): {b['edge_of_grid']['objects']} objects, {b['edge_of_grid']['ignore_regions']} ignore regions"]
        for c, r in b["classes"].items():
            out.append(f"  {c:<15}{r['objects']:>10} ({_pct(r['share'])})   " + "  ".join(f"{band}: {v}" for band, v in r["by_distance"].items()))
        u, t, f = b["unknown_classes"], b["time"], b["frames"]
        out += [f"  classes the model does not have: {u['objects']} objects ({_pct(u['share'], 2)}) {u['names'] or ''}".rstrip(),
                f"  frame step {t['step_ms_median']} ms; {t['odd_steps']} of {t['steps']} steps differ ({_pct(t['share'], 2)}), in {t['recordings_with_odd_steps']} recordings",
                f"  frames without objects {_pct(f['without_objects'])}, without pose {_pct(f['without_pose'])}, without lidar {_pct(f['without_lidar'])}",
                f"  lidar points close to the sensor (no return, or our own car) {_pct(b['lidar']['points_near_sensor'])}, not finite {_pct(b['lidar']['points_not_finite'])}; "
                f"scans above {POINT_LIMIT} points {_pct(b['lidar']['scans_over_limit'])}",
                f"  lidar sample from the frame time: {b['moment']['lidar_from_frame_ms_median']} ms (median), {b['moment']['lidar_from_frame_ms_95']} ms (95%); "
                f"labels without velocity {_pct(b['moment']['labels_without_velocity'])}"]
        out += [f"  labels {band:<12}{r['objects']:>9}   no points {_pct(r['no_points'])}   1 to {FEW_POINTS - 1} points {_pct(r[f'below_{FEW_POINTS}_points'])}"
                for band, r in b["labels_and_points"].items()]
        if b["label_problems"]:
            out.append(f"  recordings with label problems: {b['label_problems']}")
    return out


def verdict(s: dict[str, Any]) -> str:
    return " | ".join(f"{kind} labels: {_verdict(b)}" for kind, b in s.items()) or "NOTHING READ"


def _verdict(b: dict[str, Any]) -> str:
    """Says what was seen; how much is too much is decided on the page of the check, not here."""
    if "box_limit" not in b:
        return "NOTHING MEASURED."
    x, found = b["box_limit"], []
    if x["objects_lost"]:
        found.append(f"{x['objects_lost']} objects are lost at the limit and trained as background")
    if x["ignore_regions_lost"]:
        found.append(f"{x['ignore_regions_lost']} ignore regions are lost at the limit")
    if b["unknown_classes"]["objects"]:
        found.append(f"{b['unknown_classes']['objects']} objects have a class the model does not have")
    if b["edge_of_grid"]["objects"] or b["edge_of_grid"]["ignore_regions"]:
        found.append(f"{b['edge_of_grid']['objects']} objects and {b['edge_of_grid']['ignore_regions']} ignore regions are dropped at the edge of the grid")
    if b["moment"]["labels_without_velocity"]:
        found.append(f"{_pct(b['moment']['labels_without_velocity'])} of the labels have no velocity, so they teach no speed")
    if b["time"]["odd_steps"]:
        found.append(f"{b['time']['odd_steps']} frame steps are not the usual ones")
    return ("SEEN: " + "; ".join(found) + ".") if found else "NOTHING LOST: no object, ignore region or frame step stands out."

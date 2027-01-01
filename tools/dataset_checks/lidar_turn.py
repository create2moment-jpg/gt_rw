"""Are lidar points, labels and our own position from the same moment? Parked vehicles in turns tell it, in ms, without a model.

Seen in the player: in a sharp turn the points of parked cars lie beside their labels, more with distance, and fit again after the turn. Two measurements on parked
vehicles within 5 to 50 m, both as a time; positive = the first lies where vehicles were before the moment of the second:

1. POINTS AGAINST LABELS: by which angle around our car must the points turn so that they lie in the box? Against our turn rate this is a line, its slope the time.
2. LABELS AGAINST OUR POSE: ``sensor_state.metrics.label_time``.

Together they say who is off: points and labels apart while the labels fit the pose = the lidar; both off by the same time, opposite sign = the labels.
Blind spots, said in the answer: labels drawn on the same points share their error with them (1 is 0); labels placed once in the world with this pose fit it by
construction (2 says "fixed"). Our own driving is part of the pattern, and a constant offset forward is fitted beside it, as in ``turning``.

A box counts only when the points show at least ``SPAN`` of it across the line of sight, the angle is sharp, and no other label is near enough to lend its points.
The lidar sample can be some ms from the frame time; ``stamp`` is the time that is left when every sample is taken at its own stamp.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
from _labels import label_time as LT
from _labels import read
from _labels import turning as T

TITLE = "Lidar, labels and our position in turns"
VERSION = 1
TURN_FRAMES, CALM_FRAMES, PER_FRAME = 9, 3, 8  # frames per recording (reading points is slow), vehicles per frame
MIN_TURN_FRAMES = 3
WIDEST_S, EXTRA_M, GRID_DEG = 0.12, 0.6, 0.05  # the angles that are tried: our turn rate times this, and so many metres at the box more
MIN_POINTS, MAX_POINTS = 20, 400
GROUND_M, MARGIN_M = 0.3, 0.1
SPAN, SHARP_M, INSIDE = 0.7, 0.7, 0.7
LABEL_COLS, POINT_COLS = ("frame", "turn", "distance", "angle", "pattern", "forward", "left"), ("frame", "turn", "distance", "angle", "pattern", "forward", "stamp_ms")


def _grid(b: Any, turn: float) -> np.ndarray:
    """The angles (deg) to try for one box: what ``WIDEST_S`` can turn it by, and ``EXTRA_M`` more, so that the best position is never at the end."""
    steps = math.ceil((abs(turn) * WIDEST_S + math.degrees(EXTRA_M / math.hypot(*b.center[:2]))) / GRID_DEG)
    return np.arange(-steps, steps + 1) * GRID_DEG


def _inside(q: np.ndarray, b: Any, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points x angles: is the turned point in the box, and its place from the centre of the box (x, y)."""
    c, s = np.cos(np.radians(grid)), np.sin(np.radians(grid))
    dx, dy = np.outer(q[:, 0], c) - np.outer(q[:, 1], s) - b.center[0], np.outer(q[:, 0], s) + np.outer(q[:, 1], c) - b.center[1]
    cb, sb = math.cos(b.yaw_rad), math.sin(b.yaw_rad)
    return (np.abs(dx * cb + dy * sb) < b.size[0] / 2 + MARGIN_M) & (np.abs(dy * cb - dx * sb) < b.size[1] / 2 + MARGIN_M), dx, dy


def points_angle(p: np.ndarray, b: Any, turn: float) -> float | None:
    """The angle (deg, left positive) of the points against the box; None when it is not sharp. ``p``: x, y, z of the points around the box."""
    length, width, height = b.size
    x, y, z = b.center
    r, grid = math.hypot(x, y), _grid(b, turn)
    near = (np.hypot(p[:, 0] - x, p[:, 1] - y) < math.hypot(length, width) / 2 + r * math.radians(grid[-1]) + MARGIN_M) & (p[:, 2] > z - height / 2 + GROUND_M) & (p[:, 2] < z + height / 2 + 0.2)
    q = p[near, :2]
    if len(q) < MIN_POINTS:
        return None
    q = q[np.linspace(0, len(q) - 1, min(MAX_POINTS, len(q))).astype(int)]
    inside, dx, dy = _inside(q, b, grid)
    ever = inside.any(1)  # what never comes into the box belongs to something else
    n = inside.sum(0)
    if n.max() < max(MIN_POINTS, INSIDE * ever.sum()):
        return None
    good = np.flatnonzero(n >= 0.98 * n.max())
    lo, hi = int(good[0]), int(good[-1])
    if lo == 0 or hi == len(grid) - 1 or math.radians(grid[hi] - grid[lo]) * r > SHARP_M:
        return None
    mid = (lo + hi) // 2
    side = (-y / r, x / r)  # across the line of sight
    seen = (dx[:, mid] * side[0] + dy[:, mid] * side[1])[inside[:, mid]]
    cb, sb = math.cos(b.yaw_rad), math.sin(b.yaw_rad)
    wide = length * abs(cb * side[0] + sb * side[1]) + width * abs(cb * side[1] - sb * side[0])
    return None if np.ptp(seen) < SPAN * wide else -float(grid[lo] + grid[hi]) / 2


def _alone(b: Any, others: list[Any], turn: float) -> bool:
    """No other label comes into the box at any of the angles: its points cannot be taken for those of this one. Cars parked in a row are fine while the gap is wider than that."""
    grid, edge = _grid(b, turn), np.linspace(-0.5, 0.5, 7)
    ring = np.array([(u, v) for u in edge for v in edge if max(abs(u), abs(v)) == 0.5])
    for o in others:
        if o is b or math.hypot(o.center[0] - b.center[0], o.center[1] - b.center[1]) > (math.hypot(*o.size[:2]) + math.hypot(*b.size[:2])) / 2 + math.hypot(*o.center[:2]) * math.radians(grid[-1]) + MARGIN_M:
            continue
        c, s = math.cos(o.yaw_rad), math.sin(o.yaw_rad)
        u, v = ring[:, 0] * o.size[0], ring[:, 1] * o.size[1]
        if _inside(np.column_stack([o.center[0] + u * c - v * s, o.center[1] + u * s + v * c]), b, grid)[0].any():
            return False
    return True


def _spread(frames: np.ndarray, n: int) -> list[int]:
    return [int(f) for f in frames[np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)]] if len(frames) else []


def measure(reader: Any, key: str) -> dict[str, Any]:
    got = read(reader, key)
    if got is None:
        return {"why": "no labelled frames"}
    a, fr, more, stored = got
    rate = np.nan_to_num(np.abs(fr.turn))
    turning = np.flatnonzero(rate >= T.TURNING)
    if len(turning) < MIN_TURN_FRAMES:
        return {"why": "we do not turn"}
    t, seen = LT.rows(a, more["speed"], more["pose_ms"], more["heading"])
    frames = sorted([*_spread(turning, TURN_FRAMES), *_spread(np.flatnonzero(rate < LT.CALM), CALM_FRAMES)])
    labels: list[list[float]] = []
    points: list[list[float]] = []
    tried = 0
    for f in frames:
        rows = np.flatnonzero(t["frame"] == f)
        rows = rows[np.argsort(t["distance"][rows])][:PER_FRAME]
        labels += [[round(float(t[c][i]), 4) for c in LABEL_COLS] for i in rows]
        if not len(rows) or not np.isfinite(fr.lidar_ms[f]):
            continue
        cloud = reader.points(key, stored[f], "lidar")
        if cloud is None:
            continue
        p = np.stack([cloud.columns[c] for c in ("x_m", "y_m", "z_m")], 1)
        p = p[np.isfinite(p).all(1)]
        boxes = reader.labels(key, stored[f])
        speed = float(np.nanmedian(more["speed"][a.frame == f]))
        for i in rows:
            b = next(b for b in boxes if b.kind == "object" and str(b.track_id) == t["track"][i])
            r, turn = float(t["distance"][i]), float(t["turn"][i])
            if not _alone(b, boxes, turn):
                continue
            tried += 1
            angle = points_angle(p, b, turn)
            if angle is not None:
                forward = math.degrees(-b.center[1] / r**2)
                points.append([f, turn, round(r, 2), round(angle, 3), round(turn + forward * speed, 4), round(forward, 4), round(float(fr.lidar_ms[f]), 2)])
    return {"seen": seen, "rows_labels": labels, "rows_points": points, "tried": tried}


def _columns(good: list[dict[str, Any]], name: str, cols: tuple[str, ...]) -> dict[str, np.ndarray]:
    table = np.array([row for r in good for row in r[name]], dtype=float).reshape(-1, len(cols))
    return {**{c: table[:, i] for i, c in enumerate(cols)}, "recording": np.repeat(np.array([f"{i}" for i in range(len(good))], dtype=str), [len(r[name]) for r in good])}


def _short(t: dict[str, Any]) -> dict[str, Any]:
    """Without the names of single recordings: the report leaves the machine."""
    return {**t, "by_recording": {k: v for k, v in t["by_recording"].items() if k != "worst"}}


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in results if "why" not in r]
    out: dict[str, Any] = {"recordings_read": len(results), "recordings_with_turns": len(good), "not_measurable": dict(Counter(r["why"] for r in results if "why" in r))}
    if not good:
        return out
    lab, pts = _columns(good, "rows_labels", LABEL_COLS), _columns(good, "rows_points", POINT_COLS)
    seen = {k: sum(r["seen"][k] for r in good) for k in ("tracks", "parked")}
    fixed = [r["seen"]["fixed"] for r in good if r["seen"]["parked"]]
    own = {**pts, "angle": pts["angle"] + pts["stamp_ms"] / 1000.0 * pts["pattern"]}
    return {**out, "vehicles_tried": sum(r["tried"] for r in good), "vehicles_used": int(pts["turn"].size), "points_against_labels": _short(LT.time_of(pts, ("forward",))), "at_own_stamp": LT.time_of(own, ("forward",))["time"],
            "labels_against_pose": _short(LT.measure(lab, {**seen, "fixed": int(bool(fixed) and 2 * sum(fixed) > len(fixed))}))}


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = sorted({r.get("labels", "manual") for r in results}, key=lambda k: (k != "manual", k))
    return {k: _summary([r for r in results if r.get("labels", "manual") == k]) for k in kinds}


def _ms(g: dict[str, Any]) -> str:
    return "not measured" if g["ms"] is None else f"{g['ms']:+.0f} ms" + (f" ({g['interval'][0]:+.0f} to {g['interval'][1]:+.0f})" if g["interval"] else "")


def lines(s: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for kind, b in s.items():
        out.append(f"{kind} labels: {b['recordings_read']} recordings, we turn in {b['recordings_with_turns']}")
        out += [f"  not measurable: {n} x {why}" for why, n in b["not_measurable"].items()]
        if "points_against_labels" not in b:
            continue
        out.append(f"  parked vehicles with sharp points: {b['vehicles_used']} of {b['vehicles_tried']}")
        for text, name in (("points against labels", "points_against_labels"), ("labels against our pose", "labels_against_pose")):
            x = b[name]
            each = x["by_recording"]
            out.append(f"  {text:<25}{_ms(x['time']):<28} near {_ms(x['near'])}, far {_ms(x['far'])}; off on their own: {each['off']} of {each['measured']} recordings" + ("; placed with this pose, so nothing to measure" if x["verdict"] == "fixed" else ""))
        out.append(f"  points at their own stamp: {_ms(b['at_own_stamp'])}")
    return out


def verdict(s: dict[str, Any]) -> str:
    return " | ".join(f"{kind} labels: {_verdict(b)}" for kind, b in s.items()) or "NOTHING READ"


def _verdict(b: dict[str, Any]) -> str:
    if "points_against_labels" not in b:
        return f"TOO FEW: we turn in {b['recordings_with_turns']} recordings, {T.MIN_RECORDINGS} are needed."
    p, lab = b["points_against_labels"], b["labels_against_pose"]
    if p["verdict"] == "too_few":
        return f"TOO FEW: {p['time']['turning_recordings']} recordings with turns and sharp points, {T.MIN_RECORDINGS} are needed."
    if p["verdict"] == "time_error":
        ms, how = abs(p["time"]["ms"]), "older" if p["time"]["ms"] > 0 else "newer"
        text = f"TIME ERROR: the points are {ms:.0f} ms {how} than the labels"
        if lab["verdict"] == "none":
            return f"{text}; the labels fit our pose, so it is the LIDAR TIME."
        if lab["verdict"] == "time_error" and abs(lab["time"]["ms"] + p["time"]["ms"]) < max(T.HARMLESS_MS, 0.4 * ms):
            return f"{text}; the labels are off against our pose by the same time, so it is the LABELS."
        return f"{text}; our pose cannot say which of them is off."
    if p["verdict"] == "some_recordings":
        return f"IN SOME RECORDINGS: {p['by_recording']['off']} of {p['by_recording']['measured']} are off on their own, no common time."
    if p["verdict"] == "none":
        return "NO TIME ERROR between points and labels" + ("; but the labels are off against our pose: both may share the error." if lab["verdict"] == "time_error" else ".")
    return "NOT CLEAR: the range is too wide; use more recordings."

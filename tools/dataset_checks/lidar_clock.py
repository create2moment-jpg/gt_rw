"""Measure WHEN the points of a stored lidar scan were taken, and whether labels follow it (GT at full power, first check).

A scan takes about 100 ms. The stored file has one time for the whole scan, and only the motion of our own car is corrected.
A moving object is therefore stored where it was when the beam hit it, not where it was at the frame time. This tool measures

1. the CLOCK: "no return" points lie at the sensor origin, shifted by the correction for our own motion. Their place shows the time
   of every part of the scan. ``start jumps``: by how many ms the scan start moves from frame to frame;
2. the OBJECTS: for labelled moving objects, how far points and label follow that time (points are measured inside the label box). Factor 1 = follows fully,
   0 = not at all. Points near 1 and labels near 0 mean: points and label of a moving object do not belong to the same moment.
3. the IMPACT, calculated as speed x time and valid only as far as the points follow (factor near 1): the distance between points and label of
   moving objects (``offset``) and how much it changes from one frame to the next (``change``), as shares above some limits.

Started by ``run.py`` in this folder (one recording at a time, no GPU, no torch, no detector).
Recordings without "no return" points, or with our car standing still, are counted as "not measurable", never as "no shift".
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import pairwise
from typing import Any

import numpy as np

TITLE = "Lidar point time against labels of moving objects"
VERSION = 2
MIN_EGO_SPEED = 3.0  # m/s: below it the correction for our own motion is too small to read a time from
MIN_ORIGIN_POINTS = 200
MIN_OBJECT_SPEED = 4.0  # m/s
MIN_OBJECT_POINTS = 40
MIN_FRAMES = 6
LIMITS_M = (0.3, 0.5, 1.0, 2.0)
SPEEDS = (4, 10, 20, 30, 80)  # m/s
RANGES = (0, 50, 100, 150, 250)  # m
WIDEST = 6.0  # m: 40 m/s x 0.15 s, the largest shift that can happen


def scan_clock(x: np.ndarray, y: np.ndarray, z: np.ndarray, speed: float) -> tuple[float, float] | None:
    """``(place of the sensor origin at the scan start in m, duration of the scan in s)`` from the "no return" points, or None."""
    if speed < MIN_EGO_SPEED or len(x) == 0:
        return None
    near = (np.abs(y) < 0.35) & (np.abs(x) < 4.0) & (z > 0.8) & (z < 3.2)
    if near.sum() < MIN_ORIGIN_POINTS:
        return None
    near &= np.abs(z - np.median(z[near])) < 0.1
    if near.sum() < MIN_ORIGIN_POINTS:
        return None
    part = np.flatnonzero(near) / len(x)  # the file keeps the firing order, so the place in the file is the time in the scan
    if part.max() - part.min() < 0.8:
        return None  # only a piece of the scan: these are returns from our own car, not "no return" points
    slope, start = np.polyfit(part, x[near], 1)
    if np.std(x[near] - (slope * part + start)) > 0.05:
        return None
    return float(start), float(slope / speed)


def start_times(starts: np.ndarray, speeds: np.ndarray) -> tuple[np.ndarray, float | None]:
    """Scan start per frame in s relative to the mean of the recording, and that mean relative to the frame time (None = not known).

    The place of the sensor is found from the change of speed; with constant speed only the jumps are known. Assumes frames 14 images apart at 30 Hz: then the scan phase
    repeats every 3 frames (466.7 ms = 4 2/3 turns)."""
    known = float(np.ptp(speeds)) > 1.0 and len(starts) >= MIN_FRAMES
    if known:  # sensor place: the value that makes the times of equal scan phases agree at every speed
        grid = np.linspace(-1.0, 4.0, 1001)
        spread = [np.std(((starts - g) / speeds)[3:] - ((starts - g) / speeds)[:-3]) for g in grid]
        place = float(grid[int(np.argmin(spread))])
    else:
        place = float(np.median(starts))
    t = (starts - place) / speeds
    return np.asarray(t - t.mean()), float(t.mean()) if known else None


def scan_order(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Azimuth in rad where the scan starts, and the direction of rotation (+1 = to the left), from the order in the file."""
    far = np.hypot(x, y) > 5.0
    az = np.arctan2(y[far], x[far])
    n = max(20, len(az) // 200)
    start = math.atan2(float(np.median(np.sin(az[:n]))), float(np.median(np.cos(az[:n]))))
    later = az[len(az) // 10 : len(az) // 10 + n]
    turn = (float(np.median(np.unwrap(later))) - start + math.pi) % (2 * math.pi) - math.pi
    return start, 1 if turn > 0 else -1


def follow(shift: np.ndarray, expected: np.ndarray, t: np.ndarray, degree: int) -> tuple[float, float]:
    """Sums for the factor by which ``shift`` follows ``expected`` after a smooth motion (polynomial in t) is taken out of both."""
    a = np.vander(t - t.mean(), degree + 1)
    s = shift - a @ np.linalg.lstsq(a, shift, rcond=None)[0]
    e = expected - a @ np.linalg.lstsq(a, expected, rcond=None)[0]
    return float(s @ e), float(e @ e)


def _faces(lx: np.ndarray, half: float, expected: float) -> tuple[float, float]:
    """Rear and front end of the points along the object. The window holds both answers (no shift, full shift), so it favours neither."""
    m = (lx > min(0.0, expected) - half - 0.6) & (lx < max(0.0, expected) + half + 0.6)
    if m.sum() < MIN_OBJECT_POINTS:
        return math.nan, math.nan
    rear, front = np.percentile(lx[m], [2, 98])
    return float(rear), float(front)


def _count(boxes: list[list[float | None]]) -> dict[str, dict[str, list[int]]]:
    """Per speed and distance band: how many boxes, and how many of them above each limit (first number = boxes)."""
    out: dict[str, dict[str, list[int]]] = {}
    for speed, dist, offset, change in boxes:
        assert speed is not None and dist is not None
        for band in ("all", *(f"{lo}-{hi} {unit}" for v, unit, edges in ((speed, "m/s", SPEEDS), (dist, "m", RANGES))
                              for lo, hi in pairwise(edges) if lo <= v < hi)):
            for name, value in (("offset", offset), ("change", change)):
                if value is not None:
                    c = out.setdefault(band, {}).setdefault(name, [0] * (1 + len(LIMITS_M)))
                    c[0] += 1
                    for k, limit in enumerate(LIMITS_M):
                        c[k + 1] += int(value > limit)
    return out


def measure(reader: Any, key: str) -> dict[str, Any]:
    """One recording. ``{"why": ...}`` when it cannot be measured."""
    frames = reader.frames(key)
    rows: list[tuple[float, float, float, float]] = []
    tracks: dict[Any, list[tuple[Any, ...]]] = {}
    for f in frames:
        ego = f.ego
        cloud = reader.points(key, f.index, "lidar") if ego is not None else None
        if ego is None or cloud is None:
            continue
        x, y, z = (cloud.columns[c] for c in ("x_m", "y_m", "z_m"))
        clock = scan_clock(x, y, z, ego.speed_m_s)
        if clock is None:
            continue
        ok = np.isfinite(x) & (np.hypot(x, y) > 5.0)
        p, (az0, turn) = np.stack([x[ok], y[ok], z[ok]], 1), scan_order(x, y)
        n = len(rows)
        rows.append((f.frame_time_ns / 1e9, clock[0], clock[1], ego.speed_m_s))
        for b in reader.labels(key, f.index):
            if b.kind != "object" or b.track_id is None:
                continue
            c, half = np.array(b.center), np.array(b.size) / 2
            co, si = math.cos(b.yaw_rad), math.sin(b.yaw_rad)
            d = p - c
            lx, ly = d[:, 0] * co + d[:, 1] * si, -d[:, 0] * si + d[:, 1] * co
            m = (np.abs(lx) < half[0] + WIDEST) & (np.abs(ly) < half[1] + 0.2) & (np.abs(d[:, 2]) < half[2] - 0.25)
            part = ((math.atan2(c[1], c[0]) - az0) * turn % (2 * math.pi)) / (2 * math.pi)
            world = ego.rotation @ c + ego.translation
            head = ego.rotation @ np.array([co, si, 0.0])
            tracks.setdefault(b.track_id, []).append((n, world[:2], head[:2], part, lx[m], half[0], float(np.hypot(c[0], c[1]))))
    if len(rows) < MIN_FRAMES:
        moving = sum(f.ego is not None and f.ego.speed_m_s >= MIN_EGO_SPEED for f in frames)
        return {"why": "our car stands or is slow" if moving < MIN_FRAMES else "no 'no return' points in the file"}
    a = np.array(rows)
    t, turn_s = a[:, 0] - a[0, 0], float(np.median(a[:, 2]))
    start, middle = start_times(a[:, 1], a[:, 3])
    sums = {"points": [0.0, 0.0, 0], "labels": [0.0, 0.0, 0]}
    boxes: list[list[float | None]] = []  # per box of a moving object: speed, distance, offset, change since the frame before
    seen = sum(len(o) for o in tracks.values())
    for obs in tracks.values():
        if len(obs) < 3:
            continue
        i = np.array([o[0] for o in obs])
        way = obs[-1][1] - obs[0][1]
        speed = float(np.linalg.norm(way)) / max(t[i[-1]] - t[i[0]], 1e-6)
        if speed < MIN_OBJECT_SPEED:
            continue
        along = np.array([o[1] for o in obs]) @ (way / np.linalg.norm(way))
        sign = float(np.sign(np.mean([o[2] for o in obs], 0) @ way))
        tau = start[i] + np.array([o[3] for o in obs]) * turn_s
        for n, (o, k) in enumerate(zip(obs, tau, strict=True)):
            change = abs(speed * float(k - tau[n - 1])) if n and i[n] == i[n - 1] + 1 else None
            boxes.append([speed, o[6], None if middle is None else abs(speed * float(k + middle)), change])
        if len(obs) >= MIN_FRAMES + 2:
            # the label place itself: a cubic for the real motion, the rest is compared with speed x time
            n1, n2 = follow(along, speed * tau, t[i], 3)
            sums["labels"][0] += n1
            sums["labels"][1] += n2
            sums["labels"][2] += 1
        faces = np.array([_faces(o[4], o[5], sign * speed * k) for o, k in zip(obs, tau, strict=True)])
        for v in faces.T:  # rear and front face of the points, measured in the label box
            ok = np.isfinite(v)
            if ok.sum() >= MIN_FRAMES:
                n1, n2 = follow(v[ok], sign * speed * tau[ok], t[i][ok], 1)
                sums["points"][0] += n1
                sums["points"][1] += n2
                sums["points"][2] += 1
    return {"scans": len(rows), "moving": len(boxes), "turn_ms": round(turn_s * 1e3, 1), "start_ms": [round(float(v) * 1e3, 1) for v in start],
            "start_known": middle is not None, "sums": sums, "boxes": seen, "impact": _count(boxes)}


def _summary(results: list[dict[str, Any]], draws: int = 1000) -> dict[str, Any]:
    good = [r for r in results if "why" not in r]
    out: dict[str, Any] = {"recordings_read": len(results), "clock_measured": len(good),
                           "not_measurable": dict(Counter(r["why"] for r in results if "why" in r))}
    if not good:
        return out
    out["turn_ms_median"] = float(np.median([r["turn_ms"] for r in good]))
    out["start_jump_ms_median"] = round(float(np.median(np.abs(np.concatenate([np.diff(r["start_ms"]) for r in good])))), 1)
    rng = np.random.default_rng(0)
    for kind in ("points", "labels"):
        s = np.array([r["sums"][kind] for r in good], float)
        entry: dict[str, Any] = {"tracks_or_faces": int(s[:, 2].sum()), "recordings": int((s[:, 2] > 0).sum())}
        if s[:, 1].sum() > 0:
            entry["factor"] = round(float(s[:, 0].sum() / s[:, 1].sum()), 2)
            if entry["recordings"] >= 10:  # an interval by recording needs enough recordings
                pick = rng.integers(0, len(s), (draws, len(s)))
                den = s[pick, 1].sum(1)
                q = np.percentile(s[pick, 0].sum(1)[den > 0] / den[den > 0], [2.5, 97.5])
                entry["interval_95"] = [round(float(v), 2) for v in q]
        out[kind] = entry
    total: dict[str, dict[str, np.ndarray]] = {}
    for r in good:
        for band, d in r["impact"].items():
            for name, c in d.items():
                total.setdefault(band, {})[name] = total.get(band, {}).get(name, np.zeros(len(c), int)) + np.array(c)
    everything = sum(r["boxes"] for r in good)
    out["moving_share_of_boxes"] = round(sum(r["moving"] for r in good) / everything, 3) if everything else None
    order = ["all", *(f"{lo}-{hi} m/s" for lo, hi in pairwise(SPEEDS)), *(f"{lo}-{hi} m" for lo, hi in pairwise(RANGES))]
    out["impact"] = {band: {name: {"boxes": int(c[0]), **{f"above_{m}_m": round(float(c[k + 1] / c[0]), 3) for k, m in enumerate(LIMITS_M)}}
                            for name, c in total[band].items()} for band in order if band in total}
    return out


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """One block per kind of label: automatic labels come from a model that saw the shifted points, manual ones do not."""
    kinds = sorted({r.get("labels", "manual") for r in results}, key=lambda k: (k != "manual", k))
    return {k: _summary([r for r in results if r.get("labels", "manual") == k]) for k in kinds}


def lines(s: dict[str, Any]) -> list[str]:
    """The summary as a small table for the log."""
    out: list[str] = []
    for kind, b in s.items():
        out.append(f"{kind} labels: clock measured in {b['clock_measured']} of {b['recordings_read']} recordings")
        out += [f"  not measurable: {n} x {why}" for why, n in b["not_measurable"].items()]
        if not b["clock_measured"]:
            continue
        out.append(f"  scan start jumps by {b['start_jump_ms_median']} ms from frame to frame (median); one turn {b['turn_ms_median']} ms")
        for name in ("points", "labels"):
            e = b[name]
            if "factor" in e:
                out.append(f"  {name} follow the firing time: {e['factor']} (0 = not at all, 1 = fully; 95% interval {e.get('interval_95', 'needs 10 recordings')})")
        if b["impact"]:
            out.append(f"  moving objects: {100 * b['moving_share_of_boxes']:.0f}% of all labelled boxes")
            out.append(f"  {'band':<12}{'boxes':>9}   offset above 0.5 / 1 / 2 m    change between frames above 0.5 / 1 / 2 m")
        for band, d in b["impact"].items():
            cells = ["   ".join(f"{100 * d[n][f'above_{m}_m']:>3.0f}%" for m in LIMITS_M[1:]) if n in d else "not known" for n in ("offset", "change")]
            out.append(f"  {band:<12}{d.get('offset', d.get('change'))['boxes']:>9}   {cells[0]:<28}  {cells[1]}")
    return out


def verdict(s: dict[str, Any]) -> str:
    return " | ".join(f"{kind} labels: {_verdict(block)}" for kind, block in s.items()) or "NOTHING READ"


def _verdict(s: dict[str, Any]) -> str:
    p, lab = s.get("points", {}), s.get("labels", {})
    if "interval_95" not in p or "interval_95" not in lab:
        return f"TOO FEW: clock measured in {s['clock_measured']} of {s['recordings_read']} recordings; at least 10 with moving labelled objects are needed."
    if lab["interval_95"][0] > 0.5:  # first: then the points stay still inside the label box and their factor is near 0
        return "LABELS FOLLOW THE POINTS: both belong to the firing time, not to the frame time."
    if p["interval_95"][0] > 0.5 and lab["interval_95"][1] < 0.5:
        return "TIME ERROR CONFIRMED: points of moving objects follow the firing time, the labels do not."
    if p["interval_95"][1] < 0.5 and lab["interval_95"][1] < 0.5:
        return "NO TIME ERROR IN THE POINTS: moving objects are already corrected."
    return "NOT CLEAR: the intervals do not separate the cases; use more recordings."

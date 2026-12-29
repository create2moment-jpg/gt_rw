"""Measure WHEN the points of a stored lidar scan were taken, and whether labels follow it (GT at full power, first check).

A scan takes about 100 ms. The stored file has one time for the whole scan, and only the motion of our own car is corrected.
A moving object is therefore stored where it was when the beam hit it, not where it was at the frame time. This tool measures

1. the CLOCK: "no return" points lie at the sensor origin, shifted by the correction for our own motion. Their place shows the time
   of every part of the scan. ``start jumps``: by how many ms the scan start moves from frame to frame;
2. the OBJECTS: for labelled moving objects, how far points and label follow that time (points are measured inside the label box). Factor 1 = follows fully,
   0 = not at all. Points near 1 and labels near 0 mean: points and label of a moving object do not belong to the same moment.

Reads only, writes one JSON file without names or paths. No GPU, no torch, no detector::

    python tools/gt_full_power/lidar_clock.py --data <dataset root> --split train --max-recordings 50 --out clock.json

Recordings without "no return" points, or with our car standing still, are counted as "not measurable", never as "no shift".
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MIN_EGO_SPEED = 3.0  # m/s: below it the correction for our own motion is too small to read a time from
MIN_ORIGIN_POINTS = 200
MIN_OBJECT_SPEED = 4.0  # m/s
MIN_OBJECT_POINTS = 40
MIN_FRAMES = 6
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


def start_times(starts: np.ndarray, speeds: np.ndarray) -> np.ndarray:
    """Scan start per frame in s relative to the mean of the recording. The place of the sensor is found from the change of speed;
    with constant speed only the jumps are known, which is all that is used. Assumes frames 14 images apart at 30 Hz: then the scan phase
    repeats every 3 frames (466.7 ms = 4 2/3 turns)."""
    if np.ptp(speeds) > 1.0:
        jumps = np.diff(starts)  # sensor place: the value that makes the times of equal scan phases agree at every speed
        grid = np.linspace(-1.0, 4.0, 501)
        spread = [np.std(((starts - g) / speeds)[3:] - ((starts - g) / speeds)[:-3]) for g in grid] if len(jumps) >= 5 else [0.0]
        place = float(grid[int(np.argmin(spread))]) if len(spread) > 1 else float(np.median(starts))
    else:
        place = float(np.median(starts))
    t = (starts - place) / speeds
    return np.asarray(t - t.mean())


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
            tracks.setdefault(b.track_id, []).append((n, world[:2], head[:2], part, lx[m], half[0]))
    if len(rows) < MIN_FRAMES:
        moving = sum(f.ego is not None and f.ego.speed_m_s >= MIN_EGO_SPEED for f in frames)
        return {"why": "our car stands or is slow" if moving < MIN_FRAMES else "no 'no return' points in the file"}
    a = np.array(rows)
    t, turn_s = a[:, 0] - a[0, 0], float(np.median(a[:, 2]))
    start = start_times(a[:, 1], a[:, 3])
    sums = {"points": [0.0, 0.0, 0], "labels": [0.0, 0.0, 0]}
    offsets: list[float] = []
    for obs in tracks.values():
        if len(obs) < MIN_FRAMES:
            continue
        i = np.array([o[0] for o in obs])
        way = obs[-1][1] - obs[0][1]
        speed = float(np.linalg.norm(way)) / max(t[i[-1]] - t[i[0]], 1e-6)
        if speed < MIN_OBJECT_SPEED:
            continue
        along = np.array([o[1] for o in obs]) @ (way / np.linalg.norm(way))
        sign = float(np.sign(np.mean([o[2] for o in obs], 0) @ way))
        tau = start[i] + np.array([o[3] for o in obs]) * turn_s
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
        offsets.append(speed * float(np.ptp(tau)))
    return {"scans": len(rows), "turn_ms": round(turn_s * 1e3, 1), "start_ms": [round(float(v) * 1e3, 1) for v in start],
            "sums": sums, "largest_change_m": round(max(offsets), 2) if offsets else None}


def summary(results: list[dict[str, Any]], draws: int = 1000) -> dict[str, Any]:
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
    return out


def verdict(s: dict[str, Any]) -> str:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset root (the folder that holds the dataset, as for the scene facts)")
    ap.add_argument("--split", default="train", choices=["train", "val"], help="never test: this check may lead to design choices")
    ap.add_argument("--labels", default="manual", choices=["manual", "auto", "all"])
    ap.add_argument("--max-recordings", type=int, default=50)
    ap.add_argument("--dataset-name", default="")
    ap.add_argument("--lake-dir", default="")
    ap.add_argument("--path-map", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for src in ("sensor_state", "sensor_state_loomy"):
        sys.path.insert(0, str(ROOT / "modules" / src / "src"))
    from sensor_state.core.spec import LinkConfig
    from sensor_state_loomy.reader import LoomyReader

    reader = LoomyReader(a.data, a.split, LinkConfig(), dataset_name=a.dataset_name, lake_dir=a.lake_dir, path_map=a.path_map)
    keys = [r.recording_key for r in reader.recordings() if a.labels == "all" or r.label_kind == a.labels]
    if not keys:
        print(f"No recordings with {a.labels} labels in split {a.split}. Try --labels all.")
        return 2
    if len(keys) > a.max_recordings:  # spread over the whole list instead of the first ones
        keys = [keys[i] for i in np.linspace(0, len(keys) - 1, a.max_recordings).astype(int)]
    results: list[dict[str, Any]] = []
    failed: Counter[str] = Counter()
    for n, key in enumerate(keys, 1):
        try:
            results.append(measure(reader, key))
        except (OSError, ValueError, KeyError) as e:
            failed[type(e).__name__] += 1
        print(f"{n} of {len(keys)} recordings read, clock measured in {sum('why' not in r for r in results)}", flush=True)
    s = summary(results)
    s["failed_to_read"] = dict(failed)
    s["verdict"] = verdict(s)
    detail = [{k: v for k, v in r.items() if k != "sums"} for r in results]
    Path(a.out).write_text(json.dumps({"summary": s, "recordings": detail}, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    return 0 if results else 2


if __name__ == "__main__":
    raise SystemExit(main())

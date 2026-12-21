"""One sequence of two runs: everything the report needs, as small JSON-able counts (no frame is kept).

The TP / FN status of a GT box comes from ``analysis.match_cached`` (the matching ``analyze_frame`` and every other tab use), with
the same distance and score threshold for both runs. Only frames both runs have are used; the GT of the two runs must be the
same, frame by frame (class, ignore flag, centre), otherwise the unit reports ``gt_mismatch`` and the report is refused.

Speed of a GT object: the label's stored velocity; a label without one (real manual labels) gets the speed from finite differences
of the track's centres in the world frame (``ego_pose``) over the timestamps (frame ``timestamp_ns``, else the manifest's); without
a pose, timestamps or track id it is ``unknown`` (a relative speed in the ego frame would call every static object moving).
"""
from __future__ import annotations

import math
from typing import Any

from .. import fov as FOV
from ..analysis import match_cached
from ..geometry import transform_point
from ..matching import FP, TP

GT_TOL_M = 0.01
UNKNOWN = "unknown"
MOVING, STATIC = "moving", "static"
PRIORITY_PED, PRIORITY_VEH, OTHER = "moving pedestrian", "stopped in-lane vehicle", "other"
# Default of the ``negative_effects.vehicle_classes`` setting (exact lower-cased class names of the "stopped in-lane vehicle" group).
DEFAULT_VEHICLES = ("car", "truck", "bus", "van", "trailer", "vehicle", "suv", "lorry")
VEHICLES = frozenset(DEFAULT_VEHICLES)
WINDOW_S = 1.0              # derived speed: positions about this far apart in time, medians of such differences
MIN_WINDOW_S, MAX_WINDOW_S = 0.5, 2.0


def range_label(edges: list[float], i: int) -> str:
    lo = edges[i]
    if i + 1 >= len(edges):
        return f"{lo:g}+"
    return f"{lo:g}-{edges[i + 1]:g}"


def range_bin(edges: list[float], r: float) -> int:
    k = 0
    for i, e in enumerate(edges):
        if r >= e:
            k = i
    return k


def sector_name(mode: str, ranges: dict[str, tuple[float, float]], x: float, y: float) -> str:
    if mode == "none":
        return "all"
    az = FOV.azimuth_deg(x, y)
    if mode == "quadrant":
        if abs(az) <= 45.0:
            return "front"
        if abs(az) >= 135.0:
            return "rear"
        return "left" if az > 0 else "right"
    return FOV.sector_of(az, ranges) if ranges else "all"


def motion_label(speed: float | None, thr: float) -> str:
    if speed is None:
        return UNKNOWN
    return MOVING if speed >= thr else STATIC


def group_of(cname: str, lane: bool, speed: float | None, thr: float, vehicles: frozenset[str] | None = None) -> str:
    """Priority group of a GT track: moving pedestrian, stopped in-lane vehicle (class in ``vehicles``, default VEHICLES), else other."""
    if speed is None:
        return OTHER
    low = cname.lower()
    if "ped" in low and speed >= thr:
        return PRIORITY_PED
    if low in (VEHICLES if vehicles is None else vehicles) and lane and speed < thr:
        return PRIORITY_VEH
    return OTHER


def gt_mismatch(ga: list[dict], gb: list[dict]) -> str | None:
    if len(ga) != len(gb):
        return f"{len(ga)} GT boxes in A, {len(gb)} in B"
    for i, (p, q) in enumerate(zip(ga, gb, strict=True)):
        if p["cls"] != q["cls"] or bool(p.get("ignore")) != bool(q.get("ignore")):
            return f"GT box {i} differs in class or ignore flag"
        if abs(p["center"][0] - q["center"][0]) > GT_TOL_M or abs(p["center"][1] - q["center"][1]) > GT_TOL_M:
            return f"GT box {i} differs in position"
    return None


def _ts(fr: dict, manifest_ts: dict[int, int], index: int) -> int | None:
    v = fr.get("timestamp_ns")
    if isinstance(v, int) and not isinstance(v, bool):
        return v
    return manifest_ts.get(index)


def _is_identity(p: list) -> bool:
    return all(abs(float(p[i][j]) - (1.0 if i == j else 0.0)) < 1e-9 for i in range(3) for j in range(4))


def _pose(fr: dict) -> list | None:
    p = fr.get("ego_pose")
    try:
        if isinstance(p, list) and len(p) >= 3 and all(len(r) == 4 for r in p[:3]) and all(math.isfinite(float(v)) for r in p[:3] for v in r):
            return p
    except (TypeError, ValueError):
        return None
    return None


def derive_speeds(rows: list[tuple], ks: list[int], out: list[float | None]) -> None:
    """Fill ``out[k]`` (k in ``ks``, rows of ONE track in frame order). Label jitter must not read as motion, so the speed is the
    median of differences over about ``WINDOW_S`` of the world positions (pairs 0.5 to 2 s apart whose span touches the row's time
    +- half a window); a track shorter than half a second stays unknown."""
    pts = [(rows[k][9] / 1e9, rows[k][7], rows[k][8]) for k in ks if rows[k][7] is not None and rows[k][9] is not None]
    pair: list[tuple[float, float, float]] = []                    # (t0, t1, speed)
    for i, (t0, x0, y0) in enumerate(pts):
        far = None
        for t1, x1, y1 in pts[i + 1:]:
            if t1 - t0 > MAX_WINDOW_S:
                break
            far = (t1, x1, y1)
            if t1 - t0 >= WINDOW_S:
                break
        if far is not None and far[0] - t0 >= MIN_WINDOW_S:
            pair.append((t0, far[0], math.hypot(far[1] - x0, far[2] - y0) / (far[0] - t0)))
    for k in ks:
        t = rows[k][9]
        if t is None or rows[k][7] is None:
            continue
        near = sorted(v for t0, t1, v in pair if t0 - 0.5 * WINDOW_S <= t / 1e9 <= t1 + 0.5 * WINDOW_S)
        if near:
            out[k] = near[len(near) // 2] if len(near) % 2 else 0.5 * (near[len(near) // 2 - 1] + near[len(near) // 2])


def _percentile80(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[int(0.8 * (len(s) - 1))]


# row layout: 0 pos, 1 frame, 2 gt id, 3 cls, 4 track, 5 x, 6 y, 7 world x, 8 world y, 9 ts, 10 stored speed, 11 a_tp, 12 b_tp


def scan_sequence(ra: Any, rb: Any, seq: str, cfg: dict) -> dict:
    """The unit of one common sequence (see the module docstring); ``cfg`` is :func:`job.unit_config`."""
    from ..guard import pace
    fa_idx, fb_idx = set(ra.seq_frames[seq]), set(rb.seq_frames[seq])
    frames = sorted(fa_idx & fb_idx)
    edges, thr, classes = cfg["range_bins"], cfg["moving_speed_mps"], cfg["classes"]
    veh = frozenset(cfg["vehicle_classes"]) if "vehicle_classes" in cfg else VEHICLES
    dist, score, cap, cap_m = cfg["dist_thr"], cfg["score_thr"], int(cfg["max_list"]), float(cfg["control_max_range_m"])
    manifest_ts: dict[int, int] = {}
    for s in ra.manifest.get("sequences", []):
        if s.get("id") == seq:
            manifest_ts = {int(f["index"]): int(f["timestamp_ns"]) for f in s.get("frames", []) if isinstance(f.get("timestamp_ns"), int)}
    rows: list[tuple] = []
    all_identity = True                  # a sequence whose poses are all identity has no pose (a placeholder, not a measurement)
    fp: dict[int, list[int]] = {}
    mismatch: dict | None = None
    for pos, i in enumerate(frames):
        if pos % 25 == 0:
            pace(frames=f"negative effects {seq} {pos}/{len(frames)}")
        fa, fb = ra.frame(seq, i), rb.frame(seq, i)
        if mismatch is None and (why := gt_mismatch(fa["gt"], fb["gt"])):
            mismatch = {"frame": i, "why": why}
        if mismatch is not None:
            continue
        ma, mb = match_cached(ra, seq, i, dist, score), match_cached(rb, seq, i, dist, score)
        ts, pose = _ts(fa, manifest_ts, i), _pose(fa)
        if pose is not None and not _is_identity(pose):
            all_identity = False
        for gi, g in enumerate(fa["gt"]):
            if g.get("ignore"):
                continue
            x, y = float(g["center"][0]), float(g["center"][1])
            wx = wy = None
            if pose is not None:
                wx, wy, _wz = transform_point(pose, (x, y, float(g["center"][2]) if len(g["center"]) > 2 else 0.0))
            v = g.get("velocity") or [0.0, 0.0]
            stored = math.hypot(float(v[0]), float(v[1])) if g.get("velocity_known") is not False else None
            rows.append((pos, i, g["id"], g["cls"], int(g.get("track_id", -1)), x, y, wx, wy, ts, stored,
                         ma.gt_status[gi] == TP, mb.gt_status[gi] == TP))
        for side, m, fr in ((1, ma, fa), (2, mb, fb)):
            for di, st in enumerate(m.det_status):
                if st == FP:
                    fp.setdefault(fr["detections"][di]["cls"], [0, 0, 0])[side] += 1
    if all_identity:
        rows = [(*r[:7], None, None, *r[9:]) for r in rows]
    speed: list[float | None] = [r[10] for r in rows]
    source = ["stored" if r[10] is not None else UNKNOWN for r in rows]
    by_track: dict[int, list[int]] = {}
    for k, r in enumerate(rows):
        if r[4] >= 0:
            by_track.setdefault(r[4], []).append(k)
    for ks in by_track.values():
        need = [k for k in ks if rows[k][10] is None]
        if need:
            derive_speeds(rows, ks, speed)
            for k in ks:                      # keep the label's own velocity where it has one
                if rows[k][10] is not None:
                    speed[k] = rows[k][10]
            for k in need:
                if speed[k] is not None:
                    source[k] = "derived"
    tracks: dict[int, dict[str, Any]] = {}
    for tid, ks in by_track.items():
        r0 = rows[ks[0]]
        known = [v for v in (speed[k] for k in ks) if v is not None]
        p80 = _percentile80(known)
        lane = bool(r0[5] > 0 and abs(r0[6]) <= cfg["corridor_half_width_m"])
        t: dict[str, Any] = {"track": tid, "cls": r0[3], "first_frame": r0[1], "first_pos": r0[0], "first_ts": r0[9],
                             "range": round(math.hypot(r0[5], r0[6]), 2), "lane": lane, "n": len(ks),
                             "speed_p80": None if p80 is None else round(p80, 3), "a": None, "b": None,
                             "cap": {"a_n": 0, "b_n": 0, "a_pos": None, "b_pos": None},
                             "group": group_of(classes[r0[3]] if 0 <= r0[3] < len(classes) else "", lane, p80, thr, veh)}
        for k in ks:
            r = rows[k]
            rng = math.hypot(r[5], r[6])
            for side, hit in (("a", r[11]), ("b", r[12])):
                if hit and t[side] is None:
                    t[side] = {"frame": r[1], "pos": r[0], "ts": r[9], "range": round(rng, 2)}
                if hit and rng <= cap_m:
                    t["cap"][f"{side}_n"] += 1
                    if t["cap"][f"{side}_pos"] is None:
                        t["cap"][f"{side}_pos"] = r[0]
        tracks[tid] = t
    cells: dict[str, list[int]] = {}
    events: dict[str, list[list]] = {"miss": [], "hit": []}
    n_events = {"miss": 0, "hit": 0}
    for k, r in enumerate(rows):
        rng = math.hypot(r[5], r[6])
        a_tp, b_tp = r[11], r[12]
        miss = a_tp and not b_tp
        keys = [f"{r[3]}|{range_bin(edges, rng)}|{motion_label(speed[k], thr)}|{sector_name(cfg['sector_mode'], cfg['sectors'], r[5], r[6])}"]
        if r[4] in tracks and tracks[r[4]]["group"] != OTHER:
            keys.append(f"g:{tracks[r[4]]['group']}")
        for key in keys:
            c = cells.setdefault(key, [0, 0, 0, 0])
            c[0] += 1
            c[1] += a_tp
            c[2] += b_tp
            c[3] += miss
        if a_tp != b_tp:
            kind = "miss" if a_tp else "hit"
            n_events[kind] += 1
            if len(events[kind]) < cap:
                events[kind].append([r[1], r[3], round(rng, 2), r[4], r[2], r[9]])
    vel = {name: source.count(name) for name in ("stored", "derived", UNKNOWN)}
    return {"seq": seq, "frames": len(frames), "a_only": len(fa_idx - fb_idx), "b_only": len(fb_idx - fa_idx),
            "gt_mismatch": mismatch, "cells": cells, "n_miss": n_events["miss"], "n_hit": n_events["hit"],
            "miss": events["miss"], "hit": events["hit"], "tracks": list(tracks.values()), "velocity": vel,
            "fp": {str(k): v[1:] for k, v in fp.items()}}

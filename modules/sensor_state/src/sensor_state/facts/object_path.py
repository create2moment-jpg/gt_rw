"""Fact group `object_path`: where each object stands against the path ego drove, and which way it travels.

Lane and direction are an ESTIMATE: no component delivers lane information, so the lane comes from the label box and
the polyline of ego's own positions over the whole recording (see `_path.py`, DR-23 and DR-27): no map, no lane
detector, a fixed lane width. Beyond either end of the driven path the path continues as a short extension (marked by
`path_beyond_m > 0`); the geometry is one pure function that predicted boxes use as well.

Speed comes from `object_motion`. `motion_status` is about the speed, `path_status` about the path values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.core.common import (
    STATUS_NO_SENSOR,
    STATUS_NO_TRACK,
    STATUS_OK,
    aligned_keys,
    col,
    iter_objects,
    object_key_col,
    status_col,
    wrap_deg,
)
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts import _path


@dataclass(frozen=True)
class Params(_path.PathParams):
    lane_hysteresis_m: float = 0.25  # an object must be this far inside a lane (from the line) to change lane state
    standing_speed_m_s: float = 0.5  # first frame of a track: slower than this is "standing"
    standing_stop_m_s: float = 0.3  # later frames: moving becomes standing below this ...
    standing_start_m_s: float = 0.7  # ... and standing becomes moving at or above this
    same_deg: float = 45.0  # travel within this angle of the path direction: same
    oncoming_deg: float = 135.0  # travel at least this far from the path direction: oncoming; in between: crossing


def _num(x: float) -> float | None:
    return None if math.isnan(x) else float(x)


def _directions(p: Params, speed: list[float | None]) -> list[bool | None]:
    """For one track in time order: True = moving, False = standing, None = no speed. Hysteresis: standing below
    ``standing_stop_m_s``, moving from ``standing_start_m_s``, in between the state stays; the first frame decides at
    ``standing_speed_m_s``. A frame without speed keeps the state and gives None."""
    out: list[bool | None] = []
    moving: bool | None = None
    for v in speed:
        if v is None:
            out.append(None)
            continue
        if moving is None:
            moving = v >= p.standing_speed_m_s
        elif moving and v < p.standing_stop_m_s:
            moving = False
        elif not moving and v >= p.standing_start_m_s:
            moving = True
        out.append(moving)
    return out


def compute(ctx: Context) -> Columns:
    data, p = ctx.recording, ctx.params
    keys = aligned_keys(ctx)
    n = len(keys)
    motion = ctx.input("object_motion")
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(keys)
    cols["path_status"] = [STATUS_NO_TRACK] * n
    frames = sorted((f for f in data.frames if f.ego is not None), key=lambda f: f.frame_time_ns)
    pose = {f.index: i for i, f in enumerate(frames)}
    ego_xy = np.array([f.ego.translation[:2] for f in frames], dtype=float).reshape(-1, 2)  # type: ignore[union-attr]
    ego_yaw = np.array([math.atan2(f.ego.rotation[1, 0], f.ego.rotation[0, 0]) for f in frames])  # type: ignore[union-attr]
    ego_t = np.array([f.frame_time_ns / 1e9 for f in frames])
    rows: list[int] = []
    at: list[int] = []
    xy: list[np.ndarray] = []
    yaw: list[float] = []
    size: list[tuple[float, float]] = []
    classes: list[str | None] = []
    track_of: dict[int, Any] = {}
    for row, (fi, b) in enumerate(iter_objects(data)):
        if b.kind != "object":
            continue
        ego = data.frames[fi].ego
        if ego is None:
            cols["path_status"][row] = STATUS_NO_SENSOR
            continue
        rows.append(row)
        at.append(pose[fi])
        xy.append((ego.rotation @ np.asarray(b.center, dtype=float) + ego.translation)[:2])
        yaw.append(float(ego_yaw[pose[fi]]) + b.yaw_rad)
        size.append((b.size[0], b.size[1]))
        classes.append(b.label_class)
        if b.track_id is not None:
            track_of[row] = b.track_id
    res = _path.path_facts(ego_xy, ego_yaw, ego_t, np.array(at, dtype=int), np.array(xy, dtype=float).reshape(-1, 2),
                           np.array(yaw), np.array(size, dtype=float).reshape(-1, 2), classes, p)
    for j, row in enumerate(rows):
        ok = res.status[j] == STATUS_OK
        cols["path_status"][row] = res.status[j]
        if not ok:
            continue
        cols["path_offset_m"][row] = _num(res.offset_m[j])
        cols["path_distance_m"][row] = _num(res.distance_m[j])
        cols["path_beyond_m"][row] = _num(res.beyond_m[j])
        cols["heading_to_path_deg"][row] = _num(res.heading_deg[j])
        cols["road_place"][row] = res.road_place[j]
        cols["lane_rel"][row] = res.lane_rel[j]
        cols["in_ego_path"][row] = res.in_path[j]
    by_track: dict[Any, list[int]] = {}  # track -> positions j, in time order
    for j, row in enumerate(rows):
        if row in track_of:
            by_track.setdefault(track_of[row], []).append(j)
    for js in by_track.values():
        js.sort(key=lambda j: ego_t[at[j]])
        times = [float(ego_t[at[j]]) for j in js]
        moving = _directions(p, [motion["speed_m_s"][rows[j]] for j in js])
        for j, mv in zip(js, moving, strict=True):
            row = rows[j]
            if mv is None:
                continue
            if not mv:
                cols["direction"][row] = "standing"
            elif res.status[j] == STATUS_OK:
                travel = float(ego_yaw[at[j]]) + math.atan2(motion["vy_m_s"][row], motion["vx_m_s"][row])
                off = abs(wrap_deg(math.degrees(travel - res.direction_rad[j])))
                cols["direction"][row] = "same" if off <= p.same_deg else "oncoming" if off >= p.oncoming_deg else "crossing"
        # entry: the state follows the offset of the driven path only; the answer is True only for a box along our road
        offsets = [_num(res.offset_m[j]) if res.status[j] == STATUS_OK and res.beyond_m[j] == 0.0 else None for j in js]
        for j, f in zip(js, _path.entered_ego_lane(offsets, times, p.lane_width_m, p.lane_hysteresis_m), strict=True):
            if f is not None:
                lane = res.road_place[j] == "lane"
                cols["entered_ego_lane"][rows[j]] = f[0] and lane
                cols["entered_ego_lane_s"][rows[j]] = f[1] if lane else None
    return cols


_PATH = "label box and the path the car really drove (estimate; no map, no lane detector)"
_NO = "no ego sample, or the box lies beyond the path and its extension at either end (out_of_path)"

SPEC = FactSpec(
    name="object_path",
    version=1,
    level="object",
    description="Lane (estimate), direction and offset of each object against the path ego drove, with a short extension of the path at both ends.",
    needs=("object", "object_motion"),
    params=Params,
    compute=compute,
    sensors=("ego",),
    columns=(
        object_key_col(),
        status_col("path_status", "reason for empty path values; ok (also on the extension), or out_of_path when the path and its extension end before the object"),
        col("direction", "text", "", "standing (hysteresis: below standing_stop_m_s, back to moving from standing_start_m_s; first frame of a track below standing_speed_m_s), else same, oncoming, crossing: direction of travel against the path", "no speed (the state is kept); moving but no path", _PATH, "B"),
        col("path_offset_m", "real", "m", "sideways distance of the box centre to the path ego really drove (or its extension), left positive (estimate)", _NO, _PATH, "B"),
        col("path_distance_m", "real", "m", "arc length of the box along the path minus arc length of ego at this frame, rest since the last kept ego position included; negative = behind ego", "same as path_offset_m", _PATH, "B"),
        col("path_beyond_m", "real", "m", "0: the foot point is on the driven path; > 0: metres beyond its end or before its start, on the extension (lower trust: gates use rows with 0 only)", "same as path_offset_m", _PATH, "C"),
        col("heading_to_path_deg", "real", "deg", "box heading minus path direction at the nearest point, -180 to 180", "same as path_offset_m", _PATH, "B"),
        col("lane_rel", "int", "", "ESTIMATE of the lane: 0 ego lane, 1 left, -1 right, ...; nearest lane from path_offset_m and lane_width_m. Only where road_place is 'lane'. Use it only together with road_place = 'lane'", "same; also empty (does not apply) where road_place is not 'lane'", _PATH, "B"),
        col("entered_ego_lane", "bool", "", "has moved from the next lane into the ego lane (hysteresis lane_hysteresis_m); the state follows the offset of the driven path for every heading, true is reported only while road_place is 'lane'; false if it never did, or the box is across or beside", "no track, no driven path at this frame (also on the extension)", _PATH, "B"),
        col("entered_ego_lane_s", "real", "s", "time since the entry; empty (does not apply) if it never did", "same, or no entry", _PATH, "B"),
        col("road_place", "text", "", "ESTIMATE: lane (stands or drives along our road, at most max_lanes to the side), across (turned against our road: crossing road, turning, pulling out), beside (farther away, or a class that uses no lane)", "as path_offset_m", _PATH, "B"),
        col("in_ego_path", "bool", "", "the box reaches into the strip one lane wide around the path ego really drove, whatever its class or orientation", "as path_offset_m", _PATH, "B"),
    ),
)

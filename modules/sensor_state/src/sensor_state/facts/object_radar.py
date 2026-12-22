"""Fact group `object_radar`: radar evidence inside each label box.

Two counts: points as counted today, and points moved with the object. A radar point is older than the label time by
`-(offset + dt_s)` (offset: radar sample time minus label time); moving it with the object's speed over that time
puts it where the object was when the point was measured, after the points were brought from the car's axes at the
sample time into those at the label time (ego speed and yaw rate), with `v` the object's speed
from the track. Both counts use the same margin.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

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
)
from sensor_state.core.context import Context
from sensor_state.core.model import EgoState, PointSet
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._geometry import box_coordinates


@dataclass(frozen=True)
class Params:
    margin_m: float = 0.3  # box is enlarged by this on every side, for both counts
    min_points_speed: int = 2  # radar speed difference needs at least this many points
    radar_offset_m: float = 6.0  # largest distance of a radar unit from the point the car's axes are measured from (mounting positions are not known)
    max_view_error_m_s: float = 1.0  # no speed difference when the line of sight of an unknown mounting position could be this wrong


def _inside(x: np.ndarray, y: np.ndarray, cx: float, cy: float, length: float, width: float, yaw: float,
            margin: float) -> np.ndarray:
    """Indices of the points inside the enlarged box."""
    reach = math.hypot(length, width) / 2 + 2 * margin
    near = np.flatnonzero((np.abs(x - cx) < reach) & (np.abs(y - cy) < reach))
    u, v = box_coordinates(x[near], y[near], cx, cy, yaw)
    return near[(np.abs(u) <= length / 2 + margin) & (np.abs(v) <= width / 2 + margin)]


def _at_label_time(c: Mapping[str, np.ndarray], offset_s: float, ego: EgoState | None) -> tuple[np.ndarray, np.ndarray]:
    """Points in the car's axes at the label time. They are given in the car's axes at the radar sample time, which
    is ``offset_s`` after the label time; the car moved (speed, yaw rate) in between. Without an ego sample the
    points are taken as they are."""
    x, y = c["x_m"], c["y_m"]
    if ego is None or offset_s == 0.0:
        return x, y
    back = -offset_s  # label time minus sample time
    psi = math.radians(ego.yaw_rate_deg_s) * back
    xs = x - ego.speed_m_s * back
    return math.cos(psi) * xs + math.sin(psi) * y, -math.sin(psi) * xs + math.cos(psi) * y


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    obj_keys = aligned_keys(ctx)
    motion = ctx.input("object_motion")
    n = len(obj_keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(obj_keys)
    cols["radar_status"] = [STATUS_NO_SENSOR] * n
    current: tuple[int, PointSet | None, float, np.ndarray | None, tuple[np.ndarray, np.ndarray] | None] | None = None
    for row, (fi, b) in enumerate(iter_objects(data)):
        if current is None or current[0] != fi:  # the same for every object of the frame
            ps = data.points(fi, "radar")
            offset_s = (data.frames[fi].offsets_ms.get("radar") or 0.0) / 1e3  # radar sample time minus label time
            # time of each point minus label time (negative: older); points in the car's axes at the label time
            age = None if ps is None else offset_s + ps.columns["dt_s"]
            current = (fi, ps, offset_s, age, None)
        _, ps, offset_s, age_s, at_label = current
        if ps is None or age_s is None:
            continue
        cx, cy, _ = b.center
        length, width, _ = b.size
        c = ps.columns
        idx = _inside(c["x_m"], c["y_m"], cx, cy, length, width, b.yaw_rad, params.margin_m)
        frame = data.frames[fi]
        cols["radar_points"][row] = int(idx.size)
        cols["radar_scans"][row] = len(np.unique(np.stack([c["sensor_id"][idx], c["dt_s"][idx]], axis=1), axis=0))
        cols["radar_sensors"][row] = len(np.unique(c["sensor_id"][idx]))
        if idx.size:
            cols["radar_newest_age_ms"][row] = float(-np.max(age_s[idx]) * 1000.0)
            cols["radar_rcs_mean_dbsm"][row] = float(np.mean(c["rcs_dbsm"][idx]))
            cols["radar_snr_mean"][row] = float(np.mean(c["snr"][idx]))
        vx, vy = motion["vx_m_s"][row], motion["vy_m_s"][row]
        if vx is None or vy is None:
            cols["radar_status"][row] = STATUS_NO_TRACK
            continue
        cols["radar_status"][row] = STATUS_OK
        if at_label is None:
            at_label = _at_label_time(c, offset_s, frame.ego)
            current = (fi, ps, offset_s, age_s, at_label)
        px, py = at_label
        moved = _inside(px - vx * age_s, py - vy * age_s, cx, cy, length, width, b.yaw_rad, params.margin_m)
        cols["radar_points_moved"][row] = int(moved.size)
        dist = math.hypot(cx, cy)
        # the radar sees the object from its own place, up to radar_offset_m away from the origin of the car's axes: the line
        # of sight turns by about offset / d, and the speed across the line of sight leaks into the radial speed
        view_error = abs(vx * cy - vy * cx) / dist * params.radar_offset_m / dist if dist > 0 else math.inf
        if idx.size >= params.min_points_speed and dist > 0 and view_error <= params.max_view_error_m_s:
            expected = (vx * cx + vy * cy) / dist
            cols["radar_speed_diff_m_s"][row] = float(np.median(c["radial_speed_m_s"][idx]) - expected)
    return cols


_R = "radar points inside the label box"
_NEED = "no radar sample"

SPEC = FactSpec(
    name="object_radar",
    version=3,
    level="object",
    description="Radar evidence per object: points as counted, points moved with the object, scans, radars, age.",
    needs=("object", "object_motion"),
    params=Params,
    compute=compute,
    sensors=("radar",),
    columns=(
        object_key_col(),
        status_col("radar_status", "reason for empty radar values (no_track: the moved count and speed difference are empty)"),
        col("radar_points", "int", "count", "points in the box as counted today (0 when the radar sample has none)", _NEED, _R),
        col("radar_points_moved", "int", "count", "old points shifted with the object; same margin for both counts", f"{_NEED}, or no speed from the track", _R, "B"),
        col("radar_scans", "int", "count", "different (radar, time) groups among the points", _NEED, _R),
        col("radar_sensors", "int", "count", "different radar units among the points", _NEED, _R),
        col("radar_newest_age_ms", "real", "ms", "age of the newest point before the label time (radar sample offset included)", f"{_NEED}, or no point in the box", _R),
        col("radar_rcs_mean_dbsm", "real", "dBsm", "mean radar cross section of the points", f"{_NEED}, or no point in the box", _R),
        col("radar_snr_mean", "real", "unit to be asked", "mean signal to noise (unit open, I-1)", f"{_NEED}, or no point in the box", _R),
        col("radar_speed_diff_m_s", "real", "m/s", "measured minus expected speed along the line of sight", "too few points, no speed from the track, or the object moves so far across the line of sight that the unknown radar position could change the expected value by more than max_view_error_m_s", _R, "B"),
    ),
)

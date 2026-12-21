"""Fact group `object_radar`: radar evidence inside each label box.

Two counts: points as counted today, and points moved with the object. A radar point is older than the label time by
`-dt_s`; moving it by `-v * dt_s` puts it where the object was when the point was measured, with `v` the object's speed
from the track. Both counts use the same margin.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sensor_state.core.model import PointSet, RecordingData
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._common import (
    STATUS_NO_SENSOR,
    STATUS_NO_TRACK,
    STATUS_OK,
    aligned_keys,
    col,
    iter_objects,
    object_key_col,
    status_col,
)
from sensor_state.facts._geometry import box_coordinates


@dataclass(frozen=True)
class Params:
    margin_m: float = 0.3  # box is enlarged by this on every side, for both counts
    min_points_speed: int = 2  # radar speed difference needs at least this many points


def _inside(ps: PointSet, cx: float, cy: float, length: float, width: float, yaw: float, margin: float,
            dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """Indices of points inside the enlarged box; the points are shifted by (dx, dy) * -dt_s first when given."""
    c = ps.columns
    x, y = c["x_m"], c["y_m"]
    if dx or dy:
        x, y = x - dx * c["dt_s"], y - dy * c["dt_s"]
    reach = math.hypot(length, width) / 2 + 2 * margin
    near = np.flatnonzero((np.abs(x - cx) < reach) & (np.abs(y - cy) < reach))
    u, v = box_coordinates(x[near], y[near], cx, cy, yaw)
    return near[(np.abs(u) <= length / 2 + margin) & (np.abs(v) <= width / 2 + margin)]


def compute(data: RecordingData, inputs: Mapping[str, Columns], params: Params) -> Columns:
    obj_keys = aligned_keys(data, inputs)
    motion = inputs["object_motion"]
    n = len(obj_keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(obj_keys)
    cols["radar_status"] = [STATUS_NO_SENSOR] * n
    cloud: dict[int, PointSet | None] = {}
    for row, (fi, b) in enumerate(iter_objects(data)):
        if fi not in cloud:
            cloud[fi] = data.points(fi, "radar")
        ps = cloud[fi]
        if ps is None:
            continue
        cx, cy, _ = b.center
        length, width, _ = b.size
        idx = _inside(ps, cx, cy, length, width, b.yaw_rad, params.margin_m)
        c = ps.columns
        cols["radar_points"][row] = int(idx.size)
        cols["radar_scans"][row] = len(np.unique(np.stack([c["sensor_id"][idx], c["dt_s"][idx]], axis=1), axis=0))
        cols["radar_sensors"][row] = len(np.unique(c["sensor_id"][idx]))
        if idx.size:
            cols["radar_newest_age_ms"][row] = float(-np.max(c["dt_s"][idx]) * 1000.0)
            cols["radar_rcs_mean_dbsm"][row] = float(np.mean(c["rcs_dbsm"][idx]))
            cols["radar_snr_mean"][row] = float(np.mean(c["snr"][idx]))
        vx, vy = motion["vx_m_s"][row], motion["vy_m_s"][row]
        if vx is None or vy is None:
            cols["radar_status"][row] = STATUS_NO_TRACK
            continue
        cols["radar_status"][row] = STATUS_OK
        cols["radar_points_moved"][row] = int(_inside(ps, cx, cy, length, width, b.yaw_rad, params.margin_m, vx, vy).size)
        dist = math.hypot(cx, cy)
        if idx.size >= params.min_points_speed and dist > 0:
            expected = (vx * cx + vy * cy) / dist
            cols["radar_speed_diff_m_s"][row] = float(np.median(c["radial_speed_m_s"][idx]) - expected)
    return cols


_R = "radar points inside the label box"
_NEED = "no radar sample"

SPEC = FactSpec(
    name="object_radar",
    version=1,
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
        col("radar_newest_age_ms", "real", "ms", "age of the newest point before the radar sample time", f"{_NEED}, or no point in the box", _R),
        col("radar_rcs_mean_dbsm", "real", "dBsm", "mean radar cross section of the points", f"{_NEED}, or no point in the box", _R),
        col("radar_snr_mean", "real", "unit to be asked", "mean signal to noise (unit open, I-1)", f"{_NEED}, or no point in the box", _R),
        col("radar_speed_diff_m_s", "real", "m/s", "measured minus expected speed along the line of sight", "too few points, or no speed from the track", _R, "B"),
    ),
)

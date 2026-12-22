"""Fact group `frame`: one row per frame, with time offsets of every sensor and the car's own motion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from sensor_state.core import keys
from sensor_state.core.common import col, wrap_deg
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec


def _yaw_deg(rotation: np.ndarray) -> float:
    return math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))


def compute(ctx: Context) -> Columns:
    data = ctx.recording
    names = [c.name for c in SPEC.columns]
    cols: Columns = {n: [] for n in names}
    ref = next((f.ego for f in data.frames if f.ego is not None), None)  # the first frame that has ego motion
    prev_time: int | None = None
    for f in data.frames:
        e = f.ego
        row: dict[str, Any] = {
            "frame_key": keys.frame_key(data.recording_key, data.dataset.frame_clock, f.frame_time_ns),
            "recording_key": data.recording_key,
            "frame_clock": data.dataset.frame_clock,
            "frame_index": f.index,
            "frame_time_ns": f.frame_time_ns,
            "labelled": f.labelled,
            "camera_offset_ms": f.offsets_ms.get("camera"),
            "radar_offset_ms": f.offsets_ms.get("radar"),
            "lidar_offset_ms": f.offsets_ms.get("lidar"),
            "ego_offset_ms": f.offsets_ms.get("ego"),
            "gap_s": None if prev_time is None else (f.frame_time_ns - prev_time) / 1e9,
            "radar_points_total": f.n_points.get("radar"),
            "lidar_points_total": f.n_points.get("lidar"),
        }
        pose = dict.fromkeys(("ego_speed_m_s", "ego_accel_m_s2", "ego_yaw_rate_deg_s", "ego_x_m", "ego_y_m", "ego_yaw_deg"))
        if e is not None:
            pose.update(ego_speed_m_s=e.speed_m_s, ego_accel_m_s2=e.accel_m_s2, ego_yaw_rate_deg_s=e.yaw_rate_deg_s)
            if ref is not None:
                d = ref.rotation.T @ (e.translation - ref.translation)  # in the axes of the first frame
                pose.update(ego_x_m=float(d[0]), ego_y_m=float(d[1]), ego_yaw_deg=wrap_deg(_yaw_deg(e.rotation) - _yaw_deg(ref.rotation)))
        row.update(pose)
        for n in names:
            cols[n].append(row[n])
        prev_time = f.frame_time_ns
    return cols


_EGO = "odometry (ego motion)"
_REL = "relative to the first frame of the recording; no position on earth"

SPEC = FactSpec(
    name="frame",
    version=1,
    level="frame",
    spine=True,
    description="One row per frame: sensor time offsets, ego motion, point totals.",
    compute=compute,
    sensors=("camera", "radar", "lidar", "ego"),
    columns=(
        col("frame_key", "text", "", "key (recording, clock, time)", "never empty", "derived"),
        col("recording_key", "text", "", "recording", "never empty", "dataset"),
        col("frame_clock", "text", "", "stream whose times define the frames", "never empty", "dataset"),
        col("frame_index", "int", "", "from 0", "never empty", "derived"),
        col("frame_time_ns", "int", "ns", "time of the frame on its clock", "never empty", "dataset"),
        col("labelled", "bool", "", "only labelled frames count for scores", "never empty", "dataset"),
        col("camera_offset_ms", "real", "ms", "camera time minus frame time", "no camera sample within the window", "dataset"),
        col("radar_offset_ms", "real", "ms", "radar time minus frame time", "no radar sample within the window", "dataset"),
        col("lidar_offset_ms", "real", "ms", "lidar time minus frame time", "no lidar sample within the window", "dataset"),
        col("ego_offset_ms", "real", "ms", "ego motion time minus frame time", "no ego sample within the window", "dataset"),
        col("gap_s", "real", "s", "time since the previous frame", "first frame", "derived"),
        col("ego_speed_m_s", "real", "m/s", "speed of the car", "no ego sample", _EGO),
        col("ego_accel_m_s2", "real", "m/s^2", "longitudinal acceleration of the car", "no ego sample", _EGO),
        col("ego_yaw_rate_deg_s", "real", "deg/s", "turn rate of the car, left positive", "no ego sample", _EGO),
        col("ego_x_m", "real", "m", f"car position forward, {_REL}", "no ego sample", _EGO, "B"),
        col("ego_y_m", "real", "m", f"car position left, {_REL}", "no ego sample", _EGO, "B"),
        col("ego_yaw_deg", "real", "deg", f"car heading, {_REL}", "no ego sample", _EGO, "B"),
        col("radar_points_total", "int", "count", "points in the radar sample, every radar, whatever the sensor set", "no radar sample", "radar"),
        col("lidar_points_total", "int", "count", "points in the lidar sample, whatever the sensor set", "no lidar sample", "lidar"),
    ),
)

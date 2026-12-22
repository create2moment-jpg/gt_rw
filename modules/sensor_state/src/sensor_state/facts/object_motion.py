"""Fact group `object_motion`: speed over ground from the track.

Speed uses the neighbouring frames of the same track (the next frame too), so it is a fact for evaluation and
never a model input. Lane, direction and path values moved to `object_path` (v4 split): a change of the lane rules must
not compute the radar facts again, which need the speed from here.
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
from sensor_state.core.model import RecordingData
from sensor_state.core.spec import Columns, FactSpec


@dataclass(frozen=True)
class Params:
    max_gap_s: float = 1.5  # neighbouring labels of a track further apart than this give no speed (labels are ~0.5 s apart)

def _speeds(data: RecordingData, params: Params, cols: Columns, world: dict[int, tuple[int, np.ndarray, float]],
            track_of: dict[int, Any]) -> None:
    """Speed, turn rate and motion_status of the tracked rows; ``world``: row -> (frame, world xy, world yaw)."""
    tracks: dict[Any, list[tuple[int, int, np.ndarray, float, int]]] = {}  # (time, row, xy, yaw, frame)
    for row, (fi, xy, yaw) in world.items():
        tracks.setdefault(track_of[row], []).append((data.frames[fi].frame_time_ns, row, xy, yaw, fi))
    for members in tracks.values():
        members.sort(key=lambda m: m[0])
        for j, (_, row, _, _, fi) in enumerate(members):
            a = members[max(j - 1, 0)]
            b = members[min(j + 1, len(members) - 1)]
            if b[0] <= a[0]:
                continue  # one frame only: no speed
            dt = (b[0] - a[0]) / 1e9
            if dt > params.max_gap_s:
                continue  # a hole in the track: status stays no_track
            wx, wy = (b[2] - a[2]) / dt
            rot = data.frames[fi].ego.rotation  # type: ignore[union-attr]
            vx = float(rot[0, 0] * wx + rot[1, 0] * wy)
            vy = float(rot[0, 1] * wx + rot[1, 1] * wy)
            cols["vx_m_s"][row] = vx
            cols["vy_m_s"][row] = vy
            cols["speed_m_s"][row] = math.hypot(vx, vy)
            cols["turn_rate_deg_s"][row] = wrap_deg(math.degrees(b[3] - a[3])) / dt
            cols["motion_status"][row] = STATUS_OK


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    obj_keys = aligned_keys(ctx)
    n = len(obj_keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(obj_keys)
    cols["motion_status"] = [STATUS_NO_TRACK] * n

    # world position and heading of every label of an object (kind object), the track of each row
    world: dict[int, tuple[int, np.ndarray, float]] = {}
    track_of: dict[int, Any] = {}
    for row, (fi, b) in enumerate(iter_objects(data)):
        if b.kind != "object":
            continue
        ego = data.frames[fi].ego
        if ego is None:
            cols["motion_status"][row] = STATUS_NO_SENSOR
            continue
        xy = (ego.rotation @ np.asarray(b.center, dtype=float) + ego.translation)[:2]
        world[row] = (fi, xy, math.atan2(ego.rotation[1, 0], ego.rotation[0, 0]) + b.yaw_rad)
        if b.track_id is not None:
            track_of[row] = b.track_id
    _speeds(data, params, cols, {r: w for r, w in world.items() if r in track_of}, track_of)
    return cols


_TR = "track of the object over the frames, ego motion for the car's axes"

SPEC = FactSpec(
    name="object_motion",
    version=4,
    level="object",
    description="Speed and turn rate of each object from its track (lane, direction and path values: object_path).",
    needs=("object",),
    params=Params,
    compute=compute,
    sensors=("ego",),
    columns=(
        object_key_col(),
        status_col("motion_status", "reason for an empty speed (no_track also when the neighbouring labels are further apart than max_gap_s)"),
        col("vx_m_s", "real", "m/s", "speed over ground from the track, forward in car directions", "no track, one frame only, no ego sample", _TR, "B"),
        col("vy_m_s", "real", "m/s", "same, left", "same", _TR, "B"),
        col("speed_m_s", "real", "m/s", "length of (vx, vy)", "same", _TR, "B"),
        col("turn_rate_deg_s", "real", "deg/s", "turn rate of the object over the neighbouring frames, left positive", "same", _TR, "B"),
    ),
)

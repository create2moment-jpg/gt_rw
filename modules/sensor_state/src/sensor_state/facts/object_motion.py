"""Fact group `object_motion`: speed over ground from the track, in the car's axes at each frame.

Speed uses the neighbouring frames of the same track (the next frame too), so it is a fact for evaluation and
never a model input. Lane, path and direction columns are not calculated yet and stay empty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.core.model import RecordingData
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
    wrap_deg,
)

_NOT_BUILT = "not calculated yet"


@dataclass(frozen=True)
class Params:
    max_gap_s: float = 1.5  # neighbouring labels of a track further apart than this give no speed (labels are ~0.5 s apart)


def compute(data: RecordingData, inputs: Mapping[str, Columns], params: Any) -> Columns:
    obj_keys = aligned_keys(data, inputs)
    n = len(obj_keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(obj_keys)
    cols["motion_status"] = [STATUS_NO_TRACK] * n

    # world position and heading of every track member, then the neighbours of each member
    tracks: dict[Any, list[tuple[int, int, np.ndarray, float, int]]] = {}  # (time, row, xy, yaw, frame)
    for row, (fi, b) in enumerate(iter_objects(data)):
        if b.kind != "object" or b.track_id is None:
            continue
        ego = data.frames[fi].ego
        if ego is None:
            cols["motion_status"][row] = STATUS_NO_SENSOR
            continue
        world = ego.rotation @ np.asarray(b.center, dtype=float) + ego.translation
        ego_yaw = math.atan2(ego.rotation[1, 0], ego.rotation[0, 0])
        tracks.setdefault(b.track_id, []).append(
            (data.frames[fi].frame_time_ns, row, world[:2], ego_yaw + b.yaw_rad, fi)
        )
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
    return cols


_TR = "track of the object over the frames, ego motion for the car's axes"
_PATH = "path the car really drove"

SPEC = FactSpec(
    name="object_motion",
    version=2,
    level="object",
    description="Speed and turn rate of each object from its track. Lane, path and direction are not calculated yet.",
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
        col("direction", "text", "", "standing (< 0.5 m/s), same, oncoming, crossing", _NOT_BUILT, _PATH, "B", computed=False),
        col("path_offset_m", "real", "m", "sideways distance to the path ego really drove, left positive", _NOT_BUILT, _PATH, "B", computed=False),
        col("heading_to_path_deg", "real", "deg", "object direction against that path", _NOT_BUILT, _PATH, "B", computed=False),
        col("lane_rel", "int", "", "0 ego lane, 1 left, -1 right, ...", _NOT_BUILT, _PATH, "B", computed=False),
        col("entered_ego_lane", "bool", "", "has moved from a next lane into the ego lane", _NOT_BUILT, _PATH, "B", computed=False),
        col("entered_ego_lane_s", "real", "s", "time since then; empty if it never did", _NOT_BUILT, _PATH, "B", computed=False),
    ),
)

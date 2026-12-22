"""Fact group `object_motion`: speed over ground from the track, and where the object stands against the path ego drove.

Speed uses the neighbouring frames of the same track (the next frame too), so it is a fact for evaluation and
never a model input. Lane and direction are an ESTIMATE: no component delivers lane information, so the lane comes from
the label box and the polyline of ego's own positions over the whole recording (see `_path.py`): no map, no lane
detector, a fixed lane width. Speed and path fail for different reasons: `motion_status` is about the speed,
`path_status` about the path values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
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
from sensor_state.facts import _path

STATUS_OUT_OF_PATH = "out_of_path"


@dataclass(frozen=True)
class Params:
    max_gap_s: float = 1.5  # neighbouring labels of a track further apart than this give no speed (labels are ~0.5 s apart)
    ego_min_step_m: float = 0.5  # ego positions closer than this to the last kept one are dropped from the path
    ego_min_length_m: float = 2.0  # a path shorter than this (ego hardly moved) gives no path values
    ambiguity_m: float = 3.5  # parts of the path this much farther than the nearest are alternatives: the one that continues from ego wins
    lane_width_m: float = 3.5  # one fixed width; recorded lane widths are a later refinement
    lane_hysteresis_m: float = 0.25  # an object must be this far inside a lane (from the line) to change lane state
    along_deg: float = 30.0  # the box stands along our road when its axis is within this angle of the path (either way round)
    max_lanes: int = 3  # lanes to each side that can still belong to our road; farther away is "beside"
    no_lane_classes: list[str] = field(default_factory=lambda: ["Pedestrian"])  # these never drive in a lane
    standing_speed_m_s: float = 0.5  # slower than this is "standing"
    same_deg: float = 45.0  # travel within this angle of the path direction: same
    oncoming_deg: float = 135.0  # travel at least this far from the path direction: oncoming; in between: crossing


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
    cols["path_status"] = [STATUS_NO_TRACK] * n

    # world position and heading of every label of an object (kind object), the track of each row
    world: dict[int, tuple[int, np.ndarray, float]] = {}
    track_of: dict[int, Any] = {}
    for row, (fi, b) in enumerate(iter_objects(data)):
        if b.kind != "object":
            continue
        ego = data.frames[fi].ego
        if ego is None:
            cols["motion_status"][row] = cols["path_status"][row] = STATUS_NO_SENSOR
            continue
        xy = (ego.rotation @ np.asarray(b.center, dtype=float) + ego.translation)[:2]
        world[row] = (fi, xy, _ego_yaw(ego) + b.yaw_rad)
        if b.track_id is not None:
            track_of[row] = b.track_id
    _speeds(data, params, cols, {r: w for r, w in world.items() if r in track_of}, track_of)
    _path_columns(ctx, cols, world, track_of)
    return cols


def _ego_yaw(ego: Any) -> float:
    return math.atan2(ego.rotation[1, 0], ego.rotation[0, 0])


def _path_columns(ctx: Context, cols: Columns, world: dict[int, tuple[int, np.ndarray, float]],
                  track_of: dict[int, Any]) -> None:
    data, p = ctx.recording, ctx.params
    frames = sorted((f for f in data.frames if f.ego is not None), key=lambda f: f.frame_time_ns)
    if not frames:
        return
    path, arc = _path.make_path([f.ego.translation[:2] for f in frames], p.ego_min_step_m, p.ego_min_length_m)  # type: ignore[union-attr]
    s_of = {f.index: a for f, a in zip(frames, arc, strict=True)}
    offsets: dict[int, float | None] = {}  # of the rows that have a lane
    boxes = [b for _, b in iter_objects(data)]
    for row, (fi, xy, yaw) in world.items():
        offsets[row] = None
        speed = cols["speed_m_s"][row]
        if speed is not None and speed < p.standing_speed_m_s:
            cols["direction"][row] = "standing"
        if path is None:
            cols["path_status"][row] = STATUS_OUT_OF_PATH
            continue
        hit = _path.project(path, xy, s_of[fi], p.ambiguity_m)
        if hit is None:
            cols["path_status"][row] = STATUS_OUT_OF_PATH
            continue
        cols["path_status"][row] = STATUS_OK
        cols["path_offset_m"][row] = hit.offset_m
        rel = wrap_deg(math.degrees(yaw - hit.direction_rad))
        cols["heading_to_path_deg"][row] = rel
        b = boxes[row]
        reach = abs(b.size[0] / 2 * math.sin(math.radians(rel))) + abs(b.size[1] / 2 * math.cos(math.radians(rel)))
        cols["in_ego_path"][row] = abs(hit.offset_m) - reach < p.lane_width_m / 2
        lane = _path.lane_of(hit.offset_m, p.lane_width_m)
        if b.label_class in p.no_lane_classes:
            cols["road_place"][row] = "beside"
        elif min(abs(rel), 180.0 - abs(rel)) > p.along_deg:
            cols["road_place"][row] = "across"
        elif abs(lane) > p.max_lanes:
            cols["road_place"][row] = "beside"
        else:
            cols["road_place"][row], cols["lane_rel"][row], offsets[row] = "lane", lane, hit.offset_m
        if speed is not None and speed >= p.standing_speed_m_s:
            travel = _ego_yaw(data.frames[fi].ego) + math.atan2(cols["vy_m_s"][row], cols["vx_m_s"][row])
            off = abs(wrap_deg(math.degrees(travel - hit.direction_rad)))
            cols["direction"][row] = "same" if off <= p.same_deg else "oncoming" if off >= p.oncoming_deg else "crossing"
    by_track: dict[Any, list[int]] = {}
    for row in track_of:
        by_track.setdefault(track_of[row], []).append(row)
    for rows in by_track.values():
        rows.sort(key=lambda r: data.frames[world[r][0]].frame_time_ns)
        times = [data.frames[world[r][0]].frame_time_ns / 1e9 for r in rows]
        found = _path.entered_ego_lane([offsets[r] for r in rows], times, p.lane_width_m, p.lane_hysteresis_m)
        for r, f in zip(rows, found, strict=True):
            if f is not None:
                cols["entered_ego_lane"][r], cols["entered_ego_lane_s"][r] = f


_TR = "track of the object over the frames, ego motion for the car's axes"
_PATH = "label box and the path the car really drove (estimate; no map, no lane detector)"

SPEC = FactSpec(
    name="object_motion",
    version=3,
    level="object",
    description="Speed and turn rate of each object from its track; lane (estimate), direction and path offset against the path ego drove.",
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
        col("direction", "text", "", "standing (speed < standing_speed_m_s), else same, oncoming, crossing: direction of travel against the path", "no speed; moving but no path", _PATH, "B"),
        col("path_offset_m", "real", "m", "sideways distance of the box centre to the path ego really drove, left positive (estimate)", "no ego sample, ego hardly moved, or beyond either end of the path (out_of_path)", _PATH, "B"),
        col("heading_to_path_deg", "real", "deg", "box heading minus path direction at the nearest point, -180 to 180", "same", _PATH, "B"),
        col("lane_rel", "int", "", "ESTIMATE of the lane: 0 ego lane, 1 left, -1 right, ...; nearest lane from path_offset_m and lane_width_m. Only where road_place is 'lane'", "same; also empty (does not apply) where road_place is not 'lane'", _PATH, "B"),
        col("entered_ego_lane", "bool", "", "has moved from the next lane into the ego lane (hysteresis lane_hysteresis_m); false if it never did", "no track, or the path is unknown at this frame", _PATH, "B"),
        col("entered_ego_lane_s", "real", "s", "time since the entry; empty (does not apply) if it never did", "same, or no entry", _PATH, "B"),
        col("road_place", "text", "", "ESTIMATE: lane (stands or drives along our road, at most max_lanes to the side), across (turned against our road: crossing road, turning, pulling out), beside (farther away, or a class that uses no lane)", "as path_offset_m", _PATH, "B"),
        col("in_ego_path", "bool", "", "the box reaches into the strip one lane wide around the path ego really drove, whatever its class or orientation", "as path_offset_m", _PATH, "B"),
        status_col("path_status", "reason for empty path values; ok, or out_of_path when the path ends before the object or ego hardly moved"),
    ),
)

"""Fact group `object_history`: age of the track, which sensors had points in the box, and whether the camera sees the
object again after traffic hid it.

`seen_by`: evidence of a frame comes from the counts of `object_radar` and `object_lidar` (not counted again): a sensor
has evidence when it has at least `min_points` points in the box, as counted or moved with the object. One missing
sensor makes `seen_by` unknown. (v3 dropped `seen_again`: one stray point decided it.)

`camera_again`: from `hidden_by_traffic_share` of `object_visibility`. A frame is "hidden" at `hidden_share` or more,
"seen" at `seen_share` or less, in between nothing changes. A gap starts at the first hidden frame after a seen one and
ends at the next seen frame; `camera_again` is true from then on until the next hidden frame. Frames outside the image
(`outside_image_share` of `object_camera` at `outside_share` or more) neither start nor end a gap and are false; frames
with an unknown camera view are unknown. A track that starts hidden has no gap. The fact has no minimum gap: queries
filter `camera_gap_s`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
from sensor_state.core.spec import Columns, FactSpec


@dataclass(frozen=True)
class Params:
    min_points: int = 1  # points in the box that count as evidence of one sensor
    hidden_share: float = 0.8  # hidden_by_traffic_share at least this: the camera cannot see the object
    seen_share: float = 0.5  # hidden_by_traffic_share at most this: the camera sees it; in between: no change
    outside_share: float = 0.9  # outside_image_share at least this: not in the image, the frame says nothing about traffic


def _evidence(counts: list[Any], moved: list[Any] | None, row: int, need: int) -> bool | None:
    if counts[row] is None:
        return None  # no sample of this sensor
    return max(counts[row], (moved[row] if moved else None) or 0) >= need


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    keys = aligned_keys(ctx)
    n = len(keys)
    radar, lidar = ctx.input("object_radar"), ctx.input("object_lidar")
    cam, vis = ctx.input("object_camera"), ctx.input("object_visibility")
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(keys)
    cols["history_status"] = [STATUS_NO_TRACK] * n
    seen: list[bool | None] = [None] * n  # evidence of any sensor, None when a sensor is unknown
    tracks: dict[Any, list[tuple[int, int]]] = {}  # track -> (frame time, row)
    for row, (fi, b) in enumerate(iter_objects(data)):
        r = _evidence(radar["radar_points"], radar["radar_points_moved"], row, params.min_points)
        li = _evidence(lidar["lidar_points"], None, row, params.min_points)
        if r is not None and li is not None:
            seen[row] = r or li
            cols["seen_by"][row] = "radar+lidar" if r and li else "radar" if r else "lidar" if li else "none"
        if b.kind == "object" and b.track_id is not None:
            tracks.setdefault(b.track_id, []).append((data.frames[fi].frame_time_ns, row))
            cols["history_status"][row] = STATUS_OK if seen[row] is not None else STATUS_NO_SENSOR
    for members in tracks.values():
        members.sort()
        t0 = members[0][0]
        ever, hidden_at, again_at, gap = False, None, None, 0.0  # seen before, start of the open gap, start of this return, its length
        for j, (t, row) in enumerate(members):
            cols["track_age_s"][row] = (t - t0) / 1e9
            cols["track_gap_s"][row] = (t - members[j - 1][0]) / 1e9 if j else None  # first frame: does not apply
            hid, outside = vis["hidden_by_traffic_share"][row], cam["outside_image_share"][row]
            if outside is None or (outside < params.outside_share and hid is None):
                continue  # camera view unknown: the three camera values stay empty
            if outside < params.outside_share:
                if hid <= params.seen_share:
                    if hidden_at is not None:
                        again_at, gap = t, (t - hidden_at) / 1e9
                        hidden_at = None
                    ever = True
                elif hid >= params.hidden_share and ever:
                    if hidden_at is None:
                        hidden_at = t
                    again_at = None
            on = outside < params.outside_share and again_at is not None
            cols["camera_again"][row] = on
            if on:
                cols["camera_again_s"][row] = (t - again_at) / 1e9
                cols["camera_gap_s"][row] = gap
    return cols


_NB = "no track id"
_EV = "object_radar and object_lidar counts"
_CAM = "hidden_by_traffic_share (object_visibility), outside_image_share (object_camera)"

SPEC = FactSpec(
    name="object_history",
    version=3,
    level="object",
    description="Age of the track, which sensors had points in the box, and whether the camera sees the object again after traffic hid it.",
    needs=("object", "object_radar", "object_lidar", "object_camera", "object_visibility"),
    params=Params,
    compute=compute,
    columns=(
        object_key_col(),
        status_col("history_status", "reason for empty history values (no_track: no track id; no_sensor: the evidence is unknown, track values are filled)"),
        col("track_age_s", "real", "s", "since the first label of the track", _NB, "track", "B"),
        col("track_gap_s", "real", "s", "since the previous label of the track; empty (does not apply) for the first label", f"{_NB}, or first label", "track", "B"),
        col("seen_by", "text", "", "radar+lidar, radar, lidar, none (at least min_points points in the box)", "radar or lidar sample missing", _EV, "B"),
        col("camera_again", "bool", "", "the camera sees it now (hidden_by_traffic_share <= seen_share), after it was seen before and then hidden by traffic (hidden_by_traffic_share >= hidden_share); stays true until the next hidden frame. False when it was never hidden after being seen, or the frame is outside the image", f"{_NB}, or the camera view is unknown (no calibration)", _CAM, "C"),
        col("camera_again_s", "real", "s", "time since it became visible again; empty (does not apply) if camera_again is not true", f"{_NB}, or the camera view is unknown, or not again", _CAM, "C"),
        col("camera_gap_s", "real", "s", "from the first hidden frame to the first visible frame again; empty (does not apply) if camera_again is not true. Queries filter a minimum gap", f"{_NB}, or the camera view is unknown, or not again", _CAM, "C"),
    ),
)

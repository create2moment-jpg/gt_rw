"""Fact group `object_history`: age of the track and whether radar or lidar evidence came back after a gap.

Evidence of a frame comes from the counts of `object_radar` and `object_lidar` (not counted again): a sensor has evidence
when it has at least `min_points` points in the box, as counted or moved with the object. One missing sensor makes
`seen_by` unknown. Frames of a track with unknown evidence are skipped (they neither start nor end a gap).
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


def _evidence(counts: list[Any], moved: list[Any] | None, row: int, need: int) -> bool | None:
    if counts[row] is None:
        return None  # no sample of this sensor
    return max(counts[row], (moved[row] if moved else None) or 0) >= need


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    keys = aligned_keys(ctx)
    n = len(keys)
    radar, lidar = ctx.input("object_radar"), ctx.input("object_lidar")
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
        ever, lost, run_start = False, False, None  # evidence seen before, a frame without it since, start of this return
        for j, (t, row) in enumerate(members):
            cols["track_age_s"][row] = (t - t0) / 1e9
            cols["track_gap_s"][row] = (t - members[j - 1][0]) / 1e9 if j else None  # first frame: does not apply
            if seen[row] is None:
                continue
            if not seen[row]:
                lost, run_start = ever, None
            else:
                if lost:
                    run_start, lost = t, False
                ever = True
            cols["seen_again"][row] = bool(seen[row]) and run_start is not None
            cols["seen_again_s"][row] = (t - run_start) / 1e9 if seen[row] and run_start is not None else None
    return cols


_NB = "no track id"
_EV = "object_radar and object_lidar counts"

SPEC = FactSpec(
    name="object_history",
    version=2,
    level="object",
    description="Age of the track and whether radar or lidar evidence returned after a gap.",
    needs=("object", "object_radar", "object_lidar"),
    params=Params,
    compute=compute,
    columns=(
        object_key_col(),
        status_col("history_status", "reason for empty history values (no_track: no track id; no_sensor: the evidence is unknown, track values are filled)"),
        col("track_age_s", "real", "s", "since the first label of the track", _NB, "track", "B"),
        col("track_gap_s", "real", "s", "since the previous label of the track; empty (does not apply) for the first label", f"{_NB}, or first label", "track", "B"),
        col("seen_by", "text", "", "radar+lidar, radar, lidar, none (at least min_points points in the box)", "radar or lidar sample missing", _EV, "B"),
        col("seen_again", "bool", "", "evidence is there now and has returned after at least one label of the track without any", f"{_NB}, or the evidence of this frame is unknown", _EV, "B"),
        col("seen_again_s", "real", "s", "time since the evidence returned; empty (does not apply) if it did not", f"{_NB}, or unknown evidence, or not returned", _EV, "B"),
    ),
)

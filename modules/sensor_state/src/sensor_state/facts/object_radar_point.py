"""Fact group `object_radar_point`: every radar point that `object_radar` counts, one row each (DR-34).

A point has a row when it is inside the enlarged box as measured (`in_box`) or after it was moved with the object
(`in_box_moved`): the same two tests, with the same margin and the same functions, as `object_radar`. So the counts, scans,
radars, age, means and the speed difference of `object_radar` follow for any choice of radars and any age limit. A point in two
overlapping boxes has a row for each.

No row for an object = no such point. Whether a radar was there at all is said elsewhere: `frame_radar` has a row for each radar that
gave a point in the frame, `recording_sensors.radar_ids` lists the radars of the recording.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sensor_state.core.common import col, iter_objects, object_key_col
from sensor_state.core.context import Context
from sensor_state.core.model import RecordingData
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._radar import whole_ids
from sensor_state.facts.object_radar import _at_label_time, _inside


@dataclass(frozen=True)
class Params:
    margin_m: float = 0.3  # as object_radar: the box is enlarged by this on every side, for both tests


def _sample(data: RecordingData, fi: int) -> tuple[Mapping[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[int | None]] | None:
    """The radar sample of a frame: its columns, the time of each point minus the label time (s, negative: older), x and y in the car's
    axes at the label time, radar numbers. None: the frame has no radar sample."""
    ps = data.points(fi, "radar")
    if ps is None:
        return None
    offset_s = (data.frames[fi].offsets_ms.get("radar") or 0.0) / 1e3  # radar sample time minus label time
    px, py = _at_label_time(ps.columns, offset_s, data.frames[fi].ego)
    return ps.columns, offset_s + ps.columns["dt_s"], px, py, whole_ids(ps.columns["sensor_id"])


def compute(ctx: Context) -> Columns:
    data, margin = ctx.recording, ctx.params.margin_m
    keys, motion = ctx.input("object")["object_key"], ctx.input("object_motion")
    cols: Columns = {c.name: [] for c in SPEC.columns}
    frame_index, sample = -1, None
    for row, (fi, b) in enumerate(iter_objects(data)):
        if fi != frame_index:  # the same for every object of the frame
            frame_index, sample = fi, _sample(data, fi)
        if sample is None:
            continue
        c, age_s, px, py, ids = sample
        cx, cy, _ = b.center
        length, width, _ = b.size
        idx = _inside(c["x_m"], c["y_m"], cx, cy, length, width, b.yaw_rad, margin)
        vx, vy = motion["vx_m_s"][row], motion["vy_m_s"][row]
        known = vx is not None and vy is not None
        moved = _inside(px - vx * age_s, py - vy * age_s, cx, cy, length, width, b.yaw_rad, margin) if known else idx[:0]
        points = np.union1d(idx, moved)  # ascending
        if not points.size:
            continue
        n = len(points)
        cols["object_key"] += [keys[row]] * n
        cols["point"] += points.tolist()
        cols["radar_id"] += [ids[i] for i in points]
        cols["dt_s"] += c["dt_s"][points].tolist()
        cols["age_ms"] += (-age_s[points] * 1000.0).tolist()
        cols["rcs_dbsm"] += c["rcs_dbsm"][points].tolist()
        cols["snr"] += c["snr"][points].tolist()
        cols["radial_speed_m_s"] += c["radial_speed_m_s"][points].tolist()
        cols["in_box"] += np.isin(points, idx).tolist()
        cols["in_box_moved"] += np.isin(points, moved).tolist() if known else [None] * n
    return cols


_R = "radar points at the label box"
_NONE = "the radar gives no value"

SPEC = FactSpec(
    name="object_radar_point",
    version=1,
    level="radar_point",
    description="Every radar point in the box of an object, as measured or moved with the object: one row per object and point, all radars.",
    needs=("object", "object_motion"),
    params=Params,
    same_params={"object_radar": ("margin_m",)},
    compute=compute,
    sensors=("radar",),
    columns=(
        object_key_col(),
        col("point", "int", "", "number of the point in the radar sample of the frame, from 0 (order of the dataset reader)", "never empty", _R),
        col("radar_id", "int", "", "which radar unit measured it (number of the dataset; what position it stands for is not known)", _NONE, _R),
        col("dt_s", "real", "s", "time of the point relative to the radar sample (negative: older). Points with the same radar_id and dt_s are one scan", _NONE, _R),
        col("age_ms", "real", "ms", "age of the point before the label time (radar sample offset included)", _NONE, _R),
        col("rcs_dbsm", "real", "dBsm", "radar cross section", _NONE, _R),
        col("snr", "real", "unit to be asked", "signal to noise (unit open, I-1)", _NONE, _R),
        col("radial_speed_m_s", "real", "m/s", "measured speed along the line of sight, over ground", _NONE, _R),
        col("in_box", "bool", "", "inside the enlarged box as measured (counts for radar_points)", "never empty", _R),
        col("in_box_moved", "bool", "", "inside the enlarged box after moving it with the object (counts for radar_points_moved)", "no speed from the track", _R, "B"),
    ),
)

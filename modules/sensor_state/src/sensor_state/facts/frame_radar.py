"""Fact group `frame_radar`: which radars gave points in each frame, anywhere in the scene (DR-34).

One row per frame and radar with at least one point in the radar sample of the frame, whether or not the point is in a box. No row =
this radar gave nothing in this frame: what it would have seen is unknown, not 0. The newest and the oldest point say the same for an
age limit: `-(frame.radar_offset_ms + newest_dt_s * 1000)` is the age of the newest point before the label time.
"""

from __future__ import annotations

import numpy as np

from sensor_state.core.common import col
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._radar import whole_ids


def compute(ctx: Context) -> Columns:
    cols: Columns = {c.name: [] for c in SPEC.columns}
    for frame_index, key in enumerate(ctx.input("frame")["frame_key"]):
        ps = ctx.recording.points(frame_index, "radar")
        if ps is None:
            continue
        ids, dt = ps.columns["sensor_id"], ps.columns["dt_s"]
        units = np.unique(ids)
        for sensor_id, radar_id in zip(units, whole_ids(units), strict=True):
            if radar_id is None:  # a point without a radar number belongs to no radar
                continue
            mine = dt[ids == sensor_id]
            known = mine[np.isfinite(mine)]
            row = (key, radar_id, len(mine), len(np.unique(known)), float(known.max()) if known.size else None, float(known.min()) if known.size else None)
            for column, value in zip(cols.values(), row, strict=True):
                column.append(value)
    return cols


_R = "the whole radar sample of the frame"
_NONE = "the radar gives no time"

SPEC = FactSpec(
    name="frame_radar",
    version=1,
    level="radar_frame",
    description="Which radars gave points in each frame, in the whole scene: one row per frame and radar. No row: silent, so unknown and not 0.",
    needs=("frame",),
    compute=compute,
    sensors=("radar",),
    columns=(
        col("frame_key", "text", "", "frame", "never empty", "derived"),
        col("radar_id", "int", "", "radar unit (number of the dataset), as in object_radar_point", "never empty", _R),
        col("n_points", "int", "count", "points of this radar in the frame, in the whole scene", "never empty", _R),
        col("n_scans", "int", "count", "different times among them", "never empty (0: the radar gives no time)", _R),
        col("newest_dt_s", "real", "s", "time of its newest point relative to the radar sample (negative: older)", _NONE, _R),
        col("oldest_dt_s", "real", "s", "time of its oldest point relative to the radar sample", _NONE, _R),
    ),
)

"""Fact group `recording_sensors`: which sensors a recording has (DR-34).

The tables per sensor (`object_camera_part`, `object_radar_point`) have no row when a sensor saw nothing. This table says whether the
sensor was there at all, so that "not there" stays unknown and is never read as 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sensor_state.core.common import col
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts import _camera
from sensor_state.facts._radar import whole_ids


@dataclass(frozen=True)
class Params(_camera.FallbackFov):
    """The stand-in camera, as object_camera_part."""


def compute(ctx: Context) -> Columns:
    data = ctx.recording
    names = list(_camera.all_cameras(data.calibration, ctx.params))
    if any("," in n for n in names):
        raise ValueError("a camera name with a comma cannot be stored in a list")
    sampled, ids = False, set()
    for frame_index in range(len(data.frames)):
        ps = data.points(frame_index, "radar")
        if ps is not None:
            sampled = True
            ids.update(whole_ids(np.unique(ps.columns["sensor_id"])))
    return {
        "recording_key": [data.recording_key],
        "cameras": [",".join(names) if names else None],
        "radar_ids": [",".join(str(i) for i in sorted(i for i in ids if i is not None)) if sampled else None],
        "has_lidar": [any(f.offsets_ms.get("lidar") is not None for f in data.frames)],
    }


SPEC = FactSpec(
    name="recording_sensors",
    version=1,
    level="recording",
    description="Which sensors each recording has: cameras with calibration, radar units, lidar.",
    needs=("recording",),
    params=Params,
    same_params={g: _camera.FALLBACK_PARAMS for g in ("object_camera", "object_camera_part")},
    compute=compute,
    sensors=("radar",),
    columns=(
        col("recording_key", "text", "", "recording", "never empty", "dataset"),
        col("cameras", "text", "", "names of the cameras with calibration, in name order, separated by commas", "no camera with calibration", "calibration"),
        col("radar_ids", "text", "", "numbers of the radars that gave at least one point in the recording, ascending, separated by commas; an empty text: there were radar samples but no point in them", "no radar sample in the recording", "radar"),
        col("has_lidar", "bool", "", "at least one frame has a lidar sample", "never empty", "lidar"),
    ),
)

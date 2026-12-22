"""Fact group `frame_camera`: which cameras have an image in each frame (DR-34).

One row per frame and camera whose image times the dataset gives; `offset_ms` is empty when no image is within the window. No row for a
camera = the dataset does not tell. Times only, no image is opened. The totals and `object_camera_part` do not look at this: they
say what a camera would see from its calibration.
"""

from __future__ import annotations

from sensor_state.core.common import col
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec


def compute(ctx: Context) -> Columns:
    keys = ctx.input("frame")["frame_key"]
    offsets = ctx.recording.camera_offsets() or {}
    names = sorted(offsets)
    wrong = [n for n in names if len(offsets[n]) != len(keys)]
    if wrong:
        raise ValueError(f"the reader gives another number of image times than frames for camera {', '.join(wrong)}")
    rows = [(key, n, offsets[n][i]) for i, key in enumerate(keys) for n in names]
    return {"frame_key": [r[0] for r in rows], "camera": [r[1] for r in rows], "offset_ms": [r[2] for r in rows]}


SPEC = FactSpec(
    name="frame_camera",
    version=1,
    level="camera_frame",
    description="Which cameras have an image in each frame: one row per frame and camera whose image times are known.",
    needs=("frame",),
    compute=compute,
    columns=(
        col("frame_key", "text", "", "frame", "never empty", "derived"),
        col("camera", "text", "", "name of the camera, as in object_camera_part", "never empty", "dataset"),
        col("offset_ms", "real", "ms", "image time minus frame time", "no image within the window (link.max_offset_ms)", "image times"),
    ),
)

"""Fact group `object_camera_part`: what each camera alone sees of each object (DR-34).

One row per object and camera whose image holds the box centre or at least one box sample; no row = this camera has nothing
of the object. Every camera with calibration is used, whatever `object_camera.cameras` says: a sensor set is chosen when
asking, from these rows. Which cameras a recording has at all is in `recording_sensors` (no calibration = unknown, not "sees
nothing").

The box samples and the occlusion are those of `object_camera` and `object_visibility` (same grid, same functions), kept as bit
sets, so any set of cameras can be joined with `bit_or` and counted with `bit_count`. Sample number i = (a * n + b) * n + c,
a along the length (rear to front), b across the width (right to left), c up the height, n = `samples_per_axis`.
Samples 0 to 62 are bits 0 to 62 of `*_lo`, samples 63 to 125 are bits 0 to 62 of `*_hi`. The total is n ** 3 (125).

A missing image is not considered here: `frame_camera` says in which frames a camera has one.
Geometry only: a wall, vegetation or an unlabelled car can still hide what counts as seen here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sensor_state.core.common import col, iter_objects, object_key_col
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts import _camera

BITS = 63  # per column: a 64-bit integer without its sign bit
MAX_SAMPLES_PER_AXIS = 5  # 5 ** 3 = 125 samples fit in two columns
_WEIGHTS = np.int64(1) << np.arange(BITS, dtype=np.int64)


@dataclass(frozen=True)
class Params(_camera.FallbackFov):
    samples_per_axis: int = 5  # as object_camera; 1 to 5
    near_m: float = 0.1  # as object_camera


def pack(mask: np.ndarray) -> tuple[int, int]:
    """The bit sets (lo, hi) of a bool per sample."""
    lo, hi = mask[:BITS], mask[BITS:]
    return int(_WEIGHTS[: len(lo)][lo].sum()), int(_WEIGHTS[: len(hi)][hi].sum())


def compute(ctx: Context) -> Columns:
    data, p = ctx.recording, ctx.params
    if not 1 <= p.samples_per_axis <= MAX_SAMPLES_PER_AXIS:
        raise ValueError(f"facts.object_camera_part.samples_per_axis must be 1 to {MAX_SAMPLES_PER_AXIS}, not {p.samples_per_axis}")
    keys = ctx.input("object")["object_key"]
    cameras = _camera.all_cameras(data.calibration, p)  # in name order
    cols: Columns = {c.name: [] for c in SPEC.columns}
    if not cameras:
        return cols
    rows = list(iter_objects(data))
    in_frame = _camera.object_rows_by_frame(rows)
    for r, (fi, b) in enumerate(rows):
        x, y, z = b.center
        pts = np.vstack([[x, y, z], _camera.box_samples(x, y, z, *b.size, b.yaw_rad, p.samples_per_axis)])
        others = _camera.occluders(rows, in_frame[fi], r) if b.kind == "object" else []
        boxes = [rows[o][1] for o in others]
        for name, cam in cameras.items():
            seen = _camera.in_image(cam, pts, p.near_m)
            if not seen.any():
                continue
            inside = seen[1:]
            hid_lo, hid_hi, who = None, None, None
            if b.kind == "object":
                hits, who = _camera.hidden_by_boxes(cam, pts[1:][inside], boxes)
                hidden = np.zeros(len(inside), dtype=bool)
                hidden[inside] = hits
                hid_lo, hid_hi = pack(hidden)
            in_lo, in_hi = pack(inside)
            row = (keys[r], name, bool(seen[0]), in_lo, in_hi, hid_lo, hid_hi, None if who is None else keys[others[who]])
            for column, value in zip(cols.values(), row, strict=True):
                column.append(value)
    return cols


_G = "calibration, label box (projected into the image)"
_IGNORE = "an ignore region (does not apply)"

SPEC = FactSpec(
    name="object_camera_part",
    version=1,
    level="camera_part",
    description="What each camera alone sees of each object: one row per object and camera whose image holds the centre or a part of the box; "
                "every calibrated camera. Join any set of cameras with bit_or, count with bit_count.",
    needs=("object",),
    params=Params,
    same_params={g: ("samples_per_axis", "near_m", *_camera.FALLBACK_PARAMS) for g in ("object_camera", "object_visibility")},
    compute=compute,
    columns=(
        object_key_col(),
        col("camera", "text", "", "name of the camera", "never empty", "calibration"),
        col("centre_in_image", "bool", "", "the box centre is in the image (in front of the camera)", "never empty", _G, "B"),
        col("in_lo", "int", "bit set", "box samples 0 to 62 that are in the image, one bit each", "never empty", _G, "B"),
        col("in_hi", "int", "bit set", "box samples 63 to 124 that are in the image, one bit each", "never empty", _G, "B"),
        col("hid_lo", "int", "bit set", "those of in_lo that another labelled box hides from this camera", _IGNORE, _G, "C"),
        col("hid_hi", "int", "bit set", "those of in_hi that another labelled box hides from this camera", _IGNORE, _G, "C"),
        col("hidden_by_object_key", "text", "", "object_key of the box that hides most from this camera; ties: the nearer to the camera", f"nothing is hidden, or {_IGNORE}", _G, "C"),
    ),
)

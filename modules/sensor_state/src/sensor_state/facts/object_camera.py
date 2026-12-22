"""Fact group `object_camera`: which cameras see each object, by projecting the box into every calibrated camera.

GEOMETRY ONLY: a box inside an image is not necessarily visible, another car or a wall may hide it (see `object_visibility`).
The box is sampled with an n x n x n grid of equal volume cells (`samples_per_axis`); a sample counts when it is in front
of the camera (depth > `near_m`) and inside the image. `cameras_in_view` uses the box centre; the others use the samples.
Cameras without calibration are not used; the cameras that count can be chosen with the parameter `cameras`. A dataset
without camera calibration can give one stand-in camera by its field of view (`fallback_*`); it is named `fov:<name>`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sensor_state.core.common import (
    STATUS_NO_SENSOR,
    STATUS_OK,
    aligned_keys,
    col,
    iter_objects,
    object_key_col,
    status_col,
)
from sensor_state.core.context import Context
from sensor_state.core.model import CameraCalibration
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts import _camera


@dataclass(frozen=True)
class Params(_camera.FallbackFov):
    cameras: list[str] = field(default_factory=list)  # names of the cameras that count; empty = every camera with calibration
    samples_per_axis: int = 5  # box samples per axis: 5 gives 125 points
    near_m: float = 0.1  # a point nearer than this to the camera plane (or behind it) is not in the image


def used_cameras(ctx: Context) -> dict[str, CameraCalibration]:
    """The calibrated cameras that count for this build, in name order."""
    cams, wanted = _camera.all_cameras(ctx.recording.calibration, ctx.params), set(ctx.params.cameras)
    return {k: c for k, c in cams.items() if not wanted or k in wanted or not ctx.recording.calibration.cameras}


def compute(ctx: Context) -> Columns:
    data, p = ctx.recording, ctx.params
    keys = aligned_keys(ctx)
    n = len(keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(keys)
    cols["camera_status"] = [STATUS_NO_SENSOR] * n
    cams = used_cameras(ctx)
    if not cams:
        return cols
    for row, (_, b) in enumerate(iter_objects(data)):
        cx, cy, cz = b.center
        pts = np.vstack([[cx, cy, cz], _camera.box_samples(cx, cy, cz, *b.size, b.yaw_rad, p.samples_per_axis)])
        seen = {name: _camera.in_image(cam, pts, p.near_m) for name, cam in cams.items()}
        counts = {name: int(m[1:].sum()) for name, m in seen.items()}
        best = max(cams, key=lambda k: counts[k])  # cams are in name order: on equal counts the first name
        union = np.any([m[1:] for m in seen.values()], axis=0)
        cols["camera_status"][row] = STATUS_OK
        cols["cameras_in_view"][row] = sum(bool(m[0]) for m in seen.values())
        cols["best_camera"][row] = best if counts[best] else None  # no camera sees any part: does not apply
        cols["outside_image_share"][row] = 1.0 - float(union.mean())
    return cols


_G = "calibration, label box (projected into the images)"

SPEC = FactSpec(
    name="object_camera",
    version=3,
    level="object",
    description="Which cameras see each object (geometry only, not occlusion): cameras whose image holds the centre, best camera, share outside every image.",
    needs=("object",),
    params=Params,
    compute=compute,
    columns=(
        object_key_col(),
        status_col("camera_status", "reason for empty camera values (no_sensor: no camera with calibration)"),
        col("cameras_in_view", "int", "count", "cameras whose image contains the box centre (in front of the camera)", "no camera with calibration", _G, "B"),
        col("best_camera", "text", "", "camera whose image holds most box samples; ties: first name; empty (does not apply) when no camera holds any", "no camera with calibration", _G, "B"),
        col("outside_image_share", "real", "", "0-1, share of the box volume (sampled) outside every used image or behind the cameras; geometry only, says nothing about occlusion", "no camera with calibration", _G, "B"),
    ),
)

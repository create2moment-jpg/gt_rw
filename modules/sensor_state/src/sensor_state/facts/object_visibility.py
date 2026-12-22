"""Fact group `object_visibility` (EXPERIMENTAL): could the cameras see the object, and if not, why.

Keeps the causes apart: outside the field of view is not occlusion. Inputs are the results of `object_camera` (which
camera sees most, share outside every image), `object_lidar` and `object_radar` (points in the box); only the occlusion
by other boxes is calculated here. The labellers' occlusion (`object.label_occlusion`) is a separate value and is not
merged: the two are meant to be compared.

Hidden by traffic: from the best camera, take the box samples that lie in its image (the same grid as `object_camera`);
a sample is hidden when the segment camera -> sample passes through another labelled object box first (3D, so height
counts: a car does not hide a truck completely). The share is the part of the samples that any box hides (union:
overlapping occluders count once). The object's own box, boxes of the same track and ignore regions never occlude.

Limits: lidar and camera sit at different places (near objects can have lidar points and still be hidden from the
camera); boxes are bigger than the objects; unlabelled things hide too (wall, vegetation, unlabelled cars); label and
sensor times differ by some ms.
"""

from __future__ import annotations

from dataclasses import dataclass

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
)
from sensor_state.core.context import Context
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts import _camera


@dataclass(frozen=True)
class Params(_camera.FallbackFov):
    samples_per_axis: int = 5  # box samples per axis; use the value of object_camera so the numbers agree
    near_m: float = 0.1  # as in object_camera
    min_lidar_points: int = 5  # lidar points in the box that confirm that something is there
    min_radar_points: int = 3  # radar points moved with the object that confirm it
    outside_view_share: float = 0.9  # camera_visibility 1: at least this share of the box is outside every image
    hidden_traffic_share: float = 0.8  # 2: at least this share of the in-image part is hidden by traffic
    hidden_traffic_low: float = 0.2  # 3 (hidden_by_other): traffic hides less than this ...
    blocked_share_min: float = 0.5  # ... and lidar_blocked_share is at least this
    partly_share: float = 0.2  # 4: outside or hidden share (of the whole box) at least this: partly_visible; else visible


def _class_of(outside: float, hidden: float | None, blocked: float | None, p: Params) -> str:
    """The order of the checks is the documentation: outside_view, hidden_by_traffic, hidden_by_other, partly_visible, visible."""
    if outside >= p.outside_view_share:
        return "outside_view"
    if hidden is None:
        return "visible" if outside < p.partly_share else "partly_visible"
    if hidden >= p.hidden_traffic_share:
        return "hidden_by_traffic"
    if hidden < p.hidden_traffic_low and blocked is not None and blocked >= p.blocked_share_min:
        return "hidden_by_other"
    return "partly_visible" if outside + (1 - outside) * hidden >= p.partly_share else "visible"


def compute(ctx: Context) -> Columns:
    data, p = ctx.recording, ctx.params
    keys = aligned_keys(ctx)
    n = len(keys)
    cam, lidar, radar = ctx.input("object_camera"), ctx.input("object_lidar"), ctx.input("object_radar")
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(keys)
    cols["visibility_status"] = [STATUS_NO_TRACK] * n
    cameras = _camera.all_cameras(data.calibration, p)
    rows = list(iter_objects(data))
    in_frame: dict[int, list[int]] = {}  # frame -> rows of its object boxes (the occluders)
    for r, (fi, b) in enumerate(rows):
        if b.kind == "object":
            in_frame.setdefault(fi, []).append(r)
    for r, (fi, b) in enumerate(rows):
        if b.kind != "object":
            continue
        # points in the box, from the radar and lidar groups: both sensors missing = unknown
        lp, rp = lidar["lidar_points"][r], radar["radar_points_moved"][r]
        if lp is not None or rp is not None:
            cols["confirmed_by_points"][r] = bool((lp or 0) >= p.min_lidar_points or (rp or 0) >= p.min_radar_points)
        if cam["camera_status"][r] != STATUS_OK:
            cols["visibility_status"][r] = STATUS_NO_SENSOR
            continue
        cols["visibility_status"][r] = STATUS_OK
        best, outside = cam["best_camera"][r], cam["outside_image_share"][r]
        hidden = None
        if best is not None and best in cameras:
            hidden = _hidden_by_traffic(data, p, cols, keys, rows, in_frame[fi], r, cameras[best])
        elif best is not None:
            cols["visibility_status"][r] = STATUS_NO_SENSOR  # the camera of object_camera is not in this calibration
            continue
        cols["camera_visibility"][r] = _class_of(outside, hidden, lidar["lidar_blocked_share"][r], p)
    return cols


def _hidden_by_traffic(data, p: Params, cols: Columns, keys: list[str], rows: list, occluders: list[int], r: int,
                       cam) -> float:
    b = rows[r][1]
    x, y, z = b.center
    samples = _camera.box_samples(x, y, z, b.size[0], b.size[1], b.size[2], b.yaw_rad, p.samples_per_axis)
    samples = samples[_camera.in_image(cam, samples, p.near_m)]
    others = [o for o in occluders if o != r and not (b.track_id is not None and rows[o][1].track_id == b.track_id)]
    share, who = 0.0, None
    if others and len(samples):
        boxes = [rows[o][1] for o in others]
        centres = np.array([bx.center for bx in boxes])
        hits = _camera.segment_hits(cam.translation, samples, centres, np.array([bx.size for bx in boxes]) / 2,
                                    np.array([bx.yaw_rad for bx in boxes]))
        share = float(hits.any(axis=0).mean())
        counts = hits.sum(axis=1)
        if counts.max() > 0:  # most covered samples; on a tie the box nearer to the camera
            near = np.hypot(*(centres[:, :2] - cam.translation[:2]).T)
            who = keys[others[int(np.lexsort((near, -counts))[0])]]
    cols["hidden_by_traffic_share"][r] = share
    cols["hidden_by_object_key"][r] = who
    return share


_NEED = "camera view unknown (no camera calibration)"
_C = "object_camera, label boxes, object_lidar, object_radar"

SPEC = FactSpec(
    name="object_visibility",
    version=1,
    level="object",
    description="EXPERIMENTAL: could the cameras see each object, and if not why (outside the view, hidden by traffic, hidden by something else).",
    needs=("object", "object_camera", "object_lidar", "object_radar"),
    params=Params,
    compute=compute,
    columns=(
        object_key_col(),
        status_col("visibility_status", "reason for empty values (no_sensor: camera view unknown; no_track: an ignore region)"),
        col("hidden_by_traffic_share", "real", "", "0-1, share of the part of the box that the best camera sees (in its image) that nearer labelled boxes cover; union, height counted", f"{_NEED}, or in no image (does not apply)", _C, "C"),
        col("hidden_by_object_key", "text", "", "object_key of the box that covers most; ties: the nearer to the camera", "none covers any part, or see hidden_by_traffic_share", _C, "C"),
        col("confirmed_by_points", "bool", "", "something is there: lidar points >= min_lidar_points, or radar points moved with the object >= min_radar_points. False when a sensor exists and is below its threshold: not confirmed, not 'does not exist'", "neither lidar nor radar available", _C, "C"),
        col("camera_visibility", "text", "", "visible, partly_visible, hidden_by_traffic, hidden_by_other (traffic hides little, lidar_blocked_share high: wall, vegetation, unlabelled object), outside_view; checks in this order", _NEED, _C, "C"),
    ),
)

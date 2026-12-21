"""Fact group `object_lidar`: lidar evidence inside each label box.

`lidar_blocked_share` is experimental: from the lidar position, look at the rays that pass through the box's angle
range at 30-100 % of its height; the share that stops more than `front_gap_m` in front of the box is the blocked
share. Unknown with fewer than `min_rays` rays. Rays without a return are not stored in the data, so they are not seen.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from sensor_state.core.model import PointSet, RecordingData
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.facts._common import (
    STATUS_NO_SENSOR,
    STATUS_OK,
    aligned_keys,
    col,
    iter_objects,
    object_key_col,
    status_col,
)
from sensor_state.facts._geometry import box_coordinates, box_corners_xy


@dataclass(frozen=True)
class Params:
    margin_m: float = 0.1  # box is enlarged by this on every side
    ground_clearance_m: float = 0.15  # points lower than this above the box bottom are ground
    origin_default_m: list[float] = field(default_factory=lambda: [1.4, 0.0, 2.0])  # used when the origin is not known
    origin_min_z_m: float = 0.5  # a calibrated origin lower than this is taken as "not known"
    min_ray_range_m: float = 1.5
    front_gap_m: float = 0.5
    min_rays: int = 5


class _Rays:
    """All points of a frame as rays from the lidar, sorted by azimuth."""

    def __init__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, origin: tuple[float, float, float]) -> None:
        ox, oy, oz = origin
        self.origin = origin
        az = np.arctan2(y - oy, x - ox)
        order = np.argsort(az, kind="stable")
        self.az = az[order]
        self.r = np.hypot(x - ox, y - oy)[order]
        self.z = z[order]
        self.oz = oz


def _blocked_share(rays: _Rays, cx: float, cy: float, cz: float, length: float, width: float, height: float,
                   yaw: float, p: Params) -> float | None:
    ox, oy, oz = rays.origin
    dist = math.hypot(cx - ox, cy - oy)
    if dist <= 0:
        return None
    corners = box_corners_xy(cx, cy, length, width, yaw)
    a0 = math.atan2(cy - oy, cx - ox)
    da = [(math.atan2(y - oy, x - ox) - a0 + math.pi) % (2 * math.pi) - math.pi for x, y in corners]
    ranges = [math.hypot(x - ox, y - oy) for x, y in corners]
    near, far = min(ranges), max(ranges)
    e_lo, e_hi = (cz - 0.2 * height - oz) / dist, (cz + 0.5 * height - oz) / dist
    front = hit = behind = 0
    for shift in (0.0, 2 * math.pi, -2 * math.pi):
        lo = int(np.searchsorted(rays.az, a0 + min(da) + shift, side="left"))
        hi = int(np.searchsorted(rays.az, a0 + max(da) + shift, side="right"))
        r, z = rays.r[lo:hi], rays.z[lo:hi]
        elev = (z - oz) / np.maximum(r, 1e-9)
        use = (r > p.min_ray_range_m) & (elev >= e_lo) & (elev <= e_hi)
        r = r[use]
        front += int(np.count_nonzero(r < near - p.front_gap_m))
        hit += int(np.count_nonzero((r >= near - p.front_gap_m) & (r <= far + p.front_gap_m)))
        behind += int(np.count_nonzero(r > far + p.front_gap_m))
    total = front + hit + behind
    return front / total if total >= p.min_rays else None


def compute(data: RecordingData, inputs: Mapping[str, Columns], params: Params) -> Columns:
    obj_keys = aligned_keys(data, inputs)
    n = len(obj_keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(obj_keys)
    cols["lidar_status"] = [STATUS_NO_SENSOR] * n
    org = data.calibration.lidar_origin_m
    origin = tuple(org) if org is not None and org[2] > params.origin_min_z_m else tuple(params.origin_default_m)
    current: tuple[int, PointSet | None, _Rays | None] | None = None
    for row, (fi, b) in enumerate(iter_objects(data)):
        if current is None or current[0] != fi:
            ps = data.points(fi, "lidar")
            current = (fi, ps, _Rays(ps.columns["x_m"], ps.columns["y_m"], ps.columns["z_m"], origin) if ps else None)  # type: ignore[arg-type]
        _, ps, rays = current
        if ps is None or rays is None:
            continue
        cx, cy, cz = b.center
        length, width, height = b.size
        c = ps.columns
        reach = math.hypot(length, width) / 2 + 2 * params.margin_m
        near = np.flatnonzero((np.abs(c["x_m"] - cx) < reach) & (np.abs(c["y_m"] - cy) < reach))
        u, v = box_coordinates(c["x_m"][near], c["y_m"][near], cx, cy, b.yaw_rad)
        z = c["z_m"][near]
        m = params.margin_m
        keep = (
            (np.abs(u) <= length / 2 + m)
            & (np.abs(v) <= width / 2 + m)
            & (np.abs(z - cz) <= height / 2 + m)
            & (z > cz - height / 2 + params.ground_clearance_m)
        )
        u = u[keep]
        cols["lidar_status"][row] = STATUS_OK
        cols["lidar_points"][row] = int(u.size)
        cols["lidar_length_cover"][row] = min(float((u.max() - u.min()) / length), 1.0) if u.size and length > 0 else 0.0
        cols["lidar_blocked_share"][row] = _blocked_share(rays, cx, cy, cz, length, width, height, b.yaw_rad, params)
    return cols


_L = "lidar points inside the label box"
_NEED = "no lidar sample"

SPEC = FactSpec(
    name="object_lidar",
    version=1,
    level="object",
    description="Lidar evidence per object: points, visible part of the length, blocked share (experimental).",
    needs=("object",),
    params=Params,
    compute=compute,
    sensors=("lidar",),
    columns=(
        object_key_col(),
        status_col("lidar_status", "reason for empty lidar values"),
        col("lidar_points", "int", "count", "points in the box (0 when the lidar sample has none)", _NEED, _L),
        col("lidar_length_cover", "real", "", "visible part of the length, 0-1 (0 without points)", _NEED, _L, "B"),
        col("lidar_blocked_share", "real", "", "share of rays that stop in front of the box; experimental, not for release questions until checked by eye", f"{_NEED}, or fewer than min_rays rays", _L, "C"),
    ),
)

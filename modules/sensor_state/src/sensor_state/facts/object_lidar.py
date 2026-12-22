"""Fact group `object_lidar`: lidar evidence inside each label box.

`lidar_blocked_share` is experimental: from the lidar position, look at the rays that pass through the box's angle
range at 30-100 % of its height; the share that stops more than `front_gap_m` in front of the box is the blocked
share. Unknown with fewer than `min_rays` rays. Rays without a return are not stored in the data, so they are not seen.
"""

from __future__ import annotations

import math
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
from sensor_state.core.model import PointSet
from sensor_state.core.spec import Columns, FactSpec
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
    """All points of a frame as rays from the lidar (azimuth, range in the ground plane, height)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, origin: tuple[float, float, float]) -> None:
        ox, oy, _ = origin
        self.origin = origin
        self.az = np.arctan2(y - oy, x - ox)
        self.r = np.hypot(x - ox, y - oy)
        self.z = z
        known = self.az[~np.isnan(self.az)]
        self.az_min = float(known.min()) if known.size else math.inf
        self.az_max = float(known.max()) if known.size else -math.inf
        self._sorted: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def in_range(self, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        """Range and height of the rays with ``lo <= azimuth <= hi``: those between ``searchsorted(lo, "left")`` and
        ``searchsorted(hi, "right")`` in the rays sorted by azimuth (NaN last), found without sorting."""
        if math.isnan(lo) or math.isnan(hi):  # the slice of the sorted rays is not an azimuth range: sort
            if self._sorted is None:
                order = np.argsort(self.az, kind="stable")
                self._sorted = (self.az[order], self.r[order], self.z[order])
            az, r, z = self._sorted
            i, j = int(np.searchsorted(az, lo, side="left")), int(np.searchsorted(az, hi, side="right"))
            return r[i:j], z[i:j]
        if hi < self.az_min or lo > self.az_max:
            return self.r[:0], self.z[:0]
        pick = np.flatnonzero((self.az >= lo) & (self.az <= hi))
        return self.r[pick], self.z[pick]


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
        r, z = rays.in_range(a0 + min(da) + shift, a0 + max(da) + shift)
        elev = (z - oz) / np.maximum(r, 1e-9)
        use = (r > p.min_ray_range_m) & (elev >= e_lo) & (elev <= e_hi)
        r = r[use]
        front += int(np.count_nonzero(r < near - p.front_gap_m))
        hit += int(np.count_nonzero((r >= near - p.front_gap_m) & (r <= far + p.front_gap_m)))
        behind += int(np.count_nonzero(r > far + p.front_gap_m))
    total = front + hit + behind
    return front / total if total >= p.min_rays else None


class _Near:
    """``np.flatnonzero((np.abs(x - cx) < reach) & (np.abs(y - cy) < reach))`` with reused buffers (a frame has
    several 100 000 points; fresh arrays of that size per object are slow to get)."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.axes = ((x, np.empty(x.shape, bool)), (y, np.empty(y.shape, bool)))
        self.diff: dict[np.dtype, np.ndarray] = {}

    def __call__(self, cx: float, cy: float, reach: float) -> np.ndarray:
        for (v, m), c in zip(self.axes, (cx, cy), strict=True):
            dt = np.result_type(v, c)  # the type of v - c
            d = self.diff.get(dt)
            if d is None:
                d = self.diff[dt] = np.empty(v.shape, dt)
            np.subtract(v, c, out=d)
            np.abs(d, out=d)
            np.less(d, reach, out=m)
        (_, m1), (_, m2) = self.axes
        np.logical_and(m1, m2, out=m1)
        return np.flatnonzero(m1)


def compute(ctx: Context) -> Columns:
    data, params = ctx.recording, ctx.params
    obj_keys = aligned_keys(ctx)
    n = len(obj_keys)
    cols: Columns = {c.name: [None] * n for c in SPEC.columns}
    cols["object_key"] = list(obj_keys)
    cols["lidar_status"] = [STATUS_NO_SENSOR] * n
    org = data.calibration.lidar_origin_m
    origin = tuple(org) if org is not None and org[2] > params.origin_min_z_m else tuple(params.origin_default_m)
    current: tuple[int, PointSet | None, _Rays | None, _Near | None] | None = None
    for row, (fi, b) in enumerate(iter_objects(data)):
        if current is None or current[0] != fi:
            ps = data.points(fi, "lidar")
            if ps:
                c = ps.columns
                current = (fi, ps, _Rays(c["x_m"], c["y_m"], c["z_m"], origin), _Near(c["x_m"], c["y_m"]))  # type: ignore[arg-type]
            else:
                current = (fi, ps, None, None)
        _, ps, rays, find_near = current
        if ps is None or rays is None or find_near is None:
            continue
        cx, cy, cz = b.center
        length, width, height = b.size
        c = ps.columns
        reach = math.hypot(length, width) / 2 + 2 * params.margin_m
        near = find_near(cx, cy, reach)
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

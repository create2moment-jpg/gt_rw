"""The faster object_lidar and object_radar give exactly the values of their first, plain versions (copied below as
the reference) on random scenes: same counts, same floats bit for bit, same empty values."""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sensor_state.core.model import EgoState, FrameInfo, PointSet
from sensor_state.facts import object_lidar, object_radar
from sensor_state.facts._geometry import box_coordinates, box_corners_xy
from sensor_state.readers.synthetic import box

# -- reference: the code before the speed-up --------------------------------------------------------------------------


class _RefRays:
    def __init__(self, x, y, z, origin):
        ox, oy, oz = origin
        self.origin = origin
        az = np.arctan2(y - oy, x - ox)
        order = np.argsort(az, kind="stable")
        self.az = az[order]
        self.r = np.hypot(x - ox, y - oy)[order]
        self.z = z[order]
        self.oz = oz


def _ref_blocked_share(rays, cx, cy, cz, length, width, height, yaw, p):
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


def _ref_lidar(ctx):
    data, params = ctx.recording, ctx.params
    n = len(ctx.keys)
    cols: dict[str, list[Any]] = {c.name: [None] * n for c in object_lidar.SPEC.columns}
    cols["object_key"] = list(ctx.keys)
    cols["lidar_status"] = ["no_sensor"] * n
    org = data.calibration.lidar_origin_m
    origin = tuple(org) if org is not None and org[2] > params.origin_min_z_m else tuple(params.origin_default_m)
    current = None
    for row, (fi, b) in enumerate((fi, b) for fi, bs in enumerate(data.labels) for b in bs):
        if current is None or current[0] != fi:
            ps = data.points(fi, "lidar")
            current = (fi, ps, _RefRays(ps.columns["x_m"], ps.columns["y_m"], ps.columns["z_m"], origin) if ps else None)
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
        keep = ((np.abs(u) <= length / 2 + m) & (np.abs(v) <= width / 2 + m) & (np.abs(z - cz) <= height / 2 + m)
                & (z > cz - height / 2 + params.ground_clearance_m))
        u = u[keep]
        cols["lidar_status"][row] = "ok"
        cols["lidar_points"][row] = int(u.size)
        cols["lidar_length_cover"][row] = min(float((u.max() - u.min()) / length), 1.0) if u.size and length > 0 else 0.0
        cols["lidar_blocked_share"][row] = _ref_blocked_share(rays, cx, cy, cz, length, width, height, b.yaw_rad, params)
    return cols


def _ref_radar(ctx):
    data, params = ctx.recording, ctx.params
    motion = ctx.input("object_motion")
    n = len(ctx.keys)
    cols: dict[str, list[Any]] = {c.name: [None] * n for c in object_radar.SPEC.columns}
    cols["object_key"] = list(ctx.keys)
    cols["radar_status"] = ["no_sensor"] * n
    cloud = {}
    for row, (fi, b) in enumerate((fi, b) for fi, bs in enumerate(data.labels) for b in bs):
        if fi not in cloud:
            cloud[fi] = data.points(fi, "radar")
        ps = cloud[fi]
        if ps is None:
            continue
        cx, cy, _ = b.center
        length, width, _ = b.size
        c = ps.columns
        idx = object_radar._inside(c["x_m"], c["y_m"], cx, cy, length, width, b.yaw_rad, params.margin_m)
        frame = data.frames[fi]
        offset_s = (frame.offsets_ms.get("radar") or 0.0) / 1e3
        age_s = offset_s + c["dt_s"]
        cols["radar_points"][row] = int(idx.size)
        cols["radar_scans"][row] = len(np.unique(np.stack([c["sensor_id"][idx], c["dt_s"][idx]], axis=1), axis=0))
        cols["radar_sensors"][row] = len(np.unique(c["sensor_id"][idx]))
        if idx.size:
            cols["radar_newest_age_ms"][row] = float(-np.max(age_s[idx]) * 1000.0)
            cols["radar_rcs_mean_dbsm"][row] = float(np.mean(c["rcs_dbsm"][idx]))
            cols["radar_snr_mean"][row] = float(np.mean(c["snr"][idx]))
        vx, vy = motion["vx_m_s"][row], motion["vy_m_s"][row]
        if vx is None or vy is None:
            cols["radar_status"][row] = "no_track"
            continue
        cols["radar_status"][row] = "ok"
        px, py = object_radar._at_label_time(c, offset_s, frame.ego)
        moved = object_radar._inside(px - vx * age_s, py - vy * age_s, cx, cy, length, width, b.yaw_rad, params.margin_m)
        cols["radar_points_moved"][row] = int(moved.size)
        dist = math.hypot(cx, cy)
        # rule A3: no speed difference where the unknown radar position could change the expected value too much
        view_error = abs(vx * cy - vy * cx) / dist * params.radar_offset_m / dist if dist > 0 else math.inf
        if idx.size >= params.min_points_speed and dist > 0 and view_error <= params.max_view_error_m_s:
            expected = (vx * cx + vy * cy) / dist
            cols["radar_speed_diff_m_s"][row] = float(np.median(c["radial_speed_m_s"][idx]) - expected)
    return cols


# -- random scenes ----------------------------------------------------------------------------------------------------


def _scene(seed: int) -> tuple[SimpleNamespace, dict[str, list[Any]]]:
    rng = np.random.default_rng(seed)
    n_frames = 4
    labels, lidar, radar, frames, vx, vy = [], [], [], [], [], []
    for fi in range(n_frames):
        boxes = []
        for k in range(int(rng.integers(0, 9))):
            # some boxes straight behind the lidar (azimuth near +-180 degrees), at the origin, tiny or long
            where = rng.choice(["any", "behind", "origin"], p=[0.7, 0.2, 0.1])
            if where == "behind":
                c = (-float(rng.uniform(3, 30)), float(rng.normal(0, 0.5)), float(rng.normal(0.8, 0.5)))
            elif where == "origin":
                c = (1.4, 0.0, 1.0)
            else:
                c = (float(rng.uniform(-40, 40)), float(rng.uniform(-40, 40)), float(rng.normal(0.8, 0.5)))
            size = (float(rng.choice([0.05, rng.uniform(0.5, 12)])), float(rng.uniform(0.05, 3)), float(rng.uniform(0.05, 4)))
            boxes.append(box(k, c, size, float(rng.uniform(-4, 4))))
            vx.append(None if rng.random() < 0.2 else float(rng.normal(0, 8)))
            vy.append(float(rng.normal(0, 2)))
        labels.append(boxes)
        n = int(rng.integers(0, 6000))
        pts = np.column_stack([rng.uniform(-50, 50, n), rng.uniform(-50, 50, n), rng.uniform(-1, 4, n)])
        for b in boxes:  # points in and around every box
            m = int(rng.integers(0, 300))
            pts = np.vstack([pts, np.asarray(b.center) + rng.normal(0, 1.5, (m, 3))])
        if fi == 2 and len(pts):
            pts[0] = [math.nan, 1.0, 1.0]  # a point without a position
            pts[-1] = [1.4, 0.0, 2.0]  # a point at the lidar
        lidar.append(None if fi == 3 else PointSet({"x_m": pts[:, 0].copy(), "y_m": pts[:, 1].copy(), "z_m": pts[:, 2].copy()}))
        r = int(rng.integers(0, 400))
        rp = pts[rng.integers(0, len(pts), r)] if len(pts) else np.zeros((0, 3))
        radar.append(None if fi == 1 else PointSet({
            "x_m": rp[:, 0] + rng.normal(0, 0.3, r), "y_m": rp[:, 1] + rng.normal(0, 0.3, r), "z_m": rp[:, 2],
            "dt_s": -rng.choice([0.0, 0.02, 0.05, 0.1], r), "rcs_dbsm": rng.normal(5, 3, r), "snr": rng.normal(20, 5, r),
            "sensor_id": rng.integers(1, 5, r).astype(float), "radial_speed_m_s": rng.normal(0, 5, r)}))
        ego = None if fi == 0 else EgoState(float(rng.uniform(0, 30)), 0.0, float(rng.normal(0, 10)), np.eye(3), np.zeros(3))
        off = {"radar": None if fi == 2 else float(rng.normal(0, 30)), "lidar": 0.0}
        frames.append(FrameInfo(fi, fi * 100_000_000, True, off, ego, {"radar": None, "lidar": None}))
    origin = None if seed % 3 == 0 else [1.4, 0.0, 2.0] if seed % 3 == 1 else [1.0, 0.2, 0.3]
    data = SimpleNamespace(labels=labels, frames=frames, calibration=SimpleNamespace(lidar_origin_m=origin),
                           points=lambda fi, s: (lidar if s == "lidar" else radar)[fi])
    return data, {"vx_m_s": vx, "vy_m_s": vy}


def _ctx(data, motion, params):
    keys = [f"k{i}" for i in range(sum(len(b) for b in data.labels))]
    return SimpleNamespace(recording=data, params=params, keys=keys, input=lambda name: motion)


def _same(a: dict[str, list[Any]], b: dict[str, list[Any]]) -> None:
    assert list(a) == list(b)
    for name in a:
        for x, y in zip(a[name], b[name], strict=True):
            assert type(x) is type(y), (name, x, y)
            if isinstance(x, float):
                assert struct.pack("<d", x) == struct.pack("<d", y), (name, x, y)
            else:
                assert x == y, (name, x, y)


@pytest.mark.parametrize("seed", range(30))
def test_lidar_matches_the_plain_version(seed):
    data, motion = _scene(seed)
    for params in (object_lidar.Params(), object_lidar.Params(margin_m=0.5, min_rays=1, front_gap_m=0.0)):
        ctx = _ctx(data, motion, params)
        _same(object_lidar.compute(ctx), _ref_lidar(ctx))  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(30))
def test_radar_matches_the_plain_version(seed):
    data, motion = _scene(seed)
    for params in (object_radar.Params(), object_radar.Params(margin_m=0.0, min_points_speed=1)):
        ctx = _ctx(data, motion, params)
        _same(object_radar.compute(ctx), _ref_radar(ctx))  # type: ignore[arg-type]


def test_rays_in_range_is_the_sorted_slice():
    """``in_range`` against searchsorted on the sorted rays, with NaN azimuths, edges exactly on rays and NaN or
    infinite bounds."""
    rng = np.random.default_rng(7)
    x, y = rng.normal(0, 10, 3000), rng.normal(0, 10, 3000)
    x[:20] = np.nan
    x[20:40], y[20:40] = -5.0, 0.0  # azimuth exactly pi
    z = rng.normal(0, 1, 3000)
    rays, ref = object_lidar._Rays(x, y, z, (0.0, 0.0, 0.0)), _RefRays(x, y, z, (0.0, 0.0, 0.0))
    picks = [*rng.uniform(-7, 7, (200, 2)).tolist(), [math.pi, math.pi], [-math.pi, math.pi],
             [float(ref.az[100]), float(ref.az[100])], [math.nan, 1.0], [0.0, math.nan], [-math.inf, math.inf],
             [2.0, 1.0]]
    for lo, hi in picks:
        r, zz = rays.in_range(lo, hi)
        i, j = int(np.searchsorted(ref.az, lo, side="left")), int(np.searchsorted(ref.az, hi, side="right"))
        assert sorted(map(repr, zip(r.tolist(), zz.tolist(), strict=True))) == sorted(map(repr, zip(ref.r[i:j].tolist(), ref.z[i:j].tolist(), strict=True)))

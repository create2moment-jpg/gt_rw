"""Projection of boxes into camera images (not a fact group). Geometry only: it says nothing about occlusion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from sensor_state.core.model import Calibration, CameraCalibration, LabelBox


@dataclass(frozen=True)
class FallbackFov:
    """Parameters of a stand-in camera for datasets that deliver no camera calibration: position in the car, viewing
    direction and opening angles. Off while ``fallback_name`` is empty. No built-in values: they must come from the
    dataset's own documentation. The camera is named ``fov:<name>``, so results that rest on it are recognisable."""

    fallback_name: str = ""
    fallback_position_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    fallback_yaw_deg: float = 0.0  # 0 forward, left positive
    fallback_h_deg: float = 0.0  # horizontal opening angle, 0 < h < 180
    fallback_v_deg: float = 0.0  # vertical opening angle, 0 < v < 180


FALLBACK_PARAMS = tuple(f.name for f in fields(FallbackFov))


def look_rotation(yaw_deg: float) -> np.ndarray:
    """Camera axes (x right, y down, z forward) in car axes for a level camera looking along ``yaw_deg``."""
    a = math.radians(yaw_deg)
    fwd, left = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
    return np.stack([-left, np.array([0.0, 0.0, -1.0]), fwd], axis=1)


def fov_camera(p: FallbackFov) -> CameraCalibration:
    """Pinhole equivalent of the fallback description: 1000 px wide, square pixels, principal point in the middle."""
    if not (0.0 < p.fallback_h_deg < 180.0 and 0.0 < p.fallback_v_deg < 180.0 and len(p.fallback_position_m) == 3):
        raise ValueError("fallback camera needs 0 < fallback_h_deg < 180, 0 < fallback_v_deg < 180 and a 3-value position")
    f = 500.0 / math.tan(math.radians(p.fallback_h_deg) / 2)
    h = max(1, round(2 * f * math.tan(math.radians(p.fallback_v_deg) / 2)))
    return CameraCalibration((1000, h), (f, f), (500.0, h / 2), look_rotation(p.fallback_yaw_deg),
                             np.asarray(p.fallback_position_m, dtype=float), model="fov")


def all_cameras(cal: Calibration, p: Any) -> dict[str, CameraCalibration]:
    """Cameras by name: the calibrated ones, or, when the dataset has none, the fallback camera ``fov:<name>``."""
    if cal.cameras:
        return {k: cal.cameras[k] for k in sorted(cal.cameras)}
    return {"fov:" + p.fallback_name: fov_camera(p)} if p.fallback_name else {}


def segment_hits(origin: np.ndarray, pts: np.ndarray, centres: np.ndarray, halves: np.ndarray,
                 yaws: np.ndarray) -> np.ndarray:
    """(boxes, points) bool: does the segment from ``origin`` to the point pass through the box before it ends at the
    point? Boxes are upright (yaw only), centres and half sizes (m, 3). A point inside a box counts as hit; a box
    that contains the origin is never a hit (it cannot be in front of the camera)."""
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]

    def local(P: np.ndarray) -> np.ndarray:
        d = P[None, :, :] - centres[:, None, :]
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)

    o, e = local(origin[None, :]), local(pts)
    d = e - o
    h = halves[:, None, :]
    parallel = np.abs(d) < 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-h - o) / d, (h - o) / d
    inside = np.abs(o) <= h
    lo = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)).max(axis=-1)
    hi = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)).min(axis=-1)
    hit = (hi >= np.maximum(lo, 0.0)) & (hi > 0.0) & (lo < 1.0 - 1e-9)
    return hit & ~inside.all(axis=-1)


def object_rows_by_frame(rows: Sequence[tuple[int, LabelBox]]) -> dict[int, list[int]]:
    """Frame -> row numbers of its object boxes: the boxes that can hide something (ignore regions never do)."""
    out: dict[int, list[int]] = {}
    for r, (frame_index, b) in enumerate(rows):
        if b.kind == "object":
            out.setdefault(frame_index, []).append(r)
    return out


def occluders(rows: Sequence[tuple[int, LabelBox]], in_frame: Sequence[int], r: int) -> list[int]:
    """The rows of ``in_frame`` that can hide the box of row ``r``: not the box itself and no box of the same track."""
    track = rows[r][1].track_id
    return [o for o in in_frame if o != r and not (track is not None and rows[o][1].track_id == track)]


def hidden_by_boxes(cam: CameraCalibration, samples: np.ndarray, boxes: Sequence[LabelBox]) -> tuple[np.ndarray, int | None]:
    """Which samples lie behind at least one of ``boxes`` as seen from the camera (bool per sample), and the index of the box
    that hides most of them (on a tie the one nearer to the camera; None: nothing is hidden)."""
    if not boxes or not len(samples):
        return np.zeros(len(samples), dtype=bool), None
    centres = np.array([b.center for b in boxes])
    hits = segment_hits(cam.translation, samples, centres, np.array([b.size for b in boxes]) / 2,
                        np.array([b.yaw_rad for b in boxes]))
    counts = hits.sum(axis=1)
    if counts.max() == 0:
        return hits.any(axis=0), None
    near = np.hypot(*(centres[:, :2] - cam.translation[:2]).T)
    return hits.any(axis=0), int(np.lexsort((near, -counts))[0])


def box_samples(cx: float, cy: float, cz: float, length: float, width: float, height: float, yaw: float,
                n: int) -> np.ndarray:
    """``n**3`` points at the cell centres of an n x n x n grid inside the box, car coordinates: equal shares of the
    volume. Row 0 is not the centre; add the centre yourself when you need it."""
    g = (np.arange(n) + 0.5) / n - 0.5
    a, b, c = np.meshgrid(g * length, g * width, g * height, indexing="ij")
    c_, s_ = np.cos(yaw), np.sin(yaw)
    x, y = a.ravel(), b.ravel()
    return np.stack([cx + c_ * x - s_ * y, cy + s_ * x + c_ * y, cz + c.ravel()], axis=1)


def in_image(cam: CameraCalibration, pts: np.ndarray, near_m: float) -> np.ndarray:
    """Which car-coordinate points land inside the image. A point at or behind the near plane (depth <= near_m) is
    outside, so boxes crossing the image plane are handled point by point and nothing is divided by a tiny depth. For
    the cylinder models, whose image can reach beyond 90 degrees, near means the horizontal distance to the camera."""
    p = (pts - cam.translation) @ cam.rotation  # R^T (p - t)
    if cam.model in ("cylinder", "deformed_cylinder"):
        return _in_cylinder(cam, p, near_m)
    if cam.model not in ("pinhole", "fov"):
        raise ValueError(f"camera model '{cam.model}' is not supported")
    z = p[:, 2]
    front = z > near_m
    zz = np.where(front, z, 1.0)
    u = cam.focal_px[0] * p[:, 0] / zz + cam.principal_px[0]
    v = cam.focal_px[1] * p[:, 1] / zz + cam.principal_px[1]
    w, h = cam.image_size_px
    return front & (u >= 0) & (u <= w) & (v >= 0) & (v <= h)


def _in_cylinder(cam: CameraCalibration, p: np.ndarray, near_m: float) -> np.ndarray:
    """``p`` in camera axes. Same formulas as the dataset's own rectification: (deformed) cylinder with a fisheye part
    above and below the cut angle."""
    x, y, z = p.T
    r = np.hypot(x, z)
    ok = r > near_m
    r = np.where(ok, r, 1.0)
    un, vn = np.arctan2(x, z), y / r  # in units of the focal length, from the principal point
    alpha, cut = np.arctan2(y, r), cam.cut_angle_rad
    if cam.model == "deformed_cylinder" and cut > 0.0:
        far = np.abs(alpha) > cut
        ch, sign = math.tan(cut), np.sign(alpha)
        beta = alpha - sign * np.arcsin(np.clip(ch * np.cos(alpha), -1.0, 1.0))
        sx, sy, sz = np.cos(beta) * x / r, np.sin(beta), np.cos(beta) * z / r
        rd = np.maximum(np.hypot(sx, sy), 1e-6)
        f = np.arctan2(rd, sz) / rd
        u2 = sx * f
        squeeze = 1.0 - 0.329594 * (u2 * 2.0 / math.pi) ** 2  # constant of the rectification
        un = np.where(far, u2, un)
        vn = np.where(far, sign * ch + sy * f * squeeze, vn)
    u, v = cam.focal_px[0] * un + cam.principal_px[0], cam.focal_px[1] * vn + cam.principal_px[1]
    w, h = cam.image_size_px
    return ok & (u >= 0) & (u <= w) & (v >= 0) & (v <= h)

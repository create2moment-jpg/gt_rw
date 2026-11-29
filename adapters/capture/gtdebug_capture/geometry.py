"""Pure-Python geometry mirroring the GT model (stdlib only).

Mirrored reference code (paths relative to xtorch_usecases/src/xtorch_usecases/multimodal/, SD = tasks/sparse_detection):

- ``vehicle_to_camera``      <- SD/deformable_cross_attention.py:222-230 (VehicleToCameraCoordinates.forward)
                                Extrinsics are camera->vehicle [R|t] (row-major r_xx r_xy r_xz t_x / ...,
                                SD/deformable_cross_attention.py:24-50); the model applies the inverse:
                                pc = R^T (p - t).
- ``cylindrical_project``    <- SD/deformable_cross_attention.py:268-284 (CameraToImageCoordinates.forward):
                                valid = z > 0.5; z clamped to >= 0.5;  u = u0 + fu*atan(x/z);
                                v = v0 + fv*y/sqrt(x^2+z^2).  (atan(x/z) == atan2(x, z) for z > 0.)
- ``normalize_for_grid_sample`` <- SD/deformable_cross_attention.py:286-290 (normalisation, clamp to +-1.1 and
                                u := 1.1 for invalid points; grid_sample uses align_corners=False, :689-695).
- ``yaw_from_model_orientation`` <- SD/fusion_head.py:468 (Quaternion.from_rotation_vector_2d(orientation.flip(-1)))
                                + xtorch/src/xtorch/geometry/transformation/quaternion.py:93-102 and :288 (to_yaw).
- ``yaw_from_rotation_matrix`` <- MM/utils/bbox.py:351-352 (GT yaw = atan2(R[1,0], R[0,0])).
- ``size_from_log``          <- SD/fusion_head.py:467 (dimension = exp(log(l, w, h))); GT encodes log(l,w,h) in
                                xtorch/src/xtorch/nn/heads/object_detection/box3d.py:101-128.

Validity rule of the bundle (schemas/README.md): z > 0.5 and 0 <= u < W and 0 <= v < H. The model itself only
masks z <= 0.5 (u := 1.1); out-of-image points with z > 0.5 are zero-padded by grid_sample.
"""

from __future__ import annotations

import math
from typing import Sequence

MIN_VALID_Z = 0.5  # SD/deformable_cross_attention.py:273
GRID_CLAMP = 1.1  # SD/deformable_cross_attention.py:289-290

Vec3 = Sequence[float]
Mat3 = Sequence[Sequence[float]]


def vehicle_to_camera(p: Vec3, R: Mat3, t: Vec3) -> tuple[float, float, float]:
    """Vehicle point -> camera frame (z forward, x right, y down), pc = R^T (p - t)."""
    x, y, z = p[0] - t[0], p[1] - t[1], p[2] - t[2]
    # x_cam = r_xx*x + r_yx*y + r_zx*z  (column 0 of R), etc.
    x_cam = R[0][0] * x + R[1][0] * y + R[2][0] * z
    y_cam = R[0][1] * x + R[1][1] * y + R[2][1] * z
    z_cam = R[0][2] * x + R[1][2] * y + R[2][2] * z
    return x_cam, y_cam, z_cam


def cylindrical_project(
    pc: Vec3, fu: float, fv: float, u0: float, v0: float, x_cam_clamp: float | None = None
) -> tuple[float, float, bool]:
    """Camera point -> pixel (u, v) exactly as the model computes it, plus the model's z-validity flag.

    ``x_cam_clamp`` mirrors the optional clamp of CameraToImageCoordinates (unused in the GT config: the module is
    built with the default None at SD/deformable_cross_attention.py:304).
    """
    x, y, z = float(pc[0]), float(pc[1]), float(pc[2])
    valid = z > MIN_VALID_Z
    z = max(z, MIN_VALID_Z)
    if x_cam_clamp is not None:
        valid = valid and abs(x) <= x_cam_clamp
        x = min(max(x, -x_cam_clamp), x_cam_clamp)
    u = u0 + fu * math.atan(x / z)
    v = v0 + fv * (y / math.sqrt(x * x + z * z))
    return u, v, valid


def is_valid_projection(u: float, v: float, z_cam: float, width: float, height: float) -> bool:
    """Bundle validity rule: in front of the camera (z > 0.5) and inside the image."""
    return z_cam > MIN_VALID_Z and 0.0 <= u < width and 0.0 <= v < height


def normalize_for_grid_sample(u: float, v: float, model_valid: bool, width: float, height: float) -> tuple[float, float]:
    """Pixel -> normalized grid coordinates exactly as fed to grid_sample (including clamps and invalid marker)."""
    un = u / (0.5 * width) - 1.0
    vn = v / (0.5 * height) - 1.0
    un = min(max(un, -GRID_CLAMP), GRID_CLAMP) if model_valid else GRID_CLAMP
    vn = min(max(vn, -GRID_CLAMP), GRID_CLAMP)
    return un, vn


def pixel_from_normalized(n: float, size: float) -> float:
    """Inverse of the normalisation (align_corners=False convention: -1 = left edge, +1 = right edge)."""
    return (n + 1.0) * 0.5 * size


def project_vehicle_point(p: Vec3, camera: dict) -> dict:
    """Project one vehicle-frame point with a frame-JSON camera dict.

    ``camera`` = {"R": 3x3, "t": [3], "intrinsics": {"fu","fv","u0","v0"}, "image_size": [W, H]}.
    Returns {"u","v","z_cam","valid","model_valid","grid": (un, vn)}.
    """
    R, t = camera["R"], camera["t"]
    k = camera["intrinsics"]
    width, height = camera["image_size"]
    pc = vehicle_to_camera(p, R, t)
    u, v, model_valid = cylindrical_project(pc, k["fu"], k["fv"], k["u0"], k["v0"])
    return {
        "u": u,
        "v": v,
        "z_cam": pc[2],
        "model_valid": model_valid,
        "valid": is_valid_projection(u, v, pc[2], width, height),
        "grid": normalize_for_grid_sample(u, v, model_valid, width, height),
    }


# ----------------------------------------------------------------------------------------------------------------
# Box conversions
# ----------------------------------------------------------------------------------------------------------------


def wrap_yaw(yaw: float) -> float:
    """Wrap to (-pi, pi]."""
    y = math.fmod(yaw + math.pi, 2.0 * math.pi)
    if y <= 0.0:
        y += 2.0 * math.pi
    return y - math.pi


def yaw_from_sin_cos(s: float, c: float) -> float:
    """Plain atan2 of the (sin, cos) regression output (equal to the model's decode for any non-zero vector)."""
    return math.atan2(s, c)


def quaternion_xyzw_from_model_orientation(s: float, c_raw: float) -> tuple[float, float, float, float]:
    """Mirror of Quaternion.from_rotation_vector_2d((cos, sin)) (quaternion.py:93-102).

    The model passes ``orientation.flip(-1)`` = (cos, sin); the cosine is normalised, the sign of the *raw* sine is
    used. F.normalize uses eps=1e-12, so a zero vector gives c = 0.
    """
    norm = math.hypot(c_raw, s)
    c = c_raw / max(norm, 1e-12)
    cos_half = math.sqrt(max((1.0 + c) * 0.5, 0.0))
    sin_half = math.sqrt(max((1.0 - c) * 0.5, 0.0))
    if s < 0:
        sin_half = -sin_half
    return 0.0, 0.0, sin_half, cos_half


def yaw_from_quaternion_xyzw(q: Sequence[float]) -> float:
    """Mirror of xtorch Quaternion.to_yaw (quaternion.py:288): atan2(2(wz - xy), 1 - 2(y^2 + z^2))."""
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z - x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_from_model_orientation(s: float, c: float) -> float:
    """Yaw the decoder reports for a raw (sin, cos) output (SD/fusion_head.py:468, :498)."""
    return yaw_from_quaternion_xyzw(quaternion_xyzw_from_model_orientation(s, c))


def yaw_from_rotation_matrix(R: Mat3) -> float:
    """GT yaw from a 3x3 rotation matrix (MM/utils/bbox.py:351-352)."""
    return math.atan2(R[1][0], R[0][0])


def size_from_log(log_lwh: Sequence[float]) -> list[float]:
    """Predicted size (l, w, h) from the regression output log(l, w, h)."""
    return [math.exp(float(v)) for v in log_lwh]


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)

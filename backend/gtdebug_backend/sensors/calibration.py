"""Camera calibration sanity shared by the sensor health rows and the diagnostics (P1.3): matrix / intrinsics validity
and the principal-ray projection. Stdlib only; ``geometry`` (camera group) is imported lazily."""
from __future__ import annotations

import math
from typing import Any


def _finite(*xs: Any) -> bool:
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)


def calibration_problems(cam: dict) -> list[str]:
    p = []
    R, t, intr, size = cam.get("R"), cam.get("t"), cam.get("intrinsics") or {}, cam.get("image_size")
    if not (isinstance(R, list) and len(R) == 3 and all(isinstance(row, list) and len(row) == 3 and _finite(*row) for row in R)):
        return ["R is not a finite 3x3 matrix"]
    if not (isinstance(t, list) and len(t) == 3 and _finite(*t)):
        p.append("t is not a finite 3-vector")
    for i in range(3):
        for j in range(3):
            dot = sum(R[k][i] * R[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-3:
                p.append("R is not orthonormal")
                break
        else:
            continue
        break
    det = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
           + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))
    if det < 0:
        p.append("R is a reflection (det < 0)")
    if not (_finite(intr.get("fu"), intr.get("fv"), intr.get("u0"), intr.get("v0")) and intr["fu"] > 0 and intr["fv"] > 0):
        p.append("intrinsics fu / fv / u0 / v0 missing or not positive")
    if not (isinstance(size, list) and len(size) == 2 and _finite(*size) and size[0] > 0 and size[1] > 0):
        p.append("image_size missing")
    return p


def principal_ray(cam: dict) -> tuple[float, float, bool]:
    """Project the point 10 m along the camera's optical axis (column 2 of R): must land at (u0, v0)."""
    from ..geometry import project_cylindrical
    R, t = cam["R"], cam["t"]
    p = [t[0] + 10 * R[0][2], t[1] + 10 * R[1][2], t[2] + 10 * R[2][2]]
    return project_cylindrical(p, cam)

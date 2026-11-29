"""Geometry: cylindrical camera projection and BEV box geometry (rotated IoU).

Conventions (schemas/README.md):
- Ego frame: x forward, y left, z up (metres); yaw about +z from +x.
- Camera: R is 3x3 row-major camera-to-vehicle rotation (columns = camera axes in the
  vehicle frame), t the camera position. pc = R^T (p - t). Camera frame z forward,
  x right, y down.
- cylindrical: u = u0 + fu*atan2(x, z), v = v0 + fv*y/sqrt(x^2+z^2);
  valid iff z > 0.5 and 0 <= u < W and 0 <= v < H.
- deformed cylinder (real Loomy TV cameras): intrinsics.cut_angle > 0 (rad); cylindrical for |elevation| <= cut_angle,
  shifted spherical (equidistant) parts above / below, as xtorch/camera_models/deformed_cylinder.py:87-181,184-279.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

MIN_DEPTH = 0.5


# ---------------------------------------------------------------- cameras

def camera_rotation(yaw: float, pitch: float = 0.0) -> list[list[float]]:
    """Camera-to-vehicle rotation for a camera looking along heading `yaw`.

    `pitch` > 0 tilts the optical axis downwards. Returned row-major; columns are the
    camera x (right), y (down), z (forward) axes expressed in the vehicle frame.
    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    z_c = (cy * cp, sy * cp, -sp)          # forward
    x_c = (sy, -cy, 0.0)                   # right
    # y = z x x  (down)
    y_c = (z_c[1] * x_c[2] - z_c[2] * x_c[1],
           z_c[2] * x_c[0] - z_c[0] * x_c[2],
           z_c[0] * x_c[1] - z_c[1] * x_c[0])
    return [[x_c[i], y_c[i], z_c[i]] for i in range(3)]


def vehicle_to_camera(p: Sequence[float], R: Sequence[Sequence[float]], t: Sequence[float]) -> tuple[float, float, float]:
    dx, dy, dz = p[0] - t[0], p[1] - t[1], p[2] - t[2]
    return (R[0][0] * dx + R[1][0] * dy + R[2][0] * dz,
            R[0][1] * dx + R[1][1] * dy + R[2][1] * dz,
            R[0][2] * dx + R[1][2] * dy + R[2][2] * dz)


def project_cylindrical(p: Sequence[float], cam: dict) -> tuple[float, float, bool]:
    """Project a vehicle-frame point with a frame-JSON camera dict. Returns (u, v, valid)."""
    return make_projector(cam)(p[0], p[1], p[2])


def deformed_uv(x: float, y: float, z: float, fu: float, fv: float, u0: float, v0: float,
                cut: float) -> tuple[float, float]:
    """Pixel of camera-frame (x right, y down, z forward) under the deformed cylinder model (reference
    xtorch/src/xtorch/camera_models/deformed_cylinder.py: get_deformed_cylinder_projection, _get_spherical_projection,
    _squeeze_factor)."""
    r = math.hypot(x, z)
    if r < 1e-6:
        r = 1e-6
    alpha = math.atan2(y, r)
    if abs(alpha) <= cut:
        return u0 + fu * math.atan2(x, z), v0 + fv * y / r
    ch = math.tan(cut)
    delta = math.asin(max(-1.0, min(1.0, ch * math.cos(alpha))))
    beta, shift = (alpha + delta, -ch) if alpha < -cut else (alpha - delta, ch)
    sin_phi, cos_phi = -x / r, z / r
    sx, sy, sz = -math.cos(beta) * sin_phi, math.sin(beta), math.cos(beta) * cos_phi
    rd = max(math.hypot(sx, sy), 1e-6)
    f = math.atan2(rd, sz) / rd
    u = u0 + sx * f * fu
    w = ((u - u0) / fu) * 0.6366197723675814
    return u, (v0 + shift * fv) + sy * f * (1.0 - 0.329594 * w * w) * fv


def make_projector(cam: dict):
    """Return a fast closure f(x, y, z) -> (u, v, valid) for one camera.

    `cam` has keys R, t, intrinsics {fu, fv, u0, v0}, image_size [W, H].
    u/v are always finite (v uses r = max(sqrt(x^2+z^2), 1e-6)).
    """
    R = cam["R"]
    t = cam["t"]
    intr = cam["intrinsics"]
    fu, fv, u0, v0 = float(intr["fu"]), float(intr["fv"]), float(intr["u0"]), float(intr["v0"])
    W, H = cam["image_size"]
    cut = float(intr.get("cut_angle") or 0.0)
    r00, r01, r02 = R[0]
    r10, r11, r12 = R[1]
    r20, r21, r22 = R[2]
    tx, ty, tz = t
    atan2 = math.atan2
    sqrt = math.sqrt

    def proj(x: float, y: float, z: float):
        dx, dy, dz = x - tx, y - ty, z - tz
        cx = r00 * dx + r10 * dy + r20 * dz
        cyy = r01 * dx + r11 * dy + r21 * dz
        cz = r02 * dx + r12 * dy + r22 * dz
        if cut > 0.0:
            u, v = deformed_uv(cx, cyy, cz, fu, fv, u0, v0, cut)
        else:
            u = u0 + fu * atan2(cx, cz)
            r = sqrt(cx * cx + cz * cz)
            if r < 1e-6:
                r = 1e-6
            v = v0 + fv * cyy / r
        valid = cz > MIN_DEPTH and 0.0 <= u < W and 0.0 <= v < H
        return u, v, valid

    return proj


# ---------------------------------------------------------------- boxes

def box_corners_bev(cx: float, cy: float, length: float, width: float, yaw: float) -> list[tuple[float, float]]:
    """Four BEV corners, counter-clockwise."""
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    out = []
    for lx, ly in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)):
        out.append((cx + c * lx - s * ly, cy + s * lx + c * ly))
    return out


def box_corners_3d(center: Sequence[float], size: Sequence[float], yaw: float) -> list[tuple[float, float, float]]:
    """Eight corners (bottom four then top four)."""
    bev = box_corners_bev(center[0], center[1], size[0], size[1], yaw)
    z0, z1 = center[2] - size[2] / 2.0, center[2] + size[2] / 2.0
    return [(x, y, z0) for x, y in bev] + [(x, y, z1) for x, y in bev]


def polygon_area(poly: Sequence[tuple[float, float]]) -> float:
    """Signed area (positive for counter-clockwise)."""
    n = len(poly)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def clip_polygon(subject: Sequence[tuple[float, float]], clipper: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sutherland-Hodgman: clip `subject` by convex counter-clockwise `clipper`."""
    output = list(subject)
    n = len(clipper)
    for i in range(n):
        if not output:
            break
        ax, ay = clipper[i]
        bx, by = clipper[(i + 1) % n]
        ex, ey = bx - ax, by - ay

        def inside(p):
            return ex * (p[1] - ay) - ey * (p[0] - ax) >= -1e-12

        def intersect(p, q):
            px, py = p
            qx, qy = q
            dx, dy = qx - px, qy - py
            denom = ex * dy - ey * dx
            if abs(denom) < 1e-15:
                return q
            tpar = (ex * (ay - py) - ey * (ax - px)) / denom
            return (px + tpar * dx, py + tpar * dy)

        inp = output
        output = []
        m = len(inp)
        for j in range(m):
            cur = inp[j]
            prev = inp[j - 1]
            cin, pin = inside(cur), inside(prev)
            if cin:
                if not pin:
                    output.append(intersect(prev, cur))
                output.append(cur)
            elif pin:
                output.append(intersect(prev, cur))
    return output


def _box_tuple(b) -> tuple[float, float, float, float, float]:
    if isinstance(b, dict):
        c, s, yaw = b["center"], b["size"], b["yaw"]
        return float(c[0]), float(c[1]), float(s[0]), float(s[1]), float(yaw)
    return tuple(float(v) for v in b)  # (cx, cy, l, w, yaw)


def iou_bev(a, b) -> float:
    """Rotated BEV IoU of two boxes (dicts with center/size/yaw, or (cx, cy, l, w, yaw))."""
    ax, ay, al, aw, ayaw = _box_tuple(a)
    bx, by, bl, bw, byaw = _box_tuple(b)
    if al <= 0 or aw <= 0 or bl <= 0 or bw <= 0:
        return 0.0
    # quick reject by circumscribed circles
    ra = 0.5 * math.hypot(al, aw)
    rb = 0.5 * math.hypot(bl, bw)
    if math.hypot(ax - bx, ay - by) > ra + rb:
        return 0.0
    pa = box_corners_bev(ax, ay, al, aw, ayaw)
    pb = box_corners_bev(bx, by, bl, bw, byaw)
    inter = clip_polygon(pa, pb)
    ia = abs(polygon_area(inter)) if len(inter) >= 3 else 0.0
    union = al * aw + bl * bw - ia
    if union <= 0:
        return 0.0
    return max(0.0, min(1.0, ia / union))


def point_in_box_bev(px: float, py: float, center: Sequence[float], size: Sequence[float], yaw: float) -> bool:
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - center[0], py - center[1]
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    return abs(lx) <= size[0] / 2.0 and abs(ly) <= size[1] / 2.0


def dist_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- poses

def pose_inverse(T: Sequence[Sequence[float]]) -> list[list[float]]:
    """Inverse of a 4x4 rigid transform (row-major)."""
    R = [[T[i][j] for j in range(3)] for i in range(3)]
    t = [T[i][3] for i in range(3)]
    Rt = [[R[j][i] for j in range(3)] for i in range(3)]
    ti = [-(Rt[i][0] * t[0] + Rt[i][1] * t[1] + Rt[i][2] * t[2]) for i in range(3)]
    return [Rt[0] + [ti[0]], Rt[1] + [ti[1]], Rt[2] + [ti[2]], [0.0, 0.0, 0.0, 1.0]]


def transform_point(T: Sequence[Sequence[float]], p: Iterable[float]) -> tuple[float, float, float]:
    x, y, z = p
    return (T[0][0] * x + T[0][1] * y + T[0][2] * z + T[0][3],
            T[1][0] * x + T[1][1] * y + T[1][2] * z + T[1][3],
            T[2][0] * x + T[2][1] * y + T[2][2] * z + T[2][3])


def wrap_angle(a: float) -> float:
    """Wrap to (-pi, pi]."""
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0:
        a += 2.0 * math.pi
    return a - math.pi

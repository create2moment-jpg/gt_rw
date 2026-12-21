"""numpy kernels of the scale profiles: lidar ray casting, accumulated radar, camera rendering, PNG encoding.

All randomness comes from the ``numpy.random.Generator`` passed in (seeded per frame by scale_synth), so a frame's
output depends only on (seed, profile, sequence, frame) and not on the worker that computes it.

Lidar: a spinning multi-beam lidar is ray-cast against vertical prisms (OBBs with z0..z1: GT boxes, buildings,
vegetation, poles, signs, curbs, guard rails, the ego body) and the ground plane. A prism's horizontal entry / exit
distance depends only on the azimuth column, so each object is intersected once per column it covers and then
broadcast over the rings it can reach (same per-ring logic as make_synthetic_run.lidar_points: side face at the entry,
else the top / bottom face). Vegetation is porous (exponential penetration depth). Range-dependent detection
probability exp(-(r / (r0_base + r0_per_refl * refl))^2), range noise, intensity per surface class, licence plates
and retro-reflective signs with blooming, ego-body occlusion.

Radar: per device, per scan of the accumulation window, object returns on the visible faces of GT boxes (Poisson,
range dependent, at the box position of the scan time) plus a target count of static returns sampled over the
device FOV against a per-device BEV first-hit map (buildings, trees, poles, rails, parked cars), ground clutter in
front of the first surface, noise and multipath ghosts. Measurement model: range / azimuth noise growing at low SNR,
coarse elevation (z noise ~ range * tan(sigma_el)), Doppler over ground v_obj . u (+ noise and a Laplace tail),
raw Doppler v_r = v_r_og - (v_ego + omega x r_mount) . u with velocity ambiguity (gen7 modes), RCS per surface,
SNR = RCS + C - 40 log10 R clipped at the detection threshold, quality flags falling with SNR.
"""
from __future__ import annotations

import math
import random
import zlib
from typing import Any

import numpy as np

TWO_PI = 2.0 * math.pi
LEGACY_RINGS_DEG = [-24.0, -20.0, -17.0, -14.5, -12.5, -10.8, -9.3, -8.0, -7.0, -6.1, -5.3, -4.6, -4.0, -3.45, -2.95,
                    -2.5, -2.1, -1.75, -1.4, -1.1, -0.8, -0.5, -0.2, 0.15, 0.55, 1.0, 1.6, 2.4, 3.6, 5.5]

# point tags (manifest.synthetic.point_tags): legacy codes 0-14 + vegetation / curb
POINT_TAGS = {"0": "static clutter", "1": "object (GT)", "2": "guard rail", "3": "mirror ghost",
              "4": "multipath ghost", "5": "gantry / sign bridge", "6": "rain / noise", "7": "doppler alias",
              "8": "ground", "9": "bloom halo", "10": "retro-reflector", "11": "wall / building", "12": "pole / sign",
              "13": "ego self-return", "14": "lane marking", "15": "vegetation", "16": "curb / sidewalk",
              "17": "ignore region (GT)"}
KIND_CODE = {"solid": 0, "veg": 1, "curb": 2, "retro": 3, "obj": 4, "ego": 5}
GROUND = -2

# ego body (vehicle frame: rear axle on the ground, x forward); the roof occludes steep lidar rays
EGO_BOX = (1.4, 0.0, 4.8, 1.95, 0.0, 1.55)


# ---------------------------------------------------------------- rings / columns

def ring_elevations(spec: Any) -> np.ndarray:
    """Ring elevation angles (degrees, ascending) for a ring spec."""
    if isinstance(spec, list):
        return np.sort(np.asarray(spec, dtype=np.float64))
    if spec == "legacy30":
        return np.asarray(LEGACY_RINGS_DEG, dtype=np.float64)
    if spec == "vls128":
        # 128 beams over -25..+15 deg, dense around the horizon (VLS-128-like layout, nominal)
        lo = np.linspace(-25.0, -8.0, 36, endpoint=False)
        mid = np.linspace(-8.0, 3.0, 56, endpoint=False)
        hi = np.linspace(3.0, 15.0, 36)
        return np.concatenate([lo, mid, hi])
    if isinstance(spec, str) and spec.startswith("uniform:"):
        _, n, a, b = spec.split(":")
        return np.linspace(float(a), float(b), int(n))
    raise ValueError(f"unknown lidar ring spec {spec!r}")


def columns_for(points: int, rings: int, step_deg: float, return_rate: float = 0.8) -> int:
    """Azimuth columns: from a target point count (returns ~ rings * columns * return_rate) or the step."""
    if points and points > 0:
        return max(90, round(points / (rings * return_rate)))
    return round(360.0 / step_deg)


# ---------------------------------------------------------------- OBB sets

def obb_arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    """Column arrays of OBB dicts (cx, cy, l, w, yaw, z0, z1, tag, refl, kind[, gt, cls, s])."""
    n = len(rows)
    out: dict[str, Any] = {k: np.array([r[k] for r in rows], dtype=np.float64) if n else np.zeros(0)
           for k in ("cx", "cy", "l", "w", "yaw", "z0", "z1", "refl")}
    out["tag"] = np.array([r["tag"] for r in rows], dtype=np.int16) if n else np.zeros(0, np.int16)
    out["kind"] = np.array([KIND_CODE[r.get("kind", "solid")] for r in rows], dtype=np.int16) if n else np.zeros(0, np.int16)
    out["gt"] = np.array([r.get("gt", -1) for r in rows], dtype=np.int32) if n else np.zeros(0, np.int32)
    out["s"] = np.array([r.get("s", 0.0) for r in rows], dtype=np.float64) if n else np.zeros(0)
    return out


def concat_obbs(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def select(o: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[mask] for k, v in o.items()}


def statics_to_ego(st: dict[str, np.ndarray], pose: tuple, s_ego: float, window: float) -> dict[str, np.ndarray]:
    """Static OBBs (world) within |s - s_ego| < window, in the ego frame of ``pose`` = (x, y, yaw, ...)."""
    sel = select(st, np.abs(st["s"] - s_ego) < window)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = sel["cx"] - pose[0], sel["cy"] - pose[1]
    sel["cx"], sel["cy"] = c * dx + s * dy, -s * dx + c * dy
    sel["yaw"] = sel["yaw"] - pose[2]
    return sel


def gt_obbs(gts: list[dict]) -> dict[str, np.ndarray]:
    rows = []
    for i, g in enumerate(gts):
        key = g["track_id"] if g["track_id"] >= 0 else 100000 + i
        refl = random.Random(f"refl:{key}").uniform(5.0, 40.0)
        rows.append({"cx": g["center"][0], "cy": g["center"][1], "l": g["size"][0], "w": g["size"][1],
                     "yaw": g["yaw"], "z0": 0.0, "z1": g["size"][2], "tag": 17 if g["ignore"] else 1, "refl": refl,
                     "kind": "obj", "gt": i})
    return obb_arrays(rows)


def ego_obb() -> dict[str, np.ndarray]:
    cx, cy, ln, w, z0, z1 = EGO_BOX
    return obb_arrays([{"cx": cx, "cy": cy, "l": ln, "w": w, "yaw": 0.0, "z0": z0, "z1": z1, "tag": 13, "refl": 20.0,
                        "kind": "ego"}])


# ---------------------------------------------------------------- ray casting

def _col_ranges(cx: float, cy: float, ln: float, w: float, yaw: float, sx: float, sy: float, step: float,
                ncol: int, a0: float) -> list[tuple[int, int]]:
    """Contiguous column ranges [c0, c1) whose centre azimuth a0 + (c + 0.5) * step may hit the footprint."""
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy = sx - cx, sy - cy
    if abs(c * ox + s * oy) <= ln / 2 and abs(-s * ox + c * oy) <= w / 2:
        return [(0, ncol)]
    ca = math.atan2(cy - sy, cx - sx)
    hw = 0.0
    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        px = cx + c * a * ln / 2 - s * b * w / 2
        py = cy + s * a * ln / 2 + c * b * w / 2
        d = math.atan2(py - sy, px - sx) - ca
        hw = max(hw, abs(math.atan2(math.sin(d), math.cos(d))))
    hw += 1e-3 + step
    if hw >= math.pi:
        return [(0, ncol)]
    lo = math.floor((ca - hw - a0) / step - 0.5)
    hi = math.ceil((ca + hw - a0) / step - 0.5) + 1
    full = round(TWO_PI / step)
    out = []
    for k in range(-1, 2):          # unwrap into [0, full) and clip to the scanned columns
        a, b = max(lo + k * full, 0), min(hi + k * full, ncol)
        if a < b:
            out.append((a, b))
    return out


def slab(cx: float, cy: float, ln: float, w: float, yaw: float, sx: float, sy: float, ca: np.ndarray,
         sa: np.ndarray, t_min: float = 0.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontal entry / exit distance of rays (unit directions ca, sa) through a 2D OBB; ``ok`` where they hit."""
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy = sx - cx, sy - cy
    lx, ly = c * ox + s * oy, -s * ox + c * oy
    dx, dy = c * ca + s * sa, -s * ca + c * sa
    t0 = np.full(ca.shape, -1e9)
    t1 = np.full(ca.shape, 1e9)
    ok = np.ones(ca.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for o, d, half in ((lx, dx, ln / 2), (ly, dy, w / 2)):
            small = np.abs(d) < 1e-12
            a = (-half - o) / d
            b = (half - o) / d
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            lo[small], hi[small] = -1e9, 1e9
            if abs(o) > half:
                ok &= ~small
            t0 = np.maximum(t0, lo)
            t1 = np.minimum(t1, hi)
    ok &= (t0 <= t1) & (t1 >= t_min)
    return np.maximum(t0, t_min), t1, ok


def raycast(obbs: dict[str, np.ndarray], mount: tuple[float, float, float], tans: np.ndarray, ncol: int,
            max_range: float, rng: np.random.Generator | None = None, veg_depth: float = 1.2,
            a0: float = -math.pi, step: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """First hit per (column, ring): horizontal distance (inf = none) and hit index (-1 none, GROUND, else OBB)."""
    sx, sy, sz = mount
    step = step if step is not None else TWO_PI / ncol
    az = a0 + (np.arange(ncol) + 0.5) * step
    cas, sas = np.cos(az), np.sin(az)
    nr = len(tans)
    dist = np.full((ncol, nr), np.inf)
    hid = np.full((ncol, nr), -1, dtype=np.int32)
    gmask = tans < 0
    if gmask.any():
        tg = -sz / tans[gmask]
        tg = np.where(tg < max_range, tg, np.inf)
        dist[:, gmask] = tg[None, :]
        hid[:, gmask] = np.where(np.isfinite(tg), GROUND, -1)[None, :]
    for k in range(len(obbs["cx"])):
        cx, cy, ln, w, yaw = (float(obbs[n][k]) for n in ("cx", "cy", "l", "w", "yaw"))
        z0, z1 = float(obbs["z0"][k]), float(obbs["z1"][k])
        cdist = math.hypot(cx - sx, cy - sy)
        half_diag = math.hypot(ln, w) / 2
        if cdist - half_diag > max_range:
            continue
        tmin, tmax = max(cdist - half_diag, 0.3), cdist + half_diag
        if cdist - half_diag <= 0.3:
            r0, r1 = 0, nr
        else:
            lo = min((z0 - sz) / tmin, (z0 - sz) / tmax)
            hi = max((z1 - sz) / tmin, (z1 - sz) / tmax)
            r0, r1 = int(np.searchsorted(tans, lo, "left")), int(np.searchsorted(tans, hi, "right"))
            if r0 >= r1:
                continue
        te = tans[r0:r1][None, :]
        veg = int(obbs["kind"][k]) == KIND_CODE["veg"]
        for c0, c1 in _col_ranges(cx, cy, ln, w, yaw, sx, sy, step, ncol, a0):
            t0, t1, ok = slab(cx, cy, ln, w, yaw, sx, sy, cas[c0:c1], sas[c0:c1])
            ok &= t0 < max_range
            if not ok.any():
                continue
            idx = np.nonzero(ok)[0]
            t0, t1 = t0[idx, None], t1[idx, None]
            z_in = sz + t0 * te
            with np.errstate(divide="ignore", invalid="ignore"):
                tt_top = (z1 - sz) / te
                tt_bot = (z0 - sz) / te
            side = (z_in >= z0) & (z_in <= z1)
            top = (te < 0) & (z_in > z1) & (tt_top >= t0) & (tt_top <= t1)
            bot = (te > 0) & (z_in < z0) & (tt_bot >= t0) & (tt_bot <= t1)
            d = np.where(side, t0, np.where(top, tt_top, np.where(bot, tt_bot, np.inf)))
            if veg and rng is not None:
                d = d + rng.exponential(veg_depth, d.shape)
                d = np.where(d <= t1, d, np.inf)
            rows = idx + c0
            blk = dist[rows, r0:r1]
            better = d < blk
            if better.any():
                blk = np.where(better, d, blk)
                dist[rows, r0:r1] = blk
                hb = hid[rows, r0:r1]
                hid[rows, r0:r1] = np.where(better, k, hb)
    return dist, hid


# ---------------------------------------------------------------- lidar

def lane_raster(path_np: dict[str, np.ndarray], marks: list, s_ego: float, pose: tuple, half: float = 70.0,
                res: float = 0.1) -> tuple[np.ndarray, float, float]:
    """Boolean ego-frame raster of lane markings (0.15 m wide, dashes 3 m / 6 m) around the ego."""
    n = int(2 * half / res)
    ras = np.zeros((n, n), dtype=bool)
    s = np.arange(s_ego - half - 10.0, s_ego + half + 10.0, 0.05)
    f = (s - path_np["s0"]) / path_np["ds"]
    i = np.clip(np.floor(f).astype(np.int64), 0, len(path_np["x"]) - 2)
    a = f - i
    x = path_np["x"][i] + a * (path_np["x"][i + 1] - path_np["x"][i])
    y = path_np["y"][i] + a * (path_np["y"][i + 1] - path_np["y"][i])
    h = path_np["h"][i] + a * (path_np["h"][i + 1] - path_np["h"][i])
    c, sn = math.cos(pose[2]), math.sin(pose[2])
    for d, dashed in marks:
        keep = ((s % 9.0) < 3.0) if dashed else np.ones(s.shape, dtype=bool)
        for off in (-0.06, 0.0, 0.06):
            wx = x - (d + off) * np.sin(h)
            wy = y + (d + off) * np.cos(h)
            dx, dy = wx - pose[0], wy - pose[1]
            ex, ey = c * dx + sn * dy, -sn * dx + c * dy
            ii = np.floor((ex + half) / res).astype(np.int64)
            jj = np.floor((ey + half) / res).astype(np.int64)
            m = keep & (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
            ras[ii[m], jj[m]] = True
    return ras, half, res


def lidar_frame(cfg: dict, obbs: dict[str, np.ndarray], rng: np.random.Generator,
                lanes: tuple[np.ndarray, float, float] | None, ncol: int, tans: np.ndarray,
                frame_time_offset: float) -> tuple[np.ndarray, np.ndarray]:
    """One lidar scan -> (points float32 [K, F] in cfg['fields'] order, tags uint8 [K])."""
    sx, sy, sz = (float(v) for v in cfg["mount"])
    max_range = float(cfg["max_range"])
    dist, hid = raycast(obbs, (sx, sy, sz), tans, ncol, max_range * 1.05, rng)
    step = TWO_PI / ncol
    az = -math.pi + (np.arange(ncol) + 0.5) * step
    te = np.broadcast_to(tans[None, :], dist.shape)
    rng3 = dist * np.sqrt(1.0 + te * te)
    hit = np.isfinite(dist) & (rng3 < max_range)
    ego_k = np.nonzero(obbs["kind"] == KIND_CODE["ego"])[0]
    is_ego = np.isin(hid, ego_k) if len(ego_k) else np.zeros(dist.shape, dtype=bool)
    # detection probability by range and reflectivity (ground: low reflectivity, grazing)
    refl = np.where(hid >= 0, obbs["refl"][np.clip(hid, 0, None)] if len(obbs["refl"]) else 8.0, 8.0)
    r0 = float(cfg["r0_base"]) + float(cfg["r0_per_refl"]) * np.minimum(refl, 100.0)
    with np.errstate(over="ignore", invalid="ignore"):
        p_det = np.exp(-((rng3 / r0) ** 2)) * (1.0 - float(cfg["dropout"]))
    det = hit & ~is_ego & (rng.random(dist.shape) < p_det)
    ci, ri = np.nonzero(det)                      # column-major scan order
    t = dist[ci, ri] + rng.normal(0.0, float(cfg["range_noise"]), len(ci))
    ca, sa = np.cos(az[ci]), np.sin(az[ci])
    tr = tans[ri]
    x = sx + t * ca
    y = sy + t * sa
    z = sz + t * tr
    h = hid[ci, ri]
    k = np.clip(h, 0, None)
    has = h >= 0
    kind = np.where(has, obbs["kind"][k] if len(obbs["kind"]) else 0, -1)
    tag = np.where(has, obbs["tag"][k] if len(obbs["tag"]) else 8, 8).astype(np.int16)
    n = len(ci)
    inten = np.empty(n)
    g = ~has
    z[g] = rng.normal(0.0, 0.025, int(g.sum()))
    inten[g] = rng.lognormal(math.log(2.0), 0.9, int(g.sum()))
    if lanes is not None and g.any():
        ras, half, res = lanes
        ii = np.floor((x + half) / res).astype(np.int64)
        jj = np.floor((y + half) / res).astype(np.int64)
        inside = g & (ii >= 0) & (ii < ras.shape[0]) & (jj >= 0) & (jj < ras.shape[1])
        lm = np.zeros(n, dtype=bool)
        lm[inside] = ras[ii[inside], jj[inside]]
        inten[lm] = rng.uniform(35.0, 80.0, int(lm.sum()))
        tag[lm] = 14
    refl_p = np.where(has, obbs["refl"][k] if len(obbs["refl"]) else 8.0, 8.0)
    m = kind == KIND_CODE["obj"]
    inten[m] = 0.45 * refl_p[m] * rng.lognormal(0.0, 0.45, int(m.sum()))
    m = kind == KIND_CODE["solid"]
    inten[m] = 0.4 * refl_p[m] * rng.lognormal(0.0, 0.5, int(m.sum()))
    m = kind == KIND_CODE["veg"]
    inten[m] = rng.lognormal(math.log(4.0), 0.8, int(m.sum()))
    m = kind == KIND_CODE["curb"]
    inten[m] = rng.lognormal(math.log(3.5), 0.7, int(m.sum()))
    m = kind == KIND_CODE["retro"]
    inten[m] = rng.uniform(220.0, 255.0, int(m.sum()))
    # licence plates (front / rear faces of vehicles, 0.3-0.6 m high): retro-reflective
    m = kind == KIND_CODE["obj"]
    if m.any():
        kk = k[m]
        c, s = np.cos(obbs["yaw"][kk]), np.sin(obbs["yaw"][kk])
        dx, dy = x[m] - obbs["cx"][kk], y[m] - obbs["cy"][kk]
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        plate = (np.abs(lx) > obbs["l"][kk] / 2 - 0.15) & (np.abs(ly) < 0.3) & (z[m] >= 0.3) & (z[m] <= 0.6) & \
                (obbs["l"][kk] > 3.0)
        idx = np.nonzero(m)[0][plate]
        inten[idx] = rng.uniform(200.0, 255.0, len(idx))
        tag[idx] = 10
    pts_x, pts_y, pts_z, pts_i, pts_tag = [x], [y], [z], [inten], [tag]
    # blooming halos around retro-reflectors (dim points at the reflector range, spread in azimuth)
    bloom = np.nonzero(tag == 10)[0]
    if len(bloom):
        reps = 2
        src = np.repeat(bloom, reps)
        daz = rng.choice([-1.0, 1.0], len(src)) * np.radians(rng.uniform(0.4, 1.5, len(src)))
        a = az[ci[src]] + daz
        tt = t[src] + rng.normal(0.0, 0.08, len(src))
        pts_x.append(sx + tt * np.cos(a))
        pts_y.append(sy + tt * np.sin(a))
        pts_z.append(z[src] + rng.normal(0.0, 0.2, len(src)))
        pts_i.append(rng.uniform(2.0, 30.0, len(src)))
        pts_tag.append(np.full(len(src), 9, dtype=np.int16))
    if cfg["no_return"] == "origin":       # no-return rays (and ego-body hits) as zero points at the sensor
        nr_mask = ~det
        cnt = int(nr_mask.sum())
        pts_x.append(np.full(cnt, sx))
        pts_y.append(np.full(cnt, sy))
        pts_z.append(np.full(cnt, sz))
        pts_i.append(np.zeros(cnt))
        pts_tag.append(np.full(cnt, 13, dtype=np.int16))
    X = np.concatenate(pts_x)
    Y = np.concatenate(pts_y)
    Z = np.concatenate(pts_z)
    Iv = np.clip(np.round(np.concatenate(pts_i)), 0, 255)  # intensity (uint32 in the PCD)
    T = np.concatenate(pts_tag)
    cap = int(cfg["max_points"])
    if cap and len(X) > cap:
        X, Y, Z, Iv, T = X[:cap], Y[:cap], Z[:cap], Iv[:cap], T[:cap]
    cols = []
    for f in cfg["fields"]:
        if f == "x":
            cols.append(X)
        elif f == "y":
            cols.append(Y)
        elif f == "z":
            cols.append(Z)
        elif f == "intensity":
            cols.append(Iv)
        elif f == "delta_t":
            if cfg["delta_t"] == "nan":
                cols.append(np.full(len(X), np.nan))
            else:
                cols.append(-0.05 + 0.1 * ((np.arctan2(Y - sy, X - sx) + math.pi) / TWO_PI))
        elif f == "point_time_offset":
            cols.append(np.full(len(X), frame_time_offset))
        else:
            raise ValueError(f"unknown lidar field {f!r}")
    return np.stack(cols, axis=1).astype(np.float32), T.astype(np.uint8)


# ---------------------------------------------------------------- radar

RADAR_FIELDS_13 = ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model",
                   "radial_velocity", "signal_to_noise_ratio", "azimuth_angle_quality", "elevation_angle_quality",
                   "radial_distance_and_velocity_quality"]
RADAR_FIELDS_15 = [*RADAR_FIELDS_13, "radial_velocity_range_min", "radial_velocity_range_max"]
FIELD_UNITS = {"x": ("m", "vehicle frame"), "y": ("m", "vehicle frame"), "z": ("m", "vehicle frame (coarse elevation)"),
               "radial_velocity_over_ground": ("m/s", "ego-motion compensated Doppler"),
               "rcs": ("dBsm", "radar cross section"), "delta_t": ("s", "scan time relative to the frame (<= 0)"),
               "device_role": ("id", "radar id (see devices)"), "device_model": ("id", "radar generation (5 / 7)"),
               "radial_velocity": ("m/s", "raw Doppler (not compensated, ambiguous)"),
               "signal_to_noise_ratio": ("dB", "detection SNR"),
               "azimuth_angle_quality": ("0..255", "quality flag"), "elevation_angle_quality": ("0..255", "quality flag"),
               "radial_distance_and_velocity_quality": ("0..255", "quality flag"),
               "radial_velocity_range_min": ("m/s", "unambiguous Doppler interval of the scan (gen7)"),
               "radial_velocity_range_max": ("m/s", "unambiguous Doppler interval of the scan (gen7)")}

# Nominal device layouts (synthetic role ids in the style of the reference data). (role, id, mount, yaw_deg, fov_deg,
# max_range_m, in the 1v5r 5-radar set)
GEN_DEVICES = {
    "gen5": [(10, "front", (3.9, 0.0, 0.5), 0.0, 120.0, 200.0, True),
             (11, "rear", (-1.0, 0.0, 0.5), 180.0, 120.0, 200.0, False),
             (183, "front_right", (3.6, -0.95, 0.5), -45.0, 150.0, 100.0, True),
             (184, "front_left", (3.6, 0.95, 0.5), 45.0, 150.0, 100.0, True),
             (185, "rear_right", (-0.7, -0.95, 0.5), -135.0, 150.0, 100.0, True),
             (186, "rear_left", (-0.7, 0.95, 0.5), 135.0, 150.0, 100.0, True)],
    "gen7": [(180, "front", (3.85, 0.0, 0.5), 0.0, 120.0, 300.0, True),
             (181, "rear_left_long", (-1.1, 0.3, 0.5), 175.0, 120.0, 300.0, False),
             (182, "rear_right_long", (-1.1, -0.3, 0.5), -175.0, 120.0, 300.0, False),
             (183, "front_right", (3.55, -0.95, 0.5), -50.0, 150.0, 150.0, True),
             (184, "side_left_front", (1.9, 0.95, 0.5), 80.0, 150.0, 150.0, False),
             (185, "rear_right", (-0.8, -0.95, 0.5), -135.0, 150.0, 150.0, True),
             (186, "rear_left", (-0.8, 0.95, 0.5), 135.0, 150.0, 150.0, True),
             (187, "side_right", (1.4, -0.95, 0.5), -90.0, 150.0, 150.0, False),
             (188, "front_left", (3.55, 0.95, 0.5), 50.0, 150.0, 150.0, True)],
}
# Per generation measurement model (nominal values)
GEN_MODEL = {
    "gen5": {"model": 5, "C": 93.0, "rcs_offset": -10.0, "snr_min": 6.5, "snr_max": 31.0, "snr_excess": 8.0,
             "snr_knee": (24.0, 14.0), "rcs_q": 0.0, "snr_q": 0.0,
             "sig_el_deg": 6.0, "sig_r": 0.1, "sig_az_deg": 0.3, "sig_v": 0.07, "tail_v": 0.4, "tail_p": 0.08,
             "v_amb": None,
             "q_az": (150.0, 60.0, 0.0), "q_el": (115.0, 70.0, 0.0), "q_rdv": (240.0, 45.0, 0.0), "q_step": 1.0},
    "gen7": {"model": 7, "C": 84.0, "rcs_offset": 0.0, "snr_min": 6.3, "snr_max": 40.0, "snr_excess": 4.5,
             "snr_knee": (16.0, 14.0), "rcs_q": 0.5, "snr_q": 0.2,
             "sig_el_deg": 5.0, "sig_r": 0.08, "sig_az_deg": 0.25, "sig_v": 0.15, "tail_v": 1.2, "tail_p": 0.2,
             "v_amb": (21.0, 23.0, 32.0, 44.0),
             "q_az": (140.0, 70.0, 3.0), "q_el": (235.0, 25.0, 0.5), "q_rdv": (165.0, 65.0, 3.0), "q_step": 2.55},
}
# RCS (dBsm, before the generation offset): mean, sd per source
RCS_OBJ = {0: (8.0, 6.0), 1: (15.0, 6.0), 2: (-8.0, 4.0), 3: (-3.0, 4.0)}
RCS_STATIC = {"solid": (4.0, 8.0), "veg": (-6.0, 6.0), "retro": (12.0, 4.0), "rail": (2.0, 6.0)}
OBJ_RATE = {0: 6.0, 1: 10.0, 2: 2.0, 3: 2.4}   # object returns per scan and radar at 20 m (gen7; gen5 x0.5)


def radar_devices(gen: str, which: str) -> list[tuple]:
    devs = GEN_DEVICES[gen]
    return [d for d in devs if which == "full" or d[6]]


def radar_fields(gens: list[str]) -> list[str]:
    return RADAR_FIELDS_15 if "gen7" in gens else RADAR_FIELDS_13


def _quant(v: np.ndarray, q: float) -> np.ndarray:
    return np.round(v / q) * q if q > 0 else v


def _surface_points(rng: np.random.Generator, cx: np.ndarray, cy: np.ndarray, ln: float, w: float, yaw: float,
                    mx: float, my: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random points on the faces of a box (centres cx, cy per point) visible from (mx, my); corner flags."""
    n = len(cx)
    c, s = math.cos(yaw), math.sin(yaw)
    faces = []
    for nx, ny, half_len, off in ((1, 0, w / 2, ln / 2), (-1, 0, w / 2, ln / 2), (0, 1, ln / 2, w / 2),
                                  (0, -1, ln / 2, w / 2)):
        wnx, wny = c * nx - s * ny, s * nx + c * ny
        fx, fy = float(cx[0]) + wnx * off, float(cy[0]) + wny * off
        if (mx - fx) * wnx + (my - fy) * wny > 0:
            faces.append((nx, ny, half_len, off))
    if not faces:
        return cx.copy(), cy.copy(), np.zeros(n, dtype=bool)
    lens = np.array([2 * f[2] for f in faces])
    fi = rng.choice(len(faces), n, p=lens / lens.sum())
    u = rng.uniform(-1.0, 1.0, n)
    lx = np.empty(n)
    ly = np.empty(n)
    corner = np.abs(u) > 0.8
    for j, (nx, _ny, half_len, off) in enumerate(faces):
        m = fi == j
        if nx:
            lx[m], ly[m] = nx * off, u[m] * half_len
        else:
            lx[m], ly[m] = u[m] * half_len, faces[j][1] * off
    return cx + c * lx - s * ly, cy + s * lx + c * ly, corner


def radar_frame(rcfg: dict, gen: str, obbs: dict[str, np.ndarray], gts: list[dict], ego_v: float, yaw_rate: float,
                rng: np.random.Generator, fields: list[str], seq_rng_seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Accumulated radar cloud of one frame (all devices of the generation, role order, loader cap)."""
    M = GEN_MODEL[gen]
    devs = radar_devices(gen, rcfg["devices"])
    full = GEN_DEVICES[gen]
    per_dev = float(rcfg["points"][gen]) / len(full)
    scans = int(rcfg["scans"][gen])
    period = float(rcfg["period"][gen])
    # static occluders: everything but curbs / the ego body; GT boxes handled as objects
    stat = select(obbs, (obbs["kind"] != KIND_CODE["curb"]) & (obbs["kind"] != KIND_CODE["ego"]))
    phys = [g for g in gts]
    srng = random.Random(seq_rng_seed)        # per-sequence device timing / ambiguity modes
    offs = {d[0]: -0.008 - 0.012 * float(rng.random()) for d in full}   # scan phase per frame and device
    amb = {d[0]: [srng.choice(M["v_amb"]) + round(srng.uniform(-0.6, 0.6), 1) for _ in range(scans)]
           for d in full} if M["v_amb"] else {}
    obj_scale, obj_exp = (2.5, 0.4) if gen == "gen7" else (2.0, 0.8)
    out_cols: list[np.ndarray] = []
    out_tags: list[np.ndarray] = []
    for role, _did, mount, yaw_deg, fov, max_r, _in5 in devs:
        mx, my, mz = mount
        byaw = math.radians(yaw_deg)
        half = math.radians(fov / 2)
        vsx, vsy = ego_v - yaw_rate * my, yaw_rate * mx
        P: dict[str, list[np.ndarray]] = {k: [] for k in ("x", "y", "zt", "vx", "vy", "rcs", "k", "tag")}

        def add(x, y, zt, vx, vy, rcs, k, tag, P=P):
            n = len(x)
            P["x"].append(np.asarray(x, dtype=np.float64))
            P["y"].append(np.asarray(y, dtype=np.float64))
            P["zt"].append(np.broadcast_to(np.asarray(zt, dtype=np.float64), (n,)).copy())
            P["vx"].append(np.broadcast_to(np.asarray(vx, dtype=np.float64), (n,)).copy())
            P["vy"].append(np.broadcast_to(np.asarray(vy, dtype=np.float64), (n,)).copy())
            P["rcs"].append(np.asarray(rcs, dtype=np.float64))
            P["k"].append(np.broadcast_to(np.asarray(k, dtype=np.int64), (n,)).copy())
            P["tag"].append(np.broadcast_to(np.asarray(tag, dtype=np.int16), (n,)).copy())

        dts = np.array([offs[role] - period * k for k in range(scans)]) + rng.normal(0.0, 0.002, scans)
        # --- object returns (GT boxes incl. ignore regions; position at the scan time)
        n_obj = 0
        for g in phys:
            cx0, cy0 = g["center"][0], g["center"][1]
            r = math.hypot(cx0 - mx, cy0 - my)
            a = math.atan2(math.sin(math.atan2(cy0 - my, cx0 - mx) - byaw), math.cos(math.atan2(cy0 - my, cx0 - mx) - byaw))
            if r < 1.0 or r > max_r or abs(a) > half + 0.05:
                continue
            cls = g["cls"]
            lam = OBJ_RATE[cls] * obj_scale * min(max((20.0 / r) ** obj_exp, 0.1), 3.0)
            cnt = rng.poisson(lam, scans)
            n = int(cnt.sum())
            if n == 0:
                continue
            k = np.repeat(np.arange(scans), cnt)
            vx, vy = g["velocity"]
            cx = cx0 + vx * dts[k]
            cy = cy0 + vy * dts[k]
            px, py, corner = _surface_points(rng, cx, cy, g["size"][0], g["size"][1], g["yaw"], mx, my)
            mu, sd = RCS_OBJ[cls]
            rcs = mu + rng.normal(0.0, sd, n) + 4.0 * corner
            pvx = np.full(n, vx)
            pvy = np.full(n, vy)
            speed = math.hypot(vx, vy)
            if cls in (2, 3):                          # limbs / wheels: spread Doppler
                pvx = pvx + rng.normal(0.0, 0.5, n)
                pvy = pvy + rng.normal(0.0, 0.5, n)
            elif speed > 1.0:
                wheel = rng.random(n) < 0.12
                f = rng.uniform(-0.9, 0.9, n)
                pvx = np.where(wheel, vx * (1 + f), pvx)
                pvy = np.where(wheel, vy * (1 + f), pvy)
            zt = rng.uniform(0.2, max(0.3, g["size"][2] * 0.8), n)
            add(px, py, zt, pvx, pvy, rcs, k, 17 if g["ignore"] else 1)
            n_obj += n
            if role in (10, 180) and cls in (0, 1) and 4.0 < cx0 < 40.0 and abs(cy0) < 3.0:
                ghost = rng.random(n) < 0.15          # double-bounce multipath behind the vehicle ahead
                if ghost.any():
                    gx, gy = mx + 2 * (px[ghost] - mx), my + 2 * (py[ghost] - my)
                    add(gx, gy, zt[ghost], 2 * pvx[ghost], 2 * pvy[ghost], rcs[ghost] - 12.0, k[ghost], 4)
        # --- static returns over the FOV (per-device BEV first-hit map at 0.25 deg)
        n_stat = max(0, int(rng.poisson(per_dev)) - n_obj)
        ncol = max(8, round(math.degrees(2 * half) / 0.25))
        step = 2 * half / ncol
        dist, hid = raycast(stat, (mx, my, mz), np.array([0.0]), ncol, max_r, None, a0=byaw - half, step=step)
        dist, hid = dist[:, 0], hid[:, 0]
        if n_stat:
            src = rng.random(n_stat)
            j = rng.integers(0, ncol, n_stat)
            a = byaw - half + (j + rng.random(n_stat)) * step
            rh = dist[j]
            h = hid[j]
            k_ = np.clip(h, 0, None)
            kind = np.where(h >= 0, stat["kind"][k_] if len(stat["kind"]) else 0, -1)
            # surface returns on static structure; samples whose first hit is a GT box become clutter in front of it
            surf = (src < 0.45) & np.isfinite(rh) & (kind != KIND_CODE["obj"])
            noise = src > 0.96
            clutter = ~surf & ~noise
            r = np.empty(n_stat)
            veg = surf & (kind == KIND_CODE["veg"])
            r[surf] = rh[surf] + rng.normal(0.0, 0.2, int(surf.sum()))
            r[veg] += rng.exponential(1.0, int(veg.sum()))
            # clutter (ground, kerbs, multi-bounce, returns through gaps): broad in range, in front of GT boxes
            reach = np.where(np.isfinite(rh) & (kind == KIND_CODE["obj"]), rh, max_r)
            r[clutter] = 8.0 + np.maximum(reach[clutter] - 8.0, 0.0) * rng.beta(1.8, 2.2, int(clutter.sum()))
            r[noise] = rng.uniform(1.0, max_r, int(noise.sum()))
            x = mx + r * np.cos(a)
            y = my + r * np.sin(a)
            z1 = np.where(h >= 0, stat["z1"][k_] if len(stat["z1"]) else 1.0, 1.0)
            zt = np.where(surf, rng.uniform(0.0, 1.0, n_stat) * np.minimum(z1, mz + r * 0.2), rng.normal(0.0, 0.2, n_stat))
            stag = np.where(h >= 0, stat["tag"][k_] if len(stat["tag"]) else 0, 0)
            tag = np.where(surf, stag, np.where(noise, 6, 0)).astype(np.int16)
            rcs = np.empty(n_stat)
            for name, code in (("solid", KIND_CODE["solid"]), ("veg", KIND_CODE["veg"]), ("retro", KIND_CODE["retro"])):
                m = surf & (kind == code)
                mu, sd = RCS_STATIC[name]
                rcs[m] = mu + rng.normal(0.0, sd, int(m.sum()))
            rail = surf & (stag == 2)
            rcs[rail] = RCS_STATIC["rail"][0] + rng.normal(0.0, RCS_STATIC["rail"][1], int(rail.sum()))
            rcs[clutter] = -12.0 + rng.normal(0.0, 7.0, int(clutter.sum()))
            rcs[noise] = -24.0 + rng.normal(0.0, 4.0, int(noise.sum()))
            vx = np.where(noise, rng.uniform(-8.0, 8.0, n_stat), 0.0)
            vy = np.where(noise, rng.uniform(-8.0, 8.0, n_stat), 0.0)
            add(x, y, zt, vx, vy, rcs, rng.integers(0, scans, n_stat), tag)
        if not P["x"]:
            continue
        x = np.concatenate(P["x"])
        y = np.concatenate(P["y"])
        zt = np.concatenate(P["zt"])
        vx = np.concatenate(P["vx"])
        vy = np.concatenate(P["vy"])
        rcs = np.concatenate(P["rcs"]) + M["rcs_offset"]
        k = np.concatenate(P["k"])
        tag = np.concatenate(P["tag"])
        order = np.argsort(k, kind="stable")             # scan order (newest first), as accumulated
        x, y, zt, vx, vy, rcs, k, tag = (v[order] for v in (x, y, zt, vx, vy, rcs, k, tag))
        n = len(x)
        r = np.maximum(np.hypot(x - mx, y - my), 1.0)
        snr = rcs + M["C"] - 40.0 * np.log10(r) + rng.normal(0.0, 1.5, n)
        # clutter / noise is detection-limited: SNR just above the threshold (exponential excess), RCS follows
        weak = (snr < M["snr_min"]) | (tag == 0) | (tag == 6)
        snr[weak] = M["snr_min"] + rng.exponential(M["snr_excess"], int(weak.sum()))
        rcs[weak] = snr[weak] - M["C"] + 40.0 * np.log10(r[weak])
        knee, width = M["snr_knee"]
        hi = snr > knee                                      # receiver compression above the knee
        snr[hi] = knee + width * np.tanh((snr[hi] - knee) / width)
        snr = np.minimum(snr, M["snr_max"])
        sig_az = np.radians(M["sig_az_deg"]) * np.sqrt(10 ** ((20.0 - np.minimum(snr, 30.0)) / 10.0))
        th = np.arctan2(y - my, x - mx) + rng.normal(0.0, 1.0, n) * np.minimum(sig_az, np.radians(3.0))
        rr = r + rng.normal(0.0, M["sig_r"], n)
        x = mx + rr * np.cos(th)
        y = my + rr * np.sin(th)
        z = zt + rr * np.tan(rng.normal(0.0, np.radians(M["sig_el_deg"]), n))
        ux, uy = np.cos(th), np.sin(th)
        vrog = vx * ux + vy * uy + rng.normal(0.0, M["sig_v"], n)
        tail = rng.random(n) < M["tail_p"]
        vrog[tail] += rng.laplace(0.0, M["tail_v"], int(tail.sum()))
        vr = vrog - (vsx * ux + vsy * uy)
        vmin = np.full(n, np.nan)
        vmax = np.full(n, np.nan)
        if M["v_amb"]:
            vm = np.array(amb[role])[k]
            vmax, vmin = vm, -(vm + 0.1)
            span = vmax - vmin
            wrapped = vmin + np.mod(vr - vmin, span)
            alias = np.abs(wrapped - vr) > 1e-9
            vr = wrapped
            vrog = np.where(alias, vr + (vsx * ux + vsy * uy), vrog)
            tag = np.where(alias, 7, tag).astype(np.int16)
        rcs = _quant(rcs, M["rcs_q"])
        snr = _quant(snr, M["snr_q"])

        def quality(spec, n=n, snr=snr):
            mu, sd, _ = spec
            q = mu + 4.0 * (snr - 15.0) + rng.normal(0.0, sd, n)
            q = np.clip(q, 0.0, 255.0)
            return np.clip(np.round(np.round(q / M["q_step"]) * M["q_step"]), 0.0, 255.0)

        cols = {"x": x, "y": y, "z": z, "radial_velocity_over_ground": vrog, "rcs": rcs, "delta_t": dts[k],
                "device_role": np.full(n, float(role)), "device_model": np.full(n, float(M["model"])),
                "radial_velocity": vr, "signal_to_noise_ratio": snr,
                "azimuth_angle_quality": quality(M["q_az"]), "elevation_angle_quality": quality(M["q_el"]),
                "radial_distance_and_velocity_quality": quality(M["q_rdv"]),
                "radial_velocity_range_min": vmin, "radial_velocity_range_max": vmax}
        out_cols.append(np.stack([cols[f] for f in fields], axis=1))
        out_tags.append(tag)
    if not out_cols:
        return np.zeros((0, len(fields)), np.float32), np.zeros(0, np.uint8)
    pts = np.concatenate(out_cols)
    tags = np.concatenate(out_tags)
    cap = int(rcfg["max_points"])
    if cap and len(pts) > cap:
        pts, tags = pts[:cap], tags[:cap]
    return pts.astype(np.float32), tags.astype(np.uint8)


# ---------------------------------------------------------------- cameras

def project(cam: dict, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised geometry.make_projector: vehicle points [n, 3] -> u, v, camera depth (cylinder / deformed cylinder)."""
    R = np.asarray(cam["R"], dtype=np.float64)
    t = np.asarray(cam["t"], dtype=np.float64)
    intr = cam["intrinsics"]
    fu, fv, u0, v0 = float(intr["fu"]), float(intr["fv"]), float(intr["u0"]), float(intr["v0"])
    cut = float(intr.get("cut_angle") or 0.0)
    pc = (P - t) @ R                      # R columns = camera axes: pc = R^T (p - t)
    x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
    r = np.maximum(np.hypot(x, z), 1e-6)
    u = u0 + fu * np.arctan2(x, z)
    v = v0 + fv * y / r
    if cut > 0.0:
        alpha = np.arctan2(y, r)
        out = np.abs(alpha) > cut
        if out.any():
            ch = math.tan(cut)
            al = alpha[out]
            delta = np.arcsin(np.clip(ch * np.cos(al), -1.0, 1.0))
            low = al < -cut
            beta = np.where(low, al + delta, al - delta)
            shift = np.where(low, -ch, ch)
            sin_phi, cos_phi = -x[out] / r[out], z[out] / r[out]
            sx, sy, sz = -np.cos(beta) * sin_phi, np.sin(beta), np.cos(beta) * cos_phi
            rd = np.maximum(np.hypot(sx, sy), 1e-6)
            f = np.arctan2(rd, sz) / rd
            uu = u0 + sx * f * fu
            w = ((uu - u0) / fu) * 0.6366197723675814
            u[out] = uu
            v[out] = (v0 + shift * fv) + sy * f * (1.0 - 0.329594 * w * w) * fv
    return u, v, z


def background(cam: dict, spec: dict, proj) -> tuple[np.ndarray, int]:
    """Sky / road gradient image [H, W, 3] uint8 (same values as make_synthetic_run.background_rows)."""
    W, H = cam["image_size"]
    yaw = spec["yaw"]
    far = (spec["t"][0] + 1000 * math.cos(yaw), spec["t"][1] + 1000 * math.sin(yaw), spec["t"][2])
    _, hv, _ = proj(*far)
    hv = int(min(max(hv, 5), H - 5))
    rows = np.empty((H, 3), dtype=np.uint8)
    for v in range(H):
        if v < hv:
            f = v / max(1, hv)
            rows[v] = (int(90 + 110 * f), int(140 + 80 * f), int(210 + 30 * f))
        else:
            f = (v - hv) / max(1, H - hv)
            rows[v] = (int(125 - 55 * f), int(125 - 55 * f), int(128 - 50 * f))
    return np.ascontiguousarray(np.broadcast_to(rows[:, None, :], (H, W, 3))), hv


def box_corners(cx: np.ndarray, cy: np.ndarray, ln: np.ndarray, w: np.ndarray, yaw: np.ndarray, z0: np.ndarray,
                z1: np.ndarray) -> np.ndarray:
    """[n, 8, 3] corners of vertical prisms."""
    c, s = np.cos(yaw), np.sin(yaw)
    sgn = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)], dtype=np.float64)
    out = np.empty((len(cx), 8, 3))
    for j, (a, b) in enumerate(sgn):
        px = cx + c * a * ln / 2 - s * b * w / 2
        py = cy + s * a * ln / 2 + c * b * w / 2
        out[:, j] = np.stack([px, py, z0], axis=1)
        out[:, 4 + j] = np.stack([px, py, z1], axis=1)
    return out


def rects_for(cam: dict, corners: np.ndarray, min_depth: float = 0.5) -> list[tuple[int, int, int, int, int]]:
    """Screen rectangles (u0, v0, u1, v1, index) of prisms fully in front of the camera (as object_rects)."""
    W, H = cam["image_size"]
    n = corners.shape[0]
    if n == 0:
        return []
    u, v, z = project(cam, corners.reshape(-1, 3))
    u, v, z = u.reshape(n, 8), v.reshape(n, 8), z.reshape(n, 8)
    ok = (z > min_depth).all(axis=1)
    u0 = np.maximum(0, u.min(axis=1)).astype(np.int64)
    u1 = np.minimum(W, np.ceil(u.max(axis=1))).astype(np.int64)
    v0 = np.maximum(0, v.min(axis=1)).astype(np.int64)
    v1 = np.minimum(H, np.ceil(v.max(axis=1))).astype(np.int64)
    ok &= (u1 - u0 >= 1) & (v1 - v0 >= 1)
    return [(int(u0[i]), int(v0[i]), int(u1[i]), int(v1[i]), i) for i in np.nonzero(ok)[0]]


def draw_rects(base: np.ndarray, rects: list[tuple[int, int, int, int, tuple, tuple]]) -> np.ndarray:
    """Filled rectangles with a 1-pixel edge, in list order (as make_synthetic_run.render_rows)."""
    img = base.copy()
    for u0, v0, u1, v1, col, edge in rects:
        img[v0:v1, u0:u1] = col
        img[v0, u0:u1] = edge
        img[v1 - 1, u0:u1] = edge
        img[v0:v1, u0] = edge
        img[v0:v1, u1 - 1] = edge
    return img


def encode_png(img: np.ndarray, level: int = 6, filt: str = "none") -> bytes:
    """8-bit RGB PNG. filt 'none' gives the bytes of writer.encode_png_rgb; 'up' (type 2) compresses gradients."""
    import struct

    H, W, _ = img.shape
    raw = img.reshape(H, W * 3)
    buf = np.empty((H, W * 3 + 1), dtype=np.uint8)
    if filt == "up":
        buf[:, 0] = 2
        buf[0, 1:] = raw[0]
        buf[1:, 1:] = raw[1:] - raw[:-1]
    else:
        buf[:, 0] = 0
        buf[:, 1:] = raw

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(buf.tobytes(), level))
            + chunk(b"IEND", b""))

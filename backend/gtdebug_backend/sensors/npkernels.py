"""numpy kernels of the sensor-point computations (derived.py / stats.py / ext/player.py call them when
``vec.enabled()``). Each function mirrors a stdlib loop in those modules and must give the same result within float
tolerance (tests/backend/test_vec_equivalence.py). Arithmetic is float64 like the Python floats of the stdlib path;
derived columns are stored as float32 (as the points route sends them).
"""
from __future__ import annotations

import math

from . import vec

vec.available()          # imports numpy (this module is only imported on the numpy path)
np = vec.np

# BEV cell keys: (kx + OFF) * M + (ky + OFF) as int64 (cell indices within +-2^20)
_OFF = 1 << 20
_M = 1 << 21


def _keys(kx, ky):
    return (kx.astype(np.int64) + _OFF) * _M + (ky.astype(np.int64) + _OFF)


def f64(col):
    return col.astype(np.float64, copy=False) if isinstance(col, np.ndarray) else np.asarray(col, dtype=np.float64)


# ---------------------------------------------------------------- grid


class NpPointGrid:
    """BEV hash grid over a cloud's points, as derived.PointGrid (same cells, same index order per query)."""

    def __init__(self, xs, ys, k: int, cell: float = 2.0):
        self.cell = cell
        x, y = f64(xs[:k]), f64(ys[:k])
        ok = np.isfinite(x) & np.isfinite(y)
        idx = np.flatnonzero(ok).astype(np.int32)
        keys = _keys(np.floor(x[idx] / cell), np.floor(y[idx] / cell))
        order = np.argsort(keys, kind="stable")
        self.keys = keys[order]
        self.idx = idx[order]

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.idx.nbytes)

    def in_rect(self, x0: float, x1: float, y0: float, y1: float):
        c = self.cell
        b0, b1 = math.floor(y0 / c), math.floor(y1 / c)
        parts = []
        for a in range(math.floor(x0 / c), math.floor(x1 / c) + 1):
            base = (a + _OFF) * _M + _OFF
            lo = int(np.searchsorted(self.keys, base + b0, "left"))
            hi = int(np.searchsorted(self.keys, base + b1, "right"))
            if hi > lo:
                parts.append(self.idx[lo:hi])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)

    def near(self, x: float, y: float, r: float):
        return self.in_rect(x - r, x + r, y - r, y + r)


def box_points(cloud, box: dict, grid, compensate: bool, radar_margin: float, lidar_margin: float) -> list[int]:
    xs, ys, zs = cloud.col("x"), cloud.col("y"), cloud.col("z")
    if xs is None or ys is None:
        return []
    radar = cloud.kind == "radar"
    dts = cloud.col("delta_t") if radar and compensate else None
    cx, cy = box["center"][0], box["center"][1]
    bl, bw = box["size"][0], box["size"][1]
    vx, vy = (box.get("velocity") or [0.0, 0.0])[:2]
    m = radar_margin if radar else lidar_margin
    size = (bl + 2 * m, bw + 2 * m)
    reach = math.hypot(bl, bw) / 2 + m
    trail = math.hypot(vx, vy) * 0.7 if dts is not None else 0.0
    if grid is not None:
        cand = grid.in_rect(cx - reach - trail, cx + reach + trail, cy - reach - trail, cy + reach + trail)
    else:
        cand = np.arange(cloud.k)
    if cand.size == 0:
        return []
    x = f64(xs[cand])
    y = f64(ys[cand])
    if dts is not None:
        dt = f64(dts[cand])
        fin = np.isfinite(dt)
        x = np.where(fin, x - vx * dt, x)
        y = np.where(fin, y - vy * dt, y)
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    dx, dy = x - box["center"][0], y - box["center"][1]
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    keep = (np.abs(lx) <= size[0] / 2.0) & (np.abs(ly) <= size[1] / 2.0)
    if not radar and zs is not None:
        z0 = box["center"][2] - box["size"][2] / 2 - m
        z1 = box["center"][2] + box["size"][2] / 2 + m
        z = f64(zs[cand])
        keep &= ~(np.isfinite(z) & ~((z0 <= z) & (z <= z1)))
    return cand[keep].tolist()


def point_box(cloud, gts: list[dict], members: dict[int, list[int]]):
    """Per point: GT id of the containing box (-1 none; nearest box centre wins), int64 array."""
    owner = np.full(cloud.k, -1, dtype=np.int64)
    best = np.full(cloud.k, np.inf)
    xs, ys = cloud.col("x"), cloud.col("y")
    by_id = {g["id"]: g for g in gts}
    for gid, idxs in members.items():
        if not idxs:
            continue
        g = by_id[gid]
        ii = np.asarray(idxs, dtype=np.int64)
        d = np.hypot(f64(xs[ii]) - g["center"][0], f64(ys[ii]) - g["center"][1])
        # duplicates within one box cannot occur (indices are unique per box)
        better = d < best[ii]
        best[ii[better]] = d[better]
        owner[ii[better]] = gid
    return owner


# ---------------------------------------------------------------- ground


def ground_cells(xs, ys, zs, k: int, cell: float):
    """{(kx, ky): mean of the lowest 20 % z} for cells with >= 3 points in z in [-4, 1.5]."""
    x, y, z = f64(xs[:k]), f64(ys[:k]), f64(zs[:k])
    sel = np.isfinite(z) & (z <= 1.5) & (z >= -4.0) & np.isfinite(x) & np.isfinite(y)
    x, y, z = x[sel], y[sel], z[sel]
    if z.size == 0:
        return {}
    kx = np.floor(x / cell).astype(np.int64)
    ky = np.floor(y / cell).astype(np.int64)
    key = _keys(kx, ky)
    order = np.lexsort((z, key))
    key, z, kx, ky = key[order], z[order], kx[order], ky[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    counts = np.diff(np.r_[starts, key.size])
    gid = np.repeat(np.arange(starts.size), counts)
    rank = np.arange(key.size) - starts[gid]
    q = np.maximum(1, counts // 5)
    take = rank < q[gid]
    sums = np.bincount(gid[take], weights=z[take], minlength=starts.size)
    means = sums / q
    ok = counts >= 3
    return {(int(a), int(b)): float(v) for a, b, v in zip(kx[starts][ok], ky[starts][ok], means[ok], strict=True)}


def ground_heights(cells: dict, default: float, cell: float, xs, ys):
    """Vectorised GroundModel.height over arrays (cell value, else mean of present 3x3 neighbours, else default)."""
    x, y = f64(xs), f64(ys)
    out = np.full(x.shape, default, dtype=np.float64)
    if not cells:
        return out
    ks = np.array(list(cells.keys()), dtype=np.int64)
    vs = np.array(list(cells.values()), dtype=np.float64)
    ax0, ay0 = int(ks[:, 0].min()) - 1, int(ks[:, 1].min()) - 1
    nx, ny = int(ks[:, 0].max()) + 2 - ax0, int(ks[:, 1].max()) + 2 - ay0
    val = np.full((nx + 2, ny + 2), np.nan)              # one more ring so neighbour shifts stay in range
    val[ks[:, 0] - ax0 + 1, ks[:, 1] - ay0 + 1] = vs
    have = ~np.isnan(val)
    acc = np.zeros((nx, ny))
    cnt = np.zeros((nx, ny))
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            sub = val[1 + a:1 + a + nx, 1 + b:1 + b + ny]
            h = have[1 + a:1 + a + nx, 1 + b:1 + b + ny]
            acc = acc + np.where(h, sub, 0.0)
            cnt = cnt + h
    own = val[1:1 + nx, 1:1 + ny]
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(~np.isnan(own), own, np.where(cnt > 0, acc / np.maximum(cnt, 1), default))
    fin = np.isfinite(x) & np.isfinite(y)
    gx = np.zeros(x.shape, dtype=np.int64)
    gy = np.zeros(x.shape, dtype=np.int64)
    gx[fin] = np.floor(x[fin] / cell).astype(np.int64) - ax0
    gy[fin] = np.floor(y[fin] / cell).astype(np.int64) - ay0
    inside = fin & (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny)
    out[inside] = grid[gx[inside], gy[inside]]
    return out


# ---------------------------------------------------------------- derived columns


def mount_arrays(cloud, mounts: dict[int, dict], lidar_mount: dict | None, origin: dict):
    """(mx, my, mz, myaw) per point: radar by device_role (int part, as derived.FrameContext.mount_of), lidar one."""
    k = cloud.k
    if cloud.kind != "radar":
        m = lidar_mount or origin
        return (np.full(k, m["x"]), np.full(k, m["y"]), np.full(k, m["z"]), np.full(k, m.get("yaw", 0.0)))
    mx, my = np.full(k, origin["x"]), np.full(k, origin["y"])
    mz, myaw = np.full(k, origin["z"]), np.full(k, origin.get("yaw", 0.0))
    roles = cloud.col("device_role")
    if roles is not None and mounts:
        r = f64(roles)
        with np.errstate(invalid="ignore"):
            ri = np.where(np.isfinite(r), np.trunc(r), np.nan)
        for role, m in mounts.items():
            sel = ri == role
            mx[sel], my[sel], mz[sel], myaw[sel] = m["x"], m["y"], m["z"], m.get("yaw", 0.0)
    return mx, my, mz, myaw


def geometry(cloud, mounts: dict[int, dict], lidar_mount: dict | None, origin: dict, ego: dict | None) -> dict:
    """Line-of-sight quantities shared by several derived columns (float64)."""
    xs, ys, zs = cloud.col("x"), cloud.col("y"), cloud.col("z")
    x, y = f64(xs), f64(ys)
    z = f64(zs) if zs is not None else np.full(cloud.k, np.nan)
    valid = np.isfinite(x) & np.isfinite(y)
    mx, my, mz, myaw = mount_arrays(cloud, mounts, lidar_mount, origin)
    dx, dy = x - mx, y - my
    hr = np.hypot(dx, dy)
    small = hr < 1e-9
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = np.where(small, 1.0, dx / hr)
        uy = np.where(small, 0.0, dy / hr)
    hr = np.where(small, 0.0, hr)
    zf = np.isfinite(z)
    g = {"x": x, "y": y, "z": z, "valid": valid, "zf": zf, "ux": ux, "uy": uy, "hr": hr, "mx": mx, "my": my,
         "mz": mz, "myaw": myaw}
    if ego:
        w = ego.get("yaw_rate") or 0.0
        vsx, vsy = ego["vx"] - w * my, ego["vy"] + w * mx
        g["vdotu"] = vsx * ux + vsy * uy
    return g


def _f32(a, valid):
    return np.where(valid, a, np.nan).astype(np.float32)


def geometry_columns(g: dict, radar: bool) -> dict:
    v = g["valid"]
    dz = np.where(g["zf"], g["z"] - g["mz"], 0.0)
    out = {"range_m": _f32(np.hypot(g["x"], g["y"]), v),
           "azimuth_deg": _f32(np.degrees(np.arctan2(g["y"], g["x"])), v),
           "elevation_deg": _f32(np.where(g["zf"], np.degrees(np.arctan2(dz, g["hr"])), np.nan), v),
           "sensor_range_m": _f32(np.hypot(g["hr"], dz), v)}
    if radar:
        rel = np.arctan2(g["uy"], g["ux"]) - g["myaw"]
        out["sensor_azimuth_deg"] = _f32(np.degrees(np.arctan2(np.sin(rel), np.cos(rel))), v)
        out["static_doppler_expected_mps"] = _f32(-g["vdotu"], v) if "vdotu" in g else \
            np.full(g["x"].shape, np.nan, dtype=np.float32)
    return out


def height_column(g: dict, heights) -> dict:
    return {"height_above_ground_m": _f32(np.where(g["zf"], g["z"] - heights, np.nan), g["valid"])}


def box_columns(g: dict, owner, gts: list[dict]) -> dict:
    cls = np.full(owner.shape, -1.0)
    for gt in gts:
        cls[owner == gt["id"]] = float(gt["cls"])
    return {"gt_id": _f32(owner.astype(np.float64), g["valid"]), "box_class": _f32(cls, g["valid"])}


def doppler_columns(g: dict, cloud, owner, gts: list[dict]) -> dict:
    v = g["valid"]
    k = cloud.k
    og, raw = cloud.col("radial_velocity_over_ground"), cloud.col("radial_velocity")
    a = f64(og) if og is not None else np.full(k, np.nan)
    b = f64(raw) if raw is not None else np.full(k, np.nan)
    fa = v & np.isfinite(a)
    fb = fa & np.isfinite(b)
    nan = np.full(k, np.nan)
    out = {"abs_vr_og": _f32(np.abs(a), fa),
           "is_static": _f32((np.abs(a) < 0.5).astype(np.float64), fa),
           "ego_doppler_mps": _f32(a - b, fb),
           "ego_comp_residual_mps": _f32((a - b) - g["vdotu"], fb) if "vdotu" in g else nan.astype(np.float32)}
    gvx, gvy, gok = np.zeros(k), np.zeros(k), np.zeros(k, dtype=bool)
    for gt in gts:
        if gt.get("velocity_known", True) is False:
            continue
        sel = owner == gt["id"]
        vel = gt.get("velocity") or [0.0, 0.0]
        gvx[sel], gvy[sel], gok[sel] = vel[0], vel[1], True
    out["box_doppler_residual_mps"] = _f32(a - (gvx * g["ux"] + gvy * g["uy"]), fa & gok & (owner >= 0))
    return out


# ---------------------------------------------------------------- radar fit / static boundary


def radar_doppler_fit(cloud, mounts: dict[int, dict], origin: dict) -> tuple | None:
    """(n, sxx, sxy, syy, bx, by, ux, uy, e) arrays of the least-squares ego fit (derived.radar_doppler_fit)."""
    og, raw = cloud.col("radial_velocity_over_ground"), cloud.col("radial_velocity")
    xs, ys = cloud.col("x"), cloud.col("y")
    if og is None or raw is None or xs is None or ys is None:
        return None
    a, b = f64(og), f64(raw)
    mx, my, _, _ = mount_arrays(cloud, mounts, None, origin)
    dx, dy = f64(xs) - mx, f64(ys) - my
    r = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = np.where(r < 1e-9, 1.0, dx / r)
        uy = np.where(r < 1e-9, 0.0, dy / r)
    r = np.where(r < 1e-9, 0.0, r)
    sel = np.isfinite(a) & np.isfinite(b) & (r >= 1.0)
    ux, uy, e = ux[sel], uy[sel], (a - b)[sel]
    return (int(sel.sum()), float(np.sum(ux * ux)), float(np.sum(ux * uy)), float(np.sum(uy * uy)),
            float(np.sum(ux * e)), float(np.sum(uy * e)), ux, uy, e)


def static_bins(cloud, owner, static_vr: float) -> dict:
    """bins[side][b] = {n, cells, x0, x1, sy} of static radar points (derived.FrameContext.static_boundary)."""
    a = f64(cloud.col("radial_velocity_over_ground"))
    x, y = f64(cloud.col("x")), f64(cloud.col("y"))
    ay = np.abs(y)
    with np.errstate(invalid="ignore"):
        sel = np.isfinite(a) & (np.abs(a) < static_vr) & (np.abs(x) < 100) & (ay > 5.0) & (ay < 45.0) & (owner < 0)
    idx = np.flatnonzero(sel)
    bins: dict = {"left": {}, "right": {}}
    if idx.size == 0:
        return bins
    xs, ays = x[idx], ay[idx]
    left = y[idx] > 0
    bb = np.floor(ays).astype(np.int64)
    key = np.where(left, 0, 1) * 1000 + bb
    for kk in np.unique(key):
        m = key == kk
        side = "left" if kk < 1000 else "right"
        xx = xs[m]
        bins[side][int(kk % 1000)] = {"n": int(m.sum()), "cells": set(np.floor(xx / 5.0).astype(np.int64).tolist()),
                                     "x0": float(xx.min()), "x1": float(xx.max()),
                                     "sy": float(np.bincount(np.zeros(int(m.sum()), dtype=np.int64),
                                                             weights=ays[m])[0])}
    return bins


# ---------------------------------------------------------------- point context


def same_range(rng, az, inten, i: int, r0: float, a0: float) -> tuple[int, float | None]:
    r, a = f64(rng), f64(az)
    da = np.abs(a - a0)
    da = np.where(da > 180, 360 - da, da)
    sel = (da <= 2.0) & (np.abs(r - r0) <= 0.3)
    sel[i] = False
    n = int(sel.sum())
    imax = None
    if inten is not None and n:
        v = f64(inten)[sel]
        v = v[np.isfinite(v)]
        imax = float(v.max()) if v.size else None
    return n, imax


def multipath(rng, az, rcs, roles, i: int, r0: float, a0: float, s0: float) -> bool:
    r, a, s = f64(rng), f64(az), f64(rcs)
    sel = (np.abs(r - r0 / 2) <= 1.0) & (np.abs(a - a0) <= 2.0) & (s >= s0 + 3.0)
    if roles is not None:
        ro = f64(roles)
        sel &= ro == ro[i]
    sel[i] = False
    return bool(sel.any())


# ---------------------------------------------------------------- statistics


def mask_where(cols_bounds: list[tuple], k: int):
    keep = np.ones(k, dtype=bool)
    for col, lo, hi in cols_bounds:
        v = f64(col)
        with np.errstate(invalid="ignore"):
            keep &= np.isfinite(v) & (v >= lo) & (v <= hi)
    return keep


def label_codes(col, names: dict | None) -> tuple:
    """(codes int array, labels list) for a numeric group field, labels as stats.group_labels formats them."""
    v = f64(col)
    fin = np.isfinite(v)
    uniq, inv = np.unique(np.where(fin, v, np.inf), return_inverse=True)
    labels = []
    for u in uniq.tolist():
        if not math.isfinite(u):
            labels.append("NaN")
        elif names and str(int(u)) in names:
            labels.append(names[str(int(u))])
        else:
            labels.append(str(int(u)) if float(u).is_integer() else f"{u:g}")
    return inv.reshape(-1).astype(np.int64), labels


def _range_of(v) -> tuple[float, float]:
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        return 0.0, 1.0
    lo, hi = float(fin.min()), float(fin.max())
    if lo == hi:
        hi = lo + 1.0
    return lo, hi


def _ordered_groups(codes, labels: list[str], sel) -> list[tuple[int, str]]:
    """Group codes present among the selected positions, in first-occurrence order (the stdlib dict order)."""
    cs = codes[sel]
    if cs.size == 0:
        return []
    u, first = np.unique(cs, return_index=True)
    return [(int(u[j]), labels[int(u[j])]) for j in np.argsort(first, kind="stable")]


def histogram(vals, bins: int, lo, hi, groups, max_bins: int) -> dict:
    """stats.histogram; ``groups`` = (codes, labels) or None."""
    v = f64(vals)
    bins = max(1, min(max_bins, int(bins)))
    if lo is None or hi is None:
        a, b = _range_of(v)
        lo = a if lo is None else lo
        hi = b if hi is None else hi
    if not hi > lo:
        hi = lo + 1.0
    w = (hi - lo) / bins
    fin = np.isfinite(v)
    with np.errstate(invalid="ignore"):
        below = fin & (v < lo)
        above = fin & ~below & (v > hi)
    inr = fin & ~below & ~above
    bi = np.minimum(bins - 1, np.floor((v[inr] - lo) / w).astype(np.int64))
    counts = np.bincount(bi, minlength=bins)
    fs = np.sort(v[fin])
    n = int(fs.size)

    def q(p):
        return float(fs[min(n - 1, int(p * (n - 1) + 0.5))]) if n else None

    out = {"edges": [lo + j * w for j in range(bins + 1)], "counts": counts.tolist(), "n": int(v.size),
           "nan": int((~fin).sum()), "below": int(below.sum()), "above": int(above.sum()),
           "summary": {"min": float(fs[0]) if n else None, "max": float(fs[-1]) if n else None,
                       "mean": float(math.fsum(fs.tolist()) / n) if n else None,
                       "p05": q(0.05), "p50": q(0.5), "p95": q(0.95)}}
    if groups is not None:
        codes, labels = groups
        ci = codes[inr]
        per = {}
        for c, name in _ordered_groups(codes, labels, inr):
            per[name] = np.bincount(bi[ci == c], minlength=bins).tolist()
        out["groups"] = per
    return out


def binned2d(xs, ys, bx: int, by: int, xr, yr, groups, max_points: int, max_bins: int) -> dict:
    x, y = f64(xs), f64(ys)
    bx = max(1, min(max_bins, int(bx)))
    by = max(1, min(max_bins, int(by)))
    x0, x1 = xr if xr and None not in xr else _range_of(x)
    y0, y1 = yr if yr and None not in yr else _range_of(y)
    if not x1 > x0:
        x1 = x0 + 1
    if not y1 > y0:
        y1 = y0 + 1
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(x) & np.isfinite(y) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    vi = np.flatnonzero(valid)
    a = np.minimum(bx - 1, np.floor((x[vi] - x0) / (x1 - x0) * bx).astype(np.int64))
    b = np.minimum(by - 1, np.floor((y[vi] - y0) / (y1 - y0) * by).astype(np.int64))
    cell = b * bx + a
    counts = np.bincount(cell, minlength=bx * by)
    step = max(1, math.ceil(vi.size / max(1, max_points)))
    pick = vi[::step]
    if groups is not None:
        codes, labels = groups
        gl = [labels[c] for c in codes[pick].tolist()]
    else:
        gl = [None] * pick.size
    pts = [[xv, yv, g, i] for xv, yv, g, i in zip(x[pick].tolist(), y[pick].tolist(), gl, pick.tolist(), strict=True)]
    out = {"x_edges": [x0 + j * (x1 - x0) / bx for j in range(bx + 1)],
           "y_edges": [y0 + j * (y1 - y0) / by for j in range(by + 1)],
           "counts": counts.tolist(), "nx": bx, "ny": by, "n": int(vi.size), "points": pts, "points_stride": step}
    if groups is not None:
        codes, labels = groups
        cv = codes[vi]
        per = {}
        for c, name in _ordered_groups(codes, labels, valid):
            per[name] = np.bincount(cell[cv == c], minlength=bx * by).tolist()
        out["groups"] = {g: sum(v) for g, v in per.items()}
        out["group_counts"] = per
    return out

"""numpy kernels for the studies' per-point and per-frame loops (W32 item 1), with the stdlib loops kept as fallback.

Every kernel here returns exactly what the stdlib loop it replaces returns (same values, same types, same order), not
just "close": the box tests repeat the stdlib arithmetic operation by operation in float64, sums are sequential
(``cumsum``, never numpy's pairwise ``sum``), and borderline cases that numpy could round differently (``hypot``) are
decided by the stdlib function. tests/backend/test_study_kernels.py runs both paths on fixture runs and edge cases.

numpy is optional (sensors/vec.py): callers use these kernels only when ``vec.enabled()``; numpy is imported lazily so
importing the studies does not pull it into a process.
"""
from __future__ import annotations

import math
from array import array

from ..sensors import vec


def enabled() -> bool:
    return vec.enabled()


def view(t):
    """numpy array of a decoded TensorArray with its shape (zero copy for array.array data; f16 lists are copied)."""
    np = vec.np
    d = t.data
    if isinstance(d, array):
        a = np.frombuffer(d, dtype=np.dtype(d.typecode)) if len(d) else np.zeros(0, dtype=np.dtype(d.typecode))
    else:
        a = np.asarray(d, dtype=np.float64)
    return a.reshape(t.shape)


# ---------------------------------------------------------------- points in BEV boxes


class SortedPoints:
    """BEV points sorted by x once, so each box only scans the points whose x is near the box (exact afterwards)."""

    def __init__(self, x, y):
        np = vec.np
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        order = np.argsort(x, kind="stable")     # NaN sorts last
        self.x = x[order]
        self.y = y[order]

    def window(self, cx: float, half: float):
        """(x, y) of the points with cx - half - 1 <= x <= cx + half + 1: a superset of |x - cx| < half."""
        np = vec.np
        lo = int(np.searchsorted(self.x, cx - half - 1.0, side="left"))
        hi = int(np.searchsorted(self.x, cx + half + 1.0, side="right"))
        if hi < lo:
            hi = lo
        return self.x[lo:hi], self.y[lo:hi]


def fp_box_counts_frame(x, y, boxes: list) -> list[int]:
    """Points per FP box: the rule of studies.s_sensors._fp_box_counts (|dx|, |dy| < 6 prefilter, then
    geometry.point_in_box_bev with the box grown by 0.4 m, inclusive edges), evaluated in the same float64 order."""
    np = vec.np
    sp = SortedPoints(x, y)
    out = []
    with np.errstate(invalid="ignore", over="ignore"):
        for bx, by, bl, bw, byaw in boxes:
            wx, wy = sp.window(bx, 6.0)
            dx = wx - bx
            dy = wy - by
            m = (np.abs(dx) < 6) & (np.abs(dy) < 6)
            dx, dy = dx[m], dy[m]
            c, s = math.cos(byaw), math.sin(byaw)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            half_l = (bl + 0.4) / 2.0
            half_w = (bw + 0.4) / 2.0
            out.append(int(np.count_nonzero((np.abs(lx) <= half_l) & (np.abs(ly) <= half_w))))
    return out


# ---------------------------------------------------------------- per-field statistics


def _first_zero(vals, v):
    """The stdlib loops keep the first value of a run of equal values; only +0.0 / -0.0 can tell them apart."""
    np = vec.np
    if v == 0 and vals.dtype.kind == "f":
        return vals[int(np.flatnonzero(vals == 0)[0])].item()
    return v


def _distinct(vals, limit: int = 64) -> list:
    """First ``limit`` distinct values in order of appearance (equality as Python's set: 0.0 == -0.0, first kept)."""
    np = vec.np
    n = int(vals.size)
    k = 1024
    while True:
        part = vals[:k]
        _u, first = np.unique(part, return_index=True)
        if len(first) >= limit or k >= n:
            first = np.sort(first)[:limit]
            return part[first].tolist()
        k *= 4


def field_stats(a) -> list[dict]:
    """Per column of a [K, F] array: what studies.context._sensor_frame_partial's stdlib loop computes
    (n, nonfinite, min, max, sequential sum, first 64 distinct finite values)."""
    np = vec.np
    K, F = a.shape
    out = []
    with np.errstate(invalid="ignore", over="ignore"):
        for k in range(F):
            col = a[:, k]
            vals = col[np.isfinite(col)] if col.dtype.kind == "f" else col
            nf = int(K - vals.size)
            if vals.size:
                mn = _first_zero(vals, vals.min().item())
                mx = _first_zero(vals, vals.max().item())
                # the stdlib adds each value to a float running total starting at 0.0: a sequential float64 sum;
                # adding 0.0 turns a -0.0 total (all values -0.0) into the stdlib's +0.0
                total = float(np.cumsum(vals, dtype=np.float64)[-1]) + 0.0
                distinct = _distinct(vals)
            else:
                mn = mx = None
                total = 0.0
                distinct = []
            out.append({"n": K, "nonfinite": nf, "min": mn, "max": mx, "sum": total, "distinct": distinct})
    return out


class FramePoints:
    """One frame's points for _sensor_frame_partial: near-ego / out-of-range-z counts and the points-in-GT-box counts
    of the stdlib 2 m grid hash (same cells, same box test)."""

    def __init__(self, a, ix: int, iy: int, iz):
        np = vec.np
        x = a[:, ix].astype(np.float64)
        y = a[:, iy].astype(np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            notnan = ~(np.isnan(x) | np.isnan(y))
            r2 = x * x + y * y
            near = notnan & (r2 < 9.0 - 1e-6)
            self.near_ego = int(np.count_nonzero(near))
            # x*x + y*y may round differently from math.hypot right at 3 m: let math.hypot decide there
            for j in np.flatnonzero(notnan & ~near & (np.abs(r2 - 9.0) <= 1e-6)).tolist():
                if math.hypot(float(x[j]), float(y[j])) < 3.0:
                    self.near_ego += 1
            if iz is not None:
                z = a[:, iz].astype(np.float64)
                self.z_out = int(np.count_nonzero(notnan & ~np.isnan(z) & ~((z >= -5.0) & (z <= 5.0))))
            else:
                self.z_out = 0
            fin = np.isfinite(x) & np.isfinite(y)
            x, y = x[fin], y[fin]
            gx = np.floor(x / 2.0)
            order = np.argsort(gx, kind="stable")
            self.gx = gx[order]
            self.gy = np.floor(y / 2.0)[order]
            self.x = x[order]
            self.y = y[order]

    def count_in_box(self, center, size, yaw) -> int:
        """Points of the grid cells around the box that pass point_in_box_bev(center, size + 0.4, yaw)."""
        np = vec.np
        cx, cy = center[0], center[1]
        rad = 0.5 * math.hypot(size[0], size[1]) + 0.5
        gx0, gx1 = math.floor((cx - rad) / 2.0), math.floor((cx + rad) / 2.0)
        gy0, gy1 = math.floor((cy - rad) / 2.0), math.floor((cy + rad) / 2.0)
        lo = int(np.searchsorted(self.gx, gx0, side="left"))
        hi = int(np.searchsorted(self.gx, gx1, side="right"))
        if hi <= lo:
            return 0
        gy = self.gy[lo:hi]
        m = (gy >= gy0) & (gy <= gy1)
        px, py = self.x[lo:hi][m], self.y[lo:hi][m]
        c, s = math.cos(yaw), math.sin(yaw)
        with np.errstate(invalid="ignore", over="ignore"):
            dx = px - center[0]
            dy = py - center[1]
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            return int(np.count_nonzero((np.abs(lx) <= (size[0] + 0.4) / 2.0) & (np.abs(ly) <= (size[1] + 0.4) / 2.0)))


# ---------------------------------------------------------------- per-slot gathers of the query tensors
# Each gather reads the flat data at the offsets the stdlib helpers compute (TensorArray.at / block, context._points_*)
# for all slots of a frame at once, and returns {slot: value} with the stdlib value types (tolist() gives Python
# floats / ints exactly as indexing an array.array does).


def _flat(t):
    return view(t).reshape(-1)


def _slots(slots: list):
    return vec.np.asarray(slots, dtype=vec.np.int64)


def at_rows(t, slots: list, L: int) -> dict:
    """{n: [t.at(l, n) for l in range(L)]} (n < t.shape[1])."""
    np = vec.np
    st0, st1 = t.strides[0], t.strides[1]
    idx = np.arange(L, dtype=np.int64)[None, :] * st0 + _slots(slots)[:, None] * st1
    return dict(zip(slots, _flat(t)[idx].tolist(), strict=True))


def block_rows(t, slots: list, L: int) -> dict:
    """{n: [t.block(l, n) for l in range(L)]} (n < t.shape[1])."""
    np = vec.np
    st0, st1 = t.strides[0], t.strides[1]
    idx = ((np.arange(L, dtype=np.int64) * st0)[None, :, None] + (_slots(slots) * st1)[:, None, None]
           + np.arange(st1, dtype=np.int64)[None, None, :])
    return dict(zip(slots, _flat(t)[idx].tolist(), strict=True))


def block1_rows(t, slots: list) -> dict:
    """{n: t.block(n)} (n < t.shape[0])."""
    np = vec.np
    st0 = t.strides[0]
    idx = _slots(slots)[:, None] * st0 + np.arange(st0, dtype=np.int64)[None, :]
    return dict(zip(slots, _flat(t)[idx].tolist(), strict=True))


def points_any_rows(t, layer: int, slots: list) -> dict | None:
    """{n: context._points_any(t, l, n, P)}; None for a rank the stdlib helper does not handle."""
    np = vec.np
    ns = _slots(slots)
    if len(t.shape) == 3:
        C = t.shape[2]
        idx = ((layer * t.shape[1] + ns) * C)[:, None] + np.arange(C, dtype=np.int64)[None, :]
        v = _flat(t)[idx] != 0
    elif len(t.shape) == 4:
        _, N, PP, C = t.shape
        idx = (((layer * N + ns) * PP * C)[:, None, None] + (np.arange(PP, dtype=np.int64) * C)[None, :, None]
               + np.arange(C, dtype=np.int64)[None, None, :])
        v = (_flat(t)[idx] != 0).any(axis=1)
    else:
        return None
    return dict(zip(slots, v.astype(np.int8).tolist(), strict=True))


def points_mean_rows(t, layer: int, slots: list) -> dict | None:
    """{n: context._points_mean(t, l, n, P)}; the mean over P uses Python's sum() like the stdlib helper.
    None for a rank (or P = 0) the numpy path does not reproduce."""
    np = vec.np
    ns = _slots(slots)
    if len(t.shape) == 3:
        M = t.shape[2]
        idx = ((layer * t.shape[1] + ns) * M)[:, None] + np.arange(M, dtype=np.int64)[None, :]
        return dict(zip(slots, _flat(t)[idx].astype(np.float64).tolist(), strict=True))
    if len(t.shape) != 4 or t.shape[2] == 0:
        return None
    _, N, PP, M = t.shape
    idx = (((layer * N + ns) * PP * M)[:, None, None] + (np.arange(PP, dtype=np.int64) * M)[None, :, None]
           + np.arange(M, dtype=np.int64)[None, None, :])
    rows = _flat(t)[idx].astype(np.float64).tolist()
    return {n: [sum(col) / PP for col in zip(*r, strict=True)] for n, r in zip(slots, rows, strict=True)}


def points_list_rows(t, layer: int, slots: list) -> dict | None:
    """{n: context._points_list(t, l, n, P)} (the stdlib helper's offsets assume 3 values per point)."""
    np = vec.np
    ns = _slots(slots)
    if len(t.shape) == 3:
        idx = ((layer * t.shape[1] + ns) * 3)[:, None, None] + np.arange(3, dtype=np.int64)[None, None, :]
    elif len(t.shape) == 4:
        _, N, PP, _ = t.shape
        idx = (((layer * N + ns) * PP * 3)[:, None, None] + (np.arange(PP, dtype=np.int64) * 3)[None, :, None]
               + np.arange(3, dtype=np.int64)[None, None, :])
    else:
        return None
    return dict(zip(slots, _flat(t)[idx].tolist(), strict=True))


def topk_rows(ai, aw, slots: list) -> dict:
    """{n: [[[int(slot), float(w)] for the K entries] for each layer]} of [L, N, K] attention top-K tensors."""
    np = vec.np
    L = ai.shape[0]
    fi, fw = _flat(ai), _flat(aw)
    st0a, st1a = ai.strides[0], ai.strides[1]
    st0w, st1w = aw.strides[0], aw.strides[1]
    ns = _slots(slots)
    lr = np.arange(L, dtype=np.int64)
    ia = (lr * st0a)[None, :, None] + (ns * st1a)[:, None, None] + np.arange(st1a, dtype=np.int64)[None, None, :]
    iw = (lr * st0w)[None, :, None] + (ns * st1w)[:, None, None] + np.arange(st1w, dtype=np.int64)[None, None, :]
    idx = fi[ia]
    idx_l = idx.tolist() if idx.dtype.kind in "iu" else [[[int(a) for a in k] for k in ll] for ll in idx.tolist()]
    w_l = fw[iw].astype(np.float64).tolist()
    return {n: [[[a, b] for a, b in zip(ka, kw, strict=False)] for ka, kw in zip(la, lw, strict=True)]
            for n, la, lw in zip(slots, idx_l, w_l, strict=True)}


# ---------------------------------------------------------------- duplicate pair distances


def same_class_pair_dists(dets: list[dict], score_thr: float, cut: float) -> list[float]:
    """Distances below ``cut`` of the same-class pairs of detections with score >= score_thr, each computed as
    matching.find_duplicates does (math.hypot of the centre differences; the order of a pair does not change it).
    With numpy, pairs that are clearly farther than ``cut`` are dropped first; the kept ones use math.hypot."""
    by_cls: dict = {}
    for d in dets:
        if d["score"] >= score_thr:
            by_cls.setdefault(d["cls"], []).append(d["center"])
    out: list[float] = []
    hypot = math.hypot
    for cs in by_cls.values():
        n = len(cs)
        if n < 2:
            continue
        if n >= 16 and vec.enabled():
            np = vec.np
            xy = np.array([[float(c[0]), float(c[1])] for c in cs], dtype=np.float64)
            ii, jj = np.triu_indices(n, 1)
            with np.errstate(invalid="ignore", over="ignore"):
                dx = xy[jj, 0] - xy[ii, 0]
                dy = xy[jj, 1] - xy[ii, 1]
                keep = np.flatnonzero(dx * dx + dy * dy < (cut + 1.0) * (cut + 1.0))
            pairs = zip(ii[keep].tolist(), jj[keep].tolist(), strict=True)
        else:
            pairs = ((i, j) for i in range(n) for j in range(i + 1, n))
        for i, j in pairs:
            a, b = cs[i], cs[j]
            dd = hypot(b[0] - a[0], b[1] - a[1])
            if dd < cut:
                out.append(dd)
    return out

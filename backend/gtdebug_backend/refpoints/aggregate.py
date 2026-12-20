"""The aggregation of the reference points: one frame -> per-group points -> histograms and moments, mergeable by addition.

Pure numpy, no I/O besides ``run.tensor`` reads. An accumulator (``Acc``) per (scope, group) holds
  - ``bev``: counts of 1 m (``bin_m``) cells of the ego-frame x / y plane over the grid extent (flat index ``ix * ny + iy``);
  - ``hx, hy, hr, ha, hz``: 1D histograms of x, y, range sqrt(x^2 + y^2), azimuth atan2(y, x) in degrees and z, each with one
    under- and one overflow bin (index 0 and nb + 1), so percentiles of points outside the grid are not lost, only clamped;
  - ``n`` and the sums of x, y, range, z and their squares (mean and std are exact; percentiles are interpolated inside a bin,
    their error is below the bin width);
  - ``fov``: points per metric FOV sector (``fov_metric_ranges_deg``; a point can lie in several sectors).
Accumulators of chunks, sequences and the run are added; ``to_json`` / ``from_json`` make them storable chunk values.

Groups (``GROUPS``): all, learned, tracked (memory slots with ``q.track_id >= 0``), tracked_any (any slot with an active track), memory_idle
(memory slots without an active track), radar. The slot kind comes from ``q.slot_type`` when captured, else from the slot groups of the profile (``Run.slot_kind`` rule).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ..profile import SLOT_KIND_CODES

GROUPS: tuple[tuple[str, str, str], ...] = (
    ("all", "All queries", "every query slot (learned, memory, radar) after the filters"),
    ("learned", "Learned queries", "slots of kind learned (q.slot_type 0)"),
    ("tracked", "Tracked queries", "memory slots with an active track (q.track_id >= 0); a newborn track of a learned or radar slot stays in learned / radar until it is carried in memory"),
    ("tracked_any", "Any slot with an active track", "every slot of any kind with q.track_id >= 0 (learned and radar slots that start a track included)"),
    ("memory_idle", "Memory, no active track", "memory slots without an active track (q.track_id < 0)"),
    ("radar", "Radar queries", "slots of the radar slot group (q.slot_type 2); parked slots are left out unless asked for"),
)
GROUP_IDS = tuple(g[0] for g in GROUPS)
AZ_BIN_DEG = 2.0
Z_BINS = 40
STAT_KEYS = ("x", "y", "range", "z")
PERCENTILES = (5, 50, 95)
DEFAULT_X = (-100.0, 200.0)
DEFAULT_Y = (-50.0, 50.0)
DEFAULT_Z = (-5.0, 5.0)
MAX_CELLS = 2_000_000


@dataclass(frozen=True)
class Grid:
    """Extent and bin layout shared by every accumulator of a job (all values derive from it, so it is part of the cache key)."""
    x0: float
    x1: float
    y0: float
    y1: float
    z0: float
    z1: float
    bin_m: float

    @property
    def nx(self) -> int:
        return max(1, math.ceil((self.x1 - self.x0) / self.bin_m - 1e-9))

    @property
    def ny(self) -> int:
        return max(1, math.ceil((self.y1 - self.y0) / self.bin_m - 1e-9))

    @property
    def rmax(self) -> float:
        return math.hypot(max(abs(self.x0), abs(self.x1)), max(abs(self.y0), abs(self.y1)))

    def hists(self) -> dict[str, tuple[float, float, int]]:
        """name -> (lo, hi, number of regular bins); computed once per grid."""
        return self._hists

    @cached_property
    def _hists(self) -> dict[str, tuple[float, float, int]]:
        nr = max(1, math.ceil(self.rmax / self.bin_m))
        return {"x": (self.x0, self.x0 + self.nx * self.bin_m, self.nx), "y": (self.y0, self.y0 + self.ny * self.bin_m, self.ny),
                "range": (0.0, nr * self.bin_m, nr), "az": (-180.0, 180.0, int(360 / AZ_BIN_DEG)), "z": (self.z0, self.z1, Z_BINS)}

    def to_json(self) -> dict:
        return {"x": [self.x0, self.x1], "y": [self.y0, self.y1], "z": [self.z0, self.z1], "bin_m": self.bin_m, "nx": self.nx, "ny": self.ny,
                "hists": {k: {"lo": lo, "hi": hi, "n": n, "w": (hi - lo) / n} for k, (lo, hi, n) in self.hists().items()}}


def make_grid(profile: dict, model: dict, bin_m: float) -> Grid:
    """The extent: the head's radar_detection_range, else the manifest's bev_range, else a default (never an observed extent: a job's
    chunks must agree on it before they run). Edges are rounded outwards to whole bins from 0."""
    def pair(v: Any) -> tuple[float, float] | None:
        if isinstance(v, (list, tuple)) and len(v) == 2:
            try:
                a, b = float(v[0]), float(v[1])
            except (TypeError, ValueError):
                return None
            return (a, b) if math.isfinite(a) and math.isfinite(b) and b > a else None
        return None
    rr = profile.get("radar_detection_range")
    bev = model.get("bev_range") if isinstance(model.get("bev_range"), dict) else {}
    xr = pair(rr[0]) if isinstance(rr, (list, tuple)) and len(rr) == 2 else None
    yr = pair(rr[1]) if isinstance(rr, (list, tuple)) and len(rr) == 2 else None
    xr = xr or pair(bev.get("x")) or DEFAULT_X
    yr = yr or pair(bev.get("y")) or DEFAULT_Y
    zr = pair(bev.get("z")) or DEFAULT_Z
    b = float(bin_m)
    x0, x1 = math.floor(xr[0] / b) * b, math.ceil(xr[1] / b) * b
    y0, y1 = math.floor(yr[0] / b) * b, math.ceil(yr[1] / b) * b
    g = Grid(x0, x1, y0, y1, zr[0], zr[1], b)
    if g.nx * g.ny > MAX_CELLS:
        raise ValueError(f"the bird's-eye grid would have {g.nx * g.ny} cells (limit {MAX_CELLS}): raise refpoints.bin_m")
    return g


class Acc:
    """The accumulator of one (scope, group)."""

    __slots__ = ("bev", "fov", "grid", "h", "n", "outside", "s")

    def __init__(self, grid: Grid, sectors: dict[str, tuple[float, float]]) -> None:
        self.grid = grid
        self.n = 0
        self.outside = 0
        self.bev = np.zeros(grid.nx * grid.ny, dtype=np.int64)
        self.h = {k: np.zeros(n + 2, dtype=np.int64) for k, (_lo, _hi, n) in grid.hists().items()}
        self.s = np.zeros(8, dtype=np.float64)         # sum x, y, range, z, then the sums of squares
        self.fov = {k: 0 for k in sectors}

    def add_points(self, p: np.ndarray, sectors: dict[str, tuple[float, float]]) -> None:
        """``p``: float array [M, 3] of finite points."""
        if p.shape[0] == 0:
            return
        g = self.grid
        x, y, z = (p[:, 0].astype(np.float64), p[:, 1].astype(np.float64), p[:, 2].astype(np.float64))
        r = np.hypot(x, y)
        az = np.degrees(np.arctan2(y, x))
        az = np.where(az >= 180.0, az - 360.0, az)       # exactly behind the car: -180, not the overflow bin
        self.n += int(p.shape[0])
        self.s += np.array([x.sum(), y.sum(), r.sum(), z.sum(), (x * x).sum(), (y * y).sum(), (r * r).sum(), (z * z).sum()])
        for name, v in (("x", x), ("y", y), ("range", r), ("az", az), ("z", z)):
            lo, hi, nb = g.hists()[name]
            w = (hi - lo) / nb
            idx = np.clip(np.floor((v - lo) / w).astype(np.int64) + 1, 0, nb + 1)
            self.h[name] += np.bincount(idx, minlength=nb + 2)
        ix = np.floor((x - g.x0) / g.bin_m).astype(np.int64)
        iy = np.floor((y - g.y0) / g.bin_m).astype(np.int64)
        ok = (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny)
        self.outside += int((~ok).sum())
        if ok.any():
            self.bev += np.bincount(ix[ok] * g.ny + iy[ok], minlength=g.nx * g.ny)
        for name, (a, b) in sectors.items():
            self.fov[name] += int((((az - a) % 360.0) <= ((b - a) % 360.0) + 1e-9).sum())

    def add(self, o: Acc) -> None:
        self.n += o.n
        self.outside += o.outside
        self.bev += o.bev
        self.s += o.s
        for k in self.h:
            self.h[k] += o.h[k]
        for k, v in o.fov.items():
            self.fov[k] = self.fov.get(k, 0) + v

    # ---------------------------------------------------------------- storable form
    def to_chunk(self) -> dict:
        nz = np.nonzero(self.bev)[0]
        return {"n": self.n, "outside": self.outside, "bev": [nz.tolist(), self.bev[nz].tolist()],
                "h": {k: v.tolist() for k, v in self.h.items()}, "s": self.s.tolist(), "fov": dict(self.fov)}

    @classmethod
    def from_chunk(cls, d: dict, grid: Grid, sectors: dict[str, tuple[float, float]]) -> Acc:
        a = cls(grid, sectors)
        a.n, a.outside = int(d["n"]), int(d["outside"])
        idx, cnt = d["bev"]
        if idx:
            a.bev[np.asarray(idx, dtype=np.int64)] = np.asarray(cnt, dtype=np.int64)
        for k in a.h:
            a.h[k] = np.asarray(d["h"][k], dtype=np.int64)
        a.s = np.asarray(d["s"], dtype=np.float64)
        a.fov = {k: int(v) for k, v in d["fov"].items()}
        return a

    # ---------------------------------------------------------------- the report form
    def hist_json(self, name: str) -> dict:
        v = self.h[name]
        return {"counts": v[1:-1].tolist(), "under": int(v[0]), "over": int(v[-1])}

    def stats(self) -> dict:
        n = self.n
        out: dict[str, Any] = {}
        for k, key in enumerate(STAT_KEYS):
            if n == 0:
                out[key] = None
                continue
            mean = float(self.s[k] / n)
            std = math.sqrt(max(0.0, float(self.s[4 + k] / n) - mean * mean))
            lo, hi, nb = self.grid.hists()["range" if key == "range" else key]
            pc = {f"p{q}": hist_percentile(self.h["range" if key == "range" else key], lo, (hi - lo) / nb, q / 100.0) for q in PERCENTILES}
            out[key] = {"mean": mean, "std": std, **pc}
        return out

    def detail(self, with_bev: bool = True) -> dict:
        d: dict[str, Any] = {"n": self.n, "outside": self.outside, "stats": self.stats(),
                             "hist": {k: self.hist_json(k) for k in self.h},
                             "fov": {k: {"n": v, "share": (v / self.n if self.n else None)} for k, v in self.fov.items()}}
        if with_bev:
            nz = np.nonzero(self.bev)[0]
            d["bev"] = {"i": nz.tolist(), "c": self.bev[nz].tolist()}
        return d


def hist_percentile(counts: np.ndarray, lo: float, w: float, q: float) -> float | None:
    """Linear interpolation inside the bin that holds the q-quantile; ``counts`` has the under / overflow bins at both ends (a
    quantile inside them answers the grid edge)."""
    total = int(counts.sum())
    if total == 0:
        return None
    nb = len(counts) - 2
    cum = np.cumsum(counts)
    target = max(q * total, 1e-9)
    i = int(np.searchsorted(cum, target, side="left"))
    if i <= 0:
        return lo
    if i >= nb + 1:
        return lo + nb * w
    prev = float(cum[i - 1])
    return lo + (i - 1 + (target - prev) / float(counts[i])) * w


# ------------------------------------------------------------------------------------------------ one frame


_NP = {"f32": "<f4", "f16": "<f2", "u8": "u1", "i32": "<i4"}


def _read(run: Any, seq: str, index: int, name: str) -> np.ndarray | None:
    """A tensor as a copied numpy array, read through ``Run.tensor_bytes`` (uncached): a job over thousands of frames must not evict the
    interactive tensor cache. None when the frame lacks it."""
    got = run.tensor_bytes(seq, index, name)
    if got is None:
        return None
    ent, raw = got
    dt = _NP.get(ent["dtype"])
    if dt is None:
        return None
    return np.array(np.frombuffer(raw, dtype=dt).reshape([int(v) for v in ent["shape"]]))


def frame_groups(run: Any, seq: str, index: int, cfg: dict) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """(group id -> points [M, 3], what was missing) of one frame. Missing: ``ref`` (no q.ref_point: the frame counts for nothing),
    ``score`` (a score filter is asked for and q.layer.score is missing or of the wrong shape: the frame is skipped), ``track`` (no
    q.track_id: the memory slots are only in ``all``), ``parked`` (radar group without r.prop.parked: nothing could be left out)."""
    miss = {"ref": False, "score": False, "track": False, "parked": False}
    rp = _read(run, seq, index, "q.ref_point")
    if rp is None or rp.ndim != 2 or rp.shape[1] != 3 or rp.shape[0] == 0:
        miss["ref"] = True
        return {}, miss
    pts = rp.astype(np.float32, copy=False)
    n = pts.shape[0]
    kind = np.full(n, SLOT_KIND_CODES["other"], dtype=np.int64)       # the profile's kind, then q.slot_type where it has a known code
    for g in run.profile["slot_groups"]:
        kind[g["start"]:g["start"] + g["count"]] = SLOT_KIND_CODES.get(g["kind"], SLOT_KIND_CODES["other"])
    st = _read(run, seq, index, "q.slot_type")
    if st is not None and st.ndim == 1 and len(st) == n:
        st = st.astype(np.int64)
        known = np.isin(st, list(SLOT_KIND_CODES.values()))
        kind = np.where(known, st, kind)
    valid = np.isfinite(pts).all(axis=1)
    thr = cfg.get("score_min")
    if thr is not None:
        sc = _read(run, seq, index, "q.layer.score")
        if sc is None or sc.ndim != 2 or sc.shape[1] != n:
            miss["score"] = True
            return {}, miss
        valid &= sc[-1] >= float(thr)
    radar = next((g for g in run.profile["slot_groups"] if g["kind"] == "radar" and g["count"] > 0), None)
    if radar is not None and not cfg.get("include_parked"):
        pk = _read(run, seq, index, "r.prop.parked")
        if pk is None or pk.ndim != 1:
            miss["parked"] = True
        else:
            parked = pk != 0
            m = min(len(parked), radar["count"], max(0, n - radar["start"]))
            valid[radar["start"]:radar["start"] + m] &= ~parked[:m]
    tid = _read(run, seq, index, "q.track_id")
    if tid is not None and tid.ndim == 1 and len(tid) == n:
        active = tid >= 0
    else:
        active = None
        miss["track"] = True
    mem = kind == SLOT_KIND_CODES["memory"]
    masks = {"all": valid, "learned": valid & (kind == SLOT_KIND_CODES["learned"]), "radar": valid & (kind == SLOT_KIND_CODES["radar"])}
    if active is not None:
        masks["tracked"] = valid & mem & active
        masks["tracked_any"] = valid & active
        masks["memory_idle"] = valid & mem & ~active
    return {k: pts[m] for k, m in masks.items() if k in cfg["groups"]}, miss


def available_groups(run: Any) -> list[str]:
    """The group ids this run can have: learned / tracked / memory_idle / radar by its slot groups."""
    kinds = {g["kind"] for g in run.profile["slot_groups"] if g["count"] > 0}
    out = ["all"]
    if "learned" in kinds:
        out.append("learned")
    if "memory" in kinds:
        out += ["tracked", "tracked_any", "memory_idle"]
    if "radar" in kinds:
        out.append("radar")
    return out

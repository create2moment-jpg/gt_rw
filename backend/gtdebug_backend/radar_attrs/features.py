"""Per-box and per-point rows of one sequence: what the radar fields look like inside each context group (numpy).

A *box row* describes one box in one frame: the box features (range, point count, static share, Doppler spread, scans,
radars, track point-count variation, gap behind a lead, corridor / field-of-view flags) and the median of every radar field
(raw, derived-free, plus the capture-only debug fields) over the box's points. A *point sample* keeps single points with
their frame and index (click to open the frame). Values are plain floats, None = missing, so the unit result is JSON.
"""
from __future__ import annotations

import math
import warnings
import zlib
from typing import Any

from ..radar_scans import kernel as scan_kernel
from ..radar_scans import params as scan_prm
from ..sensors import vec
from ..sensors.derived import STATIC_VR_OG, box_points
from ..sensors.points import load_cloud
from ..store import StoreError
from . import groups as G

BOX_FEATURES = ("range_m", "n_pts", "static_share", "doppler_spread", "n_scans", "n_radars", "count_cv", "lead_gap_m",
                "corridor", "in_fov", "abs_az_deg", "used_share", "fresh_share")
META = ("frame", "track", "id")
SEPARABLE_FEATURES = ("n_pts", "static_share", "doppler_spread", "n_scans", "n_radars", "count_cv", "used_share",
                       "fresh_share")   # attributes of a box (the last two: radar_scans, None without delta_t)
BG_MAX_X_M = 150.0            # background points ahead of the ego out to this distance
MIN_TRACK_OBS = 5             # frames of a track needed for its point-count variation
LEAD_HALF_LANE_M = 2.0        # a lead detection is within this lateral distance


def require_numpy():
    """numpy (needed here, not by the rest of the workbench); a clear error instead of an ImportError deep inside a job."""
    if not vec.enabled():
        raise RuntimeError("the radar attribute analysis needs numpy (not installed, or disabled with GTWB_NO_NUMPY)")
    return vec.np


def scan_cfg(run: Any) -> dict:
    """Part of the unit configuration that decides the scan features: switch, fresh age and the accumulation parameters (they are
    in the content key of the job result)."""
    from ..sensors.derived import scan_config
    sc = scan_config()
    return {"scan_enabled": bool(sc["enabled"]), "scan_fresh_max_age": int(sc["fresh_max_age"]),
            "scan_params": scan_prm.params_for(run.manifest).key()}


def scan_cols(np: Any, run: Any, cloud: Any, cfg: dict) -> tuple[dict, str | None]:
    """({"scan_age", "model_used"} float64 columns of the cloud, status). Empty when switched off or the kernel failed (the box
    features are then None: unavailable, never an error)."""
    if not cfg.get("scan_enabled", True):
        return {}, None
    try:
        res = scan_kernel.compute_np(scan_kernel.model_columns(cloud), scan_prm.params_for(run.manifest))
    except Exception as e:      # the scan features must not fail the analysis of the other attributes
        return {}, f"kernel_error: {type(e).__name__}: {e}"[:200]
    cols = {"scan_age": np.asarray(res.scan_age, dtype=np.float64), "model_used": np.asarray(res.model_used, dtype=np.float64)}
    return cols, res.status


def analysed_fields(cloud: Any, exclude: list[str]) -> list[str]:
    """Radar fields to analyse: raw columns and the capture-only debug columns minus the excluded ones."""
    from ..sensors.fields import canonical
    skip = {e for x in exclude for e in (x, canonical(x))}
    return [n for n in [*cloud.names, *cloud.debug_names] if n not in skip and canonical(n) not in skip and n in cloud.cols]


def _num(v: Any) -> float | None:
    f = float(v)
    return round(f, 4) if math.isfinite(f) else None


def box_values(np: Any, cloud: Any, idx: Any, box: dict, fmat: Any, cols: dict, cfg: dict, lead_gap: float | None) -> tuple[list, list]:
    """([BOX_FEATURES values], [per-field medians]) of one box (``idx`` = indices of its points)."""
    n = int(idx.size)
    cx, cy = box["center"][0], box["center"][1]
    az = math.degrees(math.atan2(cy, cx))
    vr, dt, role = cols.get("vr"), cols.get("dt"), cols.get("role")
    static = spread = scans = radars = None
    if n and vr is not None:
        v = vr[idx]
        v = v[np.isfinite(v)]
        if v.size:
            static, spread = float((np.abs(v) < STATIC_VR_OG).mean()), float(v.std())
    if n and dt is not None:
        d = dt[idx]
        scans = float(np.unique(np.round(d[np.isfinite(d)], 3)).size)
    if n and role is not None:
        r = role[idx]
        radars = float(np.unique(r[np.isfinite(r)]).size)
    med = _medians(np, fmat[idx]) if n and fmat.shape[1] else np.full(fmat.shape[1], np.nan)
    used_share = fresh_share = None
    if n and cols.get("model_used") is not None:
        u = cols["model_used"][idx]
        u = u[np.isfinite(u)]
        used_share = float(u.mean()) if u.size else None
    if n and cols.get("scan_age") is not None:
        a = cols["scan_age"][idx]
        a = a[np.isfinite(a)]
        fresh_share = float((a <= cfg.get("scan_fresh_max_age", 1)).mean()) if a.size else None
    feats = [math.hypot(cx, cy), float(n), static, spread, scans, radars, None, lead_gap,
             float(abs(cy) <= cfg["corridor_half_width_m"]), float(abs(az) <= cfg["fov_half_deg"]), abs(az), used_share, fresh_share]
    return [_num(x) if x is not None else None for x in feats], [_num(x) for x in med]


def _medians(np: Any, sub: Any) -> Any:
    """Per-field median of a box's points. Integer-valued fields (quality flags, roles) take the LOWER median, so a flag keeps
    a real value (0, 1, 2 ...) and its per-value bins instead of a 0.5 in between."""
    med = np.nanmedian(sub, axis=0)
    finite = np.isfinite(sub)
    integral = np.all(~finite | (sub == np.round(sub)), axis=0) & finite.any(axis=0)
    if integral.any():
        low = np.nanpercentile(sub, 50, axis=0, method="lower")
        med = np.where(integral, low, med)
    return med


def _lead_gaps(dets: list[dict], cfg: dict) -> dict[int, float]:
    """id -> distance to the nearest other detection ahead in the same lane (at most ``lead_range_m`` ahead)."""
    out: dict[int, float] = {}
    for a in dets:
        best = None
        for b in dets:
            if b is a:
                continue
            dx = b["center"][0] - a["center"][0]
            if 0.0 < dx <= cfg["lead_range_m"] and abs(b["center"][1] - a["center"][1]) <= LEAD_HALF_LANE_M and (best is None or dx < best):
                best = dx
        if best is not None:
            out[id(a)] = best
    return out


class _Samples:
    """A uniform random sample of ``cap`` rows of everything added (bounded memory over a long sequence): every row gets a random
    key and the ``cap`` rows with the smallest keys are kept, so an early row is as likely to stay as a late one (a naive
    "thin when full" favours late frames). Deterministic for a seeded ``rng``."""

    def __init__(self, np: Any, cap: int, rng: Any) -> None:
        self.np, self.cap, self.rng = np, cap, rng
        self.keys: list[Any] = []
        self.parts: list[Any] = []
        self.n = 0

    def add(self, arr: Any) -> None:
        if arr.shape[0]:
            self.keys.append(self.rng.random(arr.shape[0]))
            self.parts.append(arr)
            self.n += arr.shape[0]
            if self.n > 3 * self.cap:
                self.result()

    def result(self) -> Any:
        np = self.np
        if not self.parts:
            return None
        a, k = np.concatenate(self.parts), np.concatenate(self.keys)
        if a.shape[0] > self.cap:
            keep = np.argpartition(k, self.cap - 1)[:self.cap]
            a, k = a[keep], k[keep]
        self.parts, self.keys, self.n = [a], [k], a.shape[0]
        return a[np.argsort(a[:, 0], kind="stable")] if a.shape[1] else a      # frame order for readers


def scan_sequence(run: Any, seq: str, cfg: dict, selection: list[dict]) -> dict:
    """Box rows and point samples of every context group of one sequence (one job unit). Raises when the sensor is missing."""
    np = require_numpy()
    from ..guard import pace
    from ..sensors.npkernels import NpPointGrid
    sid = cfg["sensor"]
    rng = np.random.default_rng([int(cfg.get("seed", 0)), zlib.crc32(seq.encode())])
    frames = list(run.seq_frames[seq])
    fields: list[str] = []
    debug_names: list[str] = []
    rows: dict[str, list[list]] = {}
    keys: dict[str, list[tuple]] = {}
    samples: dict[str, _Samples] = {}
    track_n: dict[tuple, list[int]] = {}
    totals: dict[str, int] = {}
    stats: dict[str, Any] = {"frames": len(frames), "frames_no_cloud": 0, "frames_unreadable": 0, "debug_notes": 0, "first_error": None, "scan_note": None}
    debug_note = None
    pts_per_box, cap = int(cfg["pts_per_box"]), int(cfg["points_cap"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # nanmedian of an all-NaN column
        for pos, index in enumerate(frames):
            if pos % 20 == 0:
                pace(frames=f"radar attrs {seq}#{index}")
            try:
                cloud = load_cloud(run, seq, index, sid)
                boxes = G.frame_boxes(run, seq, index, cfg["dist_thr"], cfg["score_thr"], selection)
            except (StoreError, ValueError, OSError) as e:
                stats["frames_unreadable"] += 1
                stats["first_error"] = stats["first_error"] or f"{seq}#{index}: {type(e).__name__}: {e}"[:300]
                continue
            if cloud is None:
                stats["frames_no_cloud"] += 1
                continue
            if cloud.debug_note:
                stats["debug_notes"] += 1
                debug_note = debug_note or cloud.debug_note
            if not fields:
                fields = analysed_fields(cloud, cfg["exclude"])
                debug_names = [n for n in fields if n in cloud.debug_names]
            nan_col = np.full(cloud.k, np.nan, dtype=np.float32)      # a field this frame lacks (e.g. no debug tensor)
            fmat = np.column_stack([np.asarray(cloud.cols.get(f, nan_col), dtype=np.float32) for f in fields]) \
                if fields and cloud.k else np.zeros((cloud.k, len(fields)), dtype=np.float32)
            xs, ys = np.asarray(cloud.cols["x"], dtype=np.float64), np.asarray(cloud.cols["y"], dtype=np.float64)
            cols = {k: np.asarray(c, dtype=np.float64) for k, n in (("vr", "radial_velocity_over_ground"), ("dt", "delta_t"),
                                                                    ("role", "device_role")) if (c := cloud.col(n)) is not None}
            sc, sc_status = scan_cols(np, run, cloud, cfg)
            cols.update(sc)
            stats["scan_note"] = stats["scan_note"] or sc_status
            grid = NpPointGrid(xs, ys, cloud.k)
            inbox = np.zeros(cloud.k, dtype=bool)
            gaps = _lead_gaps([b["box"] for b in boxes if b["kind"] == "det"], cfg)
            rr = np.hypot(xs, ys)
            for b in boxes:
                idx = np.asarray(box_points(cloud, b["box"], grid), dtype=np.intp)
                inbox[idx] = True
                feats, med = box_values(np, cloud, idx, b["box"], fmat, cols, cfg, gaps.get(id(b["box"])))
                tid = b["track_id"] if isinstance(b["track_id"], int) and b["track_id"] >= 0 else None
                g = b["group"]
                rows.setdefault(g, []).append([index, tid, b["id"], *feats, *med])
                keys.setdefault(g, []).append((b["kind"], tid))
                if tid is not None:
                    track_n.setdefault((b["kind"], tid), []).append(int(idx.size))
                totals[g] = totals.get(g, 0) + int(idx.size)
                if idx.size:
                    sel = idx if idx.size <= pts_per_box else idx[rng.choice(idx.size, pts_per_box, replace=False)]
                    samples.setdefault(g, _Samples(np, cap, rng)).add(
                        np.column_stack([np.full(sel.size, index), sel, fmat[sel], rr[sel]]).astype(np.float64))
            if cfg["bg_points_per_frame"] > 0 and pos % cfg["frame_stride_bg"] == 0 and cloud.k:
                ok = ~inbox & (np.abs(ys) <= cfg["road_band_m"]) & (xs > 0.0) & (xs < BG_MAX_X_M)
                cand = np.flatnonzero(ok)
                if cand.size:
                    sel = cand if cand.size <= cfg["bg_points_per_frame"] else cand[rng.choice(cand.size, cfg["bg_points_per_frame"], replace=False)]
                    samples.setdefault(G.BG, _Samples(np, cap, rng)).add(
                        np.column_stack([np.full(sel.size, index), sel, fmat[sel], rr[sel]]).astype(np.float64))
                    totals[G.BG] = totals.get(G.BG, 0) + int(cand.size)
    cv_i = len(META) + BOX_FEATURES.index("count_cv")
    out_groups: dict[str, dict] = {}
    for g in sorted(set(rows) | set(samples), key=G.group_sort_key):
        grows = rows.get(g, [])
        for r, key in zip(grows, keys.get(g, []), strict=True):
            obs = track_n.get(key)
            if obs is not None and len(obs) >= MIN_TRACK_OBS and sum(obs) > 0:
                a = np.asarray(obs, dtype=np.float64)
                r[cv_i] = _num(a.std() / a.mean())
        n_boxes = len(grows)
        mx = int(cfg["max_box_rows"])
        if n_boxes > mx:
            keep = np.sort(rng.choice(n_boxes, mx, replace=False))
            grows = [grows[int(i)] for i in keep]
        s = samples[g].result() if g in samples else None
        pts = [[_num(v) for v in r] for r in s.tolist()] if s is not None else []
        out_groups[g] = {"n_boxes": n_boxes, "n_points": totals.get(g, 0), "rows": grows, "points": pts}
    return {"seq": seq, "fields": fields, "debug_fields": debug_names, "box_cols": [*META, *BOX_FEATURES, *fields],
            "point_cols": ["frame", "idx", *fields, "range_m"], "groups": out_groups, "stats": stats, "debug_note": debug_note}

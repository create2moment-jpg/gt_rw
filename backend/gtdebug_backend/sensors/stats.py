"""Field statistics: histograms, 2D binned scatter, per-box point statistics and Doppler consistency."""
from __future__ import annotations

import math

from ..radar_scans.boxes import box_scan_summary
from ..store import BadRequest
from . import vec
from .derived import (
    DOPPLER_CONSISTENT,
    NAN,
    ORIGIN,
    STATIC_VR_OG,
    FrameContext,
    box_points,
    finite,
    lidar_mount,
    los,
    radar_mounts,
    scan_config,
)

MAX_BINS = 400


# ---------------------------------------------------------------- filters / groups


def parse_where(s: str | None) -> list[tuple[str, float, float]]:
    """'rcs:0:30;range_m::50' -> [(rcs, 0, 30), (range_m, -inf, 50)]."""
    out = []
    for part in (s or "").split(";"):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) != 3 or not bits[0]:
            raise BadRequest(f"where: expected field:min:max, got {part!r}")
        try:
            lo = float(bits[1]) if bits[1] != "" else -math.inf
            hi = float(bits[2]) if bits[2] != "" else math.inf
        except ValueError:
            raise BadRequest(f"where: bad number in {part!r}")
        out.append((bits[0], lo, hi))
    return out


def mask_where(fc: FrameContext, sid: str, where: list[tuple[str, float, float]]):
    """Per point: inside every ``where`` range (list of bool; a bool numpy array on the numpy path)."""
    c = fc.clouds[sid]
    if vec.enabled() and vec.is_array(c.col("x")):
        from . import npkernels as K
        bounds = [(col, lo, hi) for name, lo, hi in where if (col := fc.column(sid, name)) is not None]
        return K.mask_where(bounds, c.k)
    keep = [True] * c.k
    for name, lo, hi in where:
        col = fc.column(sid, name)
        if col is None:
            continue  # unknown for this sensor: the filter does not apply
        for i in range(c.k):
            if keep[i]:
                v = float(col[i])
                keep[i] = math.isfinite(v) and lo <= v <= hi
    return keep


def group_codes(fc: FrameContext, sid: str, group: str | None):
    """numpy path of group_labels: (int codes per point, label list) or None."""
    if not group or group == "none":
        return None
    from . import npkernels as K
    np = vec.np
    c = fc.clouds[sid]
    if group == "box_class":
        owner = np.asarray(fc.point_box(sid))
        cls = fc.run.classes
        labels = ["outside GT" if fc.has_gt else "no GT"]
        codes = np.zeros(c.k, dtype=np.int64)
        for g in fc.gts:
            if 0 <= g["cls"] < len(cls):
                name = cls[g["cls"]]
                if name not in labels:
                    labels.append(name)
                codes[owner == g["id"]] = labels.index(name)
        return codes, labels
    if group == "sensor":
        return np.zeros(c.k, dtype=np.int64), [sid]
    col = fc.column(sid, group)
    if col is None:
        raise BadRequest(f"group: unknown field {group!r} for sensor {sid!r}")
    names = (fc.run.manifest.get("synthetic") or {}).get("point_tags") if group == "synthetic_tag" else None
    return K.label_codes(col, names)


def group_labels(fc: FrameContext, sid: str, group: str | None) -> list[str] | None:
    if not group or group == "none":
        return None
    c = fc.clouds[sid]
    if group == "box_class":
        owner = fc.point_box(sid)
        gts = {g["id"]: g for g in fc.gts}
        cls = fc.run.classes
        none = "outside GT" if fc.has_gt else "no GT"
        return [cls[gts[o]["cls"]] if o >= 0 and 0 <= gts[o]["cls"] < len(cls) else none for o in owner]
    if group == "sensor":
        return [sid] * c.k
    col = fc.column(sid, group)
    if col is None:
        raise BadRequest(f"group: unknown field {group!r} for sensor {sid!r}")
    names = (fc.run.manifest.get("synthetic") or {}).get("point_tags") if group == "synthetic_tag" else None
    out = []
    for i in range(c.k):
        v = float(col[i])
        if not math.isfinite(v):
            out.append("NaN")
        elif names and str(int(v)) in names:
            out.append(names[str(int(v))])
        else:
            out.append(str(int(v)) if float(v).is_integer() else f"{v:g}")
    return out


# ---------------------------------------------------------------- histogram / scatter


def _range_of(vals: list[float]) -> tuple[float, float]:
    fin = [v for v in vals if math.isfinite(v)]
    if not fin:
        return 0.0, 1.0
    lo, hi = min(fin), max(fin)
    if lo == hi:
        hi = lo + 1.0
    return lo, hi


def histogram(vals, bins: int, lo: float | None = None, hi: float | None = None, groups=None) -> dict:
    """``vals`` list of floats and ``groups`` list of labels; or (numpy path) a float array and (codes, labels)."""
    if vec.is_array(vals):
        from . import npkernels as K
        return K.histogram(vals, bins, lo, hi, groups, MAX_BINS)
    bins = max(1, min(MAX_BINS, int(bins)))
    if lo is None or hi is None:
        a, b = _range_of(vals)
        lo = a if lo is None else lo
        hi = b if hi is None else hi
    if not hi > lo:
        hi = lo + 1.0
    w = (hi - lo) / bins
    counts = [0] * bins
    per: dict[str, list[int]] = {}
    nan = below = above = 0
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            nan += 1
            continue
        if v < lo:
            below += 1
            continue
        if v > hi:
            above += 1
            continue
        b = min(bins - 1, int((v - lo) / w))
        counts[b] += 1
        if groups is not None:
            per.setdefault(groups[i], [0] * bins)[b] += 1
    fin = sorted(v for v in vals if math.isfinite(v))
    q = (lambda p: fin[min(len(fin) - 1, int(p * (len(fin) - 1) + 0.5))]) if fin else (lambda p: None)
    out = {"edges": [lo + j * w for j in range(bins + 1)], "counts": counts, "n": len(vals), "nan": nan,
           "below": below, "above": above,
           "summary": {"min": fin[0] if fin else None, "max": fin[-1] if fin else None,
                       "mean": sum(fin) / len(fin) if fin else None, "p05": q(0.05), "p50": q(0.5), "p95": q(0.95)}}
    if groups is not None:
        out["groups"] = per
    return out


def binned2d(xs, ys, bx: int, by: int, xr=None, yr=None, groups=None, max_points: int = 3000) -> dict:
    """As histogram: lists, or numpy arrays with groups = (codes, labels)."""
    if vec.is_array(xs):
        from . import npkernels as K
        return K.binned2d(xs, ys, bx, by, xr, yr, groups, max_points, MAX_BINS)
    bx = max(1, min(MAX_BINS, int(bx)))
    by = max(1, min(MAX_BINS, int(by)))
    x0, x1 = xr if xr and None not in xr else _range_of(xs)
    y0, y1 = yr if yr and None not in yr else _range_of(ys)
    if not x1 > x0:
        x1 = x0 + 1
    if not y1 > y0:
        y1 = y0 + 1
    counts = [0] * (bx * by)
    per: dict[str, list[int]] = {}
    valid = [i for i in range(len(xs)) if math.isfinite(xs[i]) and math.isfinite(ys[i])
             and x0 <= xs[i] <= x1 and y0 <= ys[i] <= y1]
    for i in valid:
        a = min(bx - 1, int((xs[i] - x0) / (x1 - x0) * bx))
        b = min(by - 1, int((ys[i] - y0) / (y1 - y0) * by))
        counts[b * bx + a] += 1
        if groups is not None:
            per.setdefault(groups[i], [0] * (bx * by))[b * bx + a] += 1
    step = max(1, math.ceil(len(valid) / max(1, max_points)))
    pts = [[xs[i], ys[i], groups[i] if groups is not None else None, i] for i in valid[::step]]
    out = {"x_edges": [x0 + j * (x1 - x0) / bx for j in range(bx + 1)],
           "y_edges": [y0 + j * (y1 - y0) / by for j in range(by + 1)],
           "counts": counts, "nx": bx, "ny": by, "n": len(valid), "points": pts, "points_stride": step}
    if groups is not None:
        out["groups"] = {g: sum(v) for g, v in per.items()}
        out["group_counts"] = per
    return out


# ---------------------------------------------------------------- per-box statistics


def _stats(vals: list[float]) -> dict:
    v = sorted(x for x in vals if math.isfinite(x))
    if not v:
        return {"n": 0, "min": None, "max": None, "mean": None, "median": None, "std": None}
    m = sum(v) / len(v)
    return {"n": len(v), "min": v[0], "max": v[-1], "mean": m, "median": v[len(v) // 2],
            "std": math.sqrt(sum((x - m) ** 2 for x in v) / len(v))}


def _debug_stats(c, idxs: list[int]) -> dict:
    """Per capture-only (debug) radar field of a box: n, median, p10, p90, NaN share (no field is special-cased)."""
    out = {}
    for name in c.debug_names:
        col = c.cols[name]
        raw = [float(col[i]) for i in idxs]
        v = sorted(x for x in raw if math.isfinite(x))
        n = len(v)
        out[name] = {"n": n, "median": v[n // 2] if n else None, "p10": v[int(0.1 * (n - 1))] if n else None,
                     "p90": v[int(0.9 * (n - 1))] if n else None,
                     "nan_share": (1.0 - n / len(raw)) if raw else None}
    return out


def _db_sum(vals: list[float]) -> float | None:
    """Sum in linear power, back to dB (radar.md 3.1: rcs_sum in linear power, not dB)."""
    v = [x for x in vals if math.isfinite(x)]
    if not v:
        return None
    return 10.0 * math.log10(sum(10 ** (x / 10.0) for x in v))


def expected_lidar_points(box: dict, spec: dict) -> float | None:
    """Geometric upper bound of lidar returns on the visible faces: A_facing / (R^2 * d_az * d_el).

    Needs ``resolution: {azimuth_deg, elevation_deg}`` in the lidar sensor spec (lidar.md 0.2, 3.9).
    """
    res = spec.get("resolution") or {}
    da, de = res.get("azimuth_deg"), res.get("elevation_deg")
    if not (finite(da) and finite(de)) or da <= 0 or de <= 0:
        return None
    m = lidar_mount(spec) or ORIGIN
    ux, uy, r = los(box["center"][0], box["center"][1], m)
    if r < 1.0:
        return None
    rel = math.atan2(uy, ux) - box["yaw"]
    l, w, h = box["size"]
    area = h * (l * abs(math.sin(rel)) + w * abs(math.cos(rel)))
    return area / (r * r * math.radians(da) * math.radians(de))


def _scan_support(fc: FrameContext, sid: str, c, idxs: list[int]) -> dict | None:
    """Scan table of the box (radar_scans): None when the analysis is switched off; an unavailable summary with the reason when the
    columns cannot be built. Errors stay here: the rest of the box statistics is unaffected."""
    cfg = scan_config()
    if not cfg["enabled"]:
        return None
    try:
        return box_scan_summary(idxs, fc.derived(sid, "scan_age"), fc.derived(sid, "model_used"), c.col("device_role"),
                                fc.scan_result(sid), fc.scan_params, cfg["fresh_max_age"], cfg["old_min_age"])
    except Exception as e:      # an unreadable column must not break the box card
        return {"available": False, "status": f"scan summary failed: {type(e).__name__}: {e}"[:200]}


def box_stats(fc: FrameContext, box: dict, kind: str = "gt", with_indices: bool = False) -> dict:
    """Point statistics of one box (GT or detection) across all point sensors of the frame."""
    cls = fc.run.classes
    cx, cy = box["center"][0], box["center"][1]
    vx, vy = (box.get("velocity") or [0.0, 0.0])[:2]
    v_known = box.get("velocity_known", True) is not False  # False only for GT without motion labels
    out: dict = {"kind": kind, "id": box["id"], "cls": box.get("cls"),
                 "class_name": cls[box["cls"]] if 0 <= box.get("cls", -1) < len(cls) else None,
                 "range_m": math.hypot(cx, cy), "azimuth_deg": math.degrees(math.atan2(cy, cx)),
                 "speed_mps": math.hypot(vx, vy) if v_known else None, "length_m": box["size"][0], "width_m": box["size"][1],
                 "height_m": box["size"][2], "score": box.get("score"), "track_id": box.get("track_id"),
                 "box_bottom_hag_m": box["center"][2] - box["size"][2] / 2 - fc.ground.height(cx, cy),
                 "sensors": {}}
    radar_total = lidar_total = 0
    has_radar = has_lidar = False
    rcs_all: list[float] = []
    for sid, c in fc.clouds.items():
        if kind == "gt":
            idxs = fc.members(sid, "gt").get(box["id"], [])
        else:
            idxs = box_points(c, box, fc.grid(sid))
        s: dict = {"kind": c.kind, "points": len(idxs)}
        if with_indices:
            s["indices"] = idxs
        if c.kind == "radar":
            has_radar = True
            radar_total += len(idxs)
            s["points_raw_gate"] = len(box_points(c, box, fc.grid(sid), compensate=False))
            rcs = [float(c.col("rcs")[i]) for i in idxs] if c.col("rcs") is not None else []
            rcs_all += rcs
            s["rcs"] = _stats(rcs)
            s["rcs_sum_dbsm"] = _db_sum(rcs)
            snr = c.col("signal_to_noise_ratio")
            s["snr"] = _stats([float(snr[i]) for i in idxs]) if snr is not None else None
            og = c.col("radial_velocity_over_ground")
            mounts = radar_mounts(c.spec)
            roles = c.col("device_role")
            res = []
            vog = []
            if og is not None:
                for i in idxs:
                    a = float(og[i])
                    if not math.isfinite(a):
                        continue
                    vog.append(a)
                    r = float(roles[i]) if roles is not None else NAN
                    m = mounts.get(int(r)) if math.isfinite(r) else None
                    ux, uy, _ = los(float(c.col("x")[i]), float(c.col("y")[i]), m or ORIGIN)
                    if v_known:
                        res.append(a - (vx * ux + vy * uy))
            s["vr_og"] = _stats(vog)
            s["static_frac"] = (sum(1 for a in vog if abs(a) < STATIC_VR_OG) / len(vog)) if vog else None
            ar = [abs(e) for e in res]
            s["doppler"] = {
                "n": len(res),
                "residual_median_abs_mps": sorted(ar)[len(ar) // 2] if ar else None,
                "consistent_frac": (sum(1 for e in ar if e <= DOPPLER_CONSISTENT) / len(ar)) if ar else None,
                "residual_mean_mps": (sum(res) / len(res)) if res else None,
                "threshold_mps": DOPPLER_CONSISTENT,
                "definition": "e = v_r_og - v_box . u over in-box radar points (radar.md 3.11); u from the mount"
                              + ("" if v_known else " (box velocity not labelled: not computed)"),
            }
            dts = c.col("delta_t")
            s["scans"] = len({round(float(dts[i]), 3) for i in idxs if math.isfinite(float(dts[i]))}) if dts is not None else None
            s["scan_support"] = _scan_support(fc, sid, c, idxs)
            if c.debug_names:
                s["radar_attrs"] = _debug_stats(c, idxs)
        else:
            has_lidar = True
            lidar_total += len(idxs)
            inten = c.col("intensity")
            iv = [float(inten[i]) for i in idxs] if inten is not None else []
            s["intensity"] = _stats(iv)
            s["frac_intensity_ge_250"] = (sum(1 for v in iv if v >= 250) / len(iv)) if iv else None
            zs = c.col("z")
            zz = [float(zs[i]) for i in idxs] if zs is not None else []
            zst = _stats(zz)
            s["z"] = zst
            s["z_span_m"] = (zst["max"] - zst["min"]) if zst["n"] else None
            exp = expected_lidar_points(box, c.spec)
            s["expected_upper_bound"] = exp
            s["observed_ratio"] = (len(idxs) / exp) if exp else None
        out["sensors"][sid] = s
    out["radar_points"] = radar_total if has_radar else None
    out["lidar_points"] = lidar_total if has_lidar else None
    out["has_radar_sensor"] = has_radar
    out["has_lidar_sensor"] = has_lidar
    # radar hits but no lidar hits in the box; always False on a run without a lidar sensor (1v5r). Not the 1v5r
    # "radar-only" FOV sector (fov.py). ``radar_only`` is the old name, kept as an alias of the same value.
    out["radar_no_lidar"] = bool(has_radar and has_lidar and radar_total > 0 and lidar_total == 0)
    out["radar_only"] = out["radar_no_lidar"]
    out["rcs_sum_dbsm"] = _db_sum(rcs_all)
    return out


def box_context(st: dict) -> dict:
    """Flatten box_stats into the hint-evaluation context (box scope)."""
    ctx = {k: st.get(k) for k in ("kind", "class_name", "range_m", "azimuth_deg", "speed_mps", "length_m", "width_m",
                                  "height_m", "score", "radar_points", "lidar_points", "has_radar_sensor",
                                  "has_lidar_sensor", "radar_no_lidar", "radar_only", "rcs_sum_dbsm", "box_bottom_hag_m")}
    ctx["source"] = st.get("kind")
    radar = [s for s in st["sensors"].values() if s["kind"] == "radar"]
    lidar = [s for s in st["sensors"].values() if s["kind"] == "lidar"]
    if radar:
        r = radar[0]
        ctx.update({"rcs_max": r["rcs"]["max"], "rcs_mean": r["rcs"]["mean"], "rcs_median": r["rcs"]["median"],
                    "snr_max": (r.get("snr") or {}).get("max"), "vr_og_median": r["vr_og"]["median"],
                    "vr_og_std": r["vr_og"]["std"], "static_frac": r["static_frac"],
                    "doppler_residual_median_abs": r["doppler"]["residual_median_abs_mps"],
                    "doppler_consistent_frac": r["doppler"]["consistent_frac"], "radar_scans": r["scans"],
                    "radar_points_raw_gate": r["points_raw_gate"]})
        ss = r.get("scan_support") or {}
        ctx.update({"radar_used_points": ss.get("used"), "radar_used_share": ss.get("used_share"),
                    "radar_fresh_share": ss.get("fresh_share"), "radar_old_share": ss.get("old_share"),
                    "radar_scan_status": ss.get("status")})
    if lidar:
        li = lidar[0]
        ctx.update({"intensity_max": li["intensity"]["max"], "intensity_mean": li["intensity"]["mean"],
                    "frac_intensity_ge_250": li["frac_intensity_ge_250"], "lidar_z_span_m": li["z_span_m"],
                    "lidar_points_expected": li["expected_upper_bound"], "lidar_observed_ratio": li["observed_ratio"],
                    "lidar_z_max": li["z"]["max"]})
    return ctx

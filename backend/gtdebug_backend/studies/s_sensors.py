"""Sensor-data studies over raw sensor tensors s0.<sensor>.points (schema 1.2), sampled frames."""
from __future__ import annotations

from ..matching import FN, FP, TP
from . import labels
from .core import Skip, finding, sev_from, study
from .stats import describe, mean, ratio, rnd

C = "sensors"
REQ = ("sensors",)
CAPS = {"radar": 100000, "lidar": 80000}   # F-59 radar loader cap; F-88 pillar cap (pillars, not points: indicative)


def _stats(ctx, p):
    st = ctx.sensor_stats(int(p.get("max_frames", 40)))
    if not st:
        raise Skip("no sensor tensors could be read")
    return st


@study("sd.point_counts", "Points per frame per sensor", C, requires=REQ, params={"max_frames": 40},
       how="Point count per frame for each raw sensor tensor. Counts at exactly a round cap suggest truncation "
           "(radar loader keeps the first 100k points, F-59).",
       next="Compare counts with the sensor's nominal rate (docs/sensors/).", refs=("F-59", "F-88", "FM-S14"))
def point_counts(ctx, p):
    """Counts and cap hits."""
    st = _stats(ctx, p)
    out = []
    for sid, s in st.items():
        counts = [f["count"] for f in s["frames"] if f["count"] is not None]
        if not counts:
            out.append(finding("medium", f"{sid}: tensor present but unreadable in the sampled frames"))
            continue
        cap = CAPS.get(s["meta"]["kind"])
        # exactly at the cap = truncation; real Loomy lidar has ~380k points, far above the 80k pillar figure
        hits = sum(1 for c in counts if cap and c == cap)
        same = len(set(counts)) == 1 and len(counts) > 3
        sev = "high" if hits else ("low" if same else "info")
        out.append(finding(sev, f"{sid} ({s['meta']['kind']}): median {describe(counts)['median']:.0f} points/frame"
                                + (f"; {hits} frames at the {cap} cap" if hits else "")
                                + ("; identical count in every frame (subsampled or capped?)" if same else ""),
                           metrics={"median": describe(counts)["median"], "cap_hits": hits},
                           evidence={"counts": describe(counts)}))
    return out


@study("sd.nonfinite", "Non-finite sensor values (F-58)", C, requires=REQ, params={"max_frames": 40},
       how="NaN / inf share per field. Loomy lidar delta_t can be NaN (F-58); a NaN in any field can invalidate the "
           "point in the voxeliser (FM-S01).", next="Run the check_lidar_nan check on real data (adapters/capture).",
       refs=("F-58", "FM-S01", "OPP-01"))
def nonfinite(ctx, p):
    """NaN/inf per field."""
    out = []
    for sid, s in _stats(ctx, p).items():
        for f in s["fields"] or []:
            if f["nonfinite"]:
                share = f["nonfinite"] / max(1, f["n"])
                out.append(finding(sev_from(share, 0.5, 0.05, 0.0001), f"{sid}.{f['name']}: {100 * share:.2f}% "
                                   f"non-finite values", metrics={"share": rnd(share), "n": f["nonfinite"]},
                                   score=share))
    return out or [finding("info", "No NaN or inf in any sampled sensor field")]


@study("sd.constant_fields", "Constant or degenerate fields (F-60)", C, requires=REQ, params={"max_frames": 40},
       how="Fields with a single distinct value or very few distinct values across sampled points. A constant field "
           "carries no information (not loaded, zero-filled or quantised: F-60, F-75).",
       next="Check the loader's field list against docs/sensors/radar.md.", refs=("F-60", "F-75"))
def constant_fields(ctx, p):
    """Fields with <= 2 distinct values."""
    out = []
    for sid, s in _stats(ctx, p).items():
        for f in s["fields"] or []:
            if f["n"] >= 50 and f["n_distinct"] <= 2:
                out.append(finding("low", f"{sid}.{f['name']} has {f['n_distinct']} distinct value(s) "
                                          f"(min {f['min']}, max {f['max']})", metrics={"distinct": f["n_distinct"]}))
    return out or [finding("info", "Every sampled field varies")]


@study("sd.field_ranges", "Field value ranges", C, requires=REQ, params={"max_frames": 40},
       how="Min / max / mean per field with the manifest unit. Use it to spot unit errors (e.g. degrees vs radians, "
           "Doppler resolution steps F-75).", next="Compare with the sensor docs.", refs=("F-75", "F-97"))
def field_ranges(ctx, p):
    """Field statistics table."""
    table = {}
    for sid, s in _stats(ctx, p).items():
        table[sid] = [{"field": f["name"], "unit": s["meta"]["units"].get(f["name"]), "min": rnd(f["min"]),
                       "max": rnd(f["max"]), "mean": rnd(f["sum"] / max(1, f["n"] - f["nonfinite"])),
                       "distinct_sampled": f["n_distinct"]} for f in s["fields"] or []]
    return [finding("info", f"Field ranges of {len(table)} sensors", evidence={"fields": table})]


@study("sd.points_in_gt", "Sensor points inside GT boxes", C, requires=REQ + ("gt",), params={"max_frames": 40},
       how="Points of each sensor inside each GT box (BEV, +0.2 m margin), TP vs FN, by range. FNs with zero points "
           "were not observable by that sensor; FNs with many points are model misses (FM-S02).",
       next="Sensor player box inspector on the examples.", refs=("FM-S02", "FM-S13", "SC-12"))
def points_in_gt(ctx, p):
    """Points in box by status."""
    out = []
    for sid, s in _stats(ctx, p).items():
        ib = s["in_box"]
        if not ib:
            continue
        tp = [b["count"] for b in ib if b["status"] == TP]
        fn = [b["count"] for b in ib if b["status"] == FN]
        fn0 = sum(1 for c in fn if c == 0)
        out.append(finding("info" if not fn else "low" if fn0 / len(fn) < 0.5 else "medium",
                           f"{sid}: median points in box TP {describe(tp).get('median')} vs FN {describe(fn).get('median')}; "
                           f"{fn0} of {len(fn)} FNs have no {sid} point", "correlation",
                           metrics={"fn_zero": fn0, "fn": len(fn)},
                           evidence={"tp": describe(tp), "fn": describe(fn)},
                           examples=[{"label": f"{b['seq']}#{b['index']} GT {b['gt_id']} ({b['range']:.0f} m, "
                                               f"{b['count']} pts)",
                                      "link": ctx.link("player", b["seq"], b["index"], gt=b["gt_id"])}
                                     for b in ib if b["status"] == FN][:5]))
    return out or [finding("info", "No GT box in the sampled sensor frames")]


@study("sd.ego_returns", "Points near the ego (self returns)", C, requires=REQ, params={"max_frames": 40},
       how="Points within 3 m of the ego origin. Without an ego crop, self returns can produce near-ego FPs "
           "(F-167, FM-S06).", next="Ego crop (I-20).", refs=("F-167", "FM-S06"))
def ego_returns(ctx, p):
    """Near-ego points."""
    out = []
    for sid, s in _stats(ctx, p).items():
        share = s["near_ego"] / max(1, s["total"])
        out.append(finding(sev_from(share, 0.05, 0.01, 0.001) if s["near_ego"] else "info",
                           f"{sid}: {s['near_ego']} points ({100 * share:.2f}%) within 3 m of the ego",
                           metrics={"n": s["near_ego"], "share": rnd(share)}))
    return out


@study("sd.z_out_of_range", "Points outside z ∈ [-5, 5] m", C, requires=REQ, params={"max_frames": 40},
       how="Points cut away by the head's hard-coded z range (F-175) and the single-z pillar volume (F-176).",
       next="Check ramps/bridges scenes (SC-14).", refs=("F-174", "F-175", "F-176", "SC-14"))
def z_out(ctx, p):
    """Out-of-z points."""
    return [finding("info", f"{sid}: {s['z_out']} points outside z [-5, 5] m ({100 * s['z_out'] / max(1, s['total']):.2f}%)",
                    metrics={"n": s["z_out"]}) for sid, s in _stats(ctx, p).items()]


@study("sd.empty_frames", "Frames without points (outages)", C, requires=REQ, params={"max_frames": 40},
       how="Sampled frames where a sensor delivered zero points: outages or dropped frames. The model sees zeroed "
           "encoder outputs there, unlike a modelled outage (F-114, F-164).", next="Check sensor health logs.",
       refs=("F-114", "F-164", "SC-07"))
def empty_frames(ctx, p):
    """Zero-count frames."""
    out = []
    for sid, s in _stats(ctx, p).items():
        empty = [f for f in s["frames"] if f["count"] == 0]
        if empty:
            out.append(finding("medium", f"{sid}: {len(empty)} sampled frames have no points",
                               examples=[ctx.frame_example(f["seq"], f["index"], tab="player") for f in empty[:5]]))
    return out or [finding("info", "Every sampled frame has points from every sensor")]


@study("sd.radar_doppler", "Radar Doppler distribution", C, requires=REQ, params={"max_frames": 40},
       how="If a radar field with 'velocity' or 'doppler' in its name exists: its range and the share of near-zero "
           "values. In ego-motion-compensated data most returns are static (≈ 0).",
       next="Doppler vs azimuth scatter in the Sensor player.", refs=("F-60", "F-75"))
def radar_doppler(ctx, p):
    """Doppler field summary."""
    out = []
    for sid, s in _stats(ctx, p).items():
        if s["meta"]["kind"] != "radar":
            continue
        for f in s["fields"] or []:
            n = f["name"].lower()
            if "veloc" in n or "doppler" in n:
                out.append(finding("info", f"{sid}.{f['name']}: range [{rnd(f['min'], 2)}, {rnd(f['max'], 2)}], "
                                           f"{f["n_distinct"]}{"+" if f["n_distinct"] >= 64 else ""} distinct sampled values"))
    if not out:
        raise Skip("no radar velocity field")
    return out


@study("sd.fp_sensor_support", "Sensor support of FPs vs TPs", C, requires=REQ + ("gt",), params={"max_frames": 40},
       how="Uses points-in-GT-box counts as a proxy for TPs; for FPs, counts the points in the predicted box. FPs "
           "with no lidar support are candidates for camera/radar ghosts (FM-S15) or anchor artefacts.",
       next="Sensor player on the examples.", refs=("FM-S15", "FM-S04"))
def fp_support(ctx, p):
    """Points in FP boxes."""
    from .. import parallel
    from ..stages import stage
    sts = _stats(ctx, p)
    frames = set(ctx.sensor_frames(int(p.get("max_frames", 40))))
    out = []
    for sid, s in sts.items():
        names = [f["name"] for f in s["fields"] or []]
        if len(names) < 2:
            continue
        ix = names.index("x") if "x" in names else 0
        iy = names.index("y") if "y" in names else 1
        # the first 200 FPs (run order) of the sampled frames, grouped per frame (one tensor read per frame)
        picked = [r for r in ctx.above() if r["status"] == FP and (r["seq"], r["index"]) in frames][:200]
        groups: dict = {}
        for r in picked:
            groups.setdefault((r["seq"], r["index"]), []).append(r)
        items = [(sq, ix_, [(r["x"], r["y"], r["l"], r["w"], r["yaw"]) for r in rs]) for (sq, ix_), rs in groups.items()]
        tensor = s["meta"]["tensor"]
        with stage("derive", f"FP sensor support {sid}: {len(picked)} FPs"):
            if ctx.workers > 1 and len(items) > 1:
                units = [(ctx.run.path, ctx.run.key, tensor, ix, iy, ch) for ch in parallel.chunks(items, ctx.workers)]
                counts = [c for ch in parallel.map_units(fp_box_counts, units, workers=ctx.workers,
                                                         label="FP sensor support", est_mb=512) for c in ch]
            else:
                counts = _fp_box_counts(ctx.run, tensor, ix, iy, items)
        cnt_of = {}
        for (sq, ix_, _boxes), cs in zip(items, counts, strict=True):
            if cs is None:
                continue
            for r, c in zip(groups[(sq, ix_)], cs, strict=True):
                cnt_of[id(r)] = c
        zero = []
        n = 0
        for r in picked:
            if id(r) not in cnt_of:     # tensor missing in this frame
                continue
            n += 1
            if cnt_of[id(r)] == 0:
                zero.append(r)
        if n:
            out.append(finding("low" if len(zero) / n > 0.5 else "info", f"{sid}: {len(zero)} of {n} sampled FPs have "
                               f"no {sid} point in their box", "correlation", metrics={"zero": len(zero), "n": n},
                               examples=[ctx.det_example(r, "player") for r in zero[:5]]))
    return out or [finding("info", "No FP in the sampled sensor frames")]


@study("ds.gt_no_sensor_evidence", "GT boxes without any sensor point inside", "data_sanity", requires=(*REQ, "gt"),
       params={"max_frames": 120, "range_m": 60.0, "max_points": 0},
       how="Non-ignored GT boxes within range_m of the ego with at most max_points points from every raw sensor that "
           "observed them. Points count inside the box footprint (+0.2 m margin) and at a height from 0.3 m above the "
           "box bottom to 0.2 m above its top, so ground returns do not count; every frame with a box in range is "
           "read (at most max_frames, evenly spaced beyond). A real object returns something; a box "
           "with nothing inside is a ghost label, a stale box or a sensor/GT time offset. Far, small or occluded "
           "objects can legitimately be empty: check the examples.", next="Sensor player box inspector on the examples.",
       refs=("FM-S02", "FM-L09"))
def gt_no_sensor_evidence(ctx, p):
    """GT with zero points from every sensor."""
    ev, why = labels.no_sensor_evidence(ctx, float(p["range_m"]), int(p["max_frames"]), int(p["max_points"]))
    if ev is None:
        raise Skip(why)
    n_seen = len({labels.key_of(g) for g, _c in ev})
    return [finding("medium" if ev else "info", f"{n_seen} GT boxes within {p['range_m']:.0f} m have no sensor point "
                    f"inside", metrics={"n": n_seen},
                    examples=[{"label": f"{g['seq']}#{g['index']} GT {g['id']} ({ctx.cls_name(g['cls'])}, "
                                        f"{g['range']:.0f} m)",
                               "link": ctx.link("player", g["seq"], g["index"], gt=g["id"])} for g, _c in ev[:5]],
                    score=n_seen)]


def fp_box_counts(run_path: str, run_key: str, tensor: str, ix: int, iy: int, items: list) -> list:
    """Process-pool unit (W31): points of ``tensor`` in each FP box, per frame of ``items``."""
    from ..parallel import worker_run
    return _fp_box_counts(worker_run(run_path, run_key), tensor, ix, iy, items)


def _fp_box_counts(run, tensor: str, ix: int, iy: int, items: list) -> list:
    """[[count per box] or None (no tensor) for (seq, index, boxes) in items]; boxes = (x, y, l, w, yaw).

    numpy kernel (kernels.fp_box_counts_frame) when numpy is enabled, the stdlib loop otherwise; identical counts."""
    from ..geometry import point_in_box_bev
    from ..guard import pace
    from . import kernels
    use_np = kernels.enabled()
    res = []
    for k, (seq, index, boxes) in enumerate(items):
        pace(frames=k)
        t = run.tensor(seq, index, tensor)
        if t is None:
            res.append(None)
            continue
        K, F = t.shape
        if use_np:
            a = kernels.view(t).reshape(K, F)
            res.append(kernels.fp_box_counts_frame(a[:, ix], a[:, iy], boxes))
            continue
        d = t.data
        cs = []
        for bx, by, bl, bw, byaw in boxes:
            cnt = 0
            for j in range(K):
                x, y = d[j * F + ix], d[j * F + iy]
                if abs(x - bx) < 6 and abs(y - by) < 6 and point_in_box_bev(x, y, [bx, by], [bl + 0.4, bw + 0.4], byaw):
                    cnt += 1
            cs.append(cnt)
        res.append(cs)
    return res

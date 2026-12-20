"""Numerical sanity checks of an exported loomy_direct bundle (no reference access needed).

    py -3.13 -I -B adapters\\loomy_direct\\run_checks.py artifacts\\runs\\real_dyo_gt_tiny_test

- lidar points inside GT boxes (3D, box frame), by range
- radar: |v_og| of points outside every box (static world, should be ~0 after ego compensation) vs inside boxes of
  moving objects; ego-compensation identity v_og - v_r = (v_ego + w x r_s) . u for static points
- per-point lidar time offset range
- camera: GT box centres that project validly into some camera (deformed cylinder / cylinder)
"""
from __future__ import annotations

import array
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def load_points(run: Path, frame: dict, name: str) -> tuple[list[list[float]], list[int]]:
    idx = json.loads((run / frame["tensors"].replace(".bin", ".idx.json")).read_text(encoding="utf-8"))
    t = idx["tensors"][name]
    raw = (run / frame["tensors"]).read_bytes()[t["offset"]:t["offset"] + t["nbytes"]]
    a = array.array("f")
    a.frombytes(raw)
    K, F = t["shape"]
    return [list(a[i::F]) for i in range(F)], [K, F]


def in_box(px: float, py: float, pz: float, g: dict, margin: float = 0.0) -> bool:
    cx, cy, cz = g["center"]
    ln, w, h = g["size"]
    c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
    dx, dy = px - cx, py - cy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return abs(lx) <= ln / 2 + margin and abs(ly) <= w / 2 + margin and abs(pz - cz) <= h / 2 + margin


def project(p: list[float], cam: dict) -> tuple[float, float, bool]:
    """Same math as backend geometry.make_projector incl. the deformed cylinder (xtorch deformed_cylinder.py)."""
    R, t, it = cam["R"], cam["t"], cam["intrinsics"]
    d = [p[i] - t[i] for i in range(3)]
    x = sum(R[k][0] * d[k] for k in range(3))
    y = sum(R[k][1] * d[k] for k in range(3))
    z = sum(R[k][2] * d[k] for k in range(3))
    fu, fv, u0, v0 = it["fu"], it["fv"], it["u0"], it["v0"]
    r = max(math.hypot(x, z), 1e-6)
    u, v = u0 + fu * math.atan2(x, z), v0 + fv * y / r
    cut = it.get("cut_angle") or 0.0
    alpha = math.atan2(y, r)
    if cut and abs(alpha) > cut:
        ch = math.tan(cut)
        delta = math.asin(max(-1.0, min(1.0, ch * math.cos(alpha))))
        beta, shift = (alpha + delta, -ch) if alpha < -cut else (alpha - delta, ch)
        sx, sy, sz = -math.cos(beta) * (-x / r), math.sin(beta), math.cos(beta) * (z / r)
        rd = max(math.hypot(sx, sy), 1e-6)
        f = math.atan2(rd, sz) / rd
        u = u0 + sx * f * fu
        sq = 1.0 - 0.329594 * (((u - u0) / fu) * 0.6366197723675814) ** 2
        v = (v0 + shift * fv) + sy * f * sq * fv
    W, H = cam["image_size"]
    return u, v, z > 0.5 and 0 <= u < W and 0 <= v < H


def check_bundle(run: Path, max_frames: int = 0) -> dict[str, Any]:
    m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"run": m["run_id"], "frames": 0, "boxes": 0, "boxes_with_lidar": 0, "by_range": {},
                           "radar_static_abs_vog_median": None, "radar_moving_abs_vog_median": None,
                           "radar_comp_residual_median": None, "lidar_time_offset_s": None,
                           "box_centres_in_some_camera": 0, "box_centres_total": 0, "per_camera_valid": {}}
    static, moving, resid, toff = [], [], [], [float("inf"), float("-inf")]
    no_lidar_frames = 0
    for seq in m["sequences"]:
        for fi in seq["frames"][: max_frames or None]:
            fr = json.loads((run / f"frames/{seq['id']}/{fi['index']:06d}.json").read_text(encoding="utf-8"))
            out["frames"] += 1
            gts = [g for g in fr["gt"] if not g.get("ignore")]
            try:
                L, _ = load_points(run, fr, "s0.lidar.points")
            except KeyError:   # exported without --with-lidar (lidar is opt-in): lidar numbers are n/a, the rest runs
                L = [[], [], []]
                no_lidar_frames += 1
            lx, ly, lz = L[0], L[1], L[2]
            to = [v for v in L[5] if not math.isnan(v)] if len(L) > 5 else []
            if to:
                toff = [min(toff[0], min(to)), max(toff[1], max(to))]
            for g in gts:
                cx, cy, _ = g["center"]
                rng = math.hypot(cx, cy)
                bucket = "0-30" if rng < 30 else "30-60" if rng < 60 else "60+"
                n = 0
                rad = math.hypot(g["size"][0], g["size"][1]) / 2 + 0.5
                for i in range(len(lx)):
                    if abs(lx[i] - cx) <= rad and abs(ly[i] - cy) <= rad and in_box(lx[i], ly[i], lz[i], g):
                        n += 1
                b = out["by_range"].setdefault(bucket, {"boxes": 0, "with_points": 0, "points": []})
                b["boxes"] += 1
                b["with_points"] += n > 0
                b["points"].append(n)
                out["boxes"] += 1
                out["boxes_with_lidar"] += n > 0
                out["box_centres_total"] += 1
                hit = False
                for cam in fr["cameras"]:
                    if project(g["center"], cam)[2]:
                        hit = True
                        out["per_camera_valid"][cam["id"]] = out["per_camera_valid"].get(cam["id"], 0) + 1
                out["box_centres_in_some_camera"] += hit
            Rc, _ = load_points(run, fr, "s0.radar.points")
            names = [f["name"] if isinstance(f, dict) else f for f in
                     next(s for s in m["model"]["sensors"] if s["id"] == "radar")["fields"]]
            col = {n: Rc[i] for i, n in enumerate(names)}
            ev = fr["ego_motion"]["velocity"]
            w = fr["ego_motion"]["yaw_rate"] or 0.0
            devs = {d["role"]: d for d in next(s for s in m["model"]["sensors"] if s["id"] == "radar")["devices"]
                    if d.get("recording") == seq["id"]}
            movers = [g for g in gts if g.get("velocity") and math.hypot(*g["velocity"]) > 1.0]
            for i in range(0, len(col["x"]), 7):  # every 7th point is plenty
                x, y, z = col["x"][i], col["y"][i], col["z"][i]
                vog = col["radial_velocity_over_ground"][i]
                if math.isnan(vog) or col["delta_t"][i] < -0.12:  # only the most recent scans (ego pose ~ frame)
                    continue
                inside = [g for g in gts if in_box(x, y, z, g, 0.5)]
                if not inside:
                    static.append(abs(vog))
                    d = devs.get(int(col["device_role"][i]))
                    if d and "radial_velocity" in col and not math.isnan(col["radial_velocity"][i]):
                        mx, my = d["mount"][0], d["mount"][1]
                        ux, uy = x - mx, y - my
                        nrm = math.hypot(ux, uy) or 1.0
                        vsx, vsy = ev[0] - w * my, ev[1] + w * mx
                        resid.append(abs((vog - col["radial_velocity"][i]) - (vsx * ux + vsy * uy) / nrm))
                elif any(g in movers for g in inside):
                    moving.append(abs(vog))
    for b in out["by_range"].values():
        pts = b.pop("points")
        b["median_points"] = statistics.median(pts) if pts else 0
        if no_lidar_frames and no_lidar_frames == out["frames"]:
            b["with_points"] = b["median_points"] = None   # n/a: no lidar was exported
    if no_lidar_frames and no_lidar_frames == out["frames"]:
        out["boxes_with_lidar"] = None   # n/a, not 0: there was no lidar to count
        out["lidar_note"] = "no lidar exported (opt-in: --with-lidar); lidar-in-box numbers are n/a"
    out["radar_static_abs_vog_median"] = statistics.median(static) if static else None
    out["radar_static_n"] = len(static)
    out["radar_moving_abs_vog_median"] = statistics.median(moving) if moving else None
    out["radar_moving_n"] = len(moving)
    out["radar_comp_residual_median"] = statistics.median(resid) if resid else None
    out["lidar_time_offset_s"] = toff if math.isfinite(toff[0]) else None
    return out


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    res = check_bundle(Path(args[0]), int(args[1]) if len(args) > 1 else 0)
    print(json.dumps(res, indent=1))
    return 0

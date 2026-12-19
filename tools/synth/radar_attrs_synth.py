"""Synthetic runs for the radar attribute analysis (W40): a 1v5r-like run WITH ground truth whose radar points carry a
capture-style debug tensor (``s0.radar.debug``: raw Doppler, SNR, three quality flags, Doppler interval) and whose false
positives have KNOWN causes. Procedural only (no real data); the numbers say nothing about real sensors.

    py -3.13 -I -B tools\\synth\\radar_attrs_synth.py --out artifacts/runs/synthetic_radar_attrs --sequences 6 --frames 60
    py -3.13 -I -B tools\\synth\\radar_attrs_synth.py --out artifacts/runs/synthetic_radar_big --sequences 1 --frames 900 --clutter 30000

Per sequence (a straight drive at 12 m/s, objects in the ego frame):
  true positives   a lead car in the lane, a car in the next lane, two pedestrians at the road edge: high SNR, good quality,
                   a steady number of points
  vegetation FP    a hedge at the road edge reported as a pedestrian: 6 or 24 points per frame at random (flicker), low SNR,
                   static Doppler (v_r_og ~ N(0, 0.3)), poor quality flags
  spray FP         a phantom car close behind the lead car, in the lane: 0-2 very weak diffuse points
  FN               a far pedestrian nobody detects
  background       static clutter near the road (guard rail / poles), medium SNR
``--clutter N`` adds N static clutter points per frame (the 900 frames x 30k points performance run). Deterministic.
The planted causes are in ``manifest.synthetic.radar_attrs`` (track ids), so tests know the truth.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import sys
from typing import Any, cast

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(WS, "backend"))
sys.path.insert(0, HERE)

import make_synthetic_run as M  # noqa: E402  # pyrefly: ignore[missing-import]
from gtdebug_backend.writer import write_json, write_tensor_bundle  # noqa: E402

DT = 1.0 / 15.0
PROFILE = "online_1v5r_gt"
EGO_V = 12.0
FRONT_RADAR = (3.7, 0.0)
CLS = {"car": 0, "truck": 1, "pedestrian": 2, "cyclist": 3}
SIZE = {"car": (4.5, 1.9, 1.6), "pedestrian": (0.7, 0.7, 1.75)}
POINT_FIELDS = ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model"]
DEBUG_FIELDS = ["radial_velocity", "signal_to_noise_ratio", "azimuth_angle_quality", "elevation_angle_quality",
                "radial_distance_and_velocity_quality", "radial_velocity_range_min", "radial_velocity_range_max"]
TRACKS = {"lead": 1, "neighbour": 2, "ped_a": 3, "ped_b": 4, "vegetation": 10, "spray": 11, "far_ped": 12}


class Pt:
    __slots__ = ("q", "rcs", "snr", "vog", "x", "y", "z")

    def __init__(self, x: float, y: float, z: float, vog: float, rcs: float, snr: float, q: tuple[int, int, int]) -> None:
        self.x, self.y, self.z, self.vog, self.rcs, self.snr, self.q = x, y, z, vog, rcs, snr, q


def _los(x: float, y: float) -> tuple[float, float]:
    dx, dy = x - FRONT_RADAR[0], y - FRONT_RADAR[1]
    d = math.hypot(dx, dy) or 1.0
    return dx / d, dy / d


def _pts_in(rng: random.Random, cx: float, cy: float, size: tuple, n: int, v: tuple[float, float], snr_mu: float, snr_sd: float,
            q_choices: list[int], vog_sigma: float = 0.08, static: bool = False) -> list[Pt]:
    out = []
    for _ in range(n):
        x, y = cx + rng.uniform(-0.45, 0.45) * size[0], cy + rng.uniform(-0.45, 0.45) * size[1]
        ux, uy = _los(x, y)
        vog = rng.gauss(0.0, vog_sigma) if static else v[0] * ux + v[1] * uy + rng.gauss(0.0, vog_sigma)
        snr = rng.gauss(snr_mu, snr_sd)
        out.append(Pt(x, y, rng.uniform(0.2, size[2] * 0.8), vog, snr - 25.0 + rng.gauss(0.0, 2.0), snr,
                      (rng.choice(q_choices), rng.choice(q_choices), rng.choice(q_choices))))
    return out


def _box(i: int, cls: str, x: float, y: float, track: int, score: float | None = None, v=(0.0, 0.0)) -> dict:
    sx, sy, sz = SIZE[cls]
    d = {"id": i, "track_id": track, "cls": CLS[cls], "center": [round(x, 3), round(y, 3), round(sz / 2, 3)],
         "size": [sx, sy, sz], "yaw": 0.0, "velocity": [round(v[0], 3), round(v[1], 3)]}
    if score is None:
        return {**d, "ignore": False, "manual": False}
    return {**d, "query": 32 + i, "score": score}


def _frame_objects(rng: random.Random, k: int, ego_x: float, seq_i: int, extra_gt_far: bool = True):
    """(gts, dets, radar points) of frame k; objects are scripted in the world, reported in the ego frame."""
    t = k * DT
    gts: list[dict] = []
    dets: list[dict] = []
    pts: list[Pt] = []

    def tp(cls: str, wx: float, wy: float, v: tuple[float, float], track: int, n: int, snr: float, q: list[int]) -> None:
        x = wx - ego_x
        gts.append(_box(len(gts), cls, x, wy, track, None, v))
        if rng.random() < 0.97:      # a very rare miss
            dets.append(_box(len(dets), cls, x + rng.gauss(0, 0.25), wy + rng.gauss(0, 0.15), track, rng.uniform(0.6, 0.95), v))
        pts.extend(_pts_in(rng, x, wy, SIZE[cls], max(1, n + rng.randint(-1, 1)), v, snr, 2.5, q))

    lead_x = 40.0 + 10.0 * t + seq_i
    tp("car", lead_x, 0.0, (10.0, 0.0), TRACKS["lead"], 7, 24.0, [3, 3, 2])
    tp("car", 15.0 + 14.0 * t, 3.6, (14.0, 0.0), TRACKS["neighbour"], 6, 22.0, [3, 3, 2])
    tp("pedestrian", 55.0 + 0.0 * t - seq_i, -6.5 + 1.4 * t, (0.0, 1.4), TRACKS["ped_a"], 5, 18.0, [3, 2, 3])
    tp("pedestrian", 35.0, 6.0 - 1.2 * t, (0.0, -1.2), TRACKS["ped_b"], 5, 18.0, [3, 3, 2])
    # a far pedestrian nobody detects (FN)
    fx, fy = 95.0 - seq_i, 4.5
    gts.append(_box(len(gts), "pedestrian", fx - ego_x, fy, TRACKS["far_ped"], None, (0.0, 0.0)))
    pts.extend(_pts_in(rng, fx - ego_x, fy, SIZE["pedestrian"], rng.randint(1, 2), (0.0, 0.0), 14.0, 2.0, [2, 3, 3]))
    # vegetation at the road edge, reported as a pedestrian in 60 % of the frames, flickering point count
    hx, hy = 28.0 + 5.0 * seq_i, 6.8
    present = rng.random() < 0.6
    n_veg = rng.choice([6, 24])
    if present:
        dets.append(_box(len(dets), "pedestrian", hx - ego_x + rng.gauss(0, 0.2), hy + rng.gauss(0, 0.2), TRACKS["vegetation"],
                         rng.uniform(0.35, 0.7)))
        pts.extend(_pts_in(rng, hx - ego_x, hy, SIZE["pedestrian"], n_veg, (0.0, 0.0), 10.0, 2.0, [0, 1, 1], 0.25, static=True))
    pts.extend(_pts_in(rng, hx - ego_x + 6.0, hy, (8.0, 1.5, 1.2), 5, (0.0, 0.0), 9.0, 2.0, [0, 1], 0.3, static=True))
    # spray: a phantom car 8 m behind the lead, in the lane, 0-2 weak points
    if rng.random() < 0.5:
        sx = lead_x - 8.0 - ego_x
        dets.append(_box(len(dets), "car", sx, 0.3 + rng.gauss(0, 0.1), TRACKS["spray"], rng.uniform(0.35, 0.6)))
        pts.extend(_pts_in(rng, sx, 0.3, SIZE["car"], rng.choice([0, 1, 2]), (0.0, 0.0), 5.0, 1.5, [0, 0, 1], 0.2, static=True))
    # background clutter near the road
    for _ in range(25):
        x, y = rng.uniform(5.0, 110.0), rng.choice([-1, 1]) * rng.uniform(5.0, 7.5)
        pts.append(Pt(x, y, rng.uniform(0.2, 0.9), rng.gauss(0.0, 0.1), rng.gauss(0.0, 4.0), rng.gauss(14.0, 3.0), (2, 2, 2)))
    return gts, dets, pts


def _rows(pts: list[Pt], ego_v: float, extra: int, seed: int) -> tuple[bytes | list, bytes | list, int]:
    """(points flat values, debug flat values, K) of one frame; ``extra`` static clutter points use numpy."""
    pf, df = [], []
    for p in pts:
        ux, _uy = _los(p.x, p.y)
        vr = p.vog - ego_v * ux
        pf += [round(p.x, 3), round(p.y, 3), round(p.z, 3), round(p.vog, 3), round(p.rcs, 2), -0.02, 0.0, 7.0]
        df += [round(vr, 3), round(p.snr, 2), float(p.q[0]), float(p.q[1]), float(p.q[2]), -19.5, 19.5]
    k = len(pts)
    if extra <= 0:
        return pf, df, k
    import numpy as np
    rg = np.random.default_rng(seed)
    x, y = rg.uniform(1.0, 150.0, extra), rg.uniform(-40.0, 40.0, extra)
    ux = (x - FRONT_RADAR[0]) / np.hypot(x - FRONT_RADAR[0], y - FRONT_RADAR[1])
    p_arr = np.column_stack([x, y, rg.uniform(0, 3, extra), rg.normal(0, 0.1, extra), rg.normal(0, 5, extra), np.full(extra, -0.02),
                             rg.integers(0, 5, extra), np.full(extra, 7.0)])
    d_arr = np.column_stack([-ego_v * ux, rg.normal(15, 4, extra), rg.integers(0, 4, extra), rg.integers(0, 4, extra),
                             rg.integers(0, 4, extra), np.full(extra, -19.5), np.full(extra, 19.5)])
    pb = np.concatenate([np.asarray(pf, dtype="<f4").reshape(-1, 8), p_arr.astype("<f4")]).tobytes()
    db = np.concatenate([np.asarray(df, dtype="<f4").reshape(-1, 7), d_arr.astype("<f4")]).tobytes()
    return pb, db, k + extra


def generate(out_dir: str, seed: int = 1, n_seq: int = 6, n_frames: int = 60, clutter: int = 0, debug: bool = True,
             created: str = "2026-01-01T00:00:00Z", gt: bool = True) -> str:
    out_dir = os.path.abspath(out_dir)
    if os.path.isfile(os.path.join(out_dir, "manifest.json")):
        shutil.rmtree(out_dir)
    prof = M.PROFILES[PROFILE]
    cams = M.build_cameras(prof)
    seqs = []
    for si in range(n_seq):
        sid = f"seq_{si + 1:04d}"
        rng = random.Random(f"radar_attrs:{seed}:{si}")
        ego_x, metas = 0.0, []
        for k in range(n_frames):
            ego_x += EGO_V * DT
            gts, dets, pts = _frame_objects(rng, k, ego_x, si)
            gts = gts if gt else []
            pf, df, kp = _rows(pts, EGO_V, clutter, seed * 1000 + si * 100000 + k)
            fid = f"{k:06d}"
            ts = round(k * 1e9 / 15.0)
            frame = {"seq_id": sid, "index": k, "timestamp_ns": ts,
                     "ego_pose": [[1.0, 0.0, 0.0, round(ego_x, 4)], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                     "cameras": [], "gt": gts, "detections": dets, "memory_selected_slots": None,
                     "tensors": f"tensors/{sid}/{fid}.bin", "dn": None,
                     "ego_motion": {"velocity": [EGO_V, 0.0], "yaw_rate": 0.0, "source": "synthetic", "ax": 0.0},
                     "sensor_stats": {"points": {"radar": kp}}}
            write_json(os.path.join(out_dir, "frames", sid, fid + ".json"), frame)
            tensors = [("s0.radar.points", "f32", [kp, len(POINT_FIELDS)], pf)]
            if debug:
                tensors.append(("s0.radar.debug", "f32", [kp, len(DEBUG_FIELDS)], df))
            write_tensor_bundle(os.path.join(out_dir, "tensors", sid, fid + ".bin"),
                                os.path.join(out_dir, "tensors", sid, fid + ".idx.json"), tensors)
            metas.append({"index": k, "timestamp_ns": ts})
        seqs.append({"id": sid, "name": f"radar attrs {si + 1}", "frames": metas})
    m = M.build_manifest(os.path.basename(out_dir), seed, "c", seqs, created, cams, PROFILE, sensors=True, no_gt=not gt)
    for s in cast("list[dict[str, Any]]", m["model"]["sensors"]):
        if s["id"] == "radar":
            s["fields"] = [{"name": n, "unit": "", "description": ""} for n in POINT_FIELDS]
            if debug:
                s["debug_fields"], s["debug_tensor"] = list(DEBUG_FIELDS), "s0.radar.debug"
    m["synthetic"]["radar_attrs"] = {"tracks": dict(TRACKS), "vegetation_track": TRACKS["vegetation"], "spray_track": TRACKS["spray"],
                                     "debug": debug, "clutter_points_per_frame": clutter}
    m["source"]["notes"] += "; radar attribute fixture: vegetation / spray false positives and a debug tensor (procedural)"
    write_json(os.path.join(out_dir, "manifest.json"), m, indent=1)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sequences", type=int, default=6)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--clutter", type=int, default=0, help="extra static radar points per frame (needs numpy)")
    ap.add_argument("--no-debug", action="store_true", help="do not write the debug tensor")
    ap.add_argument("--no-gt", action="store_true", help="a run without ground truth (selection / other / background groups)")
    a = ap.parse_args(argv)
    print(generate(a.out, a.seed, a.sequences, a.frames, a.clutter, debug=not a.no_debug, gt=not a.no_gt))
    return 0


if __name__ == "__main__":
    sys.exit(main())

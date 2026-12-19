"""Deterministic synthetic gtdebug bundle (schema v1, capture level 'detailed').

    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_baseline --seed 7 --variant a
    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_improved --seed 7 --variant b
    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_sensors --seed 11 --sequences 2 --frames 15 --sensors
    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_sensors_nogt --seed 12 --sequences 1 --frames 15 --sensors --no-gt --lidar-dtype f16
    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_explain --seed 21 --variant b --profile explain --sequences 2 --frames 20 --sensors --explain
    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_explain ... --explain --patches   (adds p.*)
    py -3.13 -I -B tools\\synth\\make_synthetic_run.py --out artifacts/runs/synthetic_recorder --seed 31 --variant c --profile online --sequences 2 --frames 400 --sensors --no-gt --recorder --recorder-pre 10 --recorder-post 10 --patches --patch-max-slots 6

--recorder (schema 1.4) simulates a long run with the flight recorder (recorder_synth.py: triggers, events.jsonl, windows,
background frames, frames.jsonl / progress.json); --patches (schema 1.4) appends feature patches (patches_synth.py);
--explain adds schema-1.3 explain tensors and FPs with known causes (explain_synth.py, manifest.synthetic.planted_causes);
--sensors adds schema-1.2 sensor points (simulated 5-radar cloud + spinning lidar, see the "sensor points" section);
--no-gt writes empty gt lists (an offline run without labels).

The scene (ego motion, GT objects, ignore boxes, camera images) depends only on --seed, so the
two variants are directly comparable frame by frame. The "model" is a simulation of the GT
sparse detector: 896 learned query slots with fixed reference points over the BEV range plus
256 memory slots that carry tracks via top-256 memory selection (memory slot j at t+1 is slot
memory_selected_slots[j] at t). Variant 'a' (baseline) injects every error mode the workbench
knows; variant 'b' ("improved model") has fewer FPs / duplicates / evictions.

Injected error modes (recorded per frame in the extra key `synthetic_injections`):
duplicate, localization, class_confusion, background, fov_border, ignore_region,
late_layer_rise, temporal carry-over, fn (missed small/far objects), eviction (track leaves
top-256 with num_misses <= 4, F-32) which leads to an ID switch on re-birth.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(WS, "backend"))

from gtdebug_backend.geometry import (box_corners_3d, camera_rotation, make_projector,  # noqa: E402
                                      point_in_box_bev, vehicle_to_camera, wrap_angle)
from gtdebug_backend.writer import encode_png_rgb, write_json, write_tensor_bundle  # noqa: E402

sys.path.insert(0, HERE)
import explain_synth  # noqa: E402
import label_defects_synth  # noqa: E402
import patches_synth  # noqa: E402
import recorder_synth  # noqa: E402

SCHEMA_VERSION = "1.1.0"
GEN_VERSION = "tools/synth/make_synthetic_run.py 1.1.0"
CLASSES = ["car", "truck", "pedestrian", "cyclist"]
CLS_SIZE = {0: (4.5, 1.9, 1.6), 1: (10.0, 2.6, 3.4), 2: (0.7, 0.7, 1.75), 3: (1.8, 0.7, 1.7)}
CLS_COLOR = {0: (205, 45, 45), 1: (45, 95, 205), 2: (240, 200, 40), 3: (40, 180, 90)}
CONFUSE = {0: 1, 1: 0, 2: 3, 3: 2}
BEV = {"x": [-96.0, 192.0], "y": [-48.0, 48.0], "z": [-5.0, 5.0]}
NL, NM, L, K = 896, 256, 4, 8
N = NL + NM
DT = 0.1
IMG_W, IMG_H = 480, 270
TRACK_THR, BIRTH_THR, MISS_TOL = 0.3, 0.4, 4
CARRY_SCHEDULE = [0.62, 0.47, 0.36, 0.22, 0.16, 0.13, 0.11, 0.10, 0.09, 0.09, 0.08]
CALIB = [2.1, 1.8, 2.4, 1.9, 2.6]   # ReLU6(calib_embed) norm for out-of-view cameras (F-10)

CAMERAS = [
    {"id": "tv_front", "yaw": 0.0, "pitch": 0.05, "t": [3.8, 0.0, 1.0], "f": 150.0, "stride": 16},
    {"id": "tv_left", "yaw": math.pi / 2, "pitch": 0.05, "t": [2.0, 1.0, 1.0], "f": 150.0, "stride": 16},
    {"id": "tv_rear", "yaw": math.pi, "pitch": 0.05, "t": [-1.0, 0.0, 1.0], "f": 150.0, "stride": 16},
    {"id": "tv_right", "yaw": -math.pi / 2, "pitch": 0.05, "t": [2.0, -1.0, 1.0], "f": 150.0, "stride": 16},
    {"id": "camera_fc1_0", "yaw": 0.0, "pitch": 0.0, "t": [1.8, 0.0, 1.4], "f": 460.0, "stride": 8},
]
LIDAR_MAPS = [("lidar_s4", 4, 2.0), ("lidar_s32", 32, 4.0)]  # id, model stride, stored cell size (m)
RADAR_MAP = ("radar_bev_s8", 8)   # only in profiles with radar_map (explain)
EXPLAIN_SCHEMA_VERSION = "1.3.0"

FINDINGS = "docs/ground_truth/11_findings.md"
GT_NOTES = [
    {"id": "F-10", "level": "warning",
     "text": "Out-of-view cameras contribute ReLU6(calib_embed) instead of 0 to the fixed sum (sensor_norm floor).",
     "ref": FINDINGS + "#f-10"},
    {"id": "F-12", "level": "info", "text": "One sampling point per query, fixed unweighted sum over sensors.",
     "ref": FINDINGS + "#f-12"},
    {"id": "F-13", "level": "info",
     "text": "No iterative reference refinement: every layer samples at the same reference point + clipped delta.",
     "ref": FINDINGS + "#f-13"},
    {"id": "F-32", "level": "warning",
     "text": "Active tracks are evicted when they leave the top-256 memory (implicit track death, ID switches).",
     "ref": FINDINGS + "#f-32"},
]

# Model profiles (decision 0002). Slot order follows the reference FusionHead: radar queries are prepended
# (fusion_head.py:842-844), memory tokens appended (:1327-1332) -> [radar | learned | memory].
# `grid` lays the learned reference points out as nx x ny cells over the BEV range.
PROFILES: dict[str, dict[str, Any]] = {
    "gt": {"nl": 896, "nr": 0, "nm": 256, "layers": 4, "points": 1, "embed": 512, "grid": (56, 16), "ndet": 256,
           "xattn": False, "camera_heads": False, "subclasses": False, "temporal": True, "attn": True,
           "config_name": "sparse_detection_temporal_ground_truth_loomy", "task_id": "sparse_detection",
           "notes": GT_NOTES, "match_max": 10.0},
    "release": {"nl": 256, "nr": 32, "nm": 64, "layers": 4, "points": 4, "embed": 256, "grid": (32, 8),
                "ndet": 256, "xattn": True, "camera_heads": True, "subclasses": False, "temporal": True,
                "attn": True, "config_name": "release_temporal_loomy_trifocal", "task_id": "sparse_detection",
                "notes": [{"id": "SYNTH-R", "level": "info",
                           "text": "Synthetic release-like profile: 4 sampling points with cross-attention weights "
                                   "(the real release builder has 1 point and no weights)."}],
                "match_max": 16.0},
    "nontemporal": {"nl": 300, "nr": 0, "nm": 0, "layers": 3, "points": 1, "embed": 256, "grid": (30, 10),
                    "ndet": 100, "xattn": False, "camera_heads": False, "subclasses": False, "temporal": False,
                    "attn": True, "config_name": "synthetic_nontemporal_sparse_detection",
                    "task_id": "sparse_detection", "notes": [], "match_max": 16.0},
}

# Explainable fusion profile (--profile explain, used with --explain): GT-like slots plus 32 radar queries and a radar
# BEV feature map, so camera-, lidar- and radar-driven FPs can all be planted (lidar + cameras + radar is a superset of
# the GT model's lidar + cameras and the 1v5r model's camera + radar).
PROFILES["explain"] = dict(PROFILES["gt"], nr=32, radar_map=True,
                           config_name="synthetic_explain_fusion_lidar_camera_radar",
                           notes=GT_NOTES + [{"id": "SYNTH-X", "level": "info",
                                              "text": "Synthetic explain profile: lidar + 5 cameras + a radar BEV map, "
                                                      "32 radar queries; FPs with known causes are planted."}])

# 1v5r-like online profile (--profile online, used with --recorder): 1 front camera + 5 radars, no lidar, 15 Hz,
# radar queries first, memory selection with the active-track boost. Slot counts are illustrative, not the real model's.
PROFILES["online"] = {"nl": 256, "nr": 48, "nm": 64, "layers": 4, "points": 1, "embed": 256, "grid": (32, 8), "ndet": 100,
                      "xattn": False, "camera_heads": False, "subclasses": False, "temporal": True, "attn": False,
                      "config_name": "synthetic_online_1v5r_camera_radar", "task_id": "sparse_detection",
                      "notes": [{"id": "SYNTH-O", "level": "info",
                                 "text": "Synthetic 1v5r-like online profile: 1 front camera + 5 radars (radar BEV map, "
                                         "48 radar queries), no lidar, 15 Hz, active-track boost in memory selection."}],
                      "match_max": 16.0, "cameras": ["camera_fc1_0"], "lidar": False, "radar_map": True, "dt": 1.0 / 15.0,
                      "boost": True}
# The 1v5r slot layout as documented (docs/online_1v5r/04_query_lifecycle.md): radar [0,32) | learned [32,288) |
# memory [288,480), C = 256, 4 layers, top-256 decode. Used by the scale profiles (config/synth_profiles.toml).
PROFILES["online_1v5r"] = dict(PROFILES["online"], nr=32, nm=192, ndet=256,
                               config_name="synthetic_online_1v5r_camera_radar_r32_q256_m192",
                               notes=[{"id": "SYNTH-O5", "level": "info",
                                       "text": "Synthetic 1v5r profile with the documented slot layout (32 radar | "
                                               "256 learned | 192 memory, C=256, 4 layers): FC1 + 5 radars, 15 Hz."}])
# tiny_1v5r_gt (B8, test fixture): the documented 1v5r layout WITH ground truth, the reference's metric FOV sectors
# (V5 model.py:400-403: fc1 [-55.8, 55.8], radar-only [55.8, -55.8], counter-clockwise from..to) and the radar-aware
# manifest fields (label_stream, radar_detection_range). Everything else is the online_1v5r profile.
PROFILES["online_1v5r_gt"] = dict(PROFILES["online_1v5r"], radar_prop=True,
                                  config_name="synthetic_online_1v5r_trifocal_gt_r32_q256_m192",
                                  fov_metric_ranges_deg={"fc1": [-55.8, 55.8], "radar-only": [55.8, -55.8]},
                                  label_stream="LABEL_DYO", mem_skip=2, radar_detection_range=[[-96.0, 192.0], [-48.0, 48.0]],
                                  notes=[{"id": "SYNTH-O5G", "level": "info",
                                          "text": "Synthetic 1v5r profile with GT (test fixture): 32 radar | 256 learned | 192 memory, "
                                                  "FC1 + 5 radars, FOV metric sectors fc1 / radar-only."}])
RECORDER_SCHEMA_VERSION = "1.4.0"

VARIANTS = {
    "a": {"bg_fp_mean": 2.5, "dup_p": 0.07, "fov_p": 0.5, "ign_p": 0.5, "carry_p": 0.65, "conf_obj_p": 0.12,
          "conf_frame_p": 0.45, "loc_p": 0.04, "evictions": 2, "fn_scale": 1.0, "late_bg_p": 0.35,
          "late_tp_p": 0.15, "name": "baseline"},
    "b": {"bg_fp_mean": 0.8, "dup_p": 0.02, "fov_p": 0.15, "ign_p": 0.25, "carry_p": 0.3, "conf_obj_p": 0.06,
          "conf_frame_p": 0.3, "loc_p": 0.02, "evictions": 1, "fn_scale": 0.7, "late_bg_p": 0.25,
          "late_tp_p": 0.1, "name": "improved"},
    "c": {"bg_fp_mean": 0.12, "dup_p": 0.02, "fov_p": 0.05, "ign_p": 0.1, "carry_p": 0.3, "conf_obj_p": 0.05,
          "conf_frame_p": 0.3, "loc_p": 0.02, "evictions": 1, "fn_scale": 0.8, "late_bg_p": 0.2,
          "late_tp_p": 0.1, "name": "online"},
}


def r3(x):
    return round(float(x), 3)


def r4(x):
    return round(float(x), 4)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def in_range(x, y):
    return BEV["x"][0] <= x < BEV["x"][1] and BEV["y"][0] <= y < BEV["y"][1]


# ============================================================== cameras

def prof_cameras(prof=None):
    """Camera specs of a profile (all five unless the profile names a subset, e.g. the 1v5r-like 'online')."""
    if (prof or {}).get("camera_specs") is not None:   # scale profiles (scale_synth.py) bring their own specs
        return list(prof["camera_specs"])
    ids = (prof or {}).get("cameras")
    return list(CAMERAS) if ids is None else [c for c in CAMERAS if c["id"] in ids]


def prof_lidar_maps(prof=None):
    """Lidar BEV maps of a profile (none for camera + radar profiles)."""
    return list(LIDAR_MAPS) if (prof or {}).get("lidar", True) else []


def build_cameras(prof=None):
    cams = []
    for c in prof_cameras(prof):
        cams.append({"id": c["id"], "image_size": [IMG_W, IMG_H],
                     "intrinsics": {"fu": c["f"], "fv": c["f"], "u0": IMG_W / 2.0, "v0": IMG_H / 2.0},
                     "R": [[round(v, 9) for v in row] for row in camera_rotation(c["yaw"], c["pitch"])],
                     "t": list(c["t"])})
    return cams


# ============================================================== scene

class Obj:
    def __init__(self, oid, cls, x, y, vx, vy, yaw, birth, death, manual):
        self.id, self.cls = oid, cls
        base = CLS_SIZE[cls]
        self.size = None
        self.x, self.y, self.vx, self.vy, self.yaw = x, y, vx, vy, yaw
        self.birth, self.death, self.manual = birth, death, manual
        self.states = {}  # frame -> (x, y, vx, vy, yaw) world
        self.base = base


def make_scene(seed: int, seq_idx: int, n_frames: int, dt: float = DT, route: bool = False, maneuvers=None):
    """Ego trajectory, GT objects and the ignore box. ``route`` (long recorder runs) spreads extra objects along the
    driven route so the scene does not empty; ``maneuvers`` [(start, end, yaw_rate rad/s)] add ego yaw-rate episodes.
    Defaults reproduce the original scenes exactly."""
    rng = random.Random(f"scene:{seed}:{seq_idx}")
    # ego trajectory (world_from_ego)
    speed = rng.uniform(8.0, 12.0)
    yaw_rate = rng.uniform(-0.02, 0.02)
    ex, ey, eyaw = 0.0, 0.0, 0.0
    poses = []
    for t_ in range(n_frames):
        poses.append((ex, ey, eyaw, speed))
        yr = yaw_rate
        for a_, b_, w_ in (maneuvers or ()):
            if a_ <= t_ < b_:
                yr = w_
        eyaw += yr * dt
        ex += speed * math.cos(eyaw) * dt
        ey += speed * math.sin(eyaw) * dt
    objs = []
    n_obj = 28
    x_hi = 170.0
    if route:
        x_hi = 170.0 + speed * dt * n_frames
        n_obj = int(28 * x_hi / 230.0)
    for k in range(n_obj):
        cls = rng.choices([0, 1, 2, 3], weights=[0.5, 0.15, 0.2, 0.15])[0]
        if cls in (0, 1):
            if rng.random() < 0.25:
                y = rng.choice([-11.0, 11.0]) + rng.uniform(-0.3, 0.3)
                vx = 0.0
                yaw = rng.choice([0.0, math.pi]) + rng.uniform(-0.05, 0.05)
            else:
                lane = rng.choice([-7.0, -3.5, 0.0, 3.5, 7.0])
                y = lane + rng.uniform(-0.3, 0.3)
                vx = rng.uniform(6, 14) if lane <= 0 else -rng.uniform(8, 14)
                yaw = 0.0 if vx >= 0 else math.pi
            x = rng.uniform(-60, x_hi)
            if abs(y) < 2 and abs(x) < 15:
                x += 30
            vy = 0.0
        elif cls == 2:
            y = rng.choice([-1, 1]) * rng.uniform(13, 16)
            x = rng.uniform(-30, 120 + (x_hi - 170.0))
            if rng.random() < 0.25:
                vx, vy = 0.0, -math.copysign(rng.uniform(0.8, 1.4), y)
            else:
                vx, vy = rng.choice([-1, 1]) * rng.uniform(0.8, 1.6), 0.0
            yaw = math.atan2(vy, vx)
        else:
            y = rng.choice([-9.0, 9.0]) + rng.uniform(-0.4, 0.4)
            x = rng.uniform(-40, 140 + (x_hi - 170.0))
            vx = rng.uniform(3, 6) if y < 0 else -rng.uniform(3, 6)
            vy = 0.0
            yaw = 0.0 if vx >= 0 else math.pi
        r = rng.random()
        if r < 0.2:
            birth, death = rng.randint(4, n_frames // 2), n_frames
        elif r < 0.42:
            birth, death = 0, rng.randint(max(2, n_frames // 4), max(3, n_frames - 6))
        else:
            birth, death = 0, n_frames
        o = Obj(k, cls, x, y, vx, vy, wrap_angle(yaw), birth, death, rng.random() < 0.3)
        o.size = tuple(s * rng.uniform(0.9, 1.1) for s in o.base)
        # integrate constant velocity + noise
        px, py, pvx, pvy = x, y, vx, vy
        for t in range(n_frames):
            if birth <= t < death:
                o.states[t] = (px, py, pvx, pvy, o.yaw if abs(pvx) + abs(pvy) < 0.2 else math.atan2(pvy, pvx))
            if cls in (0, 1, 3) and (vx != 0 or vy != 0):
                pvx += rng.gauss(0, 0.05)
                pvy += rng.gauss(0, 0.01)
            elif cls == 2:
                pvx += rng.gauss(0, 0.02)
                pvy += rng.gauss(0, 0.02)
            px += pvx * dt
            py += pvy * dt
        objs.append(o)
    ign = {"x": rng.uniform(40, 80), "y": rng.choice([-1, 1]) * rng.uniform(19, 23),
           "size": (14.0, 8.0, 3.0), "yaw": 0.0}
    return {"poses": poses, "objects": objs, "ignore": ign}


def ego_gt_boxes(scene, t):
    """The GT boxes of frame t as simulate_sequence builds them (objects in range, then the ignore boxes; ids by
    position), for callers that need the frame's GT before its loop iteration (the label-defect ghost placement)."""
    pose = scene["poses"][t]
    gts = []
    for o in scene["objects"]:
        st = o.states.get(t)
        if st is None:
            continue
        x, y = world_to_ego(pose, st[0], st[1])
        if not in_range(x, y):
            continue
        vx, vy = rot_to_ego(pose, st[2], st[3])
        gts.append({"track_id": o.id, "cls": o.cls, "center": [x, y, o.size[2] / 2.0], "size": list(o.size),
                    "yaw": wrap_angle(st[4] - pose[2]), "velocity": [vx, vy], "ignore": False, "manual": o.manual})
    gts.sort(key=lambda g: g["track_id"])
    ign = scene["ignore"]
    ign_objs = scene.get("ignores")
    igns = []
    if ign_objs is None:
        ix, iy = world_to_ego(pose, ign["x"], ign["y"])
        if in_range(ix, iy):
            igns.append({"track_id": -1, "cls": 0, "center": [ix, iy, 1.5], "size": list(ign["size"]),
                         "yaw": wrap_angle(ign["yaw"] - pose[2]), "velocity": [0.0, 0.0], "ignore": True, "manual": False})
    else:
        for o in ign_objs:
            st = o.states.get(t)
            if st is None:
                continue
            x, y = world_to_ego(pose, st[0], st[1])
            if in_range(x, y):
                vx, vy = rot_to_ego(pose, st[2], st[3])
                igns.append({"track_id": -1, "cls": 0, "center": [x, y, o.size[2] / 2.0], "size": list(o.size),
                             "yaw": wrap_angle(st[4] - pose[2]), "velocity": [vx, vy], "ignore": True,
                             "manual": o.manual})
    all_gt = gts + igns
    for i, g in enumerate(all_gt):
        g["id"] = i
    return all_gt


def pose_matrix(ex, ey, eyaw):
    c, s = math.cos(eyaw), math.sin(eyaw)
    return [[c, -s, 0.0, ex], [s, c, 0.0, ey], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def world_to_ego(pose, x, y):
    ex, ey, eyaw = pose[0], pose[1], pose[2]
    c, s = math.cos(eyaw), math.sin(eyaw)
    dx, dy = x - ex, y - ey
    return c * dx + s * dy, -s * dx + c * dy


def rot_to_ego(pose, vx, vy):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return c * vx + s * vy, -s * vx + c * vy


# ============================================================== rendering

def background_rows(proj, cam_spec, W=IMG_W, H=IMG_H):
    """Sky/road gradient rows for one camera; horizon from projecting a far point."""
    yaw = cam_spec["yaw"]
    far = (cam_spec["t"][0] + 1000 * math.cos(yaw), cam_spec["t"][1] + 1000 * math.sin(yaw), cam_spec["t"][2])
    _, hv, _ = proj(*far)
    hv = int(clamp(hv, 5, H - 5))
    rows = []
    for v in range(H):
        if v < hv:
            f = v / max(1, hv)
            col = (int(90 + 110 * f), int(140 + 80 * f), int(210 + 30 * f))
        else:
            f = (v - hv) / max(1, H - hv)
            col = (int(125 - 55 * f), int(125 - 55 * f), int(128 - 50 * f))
        rows.append(bytes(col) * W)
    return rows, hv


def object_rects(cam, gts_ego):
    """Screen rectangles (u0, v0, u1, v1, cls, range) of GT boxes fully in front of the camera."""
    R, t = cam["R"], cam["t"]
    proj = cam["_proj"]
    W, H = cam["image_size"]
    rects = []
    for g in gts_ego:
        if g["ignore"]:
            continue
        corners = box_corners_3d(g["center"], g["size"], g["yaw"])
        ok = True
        us, vs = [], []
        for p in corners:
            if vehicle_to_camera(p, R, t)[2] <= 0.5:
                ok = False
                break
            u, v, _ = proj(*p)
            us.append(u)
            vs.append(v)
        if not ok:
            continue
        u0, u1 = int(max(0, min(us))), int(min(W, math.ceil(max(us))))
        v0, v1 = int(max(0, min(vs))), int(min(H, math.ceil(max(vs))))
        if u1 - u0 < 1 or v1 - v0 < 1:
            continue
        rects.append((u0, v0, u1, v1, g["cls"], math.hypot(g["center"][0], g["center"][1])))
    rects.sort(key=lambda r: -r[5])
    return rects


def render_png(base_rows, rects):
    return encode_png_rgb(IMG_W, IMG_H, render_rows(base_rows, rects))


def render_rows(base_rows, rects):
    """RGB rows (bytearray per image row) of one synthetic camera image."""
    rows = [bytearray(r) for r in base_rows]
    for u0, v0, u1, v1, cls, rng_ in rects:
        shade = clamp(1.0 - rng_ / 220.0, 0.45, 1.0)
        col = bytes(int(c * shade) for c in CLS_COLOR[cls])
        edge = bytes(int(c * shade * 0.5) for c in CLS_COLOR[cls])
        fill = col * (u1 - u0)
        for v in range(v0, v1):
            rows[v][u0 * 3:u1 * 3] = fill
        line = edge * (u1 - u0)
        rows[v0][u0 * 3:u1 * 3] = line
        rows[v1 - 1][u0 * 3:u1 * 3] = line
        for v in range(v0, v1):
            rows[v][u0 * 3:u0 * 3 + 3] = edge
            rows[v][(u1 - 1) * 3:u1 * 3] = edge
    return rows


def camera_fm(rects, stride, rng, hv, W=IMG_W, H=IMG_H):
    h, w = -(-H // stride), -(-W // stride)
    vals = []
    for i in range(h):
        base = 18 if i * stride < hv else 45
        vals.extend(clamp(base + rng.randint(-8, 8), 0, 255) for _ in range(w))
    for u0, v0, u1, v1, cls, rng_ in rects:
        val = int(clamp(150 + 105 * (1 - rng_ / 200.0), 120, 255))
        for i in range(v0 // stride, min(h, -(-v1 // stride))):
            for j in range(u0 // stride, min(w, -(-u1 // stride))):
                vals[i * w + j] = max(vals[i * w + j], val)
    return h, w, vals


def lidar_fm(cell, gts_ego, rng):
    h = int((BEV["x"][1] - BEV["x"][0]) / cell)
    w = int((BEV["y"][1] - BEV["y"][0]) / cell)
    vals = []
    for i in range(h):
        x = BEV["x"][0] + (i + 0.5) * cell
        for j in range(w):
            y = BEV["y"][0] + (j + 0.5) * cell
            r = math.hypot(x, y)
            vals.append(int(clamp(60 * math.exp(-r / 70.0) + rng.randint(0, 10), 0, 255)))
    for g in gts_ego:
        if g["ignore"]:
            continue
        cx, cy = g["center"][0], g["center"][1]
        r = math.hypot(cx, cy)
        val = int(clamp(255 * math.exp(-r / 160.0), 60, 255))
        ext = max(g["size"][0], g["size"][1]) / 2
        for i in range(int((cx - ext - BEV["x"][0]) // cell), int((cx + ext - BEV["x"][0]) // cell) + 1):
            for j in range(int((cy - ext - BEV["y"][0]) // cell), int((cy + ext - BEV["y"][0]) // cell) + 1):
                if 0 <= i < h and 0 <= j < w:
                    xx = BEV["x"][0] + (i + 0.5) * cell
                    yy = BEV["y"][0] + (j + 0.5) * cell
                    if point_in_box_bev(xx, yy, g["center"], (g["size"][0] + cell, g["size"][1] + cell), g["yaw"]):
                        vals[i * w + j] = max(vals[i * w + j], val)
    return h, w, vals


# ============================================================== model simulation

class Grid:
    def __init__(self, cell):
        self.cell = cell
        self.d = {}

    def key(self, x, y):
        return (int(math.floor(x / self.cell)), int(math.floor(y / self.cell)))

    def add(self, item, x, y):
        self.d.setdefault(self.key(x, y), []).append(item)

    def near(self, x, y, rings=1):
        kx, ky = self.key(x, y)
        out = []
        for i in range(kx - rings, kx + rings + 1):
            for j in range(ky - rings, ky + rings + 1):
                out.extend(self.d.get((i, j), ()))
        return out


def learned_refs(seed, grid=(56, 16)):
    rng = random.Random(f"refs:{seed}")
    refs = []
    nx, ny = grid
    sx = (BEV["x"][1] - BEV["x"][0]) / nx
    sy = (BEV["y"][1] - BEV["y"][0]) / ny
    for i in range(nx):
        for j in range(ny):
            x = BEV["x"][0] + (i + 0.5) * sx + rng.uniform(-0.3, 0.3) * sx
            y = BEV["y"][0] + (j + 0.5) * sy + rng.uniform(-0.3, 0.3) * sy
            refs.append((x, y, rng.gauss(0.8, 0.5)))
    return refs


def bg_score(rng):
    return clamp(math.exp(rng.gauss(math.log(0.02), 0.6)), 0.001, 0.25)


def poisson(rng, lam):
    lim, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= lim:
            return k
        k += 1


def clip_delta(ref, c, lim=10.0):
    return [ref[i] + clamp(c[i] - ref[i], -lim, lim) for i in range(3)]


def _layer_map(L):
    """Index into the 4-entry per-layer schedules for each of L layers (identity for L = 4)."""
    if L == 1:
        return [3]
    return [int(round(li * 3 / (L - 1))) for li in range(L)]


def simulate_sequence(seed, variant, seq_idx, seq_id, n_frames, scene, cams, refs, out_dir, images, prof=None,
                      sensors=False, no_gt=False, lidar_dtype="f32", explain=None, recorder=None, patches=None,
                      sink=None, label_defects=None):
    """Simulate and write one sequence. ``recorder`` (recorder_synth.RecorderSim) evaluates triggers and decides which
    frames are written at full / background level; ``patches`` (patches_synth.PatchSim) appends the schema-1.4 p.*
    tensors. Both use their own RNG streams; with neither the output is unchanged. ``sink(out_dir, seq_id, fid, frame,
    tensors, images_out, ctx)`` replaces the file writer (scale_synth.py adds sensors / images in worker processes;
    ``ctx`` = {"t", "pose", "gts": all GT incl. ignore boxes, also for no-GT runs}). ``label_defects`` (a list) plants
    label defects into the written ``gt`` lists (label_defects_synth.py) and receives their manifest records."""
    prof = prof or PROFILES["gt"]
    dt = prof.get("dt", DT)
    cspecs = prof_cameras(prof)
    lmaps = prof_lidar_maps(prof)
    world = make_world(seed, seq_idx) if sensors else None
    V = VARIANTS[variant]
    rng = random.Random(f"model:{seed}:{variant}:{seq_idx}")
    nrng = random.Random(f"noise:{seed}:{seq_idx}")   # image / fm noise (variant independent)
    # extras of non-GT profiles (radar refs, extra sampling points, xattn, aux detections) use their own stream so
    # the GT profile's output is unchanged
    xrng = random.Random(f"extra:{seed}:{variant}:{seq_idx}")
    NL, NR, NM, L, NP = prof["nl"], prof["nr"], prof["nm"], prof["layers"], prof["points"]
    LS, MS = NR, NR + NL          # learned start, memory start  ([radar | learned | memory])
    N = MS + NM
    NDET = min(prof["ndet"], N)
    TEMPORAL = prof["temporal"]
    MATCH_MAX = prof["match_max"]
    LM = _layer_map(L)
    lrefs = [None] * N
    for i, r in enumerate(refs):
        lrefs[LS + i] = r
    projs = [c["_proj"] for c in cams]
    C = len(cams)
    ref_grid = Grid(6.0)
    for i, (x, y, _) in enumerate(refs):
        ref_grid.add(LS + i, x, y)
    objs = scene["objects"]
    # per-object model traits
    conf_obj = {o.id for o in objs if rng.random() < V["conf_obj_p"]}
    carry_obj = {o.id for o in objs if rng.random() < V["carry_p"]}
    long_lived = [o for o in objs if o.death - o.birth >= 14]
    rng.shuffle(long_lived)
    evict_at = {}
    for o in long_lived[:V["evictions"]]:
        evict_at[o.id] = rng.randint(o.birth + 5, o.death - 5)
    base_rows = []
    for ci, c in enumerate(cams):
        base_rows.append(background_rows(projs[ci], cspecs[ci], *c["image_size"]))
    ign = scene["ignore"]
    ign_objs = scene.get("ignores")   # scale scenes: moving ignore regions (objects with o.ignore), see scale_scene.py

    ld_ops, ld_log = [], {}
    if label_defects is not None and not no_gt:
        visible: dict = {}
        for t_ in range(n_frames):
            for o in objs:
                st_ = o.states.get(t_)
                if st_ is None:
                    continue
                x_, y_ = world_to_ego(scene["poses"][t_], st_[0], st_[1])
                if in_range(x_, y_):
                    visible.setdefault(t_, {})[o.id] = (o.cls, x_, y_, o.size[:2])
        clutter = None
        if sensors:
            def clutter(t_):   # simulated sensor points of frame t_ (the same call the frame loop makes)
                pose_ = scene["poses"][t_]
                nxt_ = scene["poses"][t_ + 1] if t_ + 1 < n_frames else None
                prv_ = scene["poses"][t_ - 1] if t_ > 0 else None
                yr_ = ((nxt_[2] - pose_[2]) if nxt_ else (pose_[2] - prv_[2]) if prv_ else 0.0) / dt
                tens_ = sensor_frame(seed, seq_idx, t_, pose_, ego_gt_boxes(scene, t_), world, yr_, lidar_dtype,
                                     lidar=bool(lmaps))[0]
                return [(vals[j * shape[1]], vals[j * shape[1] + 1], vals[j * shape[1] + 2])
                        for name, _dt, shape, vals in tens_ if name in ("s0.lidar.points", "s0.radar.points")
                        for j in range(shape[0])]
        ld_ops = label_defects_synth.plan(seed, seq_idx, seq_id, n_frames, visible, max(o.id for o in objs), clutter)

    prev_rec = None       # slot -> record of previous frame (selected slots only)
    prev_sel = None
    prev_pose = None
    next_tid = 0
    frames_meta = []
    for t in range(n_frames):
        pose = scene["poses"][t]
        T = pose_matrix(pose[0], pose[1], pose[2])
        # ---------------- GT in ego frame
        gts = []
        present = {}
        for o in objs:
            st = o.states.get(t)
            if st is None:
                continue
            x, y = world_to_ego(pose, st[0], st[1])
            if not in_range(x, y):
                continue
            vx, vy = rot_to_ego(pose, st[2], st[3])
            yaw = wrap_angle(st[4] - pose[2])
            g = {"track_id": o.id, "cls": o.cls, "center": [x, y, o.size[2] / 2.0], "size": list(o.size),
                 "yaw": yaw, "velocity": [vx, vy], "ignore": False, "manual": o.manual}
            gts.append(g)
            present[o.id] = g
        gts.sort(key=lambda g: g["track_id"])
        ign_box = None
        ign_list = []
        if ign_objs is None:
            ix, iy = world_to_ego(pose, ign["x"], ign["y"])
            if in_range(ix, iy):
                ign_box = {"track_id": -1, "cls": 0, "center": [ix, iy, 1.5], "size": list(ign["size"]),
                           "yaw": wrap_angle(ign["yaw"] - pose[2]), "velocity": [0.0, 0.0], "ignore": True,
                           "manual": False}
                ign_list = [ign_box]
        else:
            for o in ign_objs:
                st = o.states.get(t)
                if st is None:
                    continue
                x, y = world_to_ego(pose, st[0], st[1])
                if not in_range(x, y):
                    continue
                vx, vy = rot_to_ego(pose, st[2], st[3])
                ign_list.append({"track_id": -1, "cls": 0, "center": [x, y, o.size[2] / 2.0], "size": list(o.size),
                                 "yaw": wrap_angle(st[4] - pose[2]), "velocity": [vx, vy], "ignore": True,
                                 "manual": o.manual})
            ign_box = ign_list[0] if ign_list else None
        all_gt = gts + ign_list
        for i, g in enumerate(all_gt):
            g["id"] = i
        obj_grid = Grid(8.0)
        for g in gts:
            obj_grid.add(g, g["center"][0], g["center"][1])

        # ---------------- slot state
        ref = [None] * N
        kind = ["bg"] * N
        target = [None] * N
        cen = [None] * N
        size = [None] * N
        yaw = [0.0] * N
        cls = [0] * N
        score = [0.0] * N
        vel = [(0.0, 0.0)] * N
        late = [False] * N
        conv = [False] * N
        conf_layer0 = [None] * N
        inherited_tid = [-1] * N
        inherited_miss = [0] * N
        carry_step = [0] * N
        injections = []

        def bg_pred(n):
            r = ref[n]
            cen[n] = [clamp(r[0] + rng.gauss(0, 1.5), BEV["x"][0], BEV["x"][1] - 0.01),
                      clamp(r[1] + rng.gauss(0, 1.5), BEV["y"][0], BEV["y"][1] - 0.01), r[2] + rng.gauss(0, 0.3)]
            c = rng.choices([0, 1, 2, 3], weights=[0.5, 0.15, 0.2, 0.15])[0]
            cls[n] = c
            size[n] = [s * rng.uniform(0.85, 1.15) for s in CLS_SIZE[c]]
            yaw[n] = rng.uniform(-math.pi, math.pi)
            score[n] = bg_score(rng)

        def obj_pred(n, g, sc, noise=0.12):
            cen[n] = [g["center"][0] + rng.gauss(0, noise), g["center"][1] + rng.gauss(0, noise),
                      g["center"][2] + rng.gauss(0, 0.05)]
            size[n] = [s * (1 + rng.gauss(0, 0.04)) for s in g["size"]]
            yaw[n] = wrap_angle(g["yaw"] + rng.gauss(0, 0.04))
            cls[n] = g["cls"]
            vel[n] = (g["velocity"][0] + rng.gauss(0, 0.2), g["velocity"][1] + rng.gauss(0, 0.2))
            score[n] = sc

        # learned slots: fixed reference points
        for n in range(LS, MS):
            ref[n] = list(lrefs[n])
        # radar slots: reference points at (noisy) radar returns of vehicles, the rest clutter
        radar_grid = Grid(6.0)
        if NR:
            veh = sorted((g for g in gts if g["cls"] in (0, 1)), key=lambda g: math.hypot(*g["center"][:2]))
            for k in range(NR):
                if k < len(veh) and k < int(NR * 0.7):
                    g = veh[k]
                    ref[k] = [g["center"][0] + xrng.gauss(0, 0.8), g["center"][1] + xrng.gauss(0, 0.6), 0.8]
                else:
                    ref[k] = [xrng.uniform(BEV["x"][0], BEV["x"][1]), xrng.uniform(BEV["y"][0], BEV["y"][1]), 0.8]
                ref[k][0] = clamp(ref[k][0], BEV["x"][0], BEV["x"][1] - 0.01)
                ref[k][1] = clamp(ref[k][1], BEV["y"][0], BEV["y"][1] - 0.01)
                lrefs[k] = tuple(ref[k])
                radar_grid.add(k, ref[k][0], ref[k][1])
        # memory slots
        rel = None
        if prev_pose is not None:
            rel = (prev_pose, pose)
        tracked = {}
        evicted_now = set()
        for j in range(NM):
            n = MS + j
            P = prev_rec[prev_sel[j]] if prev_sel is not None else None
            if P is None:
                ref[n] = [rng.uniform(BEV["x"][0], BEV["x"][1]), rng.uniform(BEV["y"][0], BEV["y"][1]),
                          rng.gauss(0.8, 0.5)]
                kind[n] = "empty"
                bg_pred(n)
                continue
            px = P["center"][0] + P["vel"][0] * dt
            py = P["center"][1] + P["vel"][1] * dt
            wx = rel[0][0] + math.cos(rel[0][2]) * px - math.sin(rel[0][2]) * py
            wy = rel[0][1] + math.sin(rel[0][2]) * px + math.cos(rel[0][2]) * py
            ex, ey = world_to_ego(pose, wx, wy)
            ref[n] = [ex, ey, P["center"][2]]
            dyaw = pose[2] - prev_pose[2]
            vel[n] = rot_to_ego((0, 0, dyaw), P["vel"][0], P["vel"][1])
            inherited_tid[n] = P["track_id"]
            inherited_miss[n] = P["misses"]
            k_ = P["kind"]
            tgt = P["target"]
            kind[n], target[n] = k_, tgt
            if k_ == "obj":
                g = present.get(tgt)
                if g is not None:
                    if evict_at.get(tgt) == t:
                        cen[n], size[n], yaw[n], cls[n] = list(ref[n]), list(P["size"]), P["yaw"], P["cls"]
                        score[n] = rng.uniform(0.001, 0.004)
                        evicted_now.add(tgt)
                        injections.append({"kind": "eviction", "slot": n, "obj_track_id": tgt,
                                           "track_id": P["track_id"]})
                    else:
                        obj_pred(n, g, clamp(0.93 + rng.gauss(0, 0.04), 0.7, 0.99))
                        tracked[tgt] = n
                        if rng.random() < V["loc_p"] * 0.5:
                            a = rng.uniform(-math.pi, math.pi)
                            dd = rng.uniform(2.3, 3.6)
                            cen[n][0] += dd * math.cos(a)
                            cen[n][1] += dd * math.sin(a)
                            injections.append({"kind": "localization", "slot": n, "obj_track_id": tgt})
                        if tgt in conf_obj and rng.random() < V["conf_frame_p"]:
                            conf_layer0[n] = cls[n]
                            cls[n] = CONFUSE[cls[n]]
                            injections.append({"kind": "class_confusion", "slot": n, "obj_track_id": tgt})
                else:
                    cen[n], size[n], yaw[n], cls[n] = list(ref[n]), list(P["size"]), P["yaw"], P["cls"]
                    if tgt in carry_obj:
                        kind[n] = "carry"
                        carry_step[n] = 0
                        score[n] = CARRY_SCHEDULE[0] * (1 + rng.gauss(0, 0.02))
                        injections.append({"kind": "carryover", "slot": n, "obj_track_id": tgt, "step": 0})
                    else:
                        kind[n] = "lost"
                        score[n] = rng.uniform(0.004, 0.02)
            elif k_ == "carry":
                step = P["carry_step"] + 1
                carry_step[n] = step
                cen[n], size[n], yaw[n], cls[n] = list(ref[n]), list(P["size"]), P["yaw"], P["cls"]
                score[n] = CARRY_SCHEDULE[min(step, len(CARRY_SCHEDULE) - 1)] * (1 + rng.gauss(0, 0.02))
                injections.append({"kind": "carryover", "slot": n, "obj_track_id": tgt, "step": step})
            elif k_ in ("dup", "fp", "lost", "weak"):
                cen[n] = [ref[n][0] + rng.gauss(0, 0.2), ref[n][1] + rng.gauss(0, 0.2), ref[n][2]]
                size[n], yaw[n], cls[n] = list(P["size"]), P["yaw"], P["cls"]
                score[n] = P["score"] * rng.uniform(0.2, 0.4)
            else:
                kind[n] = "bg"
                bg_pred(n)
                vel[n] = (0.0, 0.0)

        # radar + learned slots
        for n in range(MS):
            bg_pred(n)
        used = set()

        def nearest_learned(x, y, max_d=MATCH_MAX):
            best, bn = max_d, -1
            for rings in (1, 2, 3):
                for n in ref_grid.near(x, y, rings):
                    if n in used:
                        continue
                    d = math.hypot(lrefs[n][0] - x, lrefs[n][1] - y)
                    if d < best:
                        best, bn = d, n
                if bn >= 0:
                    break
            return bn

        def nearest_radar(x, y, max_d=2.5):
            best, bn = max_d, -1
            for n in radar_grid.near(x, y, 1):
                d = math.hypot(ref[n][0] - x, ref[n][1] - y)
                if n not in used and d < best:
                    best, bn = d, n
            return bn

        def far_from_gt(x, y, dmin):
            for g in all_gt:
                if math.hypot(g["center"][0] - x, g["center"][1] - y) < dmin + (max(g["size"][:2]) / 2 if g["ignore"] else 0):
                    return False
            return True

        for g in gts:
            oid = g["track_id"]
            if oid in tracked or oid in evicted_now:
                continue
            n = nearest_radar(g["center"][0], g["center"][1]) if NR else -1
            if n < 0:
                n = nearest_learned(g["center"][0], g["center"][1])
            if n < 0:
                continue
            used.add(n)
            rng_ = math.hypot(g["center"][0], g["center"][1])
            p_fn = {0: 0.02, 1: 0.02, 2: 0.06, 3: 0.05}[g["cls"]]
            if g["cls"] in (2, 3) and rng_ > 50:
                p_fn += 0.55
            if rng_ > 130:
                p_fn += 0.3
            p_fn *= V["fn_scale"]
            if rng.random() < p_fn:
                obj_pred(n, g, rng.uniform(0.06, 0.25), noise=0.5)
                kind[n], target[n] = "weak", oid
                injections.append({"kind": "fn", "slot": n, "obj_track_id": oid, "range": r3(rng_)})
                continue
            obj_pred(n, g, rng.uniform(0.55, 0.92), noise=0.2)
            kind[n], target[n] = "obj", oid
            if rng.random() < V["loc_p"]:
                a = rng.uniform(-math.pi, math.pi)
                dd = rng.uniform(2.3, 3.6)
                cen[n][0] += dd * math.cos(a)
                cen[n][1] += dd * math.sin(a)
                injections.append({"kind": "localization", "slot": n, "obj_track_id": oid})
            elif oid in conf_obj and rng.random() < V["conf_frame_p"]:
                conf_layer0[n] = cls[n]
                cls[n] = CONFUSE[cls[n]]
                injections.append({"kind": "class_confusion", "slot": n, "obj_track_id": oid})
            if rng.random() < V["late_tp_p"]:
                late[n] = True
        for oid, mslot in tracked.items():
            g = present[oid]
            n = nearest_learned(g["center"][0], g["center"][1])
            if n < 0:
                continue
            used.add(n)
            if rng.random() < V["dup_p"]:
                obj_pred(n, g, rng.uniform(0.35, 0.68), noise=0.05)
                a = rng.uniform(-math.pi, math.pi)
                dd = rng.uniform(0.25, 0.75)
                cen[n][0] += dd * math.cos(a)
                cen[n][1] += dd * math.sin(a)
                kind[n], target[n] = "dup", oid
                injections.append({"kind": "duplicate", "slot": n, "obj_track_id": oid, "primary_slot": mslot})
            else:
                obj_pred(n, g, rng.uniform(0.03, 0.12), noise=0.8)
                kind[n], target[n] = "bg", None
        # background FPs
        for _ in range(poisson(rng, V["bg_fp_mean"])):
            for _try in range(30):
                n = LS + rng.randrange(NL)
                if n in used or not far_from_gt(lrefs[n][0], lrefs[n][1], 7.0):
                    continue
                used.add(n)
                bg_pred(n)
                cen[n] = [lrefs[n][0] + rng.gauss(0, 0.5), lrefs[n][1] + rng.gauss(0, 0.5), 0.8]
                score[n] = rng.uniform(0.32, 0.62)
                kind[n] = "fp"
                late[n] = rng.random() < V["late_bg_p"]
                injections.append({"kind": "background", "slot": n, "late_layer_rise": late[n]})
                break
        # FOV-border FP: lateral band seen by a single TV camera
        if rng.random() < V["fov_p"]:
            for _try in range(30):
                px_ = rng.uniform(0.2, 3.0)
                py_ = rng.choice([-1, 1]) * rng.uniform(8, 30)
                pz_ = rng.uniform(0.3, 1.2)
                nvalid = sum(1 for pr in projs if pr(px_, py_, pz_)[2])
                if nvalid > 1 or not far_from_gt(px_, py_, 5.0):
                    continue
                n = nearest_learned(px_, py_)
                if n < 0:
                    continue
                used.add(n)
                bg_pred(n)
                cen[n] = [px_, py_, pz_]
                score[n] = rng.uniform(0.33, 0.55)
                kind[n], conv[n] = "fp", True
                injections.append({"kind": "fov_border", "slot": n, "num_valid": nvalid})
                break
        # FP inside the ignore region
        if ign_box is not None and rng.random() < V["ign_p"]:
            bx = ign_box["center"][0] + rng.uniform(-0.4, 0.4) * ign_box["size"][0]
            by = ign_box["center"][1] + rng.uniform(-0.4, 0.4) * ign_box["size"][1]
            n = nearest_learned(bx, by)
            if n >= 0:
                used.add(n)
                obj_pred(n, {"center": [bx, by, 0.8], "size": list(CLS_SIZE[0]), "yaw": ign_box["yaw"],
                             "cls": 0, "velocity": [0.0, 0.0]}, rng.uniform(0.35, 0.6), noise=0.0)
                kind[n] = "fp"
                injections.append({"kind": "ignore_region", "slot": n})

        # ---------------- sensor points (computed before planting: explain FPs are placed on them; same RNG stream)
        sens = None
        if sensors:
            nxt = scene["poses"][t + 1] if t + 1 < n_frames else None
            prv = scene["poses"][t - 1] if t > 0 else None
            yaw_rate = ((nxt[2] - pose[2]) if nxt else (pose[2] - prv[2]) if prv else 0.0) / dt
            sens = sensor_frame(seed, seq_idx, t, pose, all_gt, world, yaw_rate, lidar_dtype, lidar=bool(lmaps))
        if explain is not None:   # --explain: FPs with known causes (explain_synth.py), own RNG stream
            explain.plant({**locals(), "CLS_SIZE": CLS_SIZE, "BEV": BEV})
        if recorder is not None:   # --recorder: scheduled anomalies (flicker, bursts, camera-only), own RNG stream
            recorder.perturb({**locals(), "CLS_SIZE": CLS_SIZE, "BEV": BEV})

        # ---------------- residual clip + track update
        for n in range(N):
            cen[n] = clip_delta(ref[n], cen[n])
        tid = [-1] * N
        mis = [0] * N
        for n in range(N):
            if n >= MS and inherited_tid[n] >= 0:
                tid[n] = inherited_tid[n]
                mis[n] = 0 if score[n] >= TRACK_THR else inherited_miss[n] + 1
                if mis[n] > MISS_TOL:
                    injections.append({"kind": "explicit_death", "slot": n, "track_id": tid[n]})
                    tid[n], mis[n] = -1, 0
                    kind[n], target[n] = "bg", None
            elif TEMPORAL and score[n] >= BIRTH_THR:
                tid[n] = next_tid
                next_tid += 1

        # ---------------- top-K detections (K = NDET) and top-NM memory selection (GT: both top-256)
        order = sorted(range(N), key=lambda n: (-score[n], n))
        if explain is not None:
            sel = explain.select_memory(order, score, tid, NM, N)
        elif recorder is not None and prof.get("boost"):
            sel = recorder.select_memory(order, score, tid, NM, N)
        else:
            sel = order[:NM]
        if prof.get("mem_skip") and TEMPORAL:
            # F-61 analogue (1v5r decodes more boxes than the memory keeps): the `mem_skip` lowest-scored
            # above-threshold slots of the selection are replaced by the next unselected ones -> output once, never
            # propagated (their track ids end here)
            drop = set([n for n in sel if score[n] >= 0.3][-int(prof["mem_skip"]):])
            kept = set(sel)
            sel = [n for n in sel if n not in drop] + [n for n in order if n not in kept][:len(drop)]
        dets = []
        slot_det = {}
        for rank, n in enumerate(order[:NDET]):
            slot_det[n] = rank
            dets.append({"id": rank, "query": n, "cls": cls[n], "score": r4(score[n]),
                         "center": [r3(v) for v in cen[n]], "size": [r3(v) for v in size[n]], "yaw": r4(yaw[n]),
                         "velocity": [r3(vel[n][0]), r3(vel[n][1])], "track_id": tid[n]})
        for inj in injections:
            if "slot" in inj:
                inj["det_id"] = slot_det.get(inj["slot"])
            if inj["kind"] in ("background", "fov_border") and late[inj["slot"]]:
                inj["late_layer_rise"] = True

        # ---------------- per-layer arrays
        L_score, L_cls, L_cen, L_size, L_yaw, L_sp = [], [], [], [], [], []
        L_uv, L_valid, L_norm, L_aidx, L_aw = [], [], [], [], []
        layer_centers = [[None] * N for _ in range(L)]
        lay_scores = [[0.0] * N for _ in range(L)]
        for n in range(N):
            r, c, s = ref[n], cen[n], score[n]
            mem = n >= MS
            alphas = (0.85, 0.95, 0.99, 1.0) if mem else (0.55, 0.8, 0.93, 1.0)
            sig = (0.6, 0.3, 0.12, 0.0)
            ns = 0.3 if mem else 1.0
            for li in range(L):
                if conv[n]:
                    lc = list(c)
                else:
                    a = alphas[LM[li]]
                    lc = [r[i] + (c[i] - r[i]) * a + (rng.gauss(0, sig[LM[li]] * ns) if li < L - 1 else 0.0)
                          for i in range(3)]
                layer_centers[li][n] = lc
            if late[n] and s >= 0.3:
                ls = [rng.uniform(0.08, 0.15), rng.uniform(0.16, 0.22), rng.uniform(0.23, 0.29), s]
            elif kind[n] in ("obj", "dup", "weak") and not mem:
                ls = [s * 0.6, s * 0.8, s * 0.93, s]
                if s >= 0.3:
                    ls[0] = max(ls[0], 0.305)
            elif mem and kind[n] in ("obj", "carry"):
                ls = [s * 0.9, s * 0.96, s * 0.99, s]
                if s >= 0.3:
                    ls[0] = max(ls[0], 0.305)
            elif s >= 0.3:
                ls = [max(0.305, s * 0.95), s * 0.97, s * 0.99, s]
            else:
                ls = [clamp(s * f, 0.0, 1.0) for f in (1.1, 1.05, 1.02, 1.0)]
            for li in range(L):
                lay_scores[li][n] = ls[LM[li]]
        for li in range(L):
            for n in range(N):
                L_score.append(lay_scores[li][n])
                if li == 0 and conf_layer0[n] is not None:
                    L_cls.append(conf_layer0[n])
                else:
                    L_cls.append(cls[n])
                L_cen.extend(layer_centers[li][n])
                k_ = (L - 1 - li) / (L - 1)
                L_size.extend(max(0.05, v * (1 + rng.gauss(0, 0.08 * k_))) for v in size[n])
                L_yaw.append(wrap_angle(yaw[n] + rng.gauss(0, 0.1 * k_)))
        # sampling points (F-13: reference + clipped delta of the previous layer's estimate)
        samples = [[None] * N for _ in range(L)]
        for n in range(N):
            r = ref[n]
            for li in range(L):
                if conv[n]:
                    sp = list(cen[n])
                elif li == 0:
                    c0 = layer_centers[0][n]
                    sp = [r[i] + 0.3 * (c0[i] - r[i]) for i in range(3)]
                else:
                    sp = clip_delta(r, layer_centers[li - 1][n])
                samples[li][n] = sp
        tgt_g = {g["track_id"]: g for g in gts}
        L_xw = []
        for li in range(L):
            spread = 1.2 * (L - li) / L   # extra points (P > 1) spread around point 0, tighter in later layers
            for n in range(N):
                sp0 = samples[li][n]
                for pi in range(NP):
                    # point 0 is the 1.0 sampling point (main rng); extra points use the extras stream
                    prng = rng if pi == 0 else xrng
                    if pi == 0:
                        sp = sp0
                    else:
                        s_ = 0.05 if conv[n] else spread
                        sp = [sp0[0] + xrng.gauss(0, s_), sp0[1] + xrng.gauss(0, s_), sp0[2] + xrng.gauss(0, 0.2 * s_)]
                    L_sp.extend(sp)
                    vflags = []
                    for ci in range(C):
                        u, v, ok = projs[ci](sp[0], sp[1], sp[2])
                        L_uv.append(u)
                        L_uv.append(v)
                        L_valid.append(1 if ok else 0)
                        vflags.append(ok)
                    # nearness to an object (drives sensor norms)
                    near = 0.0
                    g = tgt_g.get(target[n]) if target[n] is not None else None
                    cands = [g] if g is not None else obj_grid.near(sp[0], sp[1])
                    for gg in cands:
                        d = math.hypot(gg["center"][0] - sp[0], gg["center"][1] - sp[1]) - max(gg["size"][:2]) / 2
                        near = max(near, math.exp(-max(0.0, d) / 2.0))
                    weak = 0.35 if kind[n] == "weak" else 1.0
                    rr = math.hypot(sp[0], sp[1])
                    vis = math.exp(-max(0.0, rr - 60.0) / 60.0)
                    norms = []
                    for ci in range(C):
                        if vflags[ci]:
                            norms.append(max(0.0, 3.5 + 7.0 * near * vis * weak + prng.gauss(0, 0.4)))
                        else:
                            norms.append(CALIB[ci] + prng.gauss(0, 0.01))
                    if lmaps:
                        norms.append(max(0.0, 2.0 + 10.0 * near * math.exp(-rr / 90.0) * weak + prng.gauss(0, 0.3)))
                        norms.append(max(0.0, 1.5 + 5.0 * near * weak + prng.gauss(0, 0.3)))
                    if prof.get("radar_map"):   # radar BEV map (explain profile only; extras stream)
                        norms.append(max(0.0, 1.2 + 4.0 * near * weak + xrng.gauss(0, 0.3)))
                    L_norm.extend(norms)
                    if prof["xattn"]:
                        # unnormalised weight: informative maps get more, out-of-view cameras almost none
                        L_xw.extend((math.exp(0.35 * v_) if (ci >= C or vflags[ci]) else 0.05)
                                    for ci, v_ in enumerate(norms))
        if prof["xattn"]:   # head-averaged weights normalised over (point, feature map) per (layer, slot)
            M_ = C + len(lmaps) + (1 if prof.get("radar_map") else 0)
            blk = NP * M_
            for o in range(0, len(L_xw), blk):
                tot = sum(L_xw[o:o + blk]) or 1.0
                for k in range(o, o + blk):
                    L_xw[k] /= tot
        # self-attention top-K (head averaged): nearest reference points, duplicates attend primaries
        agrid = Grid(12.0)
        for n in range(N):
            agrid.add(n, ref[n][0], ref[n][1])
        partner = {}
        for inj in injections:
            if inj["kind"] == "duplicate":
                partner[inj["slot"]] = inj["primary_slot"]
                partner.setdefault(inj["primary_slot"], inj["slot"])
        neigh = []
        for n in range(N):
            x, y = ref[n][0], ref[n][1]
            cand = [(math.hypot(ref[m][0] - x, ref[m][1] - y), m) for m in agrid.near(x, y) if m != n]
            cand.sort()
            lst = [(0.0, n)]
            if n in partner:
                lst.append((0.5, partner[n]))
            for d, m in cand:
                if len(lst) >= K:
                    break
                if m not in (n, partner.get(n)):
                    lst.append((d, m))
            while len(lst) < K:
                m = rng.randrange(N)
                if all(m != e[1] for e in lst):
                    lst.append((60.0, m))
            neigh.append(lst)
        for li in range(L):
            mass = 0.55 + 0.1 * li
            tau = 4.0 + 2.0 * li
            for n in range(N):
                lst = neigh[n]
                raw = [math.exp(-d / tau) * (1.6 if i == 0 else 1.0) for i, (d, _) in enumerate(lst)]
                tot = sum(raw)
                ws = [mass * w / tot for w in raw]
                order_k = sorted(range(K), key=lambda i: -ws[i])
                for i in order_k:
                    L_aidx.append(lst[i][1])
                    L_aw.append(ws[i])

        # ---------------- write frame
        fid = f"{t:06d}"
        cam_json = []
        fm_tensors = []
        aux = []
        images_out = []      # (relative path, PNG bytes)
        img_rows = [None] * C   # RGB rows per camera (feature patches crop from them)
        for ci, c in enumerate(cams):
            rects = object_rects(c, all_gt)
            if prof["camera_heads"]:
                # camera focal head (2D, per camera): a few of the visible objects, display only
                cw, ch = c["image_size"]
                for u0, v0, u1, v1, gcls, rng_ in sorted(rects, key=lambda r: r[5])[:4]:
                    if xrng.random() < 0.25:
                        continue
                    j = [xrng.gauss(0, 2.0) for _ in range(4)]
                    aux.append({"head": "camera_focal", "camera_id": c["id"], "cls": gcls,
                                "score": r4(clamp(0.9 - rng_ / 300.0 + xrng.gauss(0, 0.05), 0.05, 0.99)),
                                "box2d": [r3(clamp(u0 + j[0], 0, cw)), r3(clamp(v0 + j[1], 0, ch)),
                                          r3(clamp(u1 + j[2], 0, cw)), r3(clamp(v1 + j[3], 0, ch))]})
            img_rel = None
            if images or patches is not None:
                img_rows[ci] = render_rows(base_rows[ci][0], rects)
            if images:
                img_rel = f"images/{seq_id}/{fid}/{c['id']}.png"
                img_w, img_h = c["image_size"]
                images_out.append((img_rel, encode_png_rgb(img_w, img_h, img_rows[ci])))
            cam_json.append({"id": c["id"], "image": img_rel, "image_size": c["image_size"],
                             "intrinsics": c["intrinsics"], "R": c["R"], "t": c["t"]})
            h, w, vals = camera_fm(rects, cspecs[ci]["stride"], nrng, base_rows[ci][1], *c["image_size"])
            fm_tensors.append((f"fm.{c['id']}_s{cspecs[ci]['stride']}", "u8", [h, w], vals))
        for fm_id, _stride, cell in lmaps:
            h, w, vals = lidar_fm(cell, all_gt, nrng)
            fm_tensors.append((f"fm.{fm_id}", "u8", [h, w], vals))
        gt_json = [{"id": g["id"], "track_id": g["track_id"], "cls": g["cls"], "center": [r3(v) for v in g["center"]],
                    "size": [r3(v) for v in g["size"]], "yaw": r4(g["yaw"]),
                    "velocity": [r3(g["velocity"][0]), r3(g["velocity"][1])], "ignore": g["ignore"],
                    "manual": g["manual"]} for g in all_gt]
        if no_gt:
            gt_json = []   # offline run without labels (schema 1.2: gt may be empty)
        elif ld_ops:
            label_defects_synth.apply(ld_ops, t, gt_json, ld_log, r3)
        sensor_tensors = []
        if sensors:
            sensor_tensors, ego_motion, sensor_counts = sens
        M = C + len(lmaps) + (1 if prof.get("radar_map") else 0)
        explain_tensors, dn_meta = [], None
        if explain is not None:
            explain_tensors, dn_meta = explain.frame_tensors({**locals(), "BEV": BEV, "K": K, "CLASSES": CLASSES})
        tens_rel = f"tensors/{seq_id}/{fid}.bin"
        frame = {"seq_id": seq_id, "index": t, "timestamp_ns": seq_idx * 10**11 + t * round(dt * 1e9),
                 "ego_pose": [[round(v, 6) for v in row] for row in T], "cameras": cam_json,
                 "gt": gt_json, "detections": dets, "memory_selected_slots": sel if TEMPORAL else None,
                 "tensors": tens_rel, "dn": dn_meta, "synthetic_injections": injections}
        if explain is not None:
            frame["synthetic_planted"] = [r for r in explain.planted if r["index"] == t]
        if prof["camera_heads"]:
            frame["aux_detections"] = aux
        if sensors:
            frame["ego_motion"] = ego_motion
            frame["sensor_stats"] = {"points": sensor_counts}
        pt = [] if NP == 1 else [NP]   # rank rules: the point axis only exists for P > 1
        ref_flat = [v for r in ref for v in r]
        prop_tensors = []
        if prof.get("radar_prop") and NR:   # radar heatmap proposals (r.prop.*): own stream, other profiles unchanged
            prng = random.Random(f"prop:{seed}:{variant}:{seq_idx}:{t}")
            p_score, p_center, p_parked = [], [], []
            for k in range(NR):
                if kind[k] == "obj":
                    ps = clamp(score[k] * prng.uniform(0.5, 1.2), 0.02, 1.0)
                elif kind[k] == "weak":
                    ps = prng.uniform(0.005, 0.05)          # a missed object: the proposal was weak, often parked
                else:
                    ps = prng.uniform(0.0, 0.03)            # clutter
                p_score.append(ps)
                p_center.append(list(ref[k]))
                p_parked.append(1 if ps < 0.01 else 0)
                if ps < 0.01:                              # the reference moves a parked slot to the metric origin
                    ref_flat[3 * k:3 * k + 3] = [0.0, 0.0, 0.0]
            prop_tensors = [("r.prop.score", "f32", [NR], p_score),
                            ("r.prop.center", "f32", [NR, 3], [v for c in p_center for v in c]),
                            ("r.prop.parked", "u8", [NR], p_parked),
                            ("r.prop.ref_err", "f32", [NR], [0.0] * NR)]
        tensors = [("q.slot_type", "u8", [N], [2] * NR + [0] * NL + [1] * NM)]
        if TEMPORAL:
            tensors += [("q.track_id", "i32", [N], tid), ("q.num_misses", "i32", [N], mis)]
        tensors += [
            ("q.ref_point", "f32", [N, 3], ref_flat),
            ("q.layer.score", "f32", [L, N], L_score),
            ("q.layer.cls", "u8", [L, N], L_cls),
            ("q.layer.center", "f32", [L, N, 3], L_cen),
            ("q.layer.size", "f32", [L, N, 3], L_size),
            ("q.layer.yaw", "f32", [L, N], L_yaw),
            ("q.layer.sample_point", "f32", [L, N, *pt, 3], L_sp),
            ("q.layer.cam_uv", "f32", [L, N, *pt, C, 2], L_uv),
            ("q.layer.cam_valid", "u8", [L, N, *pt, C], L_valid),
            ("q.layer.sensor_norm", "f32", [L, N, *pt, M], L_norm),
        ]
        if prof["xattn"]:
            tensors.append(("q.layer.xattn_w", "f32", [L, N, *pt, M], L_xw))
        if prof["attn"]:   # (the online profile does not capture self-attention)
            tensors += [
                ("q.layer.attn_topk_idx", "i32", [L, N, K], L_aidx),
                ("q.layer.attn_topk_w", "f32", [L, N, K], L_aw),
            ]
        tensors += fm_tensors + sensor_tensors + explain_tensors + prop_tensors
        if recorder is not None:  # triggers on this frame (may adjust planted sensor norms in place)
            recorder.observe({**locals(), "BEV": BEV, "dt": dt})
        patch_fn = None
        if patches is not None:   # schema 1.4 p.* tensors, appended last (existing tensors keep their bytes/offsets)
            pV = {**locals(), "BEV": BEV, "IMG_W": IMG_W, "IMG_H": IMG_H}
            if recorder is None:
                tensors += patches.frame_tensors(pV)
            else:                 # computed only if the frame is written at full level
                pV["planted_slots"] = recorder.planted_slots()
                patch_fn = functools.partial(patches.frame_tensors, pV)
        if recorder is not None:  # the ring buffer decides full / background / drop
            recorder.push(t, frame, tensors, images_out, out_dir, patch_fn)
        elif sink is not None:
            sink(out_dir, seq_id, fid, frame, tensors, images_out, {"t": t, "pose": pose, "gts": all_gt})
            frames_meta.append({"index": t, "timestamp_ns": frame["timestamp_ns"]})
        else:
            write_frame_files(out_dir, seq_id, fid, frame, tensors, images_out)
            frames_meta.append({"index": t, "timestamp_ns": frame["timestamp_ns"]})

        # ---------------- memory records for next frame
        rec = {}
        for n in sel:
            rec[n] = {"center": cen[n], "vel": vel[n], "kind": kind[n], "target": target[n], "track_id": tid[n],
                      "misses": mis[n], "cls": cls[n], "size": size[n], "yaw": yaw[n], "score": score[n],
                      "carry_step": carry_step[n]}
        prev_rec, prev_sel, prev_pose = rec, sel, pose
    if label_defects is not None:
        label_defects.extend(label_defects_synth.records(ld_ops, ld_log))
    if recorder is not None:
        return recorder.finish(out_dir)
    return frames_meta


def write_frame_files(out_dir, seq_id, fid, frame, tensors, images_out):
    """Images, frame JSON and tensor bundle of one frame (the file contents do not depend on the order)."""
    for rel, png in images_out:
        path = os.path.join(out_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(png)
    write_json(os.path.join(out_dir, "frames", seq_id, fid + ".json"), frame)
    write_tensor_bundle(os.path.join(out_dir, "tensors", seq_id, fid + ".bin"),
                        os.path.join(out_dir, "tensors", seq_id, fid + ".idx.json"), tensors)


# ============================================================== sensor points (schema 1.2, --sensors)
#
# A stdlib simulation of what the Loomy loaders deliver, in the current ego (vehicle) frame:
#  - radar: 5 Bosch-like radars (front + 4 corners), accumulated over 9 scans (delta_t -0.02 .. -0.50 s), fields as in
#    the PCD headers (x y z radial_velocity_over_ground rcs delta_t device_role device_model radial_velocity
#    signal_to_noise_ratio). Static clutter has v_r_og ~ 0 and raw v_r on the ego-motion curve -v_s.u; moving targets
#    have v_r_og = v_obj.u; mirror ghosts behind the guard rail, double-bounce multipath, a sign gantry with poor
#    elevation, Doppler aliasing, rain clutter; RCS per class with SNR ~ RCS - 40 log10 R and CFAR-like threshold.
#  - lidar: spinning lidar (30 rings, 0.5 deg azimuth) ray-cast against GT boxes and static structures (guard rail,
#    walls, gantry, poles, a retro-reflective sign) and the ground; 1/R^2 sparsity and range dropout, lane markings,
#    licence plates and a sign with blooming halos, a few ego self-returns.
# Docs: docs/sensors/radar.md, docs/sensors/lidar.md. The physics is simplified; numbers say nothing about real sensors.
# Uses its own RNG streams, so runs without --sensors are byte-identical to before.

SENSOR_SCHEMA_VERSION = "1.2.0"
LIDAR_MOUNT = (1.0, 0.0, 2.0)
LIDAR_RINGS_DEG = [-24.0, -20.0, -17.0, -14.5, -12.5, -10.8, -9.3, -8.0, -7.0, -6.1, -5.3, -4.6, -4.0, -3.45, -2.95,
                   -2.5, -2.1, -1.75, -1.4, -1.1, -0.8, -0.5, -0.2, 0.15, 0.55, 1.0, 1.6, 2.4, 3.6, 5.5]
LIDAR_AZ_STEP_DEG = 0.5
LIDAR_MAX_RANGE = 120.0
LIDAR_FIELDS = [
    {"name": "x", "unit": "m", "description": "vehicle frame"}, {"name": "y", "unit": "m", "description": "vehicle frame"},
    {"name": "z", "unit": "m", "description": "vehicle frame"},
    {"name": "intensity", "unit": "0..255", "description": "calibrated reflectivity (101-255 retro-reflective)"},
    {"name": "delta_t", "unit": "s", "description": "point time relative to the frame time (rolling scan, synthetic; "
                                                    "the real Loomy loader delivers NaN, F-58)"},
]
RADAR_FIELDS = [
    {"name": "x", "unit": "m", "description": "vehicle frame"}, {"name": "y", "unit": "m", "description": "vehicle frame"},
    {"name": "z", "unit": "m", "description": "vehicle frame (poor elevation)"},
    {"name": "radial_velocity_over_ground", "unit": "m/s", "description": "ego-motion compensated Doppler"},
    {"name": "rcs", "unit": "dBsm", "description": "radar cross section"},
    {"name": "delta_t", "unit": "s", "description": "scan time relative to the frame time"},
    {"name": "device_role", "unit": "id", "description": "radar id (see devices)"},
    {"name": "device_model", "unit": "id", "description": "generation (5 = Gen5, synthetic coding)"},
    {"name": "radial_velocity", "unit": "m/s", "description": "raw Doppler (not compensated)"},
    {"name": "signal_to_noise_ratio", "unit": "dB", "description": "detection SNR"},
]
RADARS = [
    {"role": 0, "id": "front", "mount": (3.7, 0.0, 0.5), "yaw": 0.0, "fov": 120.0, "range": 200.0},
    {"role": 1, "id": "front_left", "mount": (3.4, 0.85, 0.5), "yaw": 45.0, "fov": 150.0, "range": 90.0},
    {"role": 2, "id": "front_right", "mount": (3.4, -0.85, 0.5), "yaw": -45.0, "fov": 150.0, "range": 90.0},
    {"role": 3, "id": "rear_left", "mount": (-0.9, 0.85, 0.5), "yaw": 135.0, "fov": 150.0, "range": 90.0},
    {"role": 4, "id": "rear_right", "mount": (-0.9, -0.85, 0.5), "yaw": -135.0, "fov": 150.0, "range": 90.0},
]
RADAR_SCANS, RADAR_SCAN_PERIOD, RADAR_NEWEST = 9, 0.06, -0.02
RADAR_V_MAX = 19.5            # unambiguous radial velocity (radar.md section 1 example)
RADAR_SNR_C, RADAR_SNR_MIN = 83.0, 8.0
CLS_RCS = {0: (10.0, 6.0), 1: (20.0, 6.0), 2: (-6.0, 4.0), 3: (-1.0, 4.0)}
CLS_RADAR_RATE = {0: 2.2, 1: 3.5, 2: 0.8, 3: 1.0}   # detections per scan and radar at 20 m
CLS_REFL = {0: (12, 60), 1: (25, 70), 2: (8, 35), 3: (15, 40)}
RAIL_Y = -18.0
POINT_TAGS = {"0": "static clutter", "1": "object (GT)", "2": "guard rail", "3": "mirror ghost",
              "4": "multipath ghost", "5": "gantry / sign bridge", "6": "rain / noise", "7": "doppler alias",
              "8": "ground", "9": "bloom halo", "10": "retro-reflector", "11": "wall / building", "12": "pole / sign",
              "13": "ego self-return", "14": "lane marking"}


def sensor_specs(prof=None):
    lid = [
        {"id": "lidar", "kind": "lidar", "frame": "vehicle", "fields": [dict(f) for f in LIDAR_FIELDS],
         "tensor": "s0.lidar.points", "mount": list(LIDAR_MOUNT),
         "resolution": {"azimuth_deg": LIDAR_AZ_STEP_DEG, "elevation_deg": 0.45},
         "notes": "synthetic spinning lidar, 30 rings"}] if prof_lidar_maps(prof) else []
    return lid + [
        {"id": "radar", "kind": "radar", "frame": "vehicle", "fields": [dict(f) for f in RADAR_FIELDS],
         "tensor": "s0.radar.points",
         "devices": [{"role": r["role"], "id": r["id"], "mount": list(r["mount"]), "yaw_deg": r["yaw"],
                      "fov_deg": r["fov"], "max_range_m": r["range"]} for r in RADARS],
         "notes": f"5 radars accumulated over {RADAR_SCANS} scans (all sensors in one cloud, as loaded)"},
    ] + [{"id": c["id"], "kind": "camera", "frame": "vehicle", "camera_id": c["id"], "fields": []} for c in prof_cameras(prof)]


def make_world(seed, seq_idx):
    """Static structures in world coordinates (guard rail, walls, gantry, poles, a retro-reflective sign)."""
    rng = random.Random(f"world:{seed}:{seq_idx}")
    gx = rng.uniform(55.0, 80.0)
    sx = rng.uniform(25.0, 40.0)
    walls = []
    x = rng.uniform(-60.0, -20.0)
    while x < 260.0:
        ln = rng.uniform(25.0, 60.0)
        walls.append((x, x + ln))
        x += ln + rng.uniform(15.0, 40.0)
    poles = [p0 for p0 in [rng.uniform(0, 30) + 35.0 * k - 70.0 for k in range(10)]]
    return {"gantry_x": gx, "sign_x": sx, "sign_y": -19.2, "walls": walls, "wall_y": 26.0, "poles": poles,
            "pole_y": -18.7}


def _obb(cx, cy, l, w, yaw, z0, z1, tag, refl, gt=-1, cls=-1):
    return {"cx": cx, "cy": cy, "l": l, "w": w, "yaw": yaw, "z0": z0, "z1": z1, "tag": tag, "refl": refl, "gt": gt,
            "cls": cls}


def world_obbs_ego(world, pose):
    """Static structures as OBBs in the current ego frame."""
    out = []
    ex = pose[0]
    dyaw = -pose[2]

    def add(wx, wy, l, w, z0, z1, tag, refl):
        x, y = world_to_ego(pose, wx, wy)
        out.append(_obb(x, y, l, w, dyaw, z0, z1, tag, refl))

    add(ex + 50.0, RAIL_Y, 400.0, 0.25, 0.45, 0.8, 2, 45)
    for a, b in world["walls"]:
        add((a + b) / 2, world["wall_y"], b - a, 0.4, 0.0, 7.0, 11, 25)
    gx = world["gantry_x"]
    add(gx, 0.0, 1.0, 36.0, 5.2, 6.2, 5, 35)
    for sy in (-18.3, 18.3):
        add(gx, sy, 0.5, 0.5, 0.0, 6.2, 5, 35)
    for px in world["poles"]:
        add(px, world["pole_y"], 0.25, 0.25, 0.0, 8.0, 12, 30)
    add(world["sign_x"], world["sign_y"], 0.08, 1.4, 1.8, 2.6, 10, 255)
    add(world["sign_x"] + 0.06, world["sign_y"], 0.08, 0.1, 0.0, 1.8, 12, 30)
    return out


def _slab(ob, sx, sy, ca, sa):
    """Horizontal-distance interval [t0, t1] of a ray (unit dir ca, sa) through a 2D OBB, or None."""
    c, s = math.cos(ob["yaw"]), math.sin(ob["yaw"])
    ox, oy = sx - ob["cx"], sy - ob["cy"]
    lx, ly = c * ox + s * oy, -s * ox + c * oy
    dx, dy = c * ca + s * sa, -s * ca + c * sa
    t0, t1 = -1e9, 1e9
    for o, d, half in ((lx, dx, ob["l"] / 2), (ly, dy, ob["w"] / 2)):
        if abs(d) < 1e-12:
            if abs(o) > half:
                return None
            continue
        a, b = (-half - o) / d, (half - o) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return None
    if t1 < 0.3:
        return None
    return max(t0, 0.3), t1


def _ang_interval(ob, sx, sy):
    """(centre angle, half width) of the OBB seen from the sensor (None if the sensor is inside)."""
    c, s = math.cos(ob["yaw"]), math.sin(ob["yaw"])
    ca = math.atan2(ob["cy"] - sy, ob["cx"] - sx)
    hw = 0.0
    for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        px = ob["cx"] + c * a * ob["l"] / 2 - s * b * ob["w"] / 2
        py = ob["cy"] + s * a * ob["l"] / 2 + c * b * ob["w"] / 2
        d = math.atan2(py - sy, px - sx) - ca
        d = math.atan2(math.sin(d), math.cos(d))
        hw = max(hw, abs(d))
    return ca, hw + 1e-3


def _lane_marking(wx, wy):
    for ly in (-8.75, -5.25, -1.75, 1.75, 5.25, 8.75):
        if abs(wy - ly) < 0.08:
            return (wx % 9.0) < 3.0
    return False


def lidar_points(rng, pose, gts, statics, noise=True):
    """Ray-cast spinning lidar -> list of (x, y, z, intensity, delta_t, tag). ``noise=False`` (tests: equivalence with
    synth_np.raycast) keeps the exact ray hits: no dropout, range / ground noise, halos or self-returns."""
    sx, sy, sz = LIDAR_MOUNT
    obbs = list(statics)
    for g in gts:
        lo, hi = CLS_REFL[g["cls"]]
        refl = random.Random(f"refl:{g['track_id']}").uniform(lo, hi)
        obbs.append(_obb(g["center"][0], g["center"][1], g["size"][0], g["size"][1], g["yaw"], 0.0, g["size"][2], 1,
                         refl, gt=g["id"], cls=g["cls"]))
    cands = []
    for ob in obbs:
        if math.hypot(ob["cx"] - sx, ob["cy"] - sy) - math.hypot(ob["l"], ob["w"]) / 2 > LIDAR_MAX_RANGE:
            continue
        ca, hw = _ang_interval(ob, sx, sy)
        cands.append((ca, hw, ob))
    rings = [(e, math.tan(math.radians(e))) for e in LIDAR_RINGS_DEG]
    step = math.radians(LIDAR_AZ_STEP_DEG)
    ncol = int(round(2 * math.pi / step))
    pts = []
    halo_seeds = []
    for ci in range(ncol):
        az = -math.pi + (ci + 0.5) * step
        ca_, sa_ = math.cos(az), math.sin(az)
        hits = []
        for ang, hw, ob in cands:
            d = az - ang
            d = math.atan2(math.sin(d), math.cos(d))
            if abs(d) > hw:
                continue
            iv = _slab(ob, sx, sy, ca_, sa_)
            if iv is not None and iv[0] < LIDAR_MAX_RANGE:
                hits.append((iv[0], iv[1], ob))
        hits.sort(key=lambda h: h[0])
        dt = -0.05 + 0.1 * ((az + math.pi) / (2 * math.pi))
        for el, te in rings:
            t_hit, ob_hit, face = None, None, "side"
            for t0, t1, ob in hits:
                z_in = sz + t0 * te
                if ob["z0"] <= z_in <= ob["z1"]:
                    t_hit, ob_hit = t0, ob
                    break
                if te < 0 and z_in > ob["z1"]:
                    tt = (ob["z1"] - sz) / te
                    if t0 <= tt <= t1:
                        t_hit, ob_hit, face = tt, ob, "top"
                        break
                if te > 0 and z_in < ob["z0"]:
                    tt = (ob["z0"] - sz) / te
                    if t0 <= tt <= t1:
                        t_hit, ob_hit, face = tt, ob, "bottom"
                        break
            if te < 0:
                tg = -sz / te
                if tg < LIDAR_MAX_RANGE and (t_hit is None or tg < t_hit):
                    t_hit, ob_hit = tg, None
            if t_hit is None:
                continue
            refl = ob_hit["refl"] if ob_hit is not None else 8.0
            r0 = 55.0 + 0.9 * min(100.0, refl)
            if noise and rng.random() > math.exp(-((t_hit / r0) ** 2)):
                continue
            t = t_hit + rng.gauss(0, 0.02) if noise else t_hit
            x, y, z = sx + t * ca_, sy + t * sa_, sz + t * te
            tag = 8
            if ob_hit is None:
                wx, wy = ego_to_world(pose, x, y)
                inten = rng.uniform(5.0, 12.0)
                if _lane_marking(wx, wy):
                    inten, tag = rng.uniform(55.0, 90.0), 14
                z = rng.gauss(0.0, 0.025) if noise else 0.0
            else:
                tag = ob_hit["tag"]
                inten = max(0.0, refl * rng.uniform(0.85, 1.15)) if refl < 250 else rng.uniform(250.0, 255.0)
                if ob_hit["gt"] >= 0 and ob_hit["cls"] in (0, 1) and face == "side":
                    # licence plate on the rear face: retro-reflective patch
                    c, s = math.cos(ob_hit["yaw"]), math.sin(ob_hit["yaw"])
                    lx = c * (x - ob_hit["cx"]) + s * (y - ob_hit["cy"])
                    ly = -s * (x - ob_hit["cx"]) + c * (y - ob_hit["cy"])
                    if lx < -ob_hit["l"] / 2 + 0.15 and abs(ly) < 0.3 and 0.3 <= z <= 0.6:
                        inten, tag = rng.uniform(248.0, 255.0), 10
                        halo_seeds.append((az, t, z, ob_hit))
                elif tag == 10:
                    halo_seeds.append((az, t, z, None))
            pts.append((x, y, z, min(255.0, inten), dt, tag))
    if not noise:
        return pts
    # blooming halos: dim points at the reflector's range, spread over a few degrees (lidar.md 3.1)
    for az, t, z, ob in halo_seeds:
        for _ in range(2 if ob is not None else 5):
            daz = math.radians(rng.choice([-1, 1]) * rng.uniform(0.6, 2.4 if ob is None else 1.2))
            a = az + daz
            tt = t + rng.gauss(0, 0.08)
            x, y = sx + tt * math.cos(a), sy + tt * math.sin(a)
            pts.append((x, y, z + rng.gauss(0, 0.25), rng.uniform(4.0, 40.0), -0.05 + 0.1 * ((a + math.pi) % (2 * math.pi)) / (2 * math.pi), 9))
    for _ in range(14):   # ego self-returns (roof edge / hood), lidar.md 3.4
        pts.append((rng.uniform(1.8, 3.2), rng.uniform(-0.8, 0.8), rng.uniform(1.0, 1.3), rng.uniform(15, 30), 0.0, 13))
    return pts


def ego_to_world(pose, x, y):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + c * x - s * y, pose[1] + s * x + c * y


def _reflect(px, py, ax, ay, dx, dy):
    """Mirror point p across the line a + s*d (d unit)."""
    vx, vy = px - ax, py - ay
    t = vx * dx + vy * dy
    fx, fy = ax + t * dx, ay + t * dy
    return 2 * fx - px, 2 * fy - py


def _surface_point(rng, g, mx, my):
    """Random point on the outline of a GT box, on a face visible from (mx, my)."""
    c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
    l, w = g["size"][0], g["size"][1]
    faces = []
    for nx, ny, half_len, off in ((1, 0, w / 2, l / 2), (-1, 0, w / 2, l / 2), (0, 1, l / 2, w / 2), (0, -1, l / 2, w / 2)):
        wnx, wny = c * nx - s * ny, s * nx + c * ny
        fx, fy = g["center"][0] + wnx * off, g["center"][1] + wny * off
        if (mx - fx) * wnx + (my - fy) * wny > 0:
            faces.append((nx, ny, half_len, off, 2 * half_len))
    if not faces:
        return g["center"][0], g["center"][1], False
    tot = sum(f[4] for f in faces)
    r = rng.uniform(0, tot)
    for nx, ny, half_len, off, ln in faces:
        if r <= ln:
            break
        r -= ln
    u = rng.uniform(-half_len, half_len)
    corner = abs(u) > 0.8 * half_len
    lx, ly = (nx * off, u) if nx else (u, ny * off)
    return g["center"][0] + c * lx - s * ly, g["center"][1] + s * lx + c * ly, corner


def radar_points(rng, pose, gts, world, ego_v, yaw_rate):
    """Accumulated 5-radar cloud -> list of (x, y, z, vrog, rcs, dt, role, model, vr, snr, tag)."""
    ax, ay = world_to_ego(pose, pose[0] - 200.0, RAIL_Y)
    bx, by = world_to_ego(pose, pose[0] + 200.0, RAIL_Y)
    rl = math.hypot(bx - ax, by - ay)
    rdx, rdy = (bx - ax) / rl, (by - ay) / rl
    gxe, gye = world_to_ego(pose, world["gantry_x"], 0.0)
    walls_e = [(world_to_ego(pose, a, world["wall_y"]), world_to_ego(pose, b, world["wall_y"])) for a, b in world["walls"]]
    poles_e = [world_to_ego(pose, px, world["pole_y"]) for px in world["poles"]]
    sign_e = world_to_ego(pose, world["sign_x"], world["sign_y"])
    out = []
    for dev in RADARS:
        mx, my, mz = dev["mount"]
        byaw = math.radians(dev["yaw"])
        half = math.radians(dev["fov"] / 2)
        vsx, vsy = ego_v - yaw_rate * my, yaw_rate * mx

        def visible(px, py, max_r=None):
            r = math.hypot(px - mx, py - my)
            a = math.atan2(py - my, px - mx) - byaw
            a = math.atan2(math.sin(a), math.cos(a))
            return 1.0 <= r <= (max_r or dev["range"]) and abs(a) <= half, r

        def emit(px, py, pz, v_obj, rcs, dt, tag, snr_extra=0.0, alias_ok=True, perturb=True):
            ok, r = visible(px, py)
            if not ok:
                return None
            snr = rcs + RADAR_SNR_C - 40.0 * math.log10(max(r, 1.0)) + rng.gauss(0, 1.5) + snr_extra
            if snr < RADAR_SNR_MIN:
                return None
            if perturb:
                sig = math.radians(0.25) * math.sqrt(10 ** ((20.0 - min(snr, 30.0)) / 10.0))
                th = math.atan2(py - my, px - mx) + rng.gauss(0, min(sig, math.radians(3.0)))
                rr = r + rng.gauss(0, 0.08)
                px, py = mx + rr * math.cos(th), my + rr * math.sin(th)
            ux, uy = (px - mx) / max(1e-6, math.hypot(px - mx, py - my)), (py - my) / max(1e-6, math.hypot(px - mx, py - my))
            vrog = v_obj[0] * ux + v_obj[1] * uy + rng.gauss(0, 0.08)
            vr = vrog - (vsx * ux + vsy * uy)
            if alias_ok and abs(vr) > RADAR_V_MAX and rng.random() < 0.25:
                vr -= math.copysign(2 * RADAR_V_MAX, vr)
                vrog = vr + (vsx * ux + vsy * uy)
                tag = 7
            rec = (px, py, pz, vrog, rcs, dt, float(dev["role"]), 5.0, vr, snr, tag)
            out.append(rec)
            return rec

        for k in range(RADAR_SCANS):
            dt = RADAR_NEWEST - RADAR_SCAN_PERIOD * k + rng.gauss(0, 0.002)
            for g in gts:
                vx, vy = g["velocity"]
                cx, cy = g["center"][0] + vx * dt, g["center"][1] + vy * dt
                ok, r = visible(cx, cy)
                if not ok:
                    continue
                lam = CLS_RADAR_RATE[g["cls"]] * clamp((20.0 / max(r, 1.0)) ** 0.7, 0.12, 2.0)
                mu, sd = CLS_RCS[g["cls"]]
                speed = math.hypot(vx, vy)
                gg = dict(g, center=[cx, cy, g["center"][2]])
                for _ in range(poisson(rng, lam)):
                    px, py, corner = _surface_point(rng, gg, mx, my)
                    rcs = mu + rng.gauss(0, sd) + (4.0 if corner else 0.0)
                    v = [vx, vy]
                    if g["cls"] == 2:
                        v = [vx + rng.gauss(0, 0.5), vy + rng.gauss(0, 0.5)]
                        if rng.random() < 0.5:
                            j = rng.uniform(-1.2, 1.2)
                            v = [v[0] + j * vx / max(speed, 0.1), v[1] + j * vy / max(speed, 0.1)]
                    elif g["cls"] == 3:
                        v = [vx + rng.gauss(0, 0.4), vy + rng.gauss(0, 0.4)]
                    elif speed > 1.0 and rng.random() < 0.12:   # wheel returns
                        f = rng.uniform(-0.9, 0.9)
                        v = [vx * (1 + f), vy * (1 + f)]
                    pz = rng.uniform(0.2, g["size"][2] * 0.8) + rng.gauss(0, 0.4)
                    rec = emit(px, py, pz, v, rcs, dt, 1)
                    if rec is None:
                        continue
                    # mirror ghost across the guard rail (radar.md 3.4)
                    if dev["role"] in (0, 2, 4) and speed > 1.0 and rng.random() < 0.3:
                        side = (px - ax) * rdy - (py - ay) * rdx
                        if side < 0:  # object on the road side of the rail
                            gpx, gpy = _reflect(px, py, ax, ay, rdx, rdy)
                            t_ = vx * rdx + vy * rdy
                            gvx, gvy = 2 * t_ * rdx - vx, 2 * t_ * rdy - vy
                            emit(gpx, gpy, pz, (gvx, gvy), rcs - 9.0 + rng.gauss(0, 2.0), dt, 3, perturb=False)
                    # double-bounce multipath for a vehicle close ahead (radar.md 3.4)
                    if dev["role"] == 0 and g["cls"] in (0, 1) and 4.0 < cx < 35.0 and abs(cy) < 2.5 and rng.random() < 0.35:
                        ux, uy = (rec[0] - mx) / math.hypot(rec[0] - mx, rec[1] - my), (rec[1] - my) / math.hypot(rec[0] - mx, rec[1] - my)
                        r2 = 2 * math.hypot(rec[0] - mx, rec[1] - my)
                        qx, qy = mx + r2 * ux, my + r2 * uy
                        vr2 = 2 * rec[8]
                        ok2, rq = visible(qx, qy)
                        if ok2:
                            rcs2 = rcs - 12.0
                            snr2 = rcs2 + RADAR_SNR_C - 40.0 * math.log10(rq) + rng.gauss(0, 1.5)
                            if snr2 >= RADAR_SNR_MIN:
                                out.append((qx, qy, pz, vr2 + (vsx * ux + vsy * uy), rcs2, dt, float(dev["role"]), 5.0,
                                            vr2, snr2, 4))
            still = (0.0, 0.0)
            # guard rail: strong near normal incidence
            lam_rail = {0: 4.0, 1: 1.0, 2: 10.0, 3: 1.0, 4: 8.0}[dev["role"]]
            for _ in range(poisson(rng, lam_rail)):
                s_ = rng.uniform(80.0, 330.0)
                px, py = ax + rdx * s_, ay + rdy * s_
                ok, r = visible(px, py, 110.0)
                if not ok:
                    continue
                cos_inc = abs(((py - my) / r) * rdx - ((px - mx) / r) * rdy)
                emit(px, py, rng.gauss(0.6, 0.4), still, -2.0 + 20.0 * cos_inc ** 4 + rng.gauss(0, 3.0), dt, 2,
                     alias_ok=False)
            lam_wall = {0: 1.0, 1: 2.5, 2: 0.3, 3: 2.0, 4: 0.3}[dev["role"]]
            for _ in range(poisson(rng, lam_wall)):
                (wa, wb) = walls_e[rng.randrange(len(walls_e))]
                f = rng.random()
                px, py = wa[0] + f * (wb[0] - wa[0]), wa[1] + f * (wb[1] - wa[1])
                emit(px, py, rng.gauss(1.5, 1.0), still, rng.gauss(6.0, 5.0), dt, 11, alias_ok=False)
            if dev["role"] == 0:
                for _ in range(poisson(rng, 2.0)):   # gantry: high static RCS, elevation poorly resolved
                    emit(gxe + rng.gauss(0, 0.3), gye + rng.uniform(-16.0, 16.0), 5.7 + rng.gauss(0, 1.8), still,
                         rng.gauss(24.0, 3.0), dt, 5, alias_ok=False)
            for pxe, pye in poles_e:
                if rng.random() < 0.25:
                    emit(pxe, pye, rng.uniform(0.5, 5.0), still, rng.gauss(8.0, 3.0), dt, 12, alias_ok=False)
            if rng.random() < 0.5:
                emit(sign_e[0], sign_e[1], rng.gauss(2.2, 0.5), still, rng.gauss(14.0, 3.0), dt, 12, alias_ok=False)
            for _ in range(poisson(rng, 1.5)):   # manholes, cans: weak static clutter on the road
                a = byaw + rng.uniform(-half, half)
                rr = rng.uniform(5.0, 60.0)
                emit(mx + rr * math.cos(a), my + rr * math.sin(a), rng.gauss(0.0, 0.3), still, rng.gauss(-12.0, 4.0),
                     dt, 0, alias_ok=False)
            for _ in range(poisson(rng, 0.5)):   # rain / interference: weak, random Doppler
                a = byaw + rng.uniform(-half, half)
                rr = rng.uniform(5.0, 50.0)
                emit(mx + rr * math.cos(a), my + rr * math.sin(a), rng.gauss(0.5, 1.0),
                     (rng.uniform(-8, 8), rng.uniform(-8, 8)), rng.gauss(-18.0, 3.0), dt, 6, snr_extra=6.0,
                     alias_ok=False)
    return out


def sensor_frame(seed, seq_idx, t, pose, gts, world, yaw_rate, lidar_dtype="f32", lidar=True):
    """Tensors (s0.lidar.points, s0.radar.points, synthetic tags) and the frame's ego_motion for one frame
    (radar only when ``lidar`` is False, e.g. the 1v5r-like online profile)."""
    rng = random.Random(f"sensors:{seed}:{seq_idx}:{t}")
    phys = [g for g in gts if not g["ignore"]]
    statics = world_obbs_ego(world, pose)
    lp = lidar_points(rng, pose, phys, statics) if lidar else []
    rp = radar_points(rng, pose, phys, world, pose[3], yaw_rate)
    tensors = []
    if lidar:
        tensors += [("s0.lidar.points", lidar_dtype, [len(lp), 5], [v for p in lp for v in p[:5]]),
                    ("synthetic.s0.lidar.points.tag", "u8", [len(lp)], [p[5] for p in lp])]
    tensors += [
        ("s0.radar.points", "f32", [len(rp), 10], [v for p in rp for v in p[:10]]),
        ("synthetic.s0.radar.points.tag", "u8", [len(rp)], [p[10] for p in rp]),
    ]
    ego = {"velocity": [r3(pose[3]), 0.0], "yaw_rate": r4(yaw_rate), "source": "synthetic"}
    counts = {"lidar": len(lp), "radar": len(rp)} if lidar else {"radar": len(rp)}
    return tensors, ego, counts


def slot_groups(prof):
    groups, pos = [], 0
    for gid, count in (("radar", prof["nr"]), ("learned", prof["nl"]), ("memory", prof["nm"])):
        if count:
            groups.append({"id": gid, "kind": gid, "start": pos, "count": count})
            pos += count
    return groups


def build_manifest(run_id, seed, variant, seqs, created, cams, profile="gt", sensors=False, no_gt=False,
                   explain=None, recorder=None, patches=None, label_defects=None):
    prof = PROFILES[profile]
    fms: list[dict] = []
    for ci, c in enumerate(prof_cameras(prof)):
        s = c["stride"]
        fms.append({"id": f"{c['id']}_s{s}", "sensor": c["id"], "kind": "camera", "stride": s,
                    "fm_shape": [-(-IMG_H // s), -(-IMG_W // s)]})
    for fm_id, stride, cell in prof_lidar_maps(prof):
        h = int((BEV["x"][1] - BEV["x"][0]) / cell)
        w = int((BEV["y"][1] - BEV["y"][0]) / cell)
        fms.append({"id": fm_id, "sensor": "lidar", "kind": "bev", "stride": stride, "fm_shape": [h, w],
                    "fm_cell_m": cell, "fm_layout": "row i: x = x_min + (i+0.5)*cell; col j: y = y_min + (j+0.5)*cell"})
    if prof.get("radar_map"):
        fms.append({"id": RADAR_MAP[0], "sensor": "radar", "kind": "bev", "stride": RADAR_MAP[1]})
    m = {
        "schema": "gtdebug.artifact", "schema_version": SCHEMA_VERSION, "run_id": run_id, "created": created,
        "source": {"kind": "synthetic", "config_name": prof["config_name"], "task_id": prof["task_id"],
                   "profile": f"synthetic:{profile}", "unsupported_tasks": [],
                   "checkpoint": None, "checkpoint_sha256": None, "reference_baseline_manifest_sha256": None,
                   "capture_level": "detailed", "capture_code_version": GEN_VERSION,
                   "notes": f"synthetic profile '{profile}', variant '{variant}' ({VARIANTS[variant]['name']}), "
                            f"seed {seed}; tensors are simulated, not model outputs"},
        "model": {"num_learned_queries": prof["nl"], "num_memory_tokens": prof["nm"], "num_layers": prof["layers"],
                  "embed_dim": prof["embed"],
                  "classes": CLASSES, "bev_range": BEV,
                  "cameras": [{"id": c["id"], "model": "cylindrical", "image_size": c["image_size"]} for c in cams],
                  "feature_maps": fms, "attn_topk": K, "score_threshold_tracking": TRACK_THR,
                  "miss_tolerance": MISS_TOL,
                  "config_name": prof["config_name"], "task_id": prof["task_id"], "head_type": "sparse_fusion",
                  "slot_groups": slot_groups(prof),
                  "capabilities": {"temporal_memory": prof["temporal"], "memory_size": prof["nm"],
                                   "cross_attn_weights": prof["xattn"], "num_sampling_points": prof["points"],
                                   "radar_queries": prof["nr"] > 0, "camera_heads": prof["camera_heads"],
                                   "subclasses": prof["subclasses"], "self_attention": prof["attn"]},
                  "notes": [dict(n) for n in prof["notes"]],
                  "max_detections": prof["ndet"]},
        "synthetic": {"seed": seed, "variant": variant, "profile": profile},
        "sequences": seqs,
    }
    for key in ("fov_metric_ranges_deg", "fov_sector_cameras", "label_stream", "radar_detection_range"):   # B2: radar-aware manifest fields
        if prof.get(key) is not None:
            m["model"][key] = json.loads(json.dumps(prof[key]))
    if prof.get("radar_prop") and prof["nr"]:   # B7: the radar proposals r.prop.* are in the tensors
        m["model"]["radar_proposals"] = {"num_queries": prof["nr"], "score_threshold": 0.01, "heatmap_hw": None}
    if sensors:  # schema 1.2: sensor points (s0.<sensor>.points) described in model.sensors
        m["schema_version"] = SENSOR_SCHEMA_VERSION
        m["model"]["sensors"] = sensor_specs(prof)
        m["synthetic"]["sensors"] = True
        m["synthetic"]["point_tags"] = dict(POINT_TAGS)
        m["source"]["notes"] += "; sensor points simulated (radar 5R + lidar)"
        m["source"]["capture_level"] = "detailed"
    if no_gt:
        m["synthetic"]["no_gt"] = True
        m["source"]["notes"] += "; GT removed (offline run without labels)"
    if label_defects is not None:   # planted label defects (label_defects_synth.py): ground truth for the label review
        m["synthetic"]["label_defects"] = label_defects
        m["source"]["notes"] += f"; {len(label_defects)} label defects planted in gt"
    if explain:  # schema 1.3: explain tensors (docs/architecture/EXPLAIN_DESIGN.md section 2)
        caps, block = explain_synth.manifest_additions(prof, explain["ablate_names"], no_gt)
        m["schema_version"] = EXPLAIN_SCHEMA_VERSION
        m["model"]["capabilities"].update(caps)
        m["model"]["explain"] = block
        m["model"]["score_threshold"] = explain_synth.SCORE_THR
        m["source"]["capture_level"] = "explain"
        m["source"]["notes"] += "; explain tensors simulated (logits, top-k, matching, DN, contributions, ablations)"
        m["synthetic"]["explain"] = True
        m["synthetic"]["planted_causes"] = explain["planted"]
        m["synthetic"]["planted_cause_factors"] = dict(explain_synth.CAUSE_FACTOR)
    if patches:   # schema 1.4: feature patches at sampled locations (RECORDER_PATCHES_DESIGN.md section 2)
        m["schema_version"] = RECORDER_SCHEMA_VERSION
        m["model"]["capabilities"]["feature_patches"] = True
        m["model"]["patches"] = patches_synth.manifest_block(patches["max_slots"], lidar=bool(sensors and prof_lidar_maps(prof)),
                                                             radar=bool(sensors))
        m["source"]["notes"] += "; feature patches simulated (camera crops, feature-norm, lidar BEV, radar windows)"
        m["synthetic"]["patches"] = True
    if recorder is not None:   # schema 1.4: flight recorder (RECORDER_PATCHES_DESIGN.md section 1)
        m["schema_version"] = RECORDER_SCHEMA_VERSION
        m["source"]["recorder"] = recorder.manifest_block()
        m["source"]["notes"] += (f"; flight recorder: {len(recorder.events)} events, {len(recorder.windows)} windows, "
                                 f"background {recorder.background}")
        m["synthetic"]["recorder"] = {"planted": list(recorder.planted)}
    if any(k in m["model"] for k in ("fov_metric_ranges_deg", "fov_sector_cameras", "label_stream", "radar_detection_range", "radar_proposals")):
        m["schema_version"] = "1.5.0"   # radar-aware optional fields (schemas/README.md "Schema 1.5")
    return m


def generate(out_dir, seed=7, variant="a", n_seq=2, n_frames=40, images=True, run_id=None,
             created="2026-01-01T00:00:00Z", quiet=False, profile="gt", sensors=False, no_gt=False, lidar_dtype="f32",
             explain=False, recorder=False, recorder_opts=None, patches=False, patch_max_slots=None,
             label_defects=False):
    """Write a synthetic run. ``recorder`` (schema 1.4): long-run flight recorder with events.jsonl and windows,
    ``recorder_opts`` {pre, post, background}; ``patches`` (schema 1.4): p.* feature patches for selected slots. ``label_defects``: plant label defects in the
    written gt (label_defects_synth.py; manifest.synthetic.label_defects); off = byte-identical output."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r} (choose from {sorted(PROFILES)})")
    prof = PROFILES[profile]
    out_dir = os.path.abspath(out_dir)
    mpath = os.path.join(out_dir, "manifest.json")
    if os.path.isfile(mpath):
        with open(mpath, "r", encoding="utf-8") as f:
            old = json.load(f)
        if (old.get("source") or {}).get("kind") != "synthetic":
            raise SystemExit(f"refusing to overwrite non-synthetic run at {out_dir}")
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    run_id = run_id or os.path.basename(out_dir)
    cams = build_cameras(prof)
    for c in cams:
        c["_proj"] = make_projector(c)
    refs = learned_refs(seed, prof["grid"])
    assert len(refs) == prof["nl"], (len(refs), prof["nl"])
    seqs = []
    ex_info = {"planted": [], "ablate_names": []} if explain else None
    map_kinds = ([(f"{c['id']}_s{c['stride']}", "camera") for c in prof_cameras(prof)]
                 + [(fm_id, "lidar") for fm_id, _, _ in prof_lidar_maps(prof)])
    if prof.get("radar_map"):
        map_kinds.append((RADAR_MAP[0], "radar"))
    ld_records = [] if label_defects else None
    rec_run = None
    if recorder:
        ro = dict(recorder_opts or {})
        rec_run = recorder_synth.RecorderRun(out_dir, ro.get("pre", 15), ro.get("post", 15), ro.get("background", "standard"))
    pmax = patch_max_slots or patches_synth.MAX_SLOTS
    psim = patches_synth.PatchSim(map_kinds, prof_lidar_maps(prof), prof_cameras(prof), pmax) if patches else None
    for s in range(n_seq):
        seq_id = f"seq_{s + 1:04d}"
        if recorder:   # long run: objects along the route, one lane-change-like yaw episode per sequence
            mrng = random.Random(f"maneuvers:{seed}:{s}")
            dtp = prof.get("dt", DT)
            a_ = int(n_frames * mrng.uniform(0.45, 0.75))
            w_ = mrng.choice([-1, 1]) * mrng.uniform(0.3, 0.4)
            n_ = max(2, round(0.5 / dtp))
            man = [(a_, a_ + n_, w_), (a_ + n_, a_ + 2 * n_, -w_)]
            scene = make_scene(seed, s, n_frames, dt=dtp, route=True, maneuvers=man)
        else:
            scene = make_scene(seed, s, n_frames, dt=prof.get("dt", DT))    # scene time base == frame spacing
        ex = explain_synth.ExplainSim(seed, s, seq_id, prof, map_kinds, no_gt=no_gt) if explain else None
        rs = recorder_synth.RecorderSim(rec_run, seed, s, seq_id, n_frames, write_frame_files, no_gt=no_gt) if recorder else None
        fm = simulate_sequence(seed, variant, s, seq_id, n_frames, scene, cams, refs, out_dir, images, prof,
                               sensors=sensors, no_gt=no_gt, lidar_dtype=lidar_dtype, explain=ex, recorder=rs,
                               patches=psim, label_defects=ld_records)
        if ex is not None:
            ex_info["planted"] += ex.planted
            ex_info["ablate_names"] = ex.ablate_names()
        seqs.append({"id": seq_id, "name": f"synthetic sequence {s + 1}", "frames": fm})
        if not quiet:
            print(f"  {run_id}: {seq_id} {n_frames} frames", flush=True)
    for c in cams:
        del c["_proj"]
    if rec_run is not None:
        rec_run.close()
    write_json(mpath, build_manifest(run_id, seed, variant, seqs, created, cams, profile, sensors, no_gt, ex_info,
                                     recorder=rec_run, patches={"max_slots": pmax} if patches else None,
                                     label_defects=ld_records), indent=1)
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="run directory, e.g. artifacts/runs/synthetic_baseline")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="a")
    ap.add_argument("--profile", choices=["gt", "release", "nontemporal", "explain", "online", "online_1v5r", "online_1v5r_gt"], default="gt",
                    help="model profile: gt (896+256 slots, P=1), release (32 radar + 256 learned + 64 memory, "
                         "P=4 with xattn_w, camera heads), nontemporal (300 learned, no memory/tracking, 3 layers), "
                         "explain (gt + 32 radar queries + radar BEV map, for --explain), "
                         "online (1v5r-like: 1 camera + 5 radars, no lidar, 15 Hz; for --recorder), online_1v5r (documented "
                         "32|256|192 slots), online_1v5r_gt (the same with GT + metric FOV sectors: the tiny_1v5r_gt fixture)")
    ap.add_argument("--sequences", type=int, default=2)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--created", default="2026-01-01T00:00:00Z")
    ap.add_argument("--sensors", action="store_true",
                    help="add schema-1.2 sensor points: 5-radar cloud + lidar (s0.radar.points, s0.lidar.points)")
    ap.add_argument("--no-gt", dest="no_gt", action="store_true", help="write frames with empty gt (no-GT run)")
    ap.add_argument("--lidar-dtype", dest="lidar_dtype", choices=["f32", "f16"], default="f32")
    ap.add_argument("--explain", action="store_true",
                    help="schema 1.3: emit all explain tensors (logits, top-k funnel, memory keep, Hungarian costs, "
                         "contributions, ablations, DN replay) and plant FPs with known causes "
                         "(manifest.synthetic.planted_causes); see tools/synth/explain_synth.py")
    ap.add_argument("--recorder", action="store_true",
                    help="schema 1.4 flight recorder: simulate a long run, evaluate the triggers on every frame, write "
                         "events.jsonl and the frames around events at full level (see tools/synth/recorder_synth.py)")
    ap.add_argument("--recorder-pre", type=int, default=15, help="frames kept before an event (ring buffer)")
    ap.add_argument("--recorder-post", type=int, default=15, help="frames written after an event")
    ap.add_argument("--recorder-background", choices=["standard", "none"], default="standard",
                    help="frames outside windows: standard-level tensors only, or dropped")
    ap.add_argument("--patches", action="store_true",
                    help="schema 1.4 feature patches p.* (camera crops, feature-norm patches, lidar BEV, radar windows) "
                         "for planted slots + detections above 0.3; appended after all other tensors")
    ap.add_argument("--patch-max-slots", type=int, default=patches_synth.MAX_SLOTS)
    ap.add_argument("--label-defects", dest="label_defects", action="store_true",
                    help="plant label defects in the written gt (class flip, size jump, duplicate, ghost box, track "
                         "break; manifest.synthetic.label_defects) as ground truth for the label review")
    ap.add_argument("--scale", default=None, metavar="PROFILE",
                    help="scale profile from config/synth_profiles.toml: tiny (this generator, today's sizes), dev, "
                         "real (5 native cameras, ~370k lidar points, gen5/gen7 radar, 60 frames), stress, tiny_1v5r, "
                         "dev_1v5r, real_1v5r (450 frames at 15 Hz); see tools/synth/scale_synth.py")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a profile key (dotted, TOML value), e.g. --set lidar.points=400000 --set frames=100")
    ap.add_argument("--profiles-file", default=None, help="profiles file (default config/synth_profiles.toml)")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes for scale profiles (default: os.cpu_count()-1 capped by free RAM)")
    ap.add_argument("--stats-json", default=None, help="write the generation summary (timings, sizes) to this file")
    a = ap.parse_args(argv)
    if a.scale is not None:
        return _main_scaled(ap, a)
    if a.overrides:
        ap.error("--set needs --scale")
    if a.frames < 12:
        ap.error("--frames must be >= 12 (error modes need room)")
    if a.recorder and a.frames < 60:
        ap.error("--recorder needs --frames >= 60")
    out = generate(a.out, a.seed, a.variant, a.sequences, a.frames, not a.no_images, a.run_id, a.created,
                   profile=a.profile, sensors=a.sensors, no_gt=a.no_gt, lidar_dtype=a.lidar_dtype, explain=a.explain,
                   recorder=a.recorder, recorder_opts={"pre": a.recorder_pre, "post": a.recorder_post,
                                                       "background": a.recorder_background},
                   patches=a.patches, patch_max_slots=a.patch_max_slots, label_defects=a.label_defects)
    print(f"wrote {out}")
    return 0


def _main_scaled(ap, a):
    """--scale: resolve the profile; legacy profiles run generate() above, the others scale_synth.generate_scaled."""
    import synth_profiles

    fixed = ("variant", "profile", "sequences", "frames", "no_images", "sensors", "no_gt", "lidar_dtype", "explain",
             "recorder", "patches", "label_defects")
    given = [n for n in fixed if getattr(a, n) != ap.get_default(n)]
    if given:
        ap.error(f"with --scale use --set instead of --{given[0].replace('_', '-')} (e.g. --set frames=100)")
    try:
        cfg = synth_profiles.resolve(a.scale, a.overrides, a.profiles_file)
    except synth_profiles.ProfileError as e:
        ap.error(str(e))
        raise  # unreachable (ap.error exits)
    t0 = time.perf_counter()
    if cfg["legacy"]:
        out = generate(a.out, a.seed, cfg["variant"], cfg["sequences"], cfg["frames"], cfg["cameras"]["images"],
                       a.run_id, a.created, profile=cfg["model"], sensors=cfg["sensors"], no_gt=cfg["no_gt"],
                       lidar_dtype=cfg["lidar_dtype"])
        summ = {"run": os.path.basename(out), "profile": cfg["name"], "frames": cfg["sequences"] * cfg["frames"],
                "workers": 1, "wall_s": round(time.perf_counter() - t0, 2)}
        print(f"wrote {out}")
    else:
        import scale_synth

        summ = scale_synth.generate_scaled(a.out, cfg, seed=a.seed, run_id=a.run_id, created=a.created,
                                           workers=a.workers)
    if a.stats_json:
        write_json(a.stats_json, summ, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Synthetic AEB scenarios: tiny 1v5r-like runs WITHOUT ground truth with known expected AEB behaviour.

    py -3.13 -I -B tools\\synth\\aeb_scenarios.py --out artifacts/runs --scenario all
    py -3.13 -I -B tools\\synth\\aeb_scenarios.py --list

Each scenario is one run ``aeb_<name>`` (profile ``online_1v5r_gt`` minus GT: 1 camera + 5 radars, 15 Hz, metric FOV
sectors fc1 / radar-only) with one sequence of a straight ego drive and a few scripted objects. The detections are the
"model output" (scripted, not simulated), radar points sit inside the boxes of objects that radar can see. The expected
behaviour of the default surrogate profile is in ``SCENARIOS[name]["expect"]`` and in ``manifest.synthetic.aeb_scenario``.

Known-negative scenarios (a normal drive; every activation is a false activation):
  known_negative_clean            same-speed lead + a car passing in the next lane: no activation (PASS)
  known_negative_spray_ghost      camera-only static car in the lane, no radar points: false activation, radar_support fails (MI-02)
  known_negative_vegetation_ped   static pedestrian-like object beside the lane whose reported velocity points into the lane,
                                  static radar points: false activation, the velocity counterfactual removes it (MI-03/04)
  known_negative_yaw_flip         slow truck in the next lane whose box yaw flips by 43 deg: false activation, the yaw
                                  counterfactual removes it (MI-01)
  hard_brake_no_object            the ego brakes hard with nothing there: no activation, listed as hard braking
Positive scenarios (activation expected): cut_in, stationary_lead, crossing_ped; crossing_ped_zero_v: the same crossing
pedestrian with the velocity estimate lost (the surrogate reacts late or not at all).

Units SI. Positions/velocities are world values in axes aligned with the (straight driving) ego; objects are reported in the
current ego frame with velocities over ground in the ego axes (the run convention to confirm on the A6000). Deterministic.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from collections.abc import Callable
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
SEQ = "seq_0001"
CLS = {"car": 0, "truck": 1, "pedestrian": 2, "cyclist": 3}
SIZE = {"car": (4.5, 1.9, 1.6), "truck": (10.0, 2.6, 3.4), "pedestrian": (0.7, 0.7, 1.75), "cyclist": (1.8, 0.7, 1.7)}
FRONT_RADAR = (3.7, 0.0)


class Obj:
    """A scripted object. ``pos(t)`` -> (x, y) world, ``vel(t)`` true world velocity, ``rep_vel(t)`` reported velocity,
    ``yaw(t)`` reported yaw, ``visible(t)``; ``radar``: number of radar points in its box (0 = camera-only)."""

    def __init__(self, track_id: int, cls: str, pos: Callable[[float], tuple[float, float]],
                 vel: Callable[[float], tuple[float, float]], *, rep_vel: Callable[[float], tuple[float, float]] | None = None,
                 yaw: Callable[[float], float] = lambda t: 0.0, visible: Callable[[float], bool] = lambda t: True,
                 radar: int = 4, score: float = 0.85, quality: tuple[int, int, int] = (3, 3, 2)) -> None:
        self.track_id, self.cls, self.pos, self.vel = track_id, cls, pos, vel
        self.rep_vel = rep_vel or vel
        self.yaw, self.visible, self.radar, self.score = yaw, visible, radar, score
        self.quality = quality      # the three radar angle / distance quality flags of its points (debug tensor, opt-in)


def line(x0: float, y0: float, vx: float, vy: float) -> tuple[Callable, Callable]:
    return (lambda t: (x0 + vx * t, y0 + vy * t)), (lambda t: (vx, vy))


def _clean() -> dict:
    lead_p, lead_v = line(35.0, 0.0, 15.0, 0.0)
    nb_p, nb_v = line(-12.0, 3.6, 17.0, 0.0)
    return {"ego_v": lambda t: 15.0, "n": 90, "objects": [Obj(1, "car", lead_p, lead_v), Obj(2, "car", nb_p, nb_v)]}


def _spray_ghost() -> dict:
    p, v = line(60.0, 0.0, 0.0, 0.0)
    return {"ego_v": lambda t: 12.0, "n": 90,
            "objects": [Obj(1, "car", p, v, visible=lambda t: 1.0 <= t <= 4.0, radar=0, score=0.7)]}


def _vegetation() -> dict:
    p, v = line(50.0, 2.2, 0.0, 0.0)
    return {"ego_v": lambda t: 14.0, "n": 90,
            "objects": [Obj(1, "pedestrian", p, v, rep_vel=lambda t: (0.0, -1.6) if 0.8 <= t <= 4.0 else (0.0, 0.0),
                            radar=3, score=0.6, quality=(0, 1, 1))]}


def _yaw_flip() -> dict:
    p, v = line(20.0, 3.6, 8.0, 0.0)
    return {"ego_v": lambda t: 15.0, "n": 90,
            "objects": [Obj(1, "truck", p, v, yaw=lambda t: 0.75 if 1.0 <= t < 3.0 else 0.0, radar=6)]}


def _hard_brake() -> dict:
    def v(t: float) -> float:
        return 15.0 - 5.0 * min(t, 1.5) if t < 1.5 else 7.5
    return {"ego_v": v, "n": 75, "objects": []}


def _cut_in() -> dict:
    def pos(t: float) -> tuple[float, float]:
        return 30.0 + 8.0 * t, max(0.0, 3.5 - 1.2 * t)

    def vel(t: float) -> tuple[float, float]:
        return (8.0, -1.2) if 3.5 - 1.2 * t > 0 else (8.0, 0.0)
    return {"ego_v": lambda t: 15.0, "n": 90, "objects": [Obj(1, "car", pos, vel)]}


def _stationary_lead() -> dict:
    p, v = line(70.0, 0.0, 0.0, 0.0)
    return {"ego_v": lambda t: 15.0, "n": 90, "objects": [Obj(1, "car", p, v, radar=5)]}


def _crossing(zero_v: bool) -> dict:
    p, v = line(50.0, -9.0, 0.0, 2.5)
    return {"ego_v": lambda t: 14.0, "n": 90,
            "objects": [Obj(1, "pedestrian", p, v, rep_vel=(lambda t: (0.0, 0.0)) if zero_v else v, radar=3, score=0.8)]}


SCENARIOS: dict[str, dict[str, Any]] = {
    "known_negative_clean": {"build": _clean, "expect": {"kind": "none"}, "triage": None,
                             "what": "same-speed lead and a passing car: nothing to activate"},
    "known_negative_spray_ghost": {"build": _spray_ghost, "expect": {"kind": "none"}, "triage": "prediction_error",
                                   "hint": "MI-02", "gate": "radar_support",
                                   "what": "camera-only static car in the lane, no radar points"},
    "known_negative_vegetation_ped": {"build": _vegetation, "expect": {"kind": "none"}, "triage": "prediction_error",
                                      "hint": "MI-03", "gate": "motion",
                                      "what": "static pedestrian-like object, reported velocity points into the lane"},
    "known_negative_yaw_flip": {"build": _yaw_flip, "expect": {"kind": "none"}, "triage": "prediction_error",
                                "hint": "MI-01", "gate": "motion",
                                "what": "slow truck in the next lane, box yaw flips by 43 deg for 2 s"},
    "hard_brake_no_object": {"build": _hard_brake, "expect": {"kind": "none"}, "triage": None,
                             "what": "hard ego braking, nothing ahead: no activation, braking listed"},
    "cut_in": {"build": _cut_in, "expect": {"kind": "activation", "t0_s": 1.7, "t1_s": 2.5}, "triage": None,
               "what": "car cuts into the lane in front of the ego"},
    "stationary_lead": {"build": _stationary_lead, "expect": {"kind": "activation", "t0_s": 2.8, "t1_s": 4.5},
                        "triage": None, "what": "stopped car in the lane ahead"},
    "crossing_ped": {"build": lambda: _crossing(False), "expect": {"kind": "activation", "t0_s": 1.5, "t1_s": 2.0},
                     "triage": None, "what": "pedestrian walks into the path"},
    "crossing_ped_zero_v": {"build": lambda: _crossing(True), "expect": {"kind": "activation", "t0_s": 1.5, "t1_s": 2.0},
                            "triage": None, "what": "the same pedestrian with the velocity estimate lost"},
}


def _radar_points(o: Obj, x: float, y: float, vx: float, vy: float, ego_v: float) -> list[list[float]]:
    """``o.radar`` points on the rear face of the box, Doppler over ground = true velocity . line of sight."""
    length, w, _h = SIZE[o.cls]
    n = o.radar
    pts = []
    for i in range(n):
        py = y + w * 0.8 * ((i / (n - 1)) - 0.5) if n > 1 else y
        px = x - length / 2.0 + 0.2
        dx, dy = px - FRONT_RADAR[0], py - FRONT_RADAR[1]
        d = math.hypot(dx, dy) or 1.0
        vr_og = (vx * dx + vy * dy) / d
        raw = vr_og - ego_v * dx / d
        pts.append([round(px, 3), round(py, 3), 0.5, round(vr_og, 3), 8.0, -0.02, 0.0, 5.0, round(raw, 3), 25.0])
    return pts


def _clutter() -> list[list[float]]:
    """Six static returns far from the lane (Doppler over ground 0) so the radar tensor is never empty."""
    return [[10.0 + 12.0 * i, -9.0 if i % 2 else 9.0, 0.6, 0.0, 2.0, -0.02, 0.0, 5.0, 0.0, 12.0] for i in range(6)]


CAM_COLORS = {"car": (200, 60, 50), "truck": (150, 90, 40), "pedestrian": (240, 200, 60), "cyclist": (60, 160, 220)}


def render_camera(width: int, height: int, focal: float, dets: list[dict]) -> bytes:
    """A procedural front-camera PNG (flat sky, road and the detections as boxes by pinhole perspective): no real data."""
    horizon = height // 2
    rows = [bytearray(bytes((120, 160, 210) if v < horizon else (70 + (v - horizon) // 4, 72 + (v - horizon) // 4, 78)) * width)
            for v in range(height)]
    for d in sorted(dets, key=lambda d: -d["center"][0]):          # far first
        x, y = d["center"][0], d["center"][1]
        if x < 2.0:
            continue
        name = next((n for n, c in CLS.items() if c == d["cls"]), "car")
        u = width / 2.0 - focal * y / x
        w_px, h_px = max(2, int(focal * d["size"][1] / x)), max(2, int(focal * d["size"][2] / x))
        v1 = int(horizon + focal * 1.5 / x)                          # camera 1.5 m above the ground
        for v in range(max(0, v1 - h_px), min(height, v1)):
            row = rows[v]
            for uu in range(max(0, int(u - w_px / 2)), min(width, int(u + w_px / 2))):
                row[3 * uu:3 * uu + 3] = bytes(CAM_COLORS[name])
    return M.encode_png_rgb(width, height, rows)


DEBUG_FIELDS = ["azimuth_angle_quality", "elevation_angle_quality", "radial_distance_and_velocity_quality"]


def generate(out_dir: str, name: str, created: str = "2026-01-01T00:00:00Z", images: bool = False, debug: bool = False) -> str:
    """One scenario run. ``debug=True`` (opt-in) also writes ``s0.radar.debug`` with the three quality flags per radar point and
    declares it in the radar sensor spec; the points tensor and every AEB result are unchanged."""
    if name not in SCENARIOS:
        raise SystemExit(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}")
    spec = SCENARIOS[name]["build"]()
    out_dir = os.path.abspath(out_dir)
    if os.path.isfile(os.path.join(out_dir, "manifest.json")):
        shutil.rmtree(out_dir)
    run_id = os.path.basename(out_dir)
    objs: list[Obj] = spec["objects"]
    ego_x, frames_meta = 0.0, []
    prof = M.PROFILES[PROFILE]
    cams = M.build_cameras(prof)
    for k in range(spec["n"]):
        t = k * DT
        v = spec["ego_v"](t)
        if k > 0:
            ego_x += 0.5 * (v + spec["ego_v"](t - DT)) * DT
        ax = (spec["ego_v"](t + DT) - spec["ego_v"](t - DT)) / (2 * DT) if k > 0 else 0.0
        ts = round(k * 1e9 / 15.0)
        dets, pts, dbg = [], [], []
        for oi, o in enumerate(objs):
            if not o.visible(t):
                continue
            wx, wy = o.pos(t)
            tvx, tvy = o.vel(t)
            rvx, rvy = o.rep_vel(t)
            x, y = wx - ego_x, wy
            length, width, height = SIZE[o.cls]
            dets.append({"id": len(dets), "query": 32 + oi, "cls": CLS[o.cls], "score": o.score,
                         "center": [round(x, 3), round(y, 3), round(height / 2, 3)], "size": [length, width, height],
                         "yaw": round(o.yaw(t), 4), "velocity": [round(rvx, 3), round(rvy, 3)], "track_id": o.track_id})
            if o.radar:
                pts += _radar_points(o, x, y, tvx, tvy, v)
                dbg += [[float(q) for q in o.quality]] * o.radar
        pts += _clutter()
        dbg += [[2.0, 2.0, 2.0]] * 6
        fid = f"{k:06d}"
        cam_json: list[dict] = []
        if images:                  # the first camera only: low-resolution, procedurally drawn (clip tests)
            c0 = cams[0]
            rel = f"images/{SEQ}/{fid}/{c0['id']}.png"
            w_px, h_px = c0["image_size"]
            os.makedirs(os.path.join(out_dir, "images", SEQ, fid), exist_ok=True)
            with open(os.path.join(out_dir, rel), "wb") as fh:
                fh.write(render_camera(w_px, h_px, c0["intrinsics"]["fu"], dets))
            cam_json = [{"id": c0["id"], "image": rel, "image_size": c0["image_size"], "intrinsics": c0["intrinsics"],
                         "R": c0["R"], "t": c0["t"]}]
        frame = {"seq_id": SEQ, "index": k, "timestamp_ns": ts,
                 "ego_pose": [[1.0, 0.0, 0.0, round(ego_x, 4)], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]],
                 "cameras": cam_json, "gt": [], "detections": dets, "memory_selected_slots": None,
                 "tensors": f"tensors/{SEQ}/{fid}.bin", "dn": None,
                 "ego_motion": {"velocity": [round(v, 4), 0.0], "yaw_rate": 0.0, "source": "synthetic",
                                "ax": round(ax, 4)},
                 "sensor_stats": {"points": {"radar": len(pts)}}}
        write_json(os.path.join(out_dir, "frames", SEQ, fid + ".json"), frame)
        write_tensor_bundle(os.path.join(out_dir, "tensors", SEQ, fid + ".bin"),
                            os.path.join(out_dir, "tensors", SEQ, fid + ".idx.json"),
                            [("s0.radar.points", "f32", [len(pts), 10], [c for p in pts for c in p])]
                            + ([("s0.radar.debug", "f32", [len(dbg), 3], [c for r in dbg for c in r])] if debug else []))
        frames_meta.append({"index": k, "timestamp_ns": ts})
    m = M.build_manifest(run_id, 0, "c", [{"id": SEQ, "name": name, "frames": frames_meta}], created, cams, PROFILE,
                         sensors=True, no_gt=True)
    if debug:
        for s in cast("list[dict[str, Any]]", m["model"]["sensors"]):
            if s["id"] == "radar":
                s["debug_fields"], s["debug_tensor"] = list(DEBUG_FIELDS), "s0.radar.debug"
    exp = dict(SCENARIOS[name]["expect"])
    m["synthetic"]["aeb_scenario"] = {"name": name, "what": SCENARIOS[name]["what"], "expect": exp,
                                      "expected_triage": SCENARIOS[name]["triage"],
                                      "expected_hint": SCENARIOS[name].get("hint"),
                                      "expected_gate": SCENARIOS[name].get("gate"), "profile": "default"}
    m["source"]["notes"] += f"; AEB scenario {name}: detections are scripted, not model outputs"
    write_json(os.path.join(out_dir, "manifest.json"), m, indent=1)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "runs"), help="runs folder (default artifacts/runs)")
    ap.add_argument("--scenario", default="all", help="scenario name or 'all'")
    ap.add_argument("--images", action="store_true", help="also write a procedural low-resolution front camera image per frame")
    ap.add_argument("--debug-fields", action="store_true", help="also write s0.radar.debug (the radar quality flags, MI-T-01 style)")
    ap.add_argument("--list", action="store_true", help="list the scenarios and their expected behaviour")
    a = ap.parse_args(argv)
    if a.list:
        for n, s in SCENARIOS.items():
            print(f"{n:32s} expect {s['expect']['kind']:10s} {s['what']}")
        return 0
    names = list(SCENARIOS) if a.scenario == "all" else [a.scenario]
    for n in names:
        print(generate(os.path.join(a.out, f"aeb_{n}"), n, images=a.images, debug=a.debug_fields))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Scale-profile pipeline of the synthetic generator (make_synthetic_run.py --scale <profile>).

Profiles (config/synth_profiles.toml, synth_profiles.py) set the sensor set, sizes and counts: `tiny` delegates to
the original stdlib generator; `dev`, `real`, `stress` and the `*_1v5r` variants run this pipeline (numpy):

  scene      scale_scene.make_scene: road with curves / intersection turns, traffic, parked cars, pedestrians,
             cyclists, moving ignore regions, buildings / trees / poles / signs / curbs / guard rails
  model      make_synthetic_run.simulate_sequence with the profile's slot layout (gt 896+256, online_1v5r 32|256|192),
             cameras at native resolution (TV deformed cylinder + FC1 cylinder); or model = "none" (GT + sensors)
  sensors    synth_np: ray-cast lidar (~370k points), accumulated gen5 / gen7 radar, camera images (PNG)

Streaming with bounded memory: a sequence is simulated frame by frame (the model keeps only the previous frame's
memory); every frame is written as soon as its sensors are computed. Parallel modes: `frames` (the model runs in
the main process, frames go to a worker pool with at most 2 x workers frames in flight) and `sequences` (one whole
sequence per worker). Each frame's random streams are seeded by (seed, sequence, frame), so the output is
byte-identical for any worker count or mode.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import deque
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(WS, "backend"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_synthetic_run as msr  # noqa: E402
import numpy as np  # noqa: E402  (the scale pipeline needs numpy; legacy profiles never import this module)
import scale_scene  # noqa: E402
import synth_np  # noqa: E402
from gtdebug_backend.geometry import camera_rotation, make_projector, wrap_angle  # noqa: E402
from gtdebug_backend.writer import encode_tensor, write_json, write_tensor_bundle  # noqa: E402

GEN_VERSION = "tools/synth/scale_synth.py 1.0.0"
RUNTIME_KEYS = ("workers", "parallel", "memory_per_worker_mb")
STATIC_WINDOW = 320.0   # statics within this arc-length window of the ego are considered per frame

# Nominal camera set (generic vehicle geometry, nominal intrinsics; not a calibration). TV: deformed cylinder,
# ~192 deg horizontal FOV, cut angle 20 deg; FC1: cylinder ~112 deg.
GT5: list[dict[str, Any]] = [
    {"id": "tv_front", "model": "deformed_cylinder", "size": (1536, 1536), "f": 460.0, "v0": 0.4, "cut": 20.0,
     "yaw": 0.0, "pitch": 0.0, "t": [3.8, 0.0, 0.65], "stride": 16},
    {"id": "tv_left", "model": "deformed_cylinder", "size": (1536, 1536), "f": 460.0, "v0": 0.4, "cut": 20.0,
     "yaw": math.pi / 2, "pitch": 0.0, "t": [2.1, 1.0, 1.0], "stride": 16},
    {"id": "tv_right", "model": "deformed_cylinder", "size": (1536, 1536), "f": 460.0, "v0": 0.4, "cut": 20.0,
     "yaw": -math.pi / 2, "pitch": 0.0, "t": [2.1, -1.0, 1.0], "stride": 16},
    {"id": "tv_rear", "model": "deformed_cylinder", "size": (1536, 1536), "f": 460.0, "v0": 0.4, "cut": 20.0,
     "yaw": math.pi, "pitch": 0.0, "t": [-1.0, 0.0, 0.95], "stride": 16},
    {"id": "fc1", "model": "cylindrical", "size": (2304, 1280), "f": 1180.0, "v0": 0.75, "cut": 0.0,
     "yaw": 0.0, "pitch": 0.0, "t": [2.0, 0.0, 1.25], "stride": 8},
]
STATIC_COLORS = {11: (150, 140, 128), 15: (55, 115, 50), 12: (120, 120, 120), 10: (235, 235, 240), 2: (165, 165, 160)}


# ---------------------------------------------------------------- setup

def build_cameras(cfg: dict) -> tuple[list[dict], list[dict]]:
    """(frame-JSON cameras with model, spec dicts for simulate_sequence) of the profile's camera set."""
    cset = cfg["cameras"]["set"]
    if cset == "legacy":
        specs = [dict(c) for c in msr.CAMERAS]
        cams = msr.build_cameras({"camera_specs": specs})
        for c in cams:
            c["model"] = "cylindrical"
        return cams, specs
    # 1v5r: FC1 only, stride-32 map (40 x 72 at 1280 x 2304, docs/online_1v5r/03_module_reference.md)
    base = GT5 if cset == "gt5" else [dict(next(c for c in GT5 if c["id"] == "fc1"), stride=32)]
    k = float(cfg["cameras"]["scale"])
    cams, specs = [], []
    for c in base:
        W, H = max(16, round(c["size"][0] * k)), max(16, round(c["size"][1] * k))
        f = c["f"] * W / c["size"][0]
        intr: dict[str, float] = {"fu": f, "fv": f, "u0": W / 2.0, "v0": c["v0"] * H}
        if c["cut"]:
            intr["cut_angle"] = math.radians(c["cut"])
        cams.append({"id": c["id"], "model": c["model"], "image_size": [W, H], "intrinsics": intr,
                     "R": [[round(v, 9) for v in row] for row in camera_rotation(c["yaw"], c["pitch"])],
                     "t": list(c["t"])})
        specs.append({"id": c["id"], "yaw": c["yaw"], "t": list(c["t"]), "stride": c["stride"]})
    return cams, specs


def sim_profile(cfg: dict, specs: list[dict]) -> dict:
    base = msr.PROFILES["gt" if cfg["model"] == "none" else cfg["model"]]
    return dict(base, camera_specs=specs, dt=float(cfg["dt"]))


def estimate_frame(cfg: dict, cams: list[dict]) -> dict[str, float]:
    """Expected bytes per frame (for the memory estimate and the report)."""
    lid = cfg["lidar"]
    lp = min(int(lid["points"]) or 100000, int(lid["max_points"]) or 10**9) if (lid["enabled"] and cfg["sensors"]) else 0
    lbytes = lp * (4 * len(lid["fields"]) + 1)
    gens = cfg["radar"]["generations"]
    rp = 0
    if cfg["radar"]["enabled"] and cfg["sensors"]:
        share = 5 / 9 if cfg["radar"]["devices"] == "5r" else 1.0
        rp = sum(min(float(cfg["radar"]["points"][g]) * share, cfg["radar"]["max_points"] or 1e12) for g in gens) / len(gens)
    rbytes = rp * (4 * len(synth_np.radar_fields(gens)) + 1)
    raw_img = sum(c["image_size"][0] * c["image_size"][1] * 3 for c in cams) if cfg["cameras"]["images"] else 0
    return {"lidar_points": lp, "radar_points": rp, "lidar_bytes": lbytes, "radar_bytes": rbytes, "raw_image_bytes": raw_img}


def memory_per_worker_mb(cfg: dict, cams: list[dict]) -> float:
    if cfg["memory_per_worker_mb"]:
        return float(cfg["memory_per_worker_mb"])
    e = estimate_frame(cfg, cams)
    rays = e["lidar_points"] / 0.75
    return 220.0 + rays * 8 * 12 / 1e6 + e["raw_image_bytes"] * 4 / 1e6 + e["radar_points"] * 8 * 40 / 1e6


def available_ram_mb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MS()
            st.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return st.ullAvailPhys / 2**20
            return None
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, AttributeError):
        return None
    return None


def resolve_workers(cfg: dict, cams: list[dict], requested: int | None) -> tuple[int, str]:
    """Worker count: explicit (--workers / workers key) or os.cpu_count() - 1 capped by free RAM."""
    if requested is not None and requested > 0:
        return requested, "requested"
    if cfg["workers"]:
        return int(cfg["workers"]), "profile"
    cpu = max(1, (os.cpu_count() or 2) - 1)
    per = memory_per_worker_mb(cfg, cams)
    avail = available_ram_mb()
    if avail is None:
        return cpu, f"cpu_count-1 = {cpu} (free RAM unknown)"
    cap = max(1, int(0.7 * avail / per))
    return min(cpu, cap), f"min(cpu_count-1 = {cpu}, 0.7 x {avail:.0f} MB free / {per:.0f} MB per worker = {cap})"


# ---------------------------------------------------------------- worker state

_W: dict[str, Any] = {}


def _init(state: dict) -> None:
    _W.clear()
    _W.update(state)
    _W["scene_key"] = None


def _scene(seq_idx: int) -> dict:
    """Scene + numpy static arrays of a sequence (only the latest sequence is cached: bounded memory)."""
    if _W.get("scene_key") != seq_idx:
        cfg = _W["cfg"]
        sc = scale_scene.make_scene(cfg, _W["seed"], seq_idx, cfg["frames"], float(cfg["dt"]))
        p = sc["path"]
        _W["scene"] = sc
        _W["statics_np"] = synth_np.obb_arrays(sc["statics"])
        _W["path_np"] = {"s0": p.s0, "ds": scale_scene.DS, "x": np.asarray(p.xs), "y": np.asarray(p.ys),
                         "h": np.unwrap(np.asarray(p.hs))}
        _W["scene_key"] = seq_idx
    return _W["scene"]


def frame_gt(scene: dict, t: int, pose: tuple) -> list[dict]:
    """GT boxes of frame t in the ego frame (same rules as simulate_sequence: BEV range, ignore regions last)."""
    gts, ign = [], []
    for objs, out in ((scene["objects"], gts), (scene["ignores"], ign)):
        for o in objs:
            st = o.states.get(t)
            if st is None:
                continue
            x, y = msr.world_to_ego(pose, st[0], st[1])
            if not msr.in_range(x, y):
                continue
            vx, vy = msr.rot_to_ego(pose, st[2], st[3])
            out.append({"track_id": -1 if o.ignore else o.id, "cls": 0 if o.ignore else o.cls,
                        "center": [x, y, o.size[2] / 2.0], "size": list(o.size), "yaw": wrap_angle(st[4] - pose[2]),
                        "velocity": [vx, vy], "ignore": o.ignore, "manual": o.manual})
    gts.sort(key=lambda g: g["track_id"])
    all_gt = gts + ign
    for i, g in enumerate(all_gt):
        g["id"] = i
    return all_gt


def gt_json(all_gt: list[dict]) -> list[dict]:
    r3, r4 = msr.r3, msr.r4
    return [{"id": g["id"], "track_id": g["track_id"], "cls": g["cls"], "center": [r3(v) for v in g["center"]],
             "size": [r3(v) for v in g["size"]], "yaw": r4(g["yaw"]),
             "velocity": [r3(g["velocity"][0]), r3(g["velocity"][1])], "ignore": g["ignore"],
             "manual": g["manual"]} for g in all_gt]


def _render(cam: dict, spec: dict, obbs: dict, gts: list[dict], ci: int, seq_idx: int, t: int) -> Any:
    key = f"bg:{cam['id']}"
    if key not in _W:
        _W[key] = synth_np.background(cam, spec, make_projector(cam))[0]
    base = _W[key]
    draw = []
    st = synth_np.select(obbs, (obbs["gt"] < 0) & (obbs["kind"] != synth_np.KIND_CODE["curb"])
                         & (obbs["kind"] != synth_np.KIND_CODE["ego"]))
    d = np.hypot(st["cx"] - cam["t"][0], st["cy"] - cam["t"][1])
    st = synth_np.select(st, d < 200.0)
    corners = synth_np.box_corners(st["cx"], st["cy"], st["l"], st["w"], st["yaw"], st["z0"], st["z1"])
    rng_st = np.hypot(st["cx"], st["cy"])
    for u0, v0, u1, v1, i in synth_np.rects_for(cam, corners):
        col = STATIC_COLORS.get(int(st["tag"][i]), (130, 130, 130))
        if int(st["tag"][i]) == 11:
            j = int(st["refl"][i]) % 7 - 3
            col = (col[0] + 6 * j, col[1] + 5 * j, col[2] + 4 * j)
        draw.append((float(rng_st[i]), u0, v0, u1, v1, col))
    if gts:
        ga = synth_np.gt_obbs(gts)
        gc = synth_np.box_corners(ga["cx"], ga["cy"], ga["l"], ga["w"], ga["yaw"], ga["z0"], ga["z1"])
        for u0, v0, u1, v1, i in synth_np.rects_for(cam, gc):
            g = gts[i]
            draw.append((math.hypot(g["center"][0], g["center"][1]), u0, v0, u1, v1, msr.CLS_COLOR[g["cls"]]))
    draw.sort(key=lambda r: -r[0])
    rects = []
    for r, u0, v0, u1, v1, col in draw:
        shade = min(max(1.0 - r / 220.0, 0.45), 1.0)
        rects.append((u0, v0, u1, v1, tuple(int(c * shade) for c in col), tuple(int(c * shade * 0.5) for c in col)))
    img = synth_np.draw_rects(base, rects)
    amp = int(_W["cfg"]["cameras"]["noise"])
    if amp:
        rng = np.random.default_rng([_W["seed"], seq_idx, t, 3, ci])
        img = np.clip(img.astype(np.int16) + rng.integers(-amp, amp + 1, img.shape), 0, 255).astype(np.uint8)
    return img


def do_frame(job: dict) -> dict:
    """Sensors + images of one frame; writes images, frame JSON and tensor bundle. Returns statistics."""
    t0 = time.perf_counter()
    cfg = _W["cfg"]
    seed, out_dir = _W["seed"], _W["out_dir"]
    seq_idx, seq_id, t = job["seq_idx"], job["seq_id"], job["t"]
    scene = _scene(seq_idx)
    pose = scene["poses"][t]
    s_ego = scene["ego_s"][t]
    yaw_rate = scene["yaw_rates"][t]
    gts = job["gts"]
    frame = job["frame"]
    fid = f"{t:06d}"
    stats: dict[str, Any] = {"seq_idx": seq_idx, "t": t, "bytes": {}, "points": {}, "time": {}}
    tensors = list(job["tensors"])
    sens_tensors = []
    statics = synth_np.statics_to_ego(_W["statics_np"], pose, s_ego, STATIC_WINDOW)
    obbs = synth_np.concat_obbs([statics, synth_np.gt_obbs(gts), synth_np.ego_obb()])
    if cfg["sensors"]:
        lid = cfg["lidar"]
        if lid["enabled"]:
            ta = time.perf_counter()
            rng = np.random.default_rng([seed, seq_idx, t, 1])
            tans = np.tan(np.radians(synth_np.ring_elevations(lid["rings"])))
            ncol = synth_np.columns_for(int(lid["points"]), len(tans), float(lid["azimuth_step_deg"]),
                                        float(lid["return_rate"]))
            lanes = synth_np.lane_raster(_W["path_np"], scene["marks"], s_ego, pose)
            pts, tags = synth_np.lidar_frame(lid, obbs, rng, lanes, ncol, tans, float(lid["time_offset_ms"]) / 1000.0)
            sens_tensors.append(("s0.lidar.points", "f32", [len(pts), pts.shape[1]], pts.tobytes()))
            if lid["tags"]:
                sens_tensors.append(("synthetic.s0.lidar.points.tag", "u8", [len(tags)], tags.tobytes()))
            stats["points"]["lidar"] = len(pts)
            stats["time"]["lidar"] = time.perf_counter() - ta
        rad = cfg["radar"]
        if rad["enabled"]:
            ta = time.perf_counter()
            gen = rad["generations"][seq_idx % len(rad["generations"])]
            rng = np.random.default_rng([seed, seq_idx, t, 2])
            fields = synth_np.radar_fields(rad["generations"])
            pts, tags = synth_np.radar_frame(rad, gen, obbs, gts, pose[3], yaw_rate, rng, fields,
                                             seed * 1000 + seq_idx)
            sens_tensors.append(("s0.radar.points", "f32", [len(pts), len(fields)], pts.tobytes()))
            if rad["tags"]:
                sens_tensors.append(("synthetic.s0.radar.points.tag", "u8", [len(tags)], tags.tobytes()))
            stats["points"]["radar"] = len(pts)
            stats["time"]["radar"] = time.perf_counter() - ta
            frame["synthetic_radar_generation"] = gen
        frame["ego_motion"] = {"velocity": [msr.r3(pose[3]), 0.0], "yaw_rate": msr.r4(yaw_rate), "source": "synthetic"}
        frame["sensor_stats"] = {"points": dict(stats["points"])}
    ta = time.perf_counter()
    cams, specs = _W["cams"], _W["specs"]
    img_bytes = 0
    for ci, cam in enumerate(cams):
        cj = frame["cameras"][ci]
        cj["model"] = cam["model"]
        if not cfg["cameras"]["images"]:
            continue
        img = _render(cam, specs[ci], obbs, gts, ci, seq_idx, t)
        png = synth_np.encode_png(img, int(cfg["cameras"]["png_level"]), cfg["cameras"]["png_filter"])
        rel = f"images/{seq_id}/{fid}/{cam['id']}.png"
        path = os.path.join(out_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(png)
        cj["image"] = rel
        img_bytes += len(png)
    stats["time"]["images"] = time.perf_counter() - ta
    stats["bytes"]["images"] = img_bytes
    ta = time.perf_counter()
    write_json(os.path.join(out_dir, "frames", seq_id, fid + ".json"), frame)
    idx = write_tensor_bundle(os.path.join(out_dir, "tensors", seq_id, fid + ".bin"),
                              os.path.join(out_dir, "tensors", seq_id, fid + ".idx.json"), tensors + sens_tensors)
    stats["bytes"]["tensors"] = sum(v["nbytes"] for v in idx["tensors"].values())
    stats["bytes"]["lidar"] = idx["tensors"].get("s0.lidar.points", {}).get("nbytes", 0)
    stats["bytes"]["radar"] = idx["tensors"].get("s0.radar.points", {}).get("nbytes", 0)
    stats["time"]["write"] = time.perf_counter() - ta
    stats["time"]["total"] = time.perf_counter() - t0
    return stats


def _encode(tensors: list) -> list:
    return [(n, d, list(s), encode_tensor(d, v)) for n, d, s, v in tensors]


def run_sequence(seq_idx: int, submit) -> list[dict]:
    """Simulate one sequence; ``submit(job)`` handles each frame (inline or pool). Returns frames_meta."""
    cfg, seed = _W["cfg"], _W["seed"]
    seq_id = f"seq_{seq_idx + 1:04d}"
    scene = _scene(seq_idx)
    n = cfg["frames"]
    cams_sim = [dict(c) for c in _W["cams"]]
    for c in cams_sim:
        c.pop("model", None)
        c["_proj"] = make_projector(c)

    def sink(out_dir, seq_id_, fid, frame, tensors, images_out, ctx):
        submit({"seq_idx": seq_idx, "seq_id": seq_id_, "t": ctx["t"], "frame": frame, "tensors": _encode(tensors),
                "gts": ctx["gts"]})

    if cfg["model"] != "none":
        prof = sim_profile(cfg, _W["specs"])
        refs = msr.learned_refs(seed, prof["grid"])
        return msr.simulate_sequence(seed, cfg["variant"], seq_idx, seq_id, n, scene, cams_sim, refs, _W["out_dir"],
                                     False, prof, sensors=False, no_gt=cfg["no_gt"], sink=sink)
    dt = float(cfg["dt"])
    meta = []
    for t in range(n):
        pose = scene["poses"][t]
        all_gt = frame_gt(scene, t, pose)
        frame = {"seq_id": seq_id, "index": t, "timestamp_ns": seq_idx * 10**11 + t * round(dt * 1e9),
                 "ego_pose": [[round(v, 6) for v in row] for row in msr.pose_matrix(pose[0], pose[1], pose[2])],
                 "cameras": [{"id": c["id"], "image": None, "image_size": c["image_size"], "intrinsics": c["intrinsics"],
                              "R": c["R"], "t": c["t"]} for c in _W["cams"]],
                 "gt": [] if cfg["no_gt"] else gt_json(all_gt), "detections": [], "memory_selected_slots": None,
                 "tensors": f"tensors/{seq_id}/{t:06d}.bin", "dn": None}
        submit({"seq_idx": seq_idx, "seq_id": seq_id, "t": t, "frame": frame, "tensors": [], "gts": all_gt})
        meta.append({"index": t, "timestamp_ns": frame["timestamp_ns"]})
    return meta


def _seq_worker(seq_idx: int) -> tuple[int, list[dict], list[dict]]:
    stats: list[dict] = []
    meta = run_sequence(seq_idx, lambda job: stats.append(do_frame(job)))
    return seq_idx, meta, stats


# ---------------------------------------------------------------- manifest

def build_manifest(cfg: dict, run_id: str, seed: int, created: str, seqs: list, cams: list[dict],
                   specs: list[dict]) -> dict:
    model = cfg["model"]
    m = msr.build_manifest(run_id, seed, cfg["variant"], seqs, created, cams, "gt" if model == "none" else model,
                           sensors=False, no_gt=cfg["no_gt"])
    md = m["model"]
    md["classes"] = list(cfg["classes"])
    md["cameras"] = [{"id": c["id"], "model": c["model"], "image_size": c["image_size"]} for c in cams]
    fms = [f for f in md["feature_maps"] if f["kind"] != "camera"]
    md["feature_maps"] = [{"id": f"{s['id']}_s{s['stride']}", "sensor": s["id"], "kind": "camera", "stride": s["stride"],
                           "fm_shape": [-(-c["image_size"][1] // s["stride"]), -(-c["image_size"][0] // s["stride"])]}
                          for c, s in zip(cams, specs, strict=True)] + fms
    if model == "none":   # sensors + GT only (like a no-model capture / the loomy_direct export)
        md.update({"num_learned_queries": 1, "num_memory_tokens": 0, "num_layers": 1, "embed_dim": 0,
                   "feature_maps": [], "head_type": "none", "task_id": "sensor_export"})
        for k in ("slot_groups", "capabilities", "attn_topk", "max_detections"):
            md.pop(k, None)
        md["notes"] = []
        m["source"]["capture_level"] = "sensors"
        m["source"]["task_id"] = "sensor_export"
    if cfg["sensors"]:
        m["schema_version"] = msr.SENSOR_SCHEMA_VERSION
        md["sensors"] = sensor_specs(cfg, cams)
    m["source"]["capture_code_version"] = GEN_VERSION
    # runtime-only keys (parallelism) do not change the data, so they stay out of the manifest (byte-identical runs)
    over = [o for o in cfg["overrides"] if o.split("=", 1)[0].strip() not in RUNTIME_KEYS]
    m["source"]["notes"] += f"; scale profile '{cfg['name']}' ({cfg['description']})" + (f", overrides {over}" if over else "")
    public = {k: v for k, v in cfg.items() if k not in RUNTIME_KEYS}
    public["overrides"] = over
    m["synthetic"].update({"scale": cfg["name"], "scale_config": public, "point_tags": dict(synth_np.POINT_TAGS),
                           "sensors": bool(cfg["sensors"])})
    return m


def sensor_specs(cfg: dict, cams: list[dict]) -> list[dict]:
    out = []
    lid = cfg["lidar"]
    if lid["enabled"]:
        units = {"x": ("m", "vehicle frame"), "y": ("m", "vehicle frame"), "z": ("m", "vehicle frame"),
                 "intensity": ("0..255", "integer reflectivity (uint32 in the PCD)"),
                 "delta_t": ("s", "NaN as the GT loader delivers it (F-58)" if lid["delta_t"] == "nan"
                             else "rolling-scan point time relative to the frame"),
                 "point_time_offset": ("s", "point time minus the frame time (one value per motion-compensated scan)")}
        rings = synth_np.ring_elevations(lid["rings"])
        ncol = synth_np.columns_for(int(lid["points"]), len(rings), float(lid["azimuth_step_deg"]),
                                    float(lid["return_rate"]))
        out.append({"id": "lidar", "kind": "lidar", "frame": "vehicle",
                    "fields": [{"name": f, "unit": units[f][0], "description": units[f][1]} for f in lid["fields"]],
                    "tensor": "s0.lidar.points", "mount": list(lid["mount"]),
                    "resolution": {"azimuth_deg": round(360.0 / ncol, 5),
                                   "elevation_deg": round(float(np.median(np.diff(rings))), 4)},
                    "notes": f"synthetic spinning lidar, {len(rings)} rings ({lid['rings']}), {ncol} columns, "
                             "motion-compensated (one scan instant)"})
    rad = cfg["radar"]
    if rad["enabled"]:
        fields = synth_np.radar_fields(rad["generations"])
        devs = []
        for gen in rad["generations"]:
            for role, did, mount, yaw, fov, rng_, _ in synth_np.radar_devices(gen, rad["devices"]):
                devs.append({"role": role, "id": f"{did}_{role}", "mount": list(mount), "yaw_deg": yaw, "fov_deg": fov,
                             "max_range_m": rng_, "generation": gen})
        out.append({"id": "radar", "kind": "radar", "frame": "vehicle", "tensor": "s0.radar.points",
                    "fields": [{"name": f, "unit": synth_np.FIELD_UNITS[f][0], "description": synth_np.FIELD_UNITS[f][1]}
                               for f in fields],
                    "devices": devs,
                    "notes": f"synthetic radar {'/'.join(rad['generations'])} (generation per sequence: "
                             "frame.synthetic_radar_generation); all devices accumulated in one cloud, loader cap "
                             f"{rad['max_points']}; gen5 rows have NaN in the gen7-only fields"})
    out += [{"id": c["id"], "kind": "camera", "frame": "vehicle", "camera_id": c["id"], "fields": []} for c in cams]
    return out


# ---------------------------------------------------------------- driver

def generate_scaled(out_dir: str, cfg: dict, seed: int = 7, run_id: str | None = None,
                    created: str = "2026-01-01T00:00:00Z", workers: int | None = None, quiet: bool = False) -> dict:
    """Write a run for a non-legacy scale profile. Returns a summary (timings, sizes) for the report."""
    if cfg["format"] == "loomy":
        raise SystemExit("--format loomy is not implemented yet (see features/synthetic_runs.md)")
    out_dir = os.path.abspath(out_dir)
    mpath = os.path.join(out_dir, "manifest.json")
    if os.path.isfile(mpath):
        with open(mpath, encoding="utf-8") as f:
            old = json.load(f)
        if (old.get("source") or {}).get("kind") != "synthetic":
            raise SystemExit(f"refusing to overwrite non-synthetic run at {out_dir}")
        shutil.rmtree(out_dir)
    elif os.path.isdir(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"{out_dir} exists and is not a synthetic run")
    os.makedirs(out_dir, exist_ok=True)
    run_id = run_id or os.path.basename(out_dir)
    cams, specs = build_cameras(cfg)
    nw, why = resolve_workers(cfg, cams, workers)
    mode = cfg["parallel"]
    if mode == "auto":
        mode = "sequences" if (cfg["sequences"] >= nw and cfg["model"] != "none" and nw > 1) else "frames"
    state = {"cfg": cfg, "seed": seed, "out_dir": out_dir, "cams": cams, "specs": specs}
    _init(state)
    t_start = time.perf_counter()
    metas: dict[int, list] = {}
    stats: list[dict] = []
    if not quiet:
        print(f"  {run_id}: scale '{cfg['name']}', {cfg['sequences']} x {cfg['frames']} frames, model {cfg['model']}, "
              f"workers {nw} ({why}), mode {mode if nw > 1 else 'inline'}", flush=True)

    def progress():
        if not quiet and stats and len(stats) % 10 == 0:
            el = time.perf_counter() - t_start
            print(f"    {len(stats)} frames, {len(stats) / el:.2f} frames/s", flush=True)

    if nw <= 1:
        for s in range(cfg["sequences"]):
            def add(job):
                stats.append(do_frame(job))
                progress()
            metas[s] = run_sequence(s, add)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(nw, initializer=_init, initargs=(state,)) as pool:
            if mode == "sequences":
                for s, meta, st in pool.imap_unordered(_seq_worker, range(cfg["sequences"])):
                    metas[s] = meta
                    stats.extend(st)
                    progress()
            else:
                pending: deque = deque()

                def submit(job):
                    pending.append(pool.apply_async(do_frame, (job,)))
                    while len(pending) >= 2 * nw:
                        stats.append(pending.popleft().get())
                        progress()

                for s in range(cfg["sequences"]):
                    metas[s] = run_sequence(s, submit)
                while pending:
                    stats.append(pending.popleft().get())
    seqs = [{"id": f"seq_{s + 1:04d}", "name": f"synthetic sequence {s + 1} ({scale_scene_kind(cfg, s)})",
             "frames": metas[s]} for s in range(cfg["sequences"])]
    write_json(mpath, build_manifest(cfg, run_id, seed, created, seqs, cams, specs), indent=1)
    wall = time.perf_counter() - t_start
    total = dir_size(out_dir)
    nf = len(stats)
    summ = {"run": run_id, "profile": cfg["name"], "frames": nf, "workers": nw, "mode": mode, "wall_s": round(wall, 2),
            "frames_per_s": round(nf / wall, 3) if wall else None, "bytes": total,
            "mb_per_s": round(total / 2**20 / wall, 2) if wall else None,
            "mb_per_frame": round(total / 2**20 / max(nf, 1), 2),
            "lidar_points_mean": mean([s["points"].get("lidar", 0) for s in stats]),
            "radar_points_mean": mean([s["points"].get("radar", 0) for s in stats]),
            "image_bytes_per_frame": mean([s["bytes"].get("images", 0) for s in stats]),
            "worker_time_per_frame_s": {k: round(mean([s["time"].get(k, 0.0) for s in stats]), 3)
                                        for k in ("lidar", "radar", "images", "write", "total")},
            "memory_per_worker_mb_estimate": round(memory_per_worker_mb(cfg, cams))}
    if not quiet:
        print(f"wrote {out_dir}: {nf} frames in {wall:.1f} s ({summ['frames_per_s']} frames/s, "
              f"{summ['mb_per_s']} MB/s, {summ['mb_per_frame']} MB/frame)", flush=True)
    return summ


def scale_scene_kind(cfg: dict, s: int) -> str:
    kinds = cfg["scene"]["kinds"]
    return kinds[s % len(kinds)]


def mean(xs: list) -> float:
    return round(sum(xs) / len(xs), 1) if xs else 0.0


def dir_size(path: str) -> int:
    tot = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            tot += os.path.getsize(os.path.join(root, f))
    return tot

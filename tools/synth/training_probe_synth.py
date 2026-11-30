"""Synthetic training run with probe bundles (W27 Training timeline), deterministic, stdlib only.

    py -3.13 -I -B tools\\synth\\training_probe_synth.py                       # -> artifacts/runs + artifacts/training
    py -3.13 -I -B tools\\synth\\training_probe_synth.py --run-id my_probe --seed 3 --out <runs dir>

Writes, exactly as the training probe (``adapters/capture/gtdebug_capture/probe``) lays them out:

- ``<out>/<run_id>__s<step:09d>/``: 15 probe bundles (steps 1000 ... 15000) written with the probe's own
  ``TrainingBundleWriter`` (``manifest.training``), standard-level tensors, ``q.layer.contrib`` on the first 5 probe
  frames (the explain subset). Probe set: 2 sequences x 12 frames (frames 4-15; 0-3 are warm-up, not written).
- ``<out>/_trainprobe/<run_id>/index.json`` (+ 3 training-batch snapshots under ``batch/``).
- ``<training-out>/<run_id>/``: a matching synthetic Lightning log (``make_synthetic_training_log`` scenario
  ``gt_reference`` with 3 epochs x 5000 steps), so the Training & Loss curves share the probe step axis.

The simulated model visibly learns (illustrative numbers, not the real model): recall rises and background FPs fall
with ``p(step) = 1 - exp(-step / 3500)``; boxes tighten; memory slots carry more TPs; the per-sensor contribution share
of TP slots moves from camera (~0.6) to lidar (~0.7). Planted (``manifest.synthetic.planted``):
  late_learned   one object in seq_0001 missed (below threshold) until step 9000, then detected
  never_learned  one object in seq_0002 never above threshold
  flicker        one object in seq_0001 detected only at every other probe step from step 4000
  fp_mid         a ghost FP (car) at a fixed world point in seq_0002, frames 6-13, present at steps 6000-10000 only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(WS, "adapters", "capture")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_synthetic_run as MS  # noqa: E402  (helpers only: scene, poses, cameras; never edited)
import make_synthetic_training_log as TL  # noqa: E402
from gtdebug_capture.probe.index import INDEX_DIR, bundle_name, parse_bundle_name  # noqa: E402
from gtdebug_capture.probe.writer import TrainingBundleWriter, training_block  # noqa: E402
from gtdebug_capture.profiles import slot_groups, slot_type_codes  # noqa: E402

GEN_VERSION = "tools/synth/training_probe_synth.py 1.0.0"
RUN_ID = "synthetic_train_probe"
STEPS = list(range(1000, 15001, 1000))
EPOCH_LENGTH = 5000
NL, NM, L = 300, 60, 4
N = NL + NM
SEQS = 2
WARMUP = 4
N_FRAMES = 16                      # frames 0-3 warm-up, 4-15 probe
EXPLAIN_FRAMES = 5                 # the first 5 probe frames (seq_0001 frames 4-8)
CLASSES = MS.CLASSES
MAPS = ([(f"{c['id']}_s16", c["id"], "camera") for c in MS.prof_cameras(None)]
        + [("lidar_s4", "lidar", "bev"), ("lidar_s32", "lidar", "bev")])
LATE_STEP = 9000
FP_STEPS = (6000, 10000)
FP_FRAMES = (6, 13)
SCORE_THR = 0.3


def progress(step: int) -> float:
    return 1.0 - math.exp(-step / 3500.0)


def r3(x: float) -> float:
    return round(float(x), 3)


def _rng(*key: object) -> random.Random:
    return random.Random(":".join(str(k) for k in key))


def poisson(rng: random.Random, lam: float) -> int:
    k, p, lim = 0, 1.0, math.exp(-lam)
    while True:
        p *= rng.random()
        if p <= lim:
            return k
        k += 1


# ------------------------------------------------------------------------------------------------ scene
def visible_gt(scene: dict, t: int) -> list[dict]:
    pose = scene["poses"][t]
    out = []
    for o in scene["objects"]:
        st = o.states.get(t)
        if st is None:
            continue
        x, y = MS.world_to_ego(pose, st[0], st[1])
        if not MS.in_range(x, y) or math.hypot(x, y) > 110:
            continue
        vx, vy = MS.rot_to_ego(pose, st[2], st[3])
        out.append({"id": o.id, "track_id": o.id, "cls": o.cls, "center": [r3(x), r3(y), r3(o.size[2] / 2)],
                    "size": [r3(s) for s in o.size], "yaw": r3(st[4] - pose[2]), "velocity": [r3(vx), r3(vy)],
                    "ignore": False, "manual": bool(o.manual)})
    return out


def pick_planted(scenes: list[dict], seed: int) -> dict:
    """Objects visible on (almost) every probe frame: one late-learned and one flicker in seq_0001, one never-learned
    in seq_0002; the ghost FP point in world coordinates of seq_0002."""
    def steady(scene):
        cnt: dict[int, int] = {}
        for t in range(WARMUP, N_FRAMES):
            for g in visible_gt(scene, t):
                if math.hypot(*g["center"][:2]) < 70:
                    cnt[g["id"]] = cnt.get(g["id"], 0) + 1
        return sorted(i for i, c in cnt.items() if c >= N_FRAMES - WARMUP - 1)

    s0, s1 = steady(scenes[0]), steady(scenes[1])
    if len(s0) < 2 or not s1:
        raise SystemExit(f"seed {seed}: not enough steadily visible objects to plant the scenario; try another seed")
    pose = scenes[1]["poses"][(FP_FRAMES[0] + FP_FRAMES[1]) // 2]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    ex, ey = 28.0, -17.5
    world = (pose[0] + c * ex - s * ey, pose[1] + s * ex + c * ey)
    return {"late_learned": {"seq_id": "seq_0001", "gt_id": s0[0], "learned_step": LATE_STEP},
            "flicker": {"seq_id": "seq_0001", "gt_id": s0[1], "from_step": 4000},
            "never_learned": {"seq_id": "seq_0002", "gt_id": s1[-1]},
            "fp_mid": {"seq_id": "seq_0002", "cls": 0, "world_xy": [r3(world[0]), r3(world[1])],
                       "frames": list(FP_FRAMES), "steps": list(FP_STEPS)}}


def difficulty(g: dict, seed: int) -> float:
    rng = _rng("diff", seed, g["id"])
    dist = math.hypot(*g["center"][:2])
    pen = {0: 0.0, 1: 0.05, 2: 0.15, 3: 0.1}[g["cls"]]
    return min(0.95, max(0.05, 0.1 + 0.45 * dist / 100.0 + pen + rng.uniform(-0.15, 0.15)))


# ------------------------------------------------------------------------------------------------ one frame
def simulate_frame(seed: int, step: int, seq_id: str, t: int, scene: dict, planted: dict, refs: list) -> tuple:
    p = progress(step)
    pose = scene["poses"][t]
    gts = visible_gt(scene, t)
    rng = _rng("frame", seed, step, seq_id, t)
    dets: list[dict] = []
    used: set[int] = set()
    mem_free = list(range(NL, N))
    rng.shuffle(mem_free)

    def slot(memory: bool, x: float, y: float) -> int:
        if memory and mem_free:
            s = mem_free.pop()
        else:
            best = min((k for k in range(NL) if k not in used),
                       key=lambda k: (refs[k][0] - x) ** 2 + (refs[k][1] - y) ** 2)
            s = best
        used.add(s)
        return s

    def add(cls, score, cx, cy, cz, size, yaw, memory, track=-1, kind="tp"):
        dets.append({"id": len(dets), "query": slot(memory, cx, cy), "cls": int(cls), "score": round(score, 4),
                     "center": [r3(cx), r3(cy), r3(cz)], "size": [r3(v) for v in size], "yaw": r3(yaw),
                     "velocity": [0.0, 0.0], "track_id": int(track), "_kind": kind})

    pl_late, pl_flick, pl_never = planted["late_learned"], planted["flicker"], planted["never_learned"]
    for g in gts:
        d = difficulty(g, seed)
        margin = p - d + rng.gauss(0.0, 0.04)
        gid = g["id"]
        if seq_id == pl_late["seq_id"] and gid == pl_late["gt_id"]:
            margin = 0.25 + 0.1 * p if step >= LATE_STEP else -0.08
        elif seq_id == pl_flick["seq_id"] and gid == pl_flick["gt_id"]:
            margin = (0.2 if (step // 1000) % 2 else -0.1) if step >= pl_flick["from_step"] else p - 0.5
        elif seq_id == pl_never["seq_id"] and gid == pl_never["gt_id"]:
            margin = -0.12
        sig = 0.12 + 1.3 * (1.0 - p)
        cx, cy = g["center"][0] + rng.gauss(0, sig), g["center"][1] + rng.gauss(0, sig * 0.6)
        size = [s * math.exp(rng.gauss(0, 0.25 * (1 - p) + 0.03)) for s in g["size"]]
        yaw = g["yaw"] + rng.gauss(0, 0.6 * (1 - p) + 0.02)
        cls = g["cls"]
        if rng.random() < 0.25 * (1 - p) ** 2:
            cls = MS.CONFUSE[cls]
        memory = t > WARMUP and rng.random() < 0.15 + 0.5 * p
        if margin > 0:
            add(cls, min(0.98, SCORE_THR + 0.02 + 1.5 * margin), cx, cy, g["center"][2], size, yaw, memory,
                g["track_id"] if memory else -1)
        elif margin > -0.2:
            add(cls, max(0.03, SCORE_THR - 0.02 + margin), cx, cy, g["center"][2], size, yaw, False, kind="below")
    for _ in range(poisson(rng, 5.0 * (1 - p) ** 1.5 + 0.15)):  # background FPs fade with training
        x, y = rng.uniform(-40, 90), rng.uniform(-30, 30)
        c = rng.choice([0, 0, 1, 2, 3])
        add(c, SCORE_THR + rng.uniform(0.0, 0.05 + 0.45 * (1 - p)), x, y, 0.8, MS.CLS_SIZE[c], rng.uniform(-3, 3),
            False, kind="bg_fp")
    fp = planted["fp_mid"]
    if (seq_id == fp["seq_id"] and FP_FRAMES[0] <= t <= FP_FRAMES[1] and FP_STEPS[0] <= step <= FP_STEPS[1]):
        gx, gy = MS.world_to_ego(pose, *fp["world_xy"])
        peak = 1.0 - abs(step - 8000) / 4000.0
        add(0, 0.45 + 0.25 * peak + rng.uniform(-0.03, 0.03), gx + rng.gauss(0, 0.2), gy + rng.gauss(0, 0.2), 0.8,
            MS.CLS_SIZE[0], 0.0, True, kind="planted_fp")
    for _ in range(12):  # low-score clutter (BELOW)
        x, y = rng.uniform(-60, 150), rng.uniform(-40, 40)
        add(rng.choice([0, 1, 2, 3]), rng.uniform(0.02, 0.2), x, y, 0.8, MS.CLS_SIZE[0], 0.0, False, kind="clutter")
    return gts, dets, pose


def frame_tensors(dets: list[dict], refs: list, p: float, rng: random.Random, explain: bool) -> dict:
    groups = slot_groups(0, NL, NM)
    ref_pts = [[refs[k][0], refs[k][1], 0.8] for k in range(NL)] + [[0.0, 0.0, 0.8]] * NM
    by_slot = {d["query"]: d for d in dets}
    score = [[0.0] * N for _ in range(L)]
    cls_ = [[0] * N for _ in range(L)]
    center = [[[0.0, 0.0, 0.0] for _ in range(N)] for _ in range(L)]
    size = [[[1.0, 1.0, 1.0] for _ in range(N)] for _ in range(L)]
    yaw = [[0.0] * N for _ in range(L)]
    track = [-1] * N
    for s in range(N):
        d = by_slot.get(s)
        base = d["score"] if d else 0.01 + 0.05 * rng.random()
        for lay in range(L):
            f = (lay + 1) / L
            score[lay][s] = round(base * (0.55 + 0.45 * f), 4)
            cls_[lay][s] = d["cls"] if d else 0
            if d:
                center[lay][s] = [r3(ref_pts[s][0] + (d["center"][0] - ref_pts[s][0]) * f) if s < NL else d["center"][0],
                                  r3(ref_pts[s][1] + (d["center"][1] - ref_pts[s][1]) * f) if s < NL else d["center"][1],
                                  d["center"][2]]
                size[lay][s] = d["size"]
                yaw[lay][s] = d["yaw"]
            else:
                center[lay][s] = list(ref_pts[s])
        if d and s >= NL:
            ref_pts[s] = list(d["center"])
            track[s] = d["track_id"]
    t: dict = {"q.slot_type": ("u8", slot_type_codes(groups)), "q.track_id": ("i32", track),
               "q.num_misses": ("i32", [0] * N), "q.ref_point": ("f32", ref_pts), "q.layer.score": ("f32", score),
               "q.layer.cls": ("u8", cls_), "q.layer.center": ("f32", center), "q.layer.size": ("f32", size),
               "q.layer.yaw": ("f32", yaw)}
    if explain:
        cam_share = 0.72 - 0.5 * p
        bias = 0.05
        n_cam = sum(1 for m in MAPS if m[2] == "camera")
        contrib, cbias = [], []
        for _lay in range(L):
            row, rb = [], []
            for _s in range(N):
                cs = min(0.9, max(0.05, cam_share + rng.gauss(0, 0.05)))
                ls = 1.0 - bias - cs
                v = []
                for k, m in enumerate(MAPS):
                    if m[2] == "camera":
                        v.append(round(cs * (0.5 if k == 0 else 0.5 / (n_cam - 1)), 5))
                    else:
                        v.append(round(ls * (0.7 if m[0] == "lidar_s4" else 0.3), 5))
                row.append(v)
                rb.append(bias)
            contrib.append(row)
            cbias.append(rb)
        t["q.layer.contrib"] = ("f32", contrib)
        t["q.layer.contrib_bias"] = ("f32", cbias)
    return t


# ------------------------------------------------------------------------------------------------ manifest
def model_block(cams: list[dict]) -> dict:
    groups = slot_groups(0, NL, NM)
    return {"num_learned_queries": NL, "num_memory_tokens": NM, "num_layers": L, "embed_dim": 256,
            "classes": CLASSES, "bev_range": MS.BEV,
            "cameras": [{"id": c["id"], "model": "cylindrical", "image_size": c["image_size"]} for c in cams],
            "feature_maps": [{"id": i, "sensor": s, "kind": k, "stride": int(i.rsplit("_s", 1)[1])} for i, s, k in MAPS],
            "config_name": "synthetic_train_probe_gt_like", "task_id": "sparse_detection", "head_type": "sparse_fusion",
            "slot_groups": groups, "score_threshold": SCORE_THR, "score_threshold_tracking": SCORE_THR,
            "max_detections": 300,
            "capabilities": {"temporal_memory": True, "memory_size": NM, "cross_attn_weights": False,
                             "num_sampling_points": 1, "radar_queries": False, "camera_heads": False,
                             "subclasses": False, "self_attention": False, "explain_logits": False,
                             "explain_topk": False, "explain_matching": False, "explain_dn": False,
                             "explain_contrib": True, "explain_attrib": False},
            "notes": [{"id": "SYNTH-TP", "level": "info",
                       "text": "Synthetic training-probe run: a simulated model that learns over 15 probe steps; "
                               "numbers are illustrative, not the real model."}]}


def learned_refs(seed: int) -> list:
    nx, ny = 30, 10
    out = []
    for i in range(nx):
        for j in range(ny):
            out.append((MS.BEV["x"][0] + (i + 0.5) * (MS.BEV["x"][1] - MS.BEV["x"][0]) / nx,
                        MS.BEV["y"][0] + (j + 0.5) * (MS.BEV["y"][1] - MS.BEV["y"][0]) / ny))
    return out


def _clean_old(out: str, run_id: str) -> None:
    if not os.path.isdir(out):
        return
    for name in os.listdir(out):
        parsed = parse_bundle_name(name)
        if parsed is None or parsed[0] != run_id:
            continue
        mp = os.path.join(out, name, "manifest.json")
        try:
            with open(mp, encoding="utf-8") as fh:
                kind = (json.load(fh).get("source") or {}).get("kind")
        except (OSError, ValueError):
            kind = None
        if kind != "synthetic":
            raise SystemExit(f"refusing to overwrite non-synthetic bundle {name}")
        shutil.rmtree(os.path.join(out, name))
    shutil.rmtree(os.path.join(out, INDEX_DIR, run_id), ignore_errors=True)


def write_training_log(training_out: str, run_id: str, quiet: bool) -> str:
    tmp_root = os.path.join(training_out, f"_tmp_{run_id}")
    shutil.rmtree(tmp_root, ignore_errors=True)
    src = TL.generate(tmp_root, "gt_reference", epoch_length=EPOCH_LENGTH, epochs=len(STEPS) // 5, log_every=50,
                      quiet=True)
    dst = os.path.join(training_out, run_id)
    meta_p = os.path.join(dst, "training_meta.json")
    if os.path.isdir(dst):
        try:
            with open(meta_p, encoding="utf-8") as fh:
                synthetic = bool(json.load(fh).get("synthetic"))
        except (OSError, ValueError):
            synthetic = False
        if not synthetic:
            shutil.rmtree(tmp_root, ignore_errors=True)
            raise SystemExit(f"refusing to overwrite non-synthetic training log {dst}")
        shutil.rmtree(dst)
    shutil.move(src, dst)
    shutil.rmtree(tmp_root, ignore_errors=True)
    with open(meta_p, encoding="utf-8") as fh:
        meta = json.load(fh)
    meta["training_probe"] = {"training_run_id": run_id, "probe_steps": STEPS}
    meta["description"] = "synthetic GT-like log matching the synthetic training-probe run (same step axis)"
    with open(meta_p, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    if not quiet:
        print(f"training log -> {dst}")
    return dst


def write_batch_snapshot(path: str, step: int, seed: int) -> int:
    p = progress(step)
    rng = _rng("snap", seed, step)
    elems = []
    for b in range(2):
        g = 18 + b * 4
        last = rng.sample(range(N), g)
        layers = []
        for lay in range(L):
            keep = 0.35 + 0.6 * p + 0.15 * lay / (L - 1)
            row = [s if (lay == L - 1 or rng.random() < keep) else rng.randrange(N) for s in last]
            layers.append([[s, t] for t, s in enumerate(row)])
        same = [round(sum(1 for t, s in enumerate(last) if layers[lay][t][0] == s) / g, 4) for lay in range(L)]
        elems.append({"b": b, "num_gt": g, "assign": layers, "stability": {"layers": L, "same_as_last": same},
                      "matched_scores_last": [round(min(0.98, 0.1 + 0.8 * p + rng.uniform(-0.1, 0.1)), 4)
                                              for _ in range(g)]})
    rec = {"schema": "gtdebug.trainprobe_batch", "version": "1.0.0", "step": step, "epoch": step // EPOCH_LENGTH,
           "frames": [{"b": 0, "sequence": "synthetic train seq 7", "frame": 31},
                      {"b": 1, "sequence": "synthetic train seq 12", "frame": 4}],
           "losses": [{"module": "_loss_fn.sparse_detection._fusion_head_loss", "num_layers": L, "num_queries": N,
                       "batch_size": 2, "box_sizes": [e["num_gt"] for e in elems], "elements": elems,
                       "dn": {"num_dn_queries": 200, "background_id": len(CLASSES),
                              "elements": [{"b": b, "positives": 100, "background": 100} for b in range(2)]}}]}
    data = json.dumps(rec, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    return len(data)


def generate(out: str, training_out: str | None = None, run_id: str = RUN_ID, seed: int = 27,
             quiet: bool = False) -> dict:
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    _clean_old(out, run_id)
    scenes = [MS.make_scene(seed, s, N_FRAMES) for s in range(SEQS)]
    planted = pick_planted(scenes, seed)
    cams = MS.build_cameras(None)
    refs = learned_refs(seed)
    probe_frames = [(f"seq_{s + 1:04d}", t) for s in range(SEQS) for t in range(WARMUP, N_FRAMES)]
    explain_keys = set(probe_frames[:EXPLAIN_FRAMES])
    probes = []
    for step in STEPS:
        name = bundle_name(run_id, step)
        epoch = (step - 1) // EPOCH_LENGTH
        ck = f"synthetic/checkpoints/step={step}.ckpt" if step % EPOCH_LENGTH == 0 else None
        trig = "checkpoint" if ck else "every_n_steps"
        w = TrainingBundleWriter(
            os.path.join(out, name), run_id=name, schema_version="1.3.0", model=model_block(cams),
            source={"kind": "synthetic", "config_name": "synthetic_train_probe_gt_like", "task_id": "sparse_detection",
                    "profile": "synthetic:training_probe", "unsupported_tasks": [], "checkpoint": ck,
                    "capture_level": f"standard+explain[{EXPLAIN_FRAMES}]", "capture_code_version": GEN_VERSION,
                    "notes": f"synthetic training probe, seed {seed}; tensors are simulated, not model outputs"},
            training=training_block(run_id, step, epoch, checkpoint_path=ck, trigger=trig,
                                    wall_time=f"2026-11-30T{8 + step // 2000:02d}:{(step // 100) % 60:02d}:00+00:00",
                                    probe_set=[{"sequence": s, "frame": t} for s, t in probe_frames],
                                    index=f"{INDEX_DIR}/{run_id}/index.json"))
        n = 0
        for s in range(SEQS):
            seq_id = f"seq_{s + 1:04d}"
            w.begin_sequence(seq_id, name=f"synthetic sequence {s + 1}")
            for t in range(WARMUP, N_FRAMES):
                gts, dets, pose = simulate_frame(seed, step, seq_id, t, scenes[s], planted, refs)
                trng = _rng("tensors", seed, step, seq_id, t)
                tensors = frame_tensors(dets, refs, progress(step), trng, (seq_id, t) in explain_keys)
                ranked = sorted(range(N), key=lambda k: -tensors["q.layer.score"][1][L - 1][k])
                frame = {"ego_pose": [[r3(v) for v in row] for row in MS.pose_matrix(*pose[:3])],
                         "cameras": cams, "gt": gts,
                         "detections": [{k: v for k, v in d.items() if not k.startswith("_")} for d in dets],
                         "memory_selected_slots": sorted(ranked[:NM]), "dn": None, "source_frame_idx": t,
                         "capture_checks": {"probe_role": "explain" if (seq_id, t) in explain_keys else "probe"}}
                w.write_frame(seq_id, t, timestamp_ns=int(t * 1e8), frame=frame, tensors=tensors)
                n += 1
        w.add_note(f"probe frames: {n} written ({EXPLAIN_FRAMES} explain), {n + SEQS * WARMUP} forwards")
        w.finalize()
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(out, name)) for f in fs)
        sec = round(16.0 + 3.0 * _rng("sec", step).random(), 2)
        probes.append({"step": step, "epoch": epoch, "trigger": trig, "triggers": [trig], "checkpoint_path": ck,
                       "status": "ok", "bundles": {"sparse_detection": name}, "frames": n,
                       "explain_frames": EXPLAIN_FRAMES, "forwards": n + SEQS * WARMUP, "seconds": sec,
                       "seconds_load": 0.4, "seconds_forward": round(sec * 0.7, 2), "seconds_write": round(sec * 0.25, 2),
                       "bytes": size, "notes": [], "wall_time": w.training["wall_time"]})
        if not quiet:
            print(f"  {name}: {n} frames, {size / 1e6:.1f} MB", flush=True)
    idx_dir = os.path.join(out, INDEX_DIR, run_id)
    snaps = []
    for step in (2000, 8000, 14000):
        rel = f"batch/step_{step:09d}.json"
        snaps.append({"step": step, "path": rel, "bytes": write_batch_snapshot(os.path.join(idx_dir, rel), step, seed)})
    index = {"schema": "gtdebug.trainprobe_index", "version": "1.0.0", "training_run_id": run_id,
             "created": "2026-11-30T08:00:00+00:00", "updated": "2026-11-30T16:00:00+00:00",
             "meta": {"probe_code_version": GEN_VERSION, "synthetic": True, "training_log": run_id, "world_size": 8,
                      "planted": planted, "config": {"every_n_steps": 1000, "on_checkpoint": True,
                                                     "warmup_frames": WARMUP, "explain_frames": EXPLAIN_FRAMES,
                                                     "level": "standard", "max_probes": 50,
                                                     "frames": [{"sequence": s, "frame": t} for s, t in probe_frames]}},
             "probes": probes, "removed": [], "failures": [], "batch_snapshots": snaps}
    os.makedirs(idx_dir, exist_ok=True)
    with open(os.path.join(idx_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    # planted scenario in every manifest (the backend tests read it from the index meta too)
    for pr in probes:
        mp = os.path.join(out, pr["bundles"]["sparse_detection"], "manifest.json")
        with open(mp, encoding="utf-8") as fh:
            m = json.load(fh)
        m["synthetic"] = {"generator": GEN_VERSION, "seed": seed, "planted": planted}
        with open(mp, "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=1)
    if training_out:
        write_training_log(training_out, run_id, quiet)
    if not quiet:
        print(f"index -> {os.path.join(idx_dir, 'index.json')}")
    return {"run_id": run_id, "probes": probes, "planted": planted, "out": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "runs"), help="runs directory (bundle root)")
    ap.add_argument("--training-out", default=os.path.join(WS, "artifacts", "training"),
                    help="training-log root of the Training & Loss tab ('' = no log)")
    ap.add_argument("--run-id", default=RUN_ID)
    ap.add_argument("--seed", type=int, default=27)
    a = ap.parse_args(argv)
    generate(a.out, a.training_out or None, a.run_id, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

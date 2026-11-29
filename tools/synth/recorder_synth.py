"""Flight recorder (W22, schema 1.4) for the synthetic generator (``make_synthetic_run.py --recorder``).

docs/architecture/RECORDER_PATCHES_DESIGN.md section 1. The generator simulates every frame of a long run (the model
state stays continuous); this module plays the capture adapter's recorder on top of it:

* ``perturb``   plants scheduled anomalies so every trigger type fires at a known frame: an FP burst (several
                unsupported births at once), a flickering track (score alternating around the tracking threshold), a
                camera-only hallucination (camera norm dominant, no radar point in the box); ego yaw-rate episodes
                come from the scene (``make_scene(maneuvers=...)``) and the custom predicate from the static world.
* ``select_memory``  top-k memory selection with the active-track boost (prioritise_tracks), so ``kept_by_boost_fp``
                is observable without the explain tensors.
* ``observe``   evaluates all triggers on the frame from cheap, standard-level quantities (scores, track ids, births,
                ego pose, radar points in the box, last-layer sensor norms); events go to ``events.jsonl`` at once.
* ``push`` / ``finish``  the ring buffer: the last ``pre`` frames are held in memory; when a trigger fires they are
                written at full level together with the next ``post`` frames (overlapping windows merge); frames that
                leave the ring outside any window are written at background level (standard tensors, no images,
                no sensor points) or dropped (``--recorder-background none``).

Everything here uses its own RNG stream (``recorder:<seed>:<seq>``); runs without --recorder are unchanged.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import random

TRIGGERS = [   # (id, params); thresholds are config-agnostic, GT optional
    ("unsupported_birth", {"min_points": 2, "score_thr": 0.5, "margin_m": 0.5, "cooldown": 150}),
    ("score_spike", {"delta": 0.45, "score_thr": 0.55, "gt_dist": 2.0, "births": False, "cooldown": 150}),
    ("sensor_disagreement", {"share_thr": 0.87, "min_points": 1, "score_thr": 0.4, "cooldown": 40}),
    ("kept_by_boost_fp", {"k": 4, "score_thr": 0.3, "cooldown": 150}),
    ("ego_yaw_spike", {"deg_s": 12.0, "cooldown": 15}),
    ("track_flicker", {"n": 3, "w": 15, "score_thr": 0.3, "cooldown": 40}),
    ("fp_burst", {"thr": 4, "score_thr": 0.4, "cooldown": 40}),
    ("custom", {"predicate": "recorder_synth:gantry_ahead", "range_m": [30.0, 45.0], "cooldown": 300}),
]
WARMUP_FRAMES = 5   # no triggers while the tracker starts up (every track is "born" on the first frames)
TRIGGER_IDS = [t for t, _ in TRIGGERS]
STANDARD_TENSORS = ("q.slot_type", "q.track_id", "q.num_misses", "q.ref_point", "q.layer.score", "q.layer.cls",
                    "q.layer.center", "q.layer.size", "q.layer.yaw")
MEMORY_BOOST = 1.0


def gantry_ahead(c: dict):
    """Custom predicate (import path ``recorder_synth:gantry_ahead``): the sign gantry is 30-45 m ahead of the ego.

    A gantry is a strong static radar reflector with poorly resolved elevation, a known source of radar-driven FPs.
    Returns (fired, value, summary)."""
    world = c.get("world")
    if not world:
        return False, None, ""
    pose = c["pose"]
    gx = world["gantry_x"]
    dx = math.cos(pose[2]) * (gx - pose[0]) + math.sin(pose[2]) * (0.0 - pose[1])
    lo, hi = c["params"]["range_m"]
    return lo <= dx <= hi, round(dx, 2), f"sign gantry {dx:.1f} m ahead (strong static radar reflector)"


def _in_box(px, py, cx, cy, length, w, yaw, margin):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - cx, py - cy
    return abs(c * dx + s * dy) <= length / 2 + margin and abs(-s * dx + c * dy) <= w / 2 + margin


class PointBins:
    """2D binning of (x, y) points for box counts."""

    def __init__(self, pts, cell=2.0):
        self.cell = cell
        self.d: dict = {}
        for p in pts:
            self.d.setdefault((math.floor(p[0] / cell), math.floor(p[1] / cell)), []).append(p)

    def count_in_box(self, cx, cy, length, w, yaw, margin):
        ext = max(length, w) / 2 + margin
        n = 0
        for i in range(math.floor((cx - ext) / self.cell), math.floor((cx + ext) / self.cell) + 1):
            for j in range(math.floor((cy - ext) / self.cell), math.floor((cy + ext) / self.cell) + 1):
                for p in self.d.get((i, j), ()):
                    if _in_box(p[0], p[1], cx, cy, length, w, yaw, margin):
                        n += 1
        return n


def _points(sens, name):
    if not sens:
        return None
    t = next((x for x in sens[0] if x[0] == name), None)
    if t is None:
        return None
    F = t[2][1]
    v = t[3]
    return [tuple(v[i * F:(i + 1) * F]) for i in range(t[2][0])]


def _append_line(path, line):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


class RecorderRun:
    """Run-level recorder state: config, events.jsonl, windows, counters."""

    def __init__(self, out_dir, pre=15, post=15, background="standard", max_mb=512):
        if background not in ("standard", "none"):
            raise ValueError("background must be 'standard' or 'none'")
        self.pre, self.post, self.background, self.max_mb = int(pre), int(post), background, max_mb
        self.params = {t: dict(p) for t, p in TRIGGERS}
        self.events: list[dict] = []
        self.windows: list[dict] = []
        self.planted: list[dict] = []
        self.dropped = 0
        self.simulated = 0
        self.path = os.path.join(out_dir, "events.jsonl")
        self.out_dir = out_dir
        self.frames_written = 0
        self.last = None
        os.makedirs(out_dir, exist_ok=True)
        self.frames_path = os.path.join(out_dir, "frames.jsonl")
        # live following, as the capture writes it: frames.jsonl (one line per written frame) + progress.json
        for path in (self.path, self.frames_path):
            with open(path, "w", encoding="utf-8"):
                pass
        self.closed = False
        self.progress("running")

    def emit(self, ev: dict) -> dict:
        ev = {"event_id": f"ev{len(self.events) + 1:05d}", **ev}
        self.events.append(ev)
        _append_line(self.path, json.dumps(ev, separators=(",", ":"), allow_nan=False))
        return ev

    def frame_written(self, seq_id, index, level, timestamp_ns):
        """frames.jsonl line; ``t`` is the simulated frame time (s), not wall time, so the output is deterministic."""
        _append_line(self.frames_path, json.dumps({"n": self.frames_written, "seq_id": seq_id, "index": index,
                                                   "level": level, "t": round(timestamp_ns / 1e9, 3)},
                                                  separators=(",", ":")))
        self.frames_written += 1
        self.last = {"seq_id": seq_id, "index": index}

    def progress(self, state):
        from gtdebug_backend.writer import write_json
        write_json(os.path.join(self.out_dir, "progress.json"),
                   {"schema": "gtdebug.progress", "state": state, "frames_written": self.frames_written,
                    "events": len(self.events), "last": self.last, "updated": None,
                    "note": "synthetic recorder run (tools/synth/recorder_synth.py); updated is not recorded"})

    def close(self):
        if not self.closed:
            self.closed = True
            self.progress("finished")

    def manifest_block(self) -> dict:
        return {"enabled": True, "pre": self.pre, "post": self.post, "background": self.background,
                "max_mb": self.max_mb, "triggers": [{"id": t, "params": dict(p)} for t, p in TRIGGERS],
                "dropped_frames": self.dropped, "frames_simulated": self.simulated, "events_file": "events.jsonl",
                "warmup_frames": WARMUP_FRAMES,
                "num_events": len(self.events), "windows": [dict(w) for w in self.windows]}


class RecorderSim:
    """Per-sequence recorder: anomaly planting, boosted memory selection, triggers, ring buffer."""

    def __init__(self, run: RecorderRun, seed, seq_idx, seq_id, n_frames, write_fn, no_gt=True):
        self.run = run
        self.write_fn = write_fn     # make_synthetic_run.write_frame_files(out_dir, seq_id, fid, frame, tensors, images)
        self.rng = random.Random(f"recorder:{seed}:{seq_idx}")
        self.seq_id = seq_id
        self.n = n_frames
        self.no_gt = no_gt
        rng = self.rng
        # one planted anomaly of each kind per sequence, at least 40 frames apart
        lo, hi = 20, max(21, n_frames - 25)
        slots = list(range(lo, hi, 40))
        pick = rng.sample(slots, 3) if len(slots) >= 3 else [lo, lo + 1, lo + 2]
        self.burst_at = [pick[0] + rng.randrange(10)]
        self.flicker_at = [pick[1] + rng.randrange(10)]
        self.camonly_at = [pick[2] + rng.randrange(10)]
        self.flicker_tid = None
        self.cam_only: set = set()
        self.planted_now: dict[int, str] = {}
        self.seen_tids: set = set()
        self.prev_score: list | None = None
        self.prev_sel = None
        self.low_count: dict[int, int] = {}
        self.vis_prev: dict[int, bool] = {}
        self.toggles: dict[int, list] = {}
        self.last_fire: dict[str, int] = {}
        self.kept_by_boost: set = set()
        self.frame_events: dict[int, list] = {}
        self.ring: list = []
        self.post_until = -1
        self.frames_meta: list[dict] = []

    # ------------------------------------------------------------------ planting (before the track update)
    def perturb(self, V):
        rng = self.rng
        t, N, LS, MS, NL = V["t"], V["N"], V["LS"], V["MS"], V["NL"]
        score, kind, cen, size, yaw, cls = (V[k] for k in ("score", "kind", "cen", "size", "yaw", "cls"))
        lrefs, used, far_from_gt, projs = V["lrefs"], V["used"], V["far_from_gt"], V["projs"]
        inherited_tid, cls_size = V["inherited_tid"], V["CLS_SIZE"]
        self.cam_only = set()
        self.planted_now = {}
        rbins = None

        def free_slot(need_view=False):
            nonlocal rbins
            for _ in range(200):
                n = LS + rng.randrange(NL)
                x, y = lrefs[n][0], lrefs[n][1]
                if n in used or not far_from_gt(x, y, 8.0) or not (5 < x < 110 and abs(y) < 30):
                    continue
                if need_view:   # camera-only: in the camera's view and no radar return within 3 m
                    if not any(pr(x, y, 0.8)[2] for pr in projs):
                        continue
                    if rbins is None:
                        rbins = PointBins(_points(V.get("sens"), "s0.radar.points") or [])
                    if rbins.count_in_box(x, y, 3.0, 3.0, 0.0, 1.5):
                        continue
                return n
            return -1

        def fp(n, sc, cause):
            used.add(n)
            c_ = rng.choice([0, 0, 2, 3])
            cen[n] = [lrefs[n][0] + rng.gauss(0, 0.4), lrefs[n][1] + rng.gauss(0, 0.4), 0.8]
            cls[n], size[n], yaw[n] = c_, [v * rng.uniform(0.9, 1.1) for v in cls_size[c_]], rng.uniform(-math.pi, math.pi)
            score[n] = sc
            kind[n] = "fp"
            self.planted_now[n] = cause

        if t in self.burst_at:
            for _ in range(5):
                n = free_slot()
                if n >= 0:
                    fp(n, rng.uniform(0.45, 0.62), "fp_burst")
            self.run.planted.append({"seq_id": self.seq_id, "index": t, "kind": "fp_burst", "slots": sorted(
                n for n, c in self.planted_now.items() if c == "fp_burst"), "expected_trigger": "fp_burst"})
        if t in self.camonly_at:
            n = free_slot(need_view=True)
            if n >= 0:
                fp(n, rng.uniform(0.5, 0.6), "camera_only")
                self.cam_only.add(n)
                self.run.planted.append({"seq_id": self.seq_id, "index": t, "kind": "camera_only", "slots": [n],
                                         "expected_trigger": "sensor_disagreement"})
        # flickering track: a tracked object's score alternates around the tracking threshold for 10 frames
        for f0 in self.flicker_at:
            if t == f0:
                best = None
                for n in range(MS, N):
                    if kind[n] == "obj" and inherited_tid[n] >= 0 and score[n] >= 0.5 and (
                            best is None or score[n] > score[best]):
                        best = n
                self.flicker_tid = inherited_tid[best] if best is not None else None
                if self.flicker_tid is not None:
                    self.run.planted.append({"seq_id": self.seq_id, "index": t, "kind": "track_flicker",
                                             "track_id": self.flicker_tid, "expected_trigger": "track_flicker"})
            if f0 <= t < f0 + 10 and self.flicker_tid is not None:
                for n in range(MS, N):
                    if inherited_tid[n] == self.flicker_tid:
                        if (t - f0) % 2 == 0:
                            score[n] = rng.uniform(0.16, 0.22)
                        self.planted_now[n] = "track_flicker"
                        break
            if t == f0 + 10:
                self.flicker_tid = None

    def planted_slots(self) -> list:
        return sorted(self.planted_now)

    # ------------------------------------------------------------------ memory selection with the active-track boost
    def select_memory(self, order, score, tid, NM, N):
        raw_rank = [0] * N
        for r, n in enumerate(order):
            raw_rank[n] = r
        boosted = sorted(range(N), key=lambda n: (-(score[n] + (MEMORY_BOOST if tid[n] >= 0 else 0.0)), n))
        sel = boosted[:NM]
        self.kept_by_boost = {n for n in sel if raw_rank[n] >= NM}
        return sel

    # ------------------------------------------------------------------ triggers
    def observe(self, V):
        t, N, MS, L, NP, M, C = V["t"], V["N"], V["MS"], V["L"], V["NP"], V["M"], V["C"]
        score, tid, cen, size, yaw = V["score"], V["tid"], V["cen"], V["size"], V["yaw"]
        dets, L_norm, sens, lmaps = V["dets"], V["L_norm"], V.get("sens"), V["lmaps"]
        P = self.run.params
        self.run.simulated += 1
        LL = L - 1
        # camera-only hallucination: camera norms dominate, radar norm low (written in place before the bundle is)
        for n in self.cam_only:
            for li in range(L):
                b_ = ((li * N + n) * NP) * M
                for m in range(C):
                    L_norm[b_ + m] = 9.5 + self.rng.gauss(0, 0.3)
                for m in range(C, M):
                    L_norm[b_ + m] = max(0.0, 0.9 + self.rng.gauss(0, 0.1))
        rp = _points(sens, "s0.radar.points") or []
        lp = _points(sens, "s0.lidar.points")
        rbins = PointBins(rp)
        lbins = PointBins([p for p in lp if p[2] > 0.25]) if lp else None
        gts = [] if self.no_gt else [g for g in V["all_gt"] if not g["ignore"]]
        cands: dict[str, dict] = {}

        def cand(trig, value, thr, summary, slot=None, track_id=None, key=None):
            cur = cands.get(trig)
            k = value if key is None else key
            if cur is None or k > cur["_k"]:
                cands[trig] = {"trigger": trig, "slot": slot, "track_id": track_id, "value": value, "threshold": thr,
                               "summary": summary, "_k": k}

        def gt_near(n, d):
            return any(math.hypot(g["center"][0] - cen[n][0], g["center"][1] - cen[n][1]) < d for g in gts)

        births = [n for n in range(N) if tid[n] >= 0 and tid[n] not in self.seen_tids]
        # unsupported_birth
        p = P["unsupported_birth"]
        for n in births:
            if score[n] < p["score_thr"]:
                continue
            k = rbins.count_in_box(cen[n][0], cen[n][1], size[n][0], size[n][1], yaw[n], p["margin_m"])
            if lbins is not None:
                k += lbins.count_in_box(cen[n][0], cen[n][1], size[n][0], size[n][1], yaw[n], p["margin_m"])
            if k < p["min_points"]:
                cand("unsupported_birth", k, p["min_points"],
                     f"track {tid[n]} born at score {score[n]:.2f} with {k} sensor point(s) in the box",
                     slot=n, track_id=tid[n], key=score[n])
        # score_spike
        p = P["score_spike"]
        bset = set(births)
        if self.prev_score is not None:
            for n in range(N):
                if score[n] < p["score_thr"] or (not p["births"] and n in bset):
                    continue
                if n >= MS:
                    if self.prev_sel is None:
                        continue
                    prev = self.prev_score[self.prev_sel[n - MS]]
                else:
                    prev = self.prev_score[n]
                d = score[n] - prev
                if d >= p["delta"] and not gt_near(n, p["gt_dist"]):
                    cand("score_spike", round(d, 4), p["delta"],
                         f"slot {n} score {prev:.2f} -> {score[n]:.2f} in one frame{' (no GT)' if self.no_gt else ' without a GT'}",
                         slot=n, track_id=tid[n] if tid[n] >= 0 else None)
        # sensor_disagreement (last-layer sensor norms; camera maps first, then lidar maps, then the radar map)
        p = P["sensor_disagreement"]
        nl = len(lmaps)
        for d in dets:
            n = d["query"]
            if d["score"] < p["score_thr"]:
                continue
            b_ = ((LL * N + n) * NP) * M
            cam = sum(L_norm[b_ + m] for m in range(C))
            lid = sum(L_norm[b_ + C + m] for m in range(nl))
            rad = sum(L_norm[b_ + m] for m in range(C + nl, M))
            tot = cam + lid + rad
            if tot <= 0:
                continue
            groups = {"camera": cam, "lidar": lid, "radar": rad}
            dom = max(groups, key=lambda g: groups[g])
            share = groups[dom] / tot
            if share < p["share_thr"]:
                continue
            k = 0
            if dom != "radar":
                k += rbins.count_in_box(cen[n][0], cen[n][1], size[n][0], size[n][1], yaw[n], 0.5)
            if dom != "lidar" and lbins is not None:
                k += lbins.count_in_box(cen[n][0], cen[n][1], size[n][0], size[n][1], yaw[n], 0.5)
            if dom == "radar" and lbins is None:
                continue   # nothing to disagree with
            if k < p["min_points"]:
                cand("sensor_disagreement", round(share, 3), p["share_thr"],
                     f"det {d['id']}: {dom} carries {share:.0%} of the sampled norm, other sensors see {k} point(s) in the box",
                     slot=n, track_id=tid[n] if tid[n] >= 0 else None)
        # kept_by_boost_fp
        p = P["kept_by_boost_fp"]
        low_now = {}
        for n in self.kept_by_boost:
            if tid[n] >= 0 and score[n] < p["score_thr"]:
                low_now[tid[n]] = (self.low_count.get(tid[n], 0) + 1, n)
        self.low_count = {k: v[0] for k, v in low_now.items()}
        for k_tid, (cnt, n) in low_now.items():
            if cnt >= p["k"]:
                cand("kept_by_boost_fp", cnt, p["k"],
                     f"track {k_tid} kept in memory only by the active-track boost for {cnt} frames (score {score[n]:.2f})",
                     slot=n, track_id=k_tid)
        # ego_yaw_spike
        p = P["ego_yaw_spike"]
        poses = V["scene"]["poses"]
        if t > 0:
            yr = math.degrees(poses[t][2] - poses[t - 1][2]) / V["dt"]
            if abs(yr) >= p["deg_s"]:
                cand("ego_yaw_spike", round(yr, 2), p["deg_s"], f"ego yaw rate {yr:+.1f} deg/s", key=abs(yr))
        # track_flicker (output visibility of a track id toggles >= n times within w frames)
        p = P["track_flicker"]
        vis = {}
        for d in dets:
            if d["track_id"] >= 0 and d["score"] >= p["score_thr"]:
                vis[d["track_id"]] = True
        alive = {tid[n] for n in range(N) if tid[n] >= 0}
        for k_tid in alive | set(self.vis_prev):
            v_now = vis.get(k_tid, False)
            if k_tid in self.vis_prev and self.vis_prev[k_tid] != v_now:
                self.toggles.setdefault(k_tid, []).append(t)
            hist = [x for x in self.toggles.get(k_tid, []) if x > t - p["w"]]
            if hist:
                self.toggles[k_tid] = hist
            else:
                self.toggles.pop(k_tid, None)
            if len(hist) >= p["n"]:
                slot = next((n for n in range(N) if tid[n] == k_tid), None)
                cand("track_flicker", len(hist), p["n"], f"track {k_tid} toggled visibility {len(hist)}x in {p['w']} frames",
                     slot=slot, track_id=k_tid)
        self.vis_prev = {k_tid: vis.get(k_tid, False) for k_tid in alive}
        # fp_burst
        p = P["fp_burst"]
        if self.no_gt:
            nb = sum(1 for n in births if score[n] >= p["score_thr"])
            if nb >= p["thr"]:
                cand("fp_burst", nb, p["thr"], f"{nb} new tracks in one frame (no GT)")
        else:
            from gtdebug_backend.matching import match_frame
            m = match_frame(V["all_gt"], dets, 2.0, 0.3)
            nfp = sum(1 for s in m.det_status if s == "FP")
            if nfp >= p["thr"]:
                cand("fp_burst", nfp, p["thr"], f"{nfp} FPs in one frame")
        # custom predicate (import path)
        p = P["custom"]
        mod, _, fn = p["predicate"].partition(":")
        fired, value, summary = getattr(importlib.import_module(mod), fn)({**V, "params": p})
        if fired:
            cand("custom", value, p["range_m"][0], summary)

        self.seen_tids.update(tid[n] for n in births)
        self.prev_score = list(score)
        self.prev_sel = V["sel"]
        ids = []
        for trig in TRIGGER_IDS:
            c = cands.get(trig)
            if c is None or t < WARMUP_FRAMES:
                continue
            last = self.last_fire.get(trig)
            if last is not None and t - last < P[trig]["cooldown"]:
                continue
            self.last_fire[trig] = t
            ev = {"trigger": trig, "seq_id": self.seq_id, "index": t}
            for k in ("slot", "track_id"):
                if c[k] is not None:
                    ev[k] = int(c[k])
            ev.update({"value": c["value"], "threshold": c["threshold"], "summary": c["summary"]})
            if c["slot"] is not None and c["slot"] in self.planted_now:
                ev["synthetic_planted"] = self.planted_now[c["slot"]]
            ids.append(self.run.emit(ev)["event_id"])
        if ids:
            self.frame_events[t] = ids

    # ------------------------------------------------------------------ ring buffer
    def _write(self, item, level, out_dir):
        write_frame_files = self.write_fn
        t, frame, tensors, images_out, patch_fn = item
        fid = f"{t:06d}"
        fr = dict(frame)
        if level == "full":
            fr["recorder"] = {"level": "full", "events": list(self.frame_events.get(t, []))}
            write_frame_files(out_dir, self.seq_id, fid, fr, tensors + (patch_fn() if patch_fn else []), images_out)
        else:
            if self.run.background == "none":
                self.run.dropped += 1
                return
            fr["cameras"] = [dict(c, image=None) for c in frame["cameras"]]
            fr["recorder"] = {"level": "background", "events": []}
            fr.pop("sensor_stats", None)
            write_frame_files(out_dir, self.seq_id, fid, fr, [x for x in tensors if x[0] in STANDARD_TENSORS], [])
        self.frames_meta.append({"index": t, "timestamp_ns": frame["timestamp_ns"]})
        self.run.frame_written(self.seq_id, t, level, frame["timestamp_ns"])

    def push(self, t, frame, tensors, images_out, out_dir, patch_fn=None):
        item = (t, frame, tensors, images_out, patch_fn)
        if t in self.frame_events:
            for old in self.ring:
                self._write(old, "full", out_dir)
            self.ring = []
            self._write(item, "full", out_dir)
            self.post_until = t + self.run.post
        elif t <= self.post_until:
            self._write(item, "full", out_dir)
        else:
            self.ring.append(item)
            if len(self.ring) > self.run.pre:
                self._write(self.ring.pop(0), "background", out_dir)

    def finish(self, out_dir):
        for old in self.ring:
            self._write(old, "background", out_dir)
        self.ring = []
        spans = []
        for t in sorted(self.frame_events):
            a, b = max(0, t - self.run.pre), min(self.n - 1, t + self.run.post)
            if spans and a <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], b)
                spans[-1][2].extend(self.frame_events[t])
            else:
                spans.append([a, b, list(self.frame_events[t])])
        for a, b, ids in spans:
            self.run.windows.append({"window_id": f"w{len(self.run.windows) + 1:04d}", "seq_id": self.seq_id,
                                     "start": a, "end": b, "events": ids})
        self.frames_meta.sort(key=lambda f: f["index"])
        return self.frames_meta

"""Bundle checks for the schema-1.4 additions (flight recorder, feature patches, ego motion). Stdlib only.

Called by ``python -B -m gtdebug_capture.explain.report <run_dir>`` (``check_bundle`` adds a ``schema_1_4`` block) and
usable on its own: ``check_schema14(run_dir) -> {"ok", "problems", "recorder", "patches", "ego", "live"}``.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

from .patches import TENSOR_SPECS as PATCH_SPECS

EVENT_KEYS = ("event_id", "trigger", "seq_id", "index", "value", "threshold", "summary")
RECORDER_KEYS = ("enabled", "pre", "post", "background", "max_mb", "triggers", "dropped_frames", "windows")


def read_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    """Complete JSON lines of a file (a trailing partial line of a running capture is ignored)."""
    if not path.exists():
        return [], []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    tail_partial = not text.endswith("\n") and bool(lines[-1])
    rows, bad = [], []
    for k, line in enumerate(lines[:-1] if tail_partial else lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            bad.append(f"{path.name}:{k + 1}: {e}")
    return rows, bad


def check_windows(windows: list[dict]) -> list[str]:
    """Windows sorted, start <= end, and merged (no overlap / adjacency within a sequence)."""
    bad = []
    by_seq: dict[str, list[dict]] = {}
    for w in windows:
        if w.get("start") is None or w.get("end") is None or w["start"] > w["end"]:
            bad.append(f"window {w}: start > end")
        by_seq.setdefault(w.get("seq_id"), []).append(w)
    for seq, ws in by_seq.items():
        ws = sorted(ws, key=lambda w: w["start"])
        for a, b in itertools.pairwise(ws):
            if b["start"] <= a["end"] + 1:
                bad.append(f"{seq}: windows [{a['start']},{a['end']}] and [{b['start']},{b['end']}] are not merged")
    return bad


def check_recorder(run_dir: Path, man: dict, frames: dict[tuple[str, int], dict]) -> tuple[dict, list[str]]:
    rec = (man.get("source") or {}).get("recorder")
    if not rec:
        if any(f.get("recorder") for f in frames.values()):
            return {"present": False}, ["frames carry a recorder field but manifest.source.recorder is missing"]
        return {"present": False}, []
    bad = [f"manifest.source.recorder.{k} missing" for k in RECORDER_KEYS if k not in rec]
    events, jbad = read_jsonl(run_dir / "events.jsonl")
    bad += jbad
    ids = set()
    for e in events:
        miss = [k for k in EVENT_KEYS if k not in e]
        if miss:
            bad.append(f"event {e.get('event_id')}: missing {miss}")
        if e.get("event_id") in ids:
            bad.append(f"event id {e.get('event_id')} duplicated")
        ids.add(e.get("event_id"))
        key = (e.get("seq_id"), e.get("index"))
        f = frames.get(key)
        if f is None:
            bad.append(f"event {e.get('event_id')}: frame {key} not written")
        elif (f.get("recorder") or {}).get("level") != "full":
            bad.append(f"event {e.get('event_id')}: frame {key} is not written at full level")
    windows = rec.get("windows") or []
    bad += check_windows(windows)
    in_win: dict[tuple[str, int], dict] = {}
    for w in windows:
        for ev in w.get("events") or []:
            if ev not in ids:
                bad.append(f"window [{w['start']},{w['end']}] lists unknown event {ev}")
        for i in range(w["start"], w["end"] + 1):
            in_win[(w["seq_id"], i)] = w
    for e in events:
        w = in_win.get((e.get("seq_id"), e.get("index")))
        if w is None or e.get("event_id") not in (w.get("events") or []):
            bad.append(f"event {e.get('event_id')} is not listed by the window containing its frame")
    full = bg = 0
    for key, f in frames.items():
        r = f.get("recorder")
        if r is None:
            bad.append(f"frame {key}: recorder field missing in a recorder bundle")
            continue
        lvl = r.get("level")
        if lvl == "full":
            full += 1
            if key not in in_win:
                bad.append(f"frame {key}: full level outside every window")
        elif lvl == "background":
            bg += 1
            if key in in_win:
                bad.append(f"frame {key}: background level inside a window")
            if rec.get("background") == "none":
                bad.append(f"frame {key}: background frame written although background = none")
        else:
            bad.append(f"frame {key}: recorder.level {lvl!r}")
        for ev in r.get("events") or []:
            if ev not in ids:
                bad.append(f"frame {key}: unknown event {ev}")
    missing_full = [k for k in in_win if k not in frames]
    if missing_full:  # finished bundles clip windows to the last frame of the sequence
        bad.append(f"{len(missing_full)} window frames not written (first {sorted(missing_full)[:3]})")
    return {"present": True, "events": len(events), "windows": len(windows), "full_frames": full,
            "background_frames": bg, "dropped_frames": rec.get("dropped_frames")}, bad


def check_patch_tensors(t: dict, shapes: dict, dtypes: dict, model: dict) -> list[str]:
    """One frame's ``p.*`` tensors (decoded nested lists) against the 1.4 contract."""
    bad: list[str] = []
    if "p.slots" not in t:
        return ["feature_patches capability set but p.slots missing"]
    info = model.get("patches") or {}
    S = len(t["p.slots"])
    L = int(model.get("num_layers") or 0)
    C = len(model.get("cameras") or [])
    M = len(model.get("feature_maps") or [])
    R, r, K = int(info.get("R", 48)), int(info.get("r", 9)), int(info.get("radar_k", 32))
    F = len(info.get("fields") or [])
    dims = {"S": S, "L": L, "C": C, "M": M, "R": R, "r": r, "K": K, "F": F}
    for name, (dt, sym) in PATCH_SPECS.items():
        if name not in shapes:
            bad.append(f"{name} missing")
            continue
        want = [int(s) if s.isdigit() else dims[s] for s in sym]
        if shapes[name] != want:
            bad.append(f"{name}: shape {shapes[name]} != {want}")
        if dtypes.get(name) != dt:
            bad.append(f"{name}: dtype {dtypes.get(name)} != {dt}")
    if bad:
        return bad
    slots = t["p.slots"]
    if len(set(slots)) != S or slots != sorted(slots):
        bad.append("p.slots not unique / ascending")
    if info.get("max_slots") is not None and int(info["max_slots"]) < S:
        bad.append(f"S = {S} > max_slots {info['max_slots']}")
    n_slots = sum(g.get("count", 0) for g in model.get("slot_groups") or []) or None
    if n_slots and any(not 0 <= s < n_slots for s in slots):
        bad.append("p.slots out of range")
    for s in range(S):
        for layer in range(L):
            for c in range(C):
                ok = t["p.cam.valid"][s][layer][c]
                box = t["p.cam.box"][s][layer][c]
                if ok not in (0, 1):
                    bad.append("p.cam.valid not 0/1")
                if not ok:
                    if any(v != 0 for row in t["p.cam.rgb"][s][layer][c] for px in row for v in px):
                        bad.append(f"p.cam.rgb non-zero for an invalid crop (slot {slots[s]}, layer {layer}, cam {c})")
                    if not all(isinstance(v, float) and math.isnan(v) for v in box):
                        bad.append("p.cam.box must be NaN for an invalid crop")
                elif not (box[0] < box[2] and box[1] < box[3]):
                    bad.append("p.cam.box is not a rectangle")
            for m in range(M):
                if not t["p.fm.valid"][s][layer][m]:
                    if any(v != 0 for row in t["p.fm.norm"][s][layer][m] for v in row):
                        bad.append("p.fm.norm non-zero for an invalid sample")
                else:
                    lo, hi = t["p.fm.scale"][s][layer][m]
                    if not (lo <= hi):
                        bad.append("p.fm.scale min > max")
            n = t["p.bev.radar_n"][s][layer]
            if not 0 <= n <= K:
                bad.append(f"p.bev.radar_n {n} outside 0..{K}")
            else:
                pts = t["p.bev.radar"][s][layer]
                if any(not all(isinstance(v, float) and math.isnan(v) for v in row) for row in pts[n:]):
                    bad.append("p.bev.radar rows beyond radar_n are not NaN")
    if bad:
        bad = sorted(set(bad))
    return bad


# capture_checks.ego: pose-derived curr_T_prev vs the model input's rel_odometry (float32 in the model)
EGO_TOLERANCES = {"translation_err_m": 1e-3, "yaw_err_deg": 1e-2, "dt_err_s": 1e-3}


def check_ego(frame: dict) -> list[str]:
    bad = []
    chk = (frame.get("capture_checks") or {}).get("ego") or {}
    for k, tol in EGO_TOLERANCES.items():
        v = chk.get(k)
        if isinstance(v, (int, float)) and not v <= tol:
            bad.append(f"ego consistency: {k} = {v:.3g} > {tol:g} (Loomy odometry vs model rel_odometry)")
    em = frame.get("ego_motion")
    if em is not None:
        if not isinstance(em.get("velocity"), list) or len(em["velocity"]) not in (2, 3):
            bad.append("ego_motion.velocity must have 2 or 3 components")
        if str(em.get("source")).startswith(("loomy_odometry", "scene_")):
            for k in ("yaw_rate", "angular_rates", "speed", "timestamp_ns"):
                if k not in em:
                    bad.append(f"ego_motion.{k} missing")
    rel = frame.get("rel_ego")
    if rel is not None:
        T = rel.get("curr_T_prev")
        if not (isinstance(T, list) and len(T) == 4 and all(len(r) == 4 for r in T)):
            bad.append("rel_ego.curr_T_prev is not 4x4")
        if rel.get("source") not in ("model_input", "derived"):
            bad.append(f"rel_ego.source {rel.get('source')!r}")
    return bad


def check_schema14(run_dir: Path | str, *, max_frames: int | None = None, read_tensors: Any = None) -> dict:
    from .explain.report import read_tensors as _rt

    read_tensors = read_tensors or _rt
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    model = man.get("model") or {}
    frames: dict[tuple[str, int], dict] = {}
    problems: list[str] = []
    n = 0
    patches_on = bool((model.get("capabilities") or {}).get("feature_patches"))
    if patches_on and not model.get("patches"):
        problems.append("capabilities.feature_patches without manifest.model.patches")
    for seq in man.get("sequences", []):
        prev = None
        for fr in seq["frames"]:
            if prev is not None and fr["index"] <= prev:
                problems.append(f"{seq['id']}: manifest frames not in increasing order")
            prev = fr["index"]
            path = run_dir / "frames" / seq["id"] / f"{fr['index']:06d}.json"
            if not path.exists():
                problems.append(f"{seq['id']}/{fr['index']}: frame JSON missing")
                continue
            frame = json.loads(path.read_text(encoding="utf-8"))
            frames[(seq["id"], fr["index"])] = frame
            for p in check_ego(frame):
                problems.append(f"{seq['id']}/{fr['index']}: {p}")
            if patches_on and (max_frames is None or n < max_frames) and frame.get("tensors") and (
                    (frame.get("recorder") or {}).get("level", "full") == "full"):
                idx, t = read_tensors(run_dir, frame["tensors"], list(PATCH_SPECS))
                shapes = {k: v["shape"] for k, v in idx["tensors"].items()}
                dtypes = {k: v["dtype"] for k, v in idx["tensors"].items()}
                for p in check_patch_tensors(t, shapes, dtypes, model):
                    problems.append(f"{seq['id']}/{fr['index']}: {p}")
                n += 1
    rec_info, rbad = check_recorder(run_dir, man, frames)
    problems += rbad
    live = {}
    prog = run_dir / "progress.json"
    if prog.exists():
        pj = json.loads(prog.read_text(encoding="utf-8"))
        rows, jbad = read_jsonl(run_dir / "frames.jsonl")
        problems += jbad
        live = {"state": pj.get("state"), "frames_written": pj.get("frames_written"), "frames_jsonl": len(rows)}
        if [r.get("n") for r in rows] != list(range(len(rows))):
            problems.append("frames.jsonl counters are not 0..n-1")
        if pj.get("state") == "finished" and pj.get("frames_written") != len(frames):
            problems.append(f"progress.json frames_written {pj.get('frames_written')} != {len(frames)} frames")
        if pj.get("state") == "finished" and len(rows) != len(frames):
            problems.append("frames.jsonl does not list every written frame")
    return {"ok": not problems, "schema_version": man.get("schema_version"), "recorder": rec_info,
            "patches": {"present": patches_on, "frames_checked": n}, "live": live, "problems": problems}


__all__ = ["check_patch_tensors", "check_recorder", "check_schema14", "check_windows", "read_jsonl"]

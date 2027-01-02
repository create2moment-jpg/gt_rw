"""Head-only re-run of a whole captured run with changed settings (owner request 2026-12-04; W28).

    PYTHONPATH=adapters/capture:adapters/live python -B -m gtdebug_live.head_replay \\
        --from-run <run with head_inputs/> [--preset fewer_queries --keep 300 | --changes '<json list>'] \\
        [--run_id <new run>] [--checkpoint <ckpt>] [--seq <id,...>] [run_capture options: --device, ...]

The full run (``25_eval_capture.sh`` with ``EVAL_HEAD_INPUTS=1``) saved the fusion-head input of every frame
(``gtdebug_capture.head_inputs``). This loads the same checkpoint, runs **only** ``fusion_head`` + the box decoder
on the saved inputs with the requested changes, chains the memory state frame to frame from each sequence's saved
start state (same as the full run), and writes a normal bundle ``artifacts/runs/<new run>``: open it in Compare
against the full run (run B). The encoders, the data reading and the camera decoding are skipped, so a re-run takes a
fraction of the full run.

Changes are What-if interventions (``protocol.OPS``) applied on **every** frame (``RUN_WIDE_OPS``): fewer queries
(``disable_slots``), drop / scale a sensor group or feature map, ego motion variants (no compensation, zero yaw,
zero translation, scale, delta), Δt, clear the memory on every frame, block self-attention pairs, top-k and score
threshold. Without changes the re-run is the **parity check**: its detections must equal the full run's (the summary
reports the largest score and position differences per frame).

What a head-only re-run cannot change (review studies/head/head_only_recompute/review.md, section 4): the encoders,
the data, shape-defining head parameters (number of queries trained, embed dim, layers: use fewer queries instead),
and settings applied before the fusion head (radar-query score threshold). The checkpoint must be the one of the full
run (sha256 checked; ``--allow-other-checkpoint`` only for experiments, the saved features came from the old encoders).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import protocol as P

RUN_WIDE_OPS = ("scale_input", "drop_input", "clear_memory", "ego_motion", "ego_perturb", "dt_override",
                "block_attention", "disable_slots", "score_threshold", "top_k")
NOT_RUN_WIDE = {
    "move_ref": "moves one slot at one place: a What-if (single frame) change",
    "inject_query": "places a query at one BEV location: a What-if (single frame) change",
    "reset_memory_slot": "resets listed memory slots of one frame: a What-if change",
    "stride": "a different frame stride needs the frames in between saved at that stride: use a full run",
    "memory": "memory size / boost is not replayed by the model server yet",
    "calib_perturb": "calibration changes act before the fusion head (camera features): needs a full run",
}
IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
PRESETS = ("none", "fewer_queries", "drop_camera", "drop_lidar", "drop_radar", "radar_off", "ego_off", "ego_no_yaw",
           "ego_no_translation", "no_memory", "fewer_tracked")
# sensor group a preset needs in the model (the feature-map groups of the run); a preset of a missing group is refused
# before the model is built (Run Control filters its list the same way: gtdebug_backend.replay_presets)
PRESET_NEEDS = {"drop_camera": "camera", "drop_lidar": "lidar", "drop_radar": "radar", "radar_off": "radar"}


def preset_changes(preset: str, keep: int | None = None) -> list[dict]:
    """Interventions of a named preset (Run Control); ``none`` = parity check."""
    p = (preset or "none").strip().lower()
    if p == "none":
        return []
    if p == "fewer_queries":
        if keep is None or keep < 1:
            raise ValueError("fewer_queries needs keep >= 1 (learned queries that stay on)")
        return [{"op": "disable_slots", "group": "learned", "keep": int(keep)}]
    if p in ("drop_camera", "drop_lidar", "drop_radar"):
        return [{"op": "drop_input", "target": {"drop_camera": "camera_all"}.get(p, p.split("_", 1)[1])}]
    if p == "radar_off":
        # the whole radar path: the sampled radar features AND the radar-initialised queries (drop_radar alone keeps
        # the 32 radar query positions, which are chosen before the head inputs are saved, head_inputs.py)
        return [{"op": "drop_input", "target": "radar"}, {"op": "disable_slots", "group": "radar", "keep": 0}]
    if p == "ego_off":
        return [{"op": "ego_motion", "mode": "no_compensation"}]
    if p == "ego_no_yaw":
        return [{"op": "ego_motion", "mode": "zero_yaw"}]
    if p == "ego_no_translation":
        return [{"op": "ego_motion", "mode": "zero_translation"}]
    if p == "no_memory":
        return [{"op": "clear_memory"}]      # here: an empty memory for every frame, see run()
    if p == "fewer_tracked":
        if keep is None or keep < 1:
            raise ValueError("fewer_tracked needs keep >= 1 (queries carried to the next frame)")
        return [{"op": "disable_slots", "group": "memory", "keep": int(keep)}]
    raise ValueError(f"unknown preset {preset!r}; presets: {', '.join(PRESETS)}")


def model_groups(model: dict | None) -> set[str] | None:
    """Sensor groups (camera | lidar | radar) of a manifest ``model`` from its feature maps; None when it lists none
    (an old run: nothing is known, nothing is refused)."""
    fms = [f for f in (model or {}).get("feature_maps") or [] if isinstance(f, dict)]
    if not fms:
        return None
    out: set[str] = set()
    for f in fms:
        sensor, kind, fid = (str(f.get(k, "")).lower() for k in ("sensor", "kind", "id"))
        if kind == "camera":
            out.add("camera")
        elif "radar" in sensor or "radar" in fid:
            out.add("radar")
        elif "lidar" in sensor or kind == "bev":
            out.add("lidar")
    return out


def has_radar_slots(model: dict | None) -> bool | None:
    """True when ``manifest.model.slot_groups`` has a radar group (``kind`` or ``id`` radar) with ``count`` > 0; None
    when the run lists no sensor feature maps (nothing known). The GT config has a radar BEV map but no radar queries."""
    if model_groups(model) is None:
        return None
    for g in (model or {}).get("slot_groups") or []:
        if isinstance(g, dict) and "radar" in (str(g.get("kind", "")).lower(), str(g.get("id", "")).lower()):
            try:
                if int(g.get("count", 0)) > 0:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def preset_problem(preset: str, model: dict | None) -> str | None:
    """Why ``preset`` cannot run on a run with this manifest ``model`` (None = fine or unknown)."""
    name = (preset or "none").strip().lower()
    need = PRESET_NEEDS.get(name)
    groups = model_groups(model)
    if need is None or groups is None:
        return None
    if need not in groups:
        return f"preset {preset!r} needs a {need} input, but this run has none (it has: {', '.join(sorted(groups)) or 'none'})"
    if name == "radar_off" and not has_radar_slots(model):
        return ("preset 'radar_off' needs radar query slots (manifest slot_groups); this run has a radar input but none, "
                "so there is nothing to switch off: use drop_radar")
    return None


def memory_problem(changes: Sequence[dict], info: dict, frames: int, fixed_places: bool) -> str | None:
    """Why "fewer tracked queries" would not be what it says on this model (None = fine)."""
    if not any(c.get("op") == "disable_slots" and c.get("group") == "memory" for c in changes):
        return None
    if not int(info.get("memory_size") or 0):
        return "this model carries no queries from frame to frame, so there is nothing to switch off"
    if frames > 1:
        return f"this model remembers {frames} frames; only the last one can be switched off here"
    if fixed_places:
        return "this model keeps tracked queries at fixed places (reorder_topk), so the first N are not the N best"
    return None


def silence(box_logits: Any, disabled: Sequence[int]) -> Any:
    """Box scores [B, slots, classes] per layer with the switched-off slots at practically 0: the decoder keeps only the
    best K boxes, and a switched-off slot must not take the place of a live one."""
    def one(x: Any) -> Any:
        x = x.clone()
        x[:, list(disabled)] = -100.0
        return x

    return type(box_logits)(one(x) for x in box_logits) if isinstance(box_logits, (list, tuple)) else one(box_logits)


def check_run_wide(changes: Any) -> list[dict]:
    """The changes, refused when an op is not meaningful on every frame (before ``protocol.normalize``)."""
    if changes is None:
        return []
    if not isinstance(changes, list):
        raise P.InterventionError("changes must be a JSON list of interventions")
    for k, iv in enumerate(changes):
        op = iv.get("op") if isinstance(iv, dict) else None
        if op in NOT_RUN_WIDE:
            raise P.InterventionError(f"changes[{k}] ({op}): not available in a head-only re-run: {NOT_RUN_WIDE[op]}")
        if op is not None and op not in RUN_WIDE_OPS and op in P.OPS:
            raise P.InterventionError(f"changes[{k}] ({op}): not available in a head-only re-run")
    return list(changes)


def post_filter(dets: list[dict], *, disabled: set[int], top_k: int | None) -> list[dict]:
    """Detections after the run-wide changes: switched-off slots leave the output; top-k keeps the best scores."""
    out = [d for d in dets if int(d.get("query", -1)) not in disabled]
    if top_k is not None and top_k >= 0 and len(out) > top_k:
        out = sorted(out, key=lambda d: -float(d.get("score", 0.0)))[:top_k]
    for i, d in enumerate(out):
        d["id"] = i
    return out


def parity(orig: list[dict], new: list[dict]) -> dict:
    """Detections of the full run vs the re-run of the same frame, matched by query slot."""
    a = {int(d["query"]): d for d in orig if "query" in d}
    b = {int(d["query"]): d for d in new if "query" in d}
    common = sorted(set(a) & set(b))
    ds = max((abs(float(a[q]["score"]) - float(b[q]["score"])) for q in common), default=0.0)
    dc = max((math.dist(a[q]["center"][:3], b[q]["center"][:3]) for q in common), default=0.0)
    cls = sum(1 for q in common if int(a[q]["cls"]) != int(b[q]["cls"]))
    return {"n_full": len(a), "n_rerun": len(b), "only_full": len(set(a) - set(b)), "only_rerun": len(set(b) - set(a)),
            "max_score_diff": round(ds, 6), "max_center_diff_m": round(dc, 4), "class_changes": cls}


def parity_summary(rows: Sequence[dict], score_tol: float = 1e-3, center_tol_m: float = 0.01) -> dict:
    """Whole-run parity verdict from the per-frame ``parity`` rows."""
    if not rows:
        return {"frames": 0, "ok": False, "verdict": "no frames compared"}
    worst_s = max(r["max_score_diff"] for r in rows)
    worst_c = max(r["max_center_diff_m"] for r in rows)
    set_diff = sum(r["only_full"] + r["only_rerun"] for r in rows)
    cls = sum(r["class_changes"] for r in rows)
    ok = worst_s <= score_tol and worst_c <= center_tol_m and set_diff == 0 and cls == 0
    return {"frames": len(rows), "ok": ok, "max_score_diff": worst_s, "max_center_diff_m": worst_c,
            "detections_only_in_one": set_diff, "class_changes": cls,
            "verdict": ("parity: the head-only re-run reproduces the full run" if ok else
                        "NO parity: the re-run differs from the full run without changes (dtype, module state or "
                        "non-deterministic kernels); compare variants against this re-run, not the full run")}


def checkpoint_problem(manifest: dict, sha: str | None, allow_other: bool) -> str | None:
    want = manifest.get("checkpoint_sha256")
    if not want or not sha or want == sha:
        return None
    msg = (f"checkpoint sha256 {sha[:12]} differs from the full run's {str(want)[:12]}: the saved features come from "
           "the full run's encoders")
    return None if allow_other else msg + " (--allow-other-checkpoint to run anyway)"


def new_run_id(from_run: str, norm_desc: Sequence[str]) -> str:
    tag = "parity" if not norm_desc else "hr"
    return f"{from_run}__{tag}_{time.strftime('%Y_%m_%d_%H%M%S')}"


# ------------------------------------------------------------------------------------------------ GPU side
def own_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(prog="gtdebug_live.head_replay", add_help=True)
    p.add_argument("--from-run", dest="from_run", required=True, help="run id (artifacts/runs/<id>) with head_inputs/")
    p.add_argument("--preset", default="none", choices=PRESETS)
    p.add_argument("--keep", type=int, default=None, help="fewer_queries: learned queries that stay on; fewer_tracked: queries carried to the next frame")
    p.add_argument("--changes", default=None, help="JSON list of interventions (added after the preset)")
    p.add_argument("--seq", default=None, help="comma-separated sequence ids (default all saved)")
    p.add_argument("--allow-other-checkpoint", dest="allow_other", action="store_true")
    return p.parse_known_args(argv)


def capture_args_from_meta(hm: dict, rest: list[str]) -> list[str]:
    """The capture arguments for the re-run: the caller's ``rest`` plus what the full run recorded in its
    ``head_inputs.json`` (config, checkpoint, level, overrides, data source).

    A run of the ``scene`` source (decision 0005) passes ``--source scene`` so ``build_config`` skips the dataset
    loader path; the saved head inputs already hold everything the data path produced, no scene is read again."""
    rest = list(rest)
    if "--config_name" not in rest and hm.get("config_name"):
        rest += ["--config_name", str(hm["config_name"])]
    if "--checkpoint" not in rest and hm.get("checkpoint"):
        rest += ["--checkpoint", str(hm["checkpoint"])]
    if "--level" not in rest and hm.get("level"):
        rest += ["--level", str(hm["level"])]
    if "--source" not in rest and hm.get("data_source") == "scene":
        rest += ["--source", "scene"]
    missing = [str(o) for o in hm.get("overrides") or [] if str(o) not in rest]
    if missing:   # --overrides is an option of run_capture (repeated ones accumulate): bare tokens would not parse
        rest += ["--overrides", *missing]
    return rest


def main(argv: list[str] | None = None) -> int:
    own, rest = own_args(list(sys.argv[1:] if argv is None else argv))
    from gtdebug_capture import safety
    from gtdebug_capture.head_inputs import read_manifest, saved_frames

    layout = safety.resolve_layout()
    runs = Path(layout.output_root) / "artifacts" / "runs"
    src = runs / own.from_run
    hm = read_manifest(src)
    if hm is None:
        raise SystemExit(f"{src} has no head_inputs/ (run the full capture with EVAL_HEAD_INPUTS=1 / --save-head-inputs)")
    with open(src / "manifest.json", encoding="utf-8") as fh:
        orig = json.load(fh)
    problem = preset_problem(own.preset, orig.get("model"))
    if problem:
        raise SystemExit(problem)
    changes = preset_changes(own.preset, own.keep) + (json.loads(own.changes) if own.changes else [])
    check_run_wide(changes)
    frames = saved_frames(src)
    if own.seq:
        want = {s.strip() for s in own.seq.split(",") if s.strip()}
        frames = {k: v for k, v in frames.items() if k in want}
    if not frames:
        raise SystemExit("no saved head inputs to replay (check --seq)")

    from gtdebug_capture.run_capture import parse_args

    args = parse_args(capture_args_from_meta(hm, rest))
    if getattr(args, "radar_frames_per_sensor", None) is not None:   # the encoders do not run here: k stays that of the full run
        print("WARNING: --radar-frames-per-sensor is ignored by a head-only re-run (the radar encoder output comes from "
              f"the full run, k = {(hm.get('radar_accumulation') or {}).get('voxelizer_frames_per_sensor')})", file=sys.stderr)
        args.radar_frames_per_sensor = None
    if getattr(args, "radar_point_filter", None):   # same: the filter acted on the encoder input of the full run
        print("WARNING: --radar-point-filter is ignored by a head-only re-run (the radar encoder output comes from the "
              f"full run, filter: {(hm.get('radar_point_filter') or {}).get('spec') or 'none'})", file=sys.stderr)
        args.radar_point_filter = None
    return run(args, own, src, orig, hm, frames, changes, layout)


def run(args: Any, own: Any, src: Path, orig: dict, hm: dict, frames: dict, changes: list, layout: Any) -> int:
    import torch
    from gtdebug_capture import run_capture as rc
    from gtdebug_capture import safety
    from gtdebug_capture.bundle_writer import BundleWriter
    from gtdebug_capture.hooks import CaptureHooks, find_sparse_heads
    from gtdebug_capture.integ_ref.runtime import ReferenceRuntime

    from .model_engine import LiveHooks, _rel_dt, _rel_from, _rel_list, _to, effective_rel, engine_info, plan_replay

    sha = rc.sha256_file(args.checkpoint) if args.checkpoint else None
    prob = checkpoint_problem(hm, sha, own.allow_other)
    if prob:
        raise SystemExit(prob)
    run_id = args.run_id or new_run_id(own.from_run, [c.get("op", "") for c in changes])
    run_dir = Path(layout.output_root) / "artifacts" / "runs" / run_id
    safety.assert_output_allowed(run_dir, reference=layout.reference, workspace_root=layout.output_root)
    safety.apply_isolation(run_dir, reference=layout.reference, workspace_root=layout.output_root)
    runtime = ReferenceRuntime()
    config, notes = runtime.build_config(args, run_dir, layout.reference)
    module, _sd_tasks, backend = runtime.build(config)
    if args.checkpoint:
        runtime.load_weights(module, args.checkpoint, args.allow_partial_checkpoint)
    device = torch.device(args.device)
    module.to(device)
    module.eval()
    heads = {tid: (path, head) for tid, path, head in find_sparse_heads(backend.model)}
    tid = hm.get("task_id") or next(iter(heads))
    path, head = heads[tid]
    fh = head._fusion_head   # no radar voxelizer knob here: the saved head inputs carry the full run's setting (hm.radar_accumulation)
    level = rc.effective_level(args.level)
    hooks = CaptureHooks(backend.model, level=level, head=head, head_path=path)
    hooks.register()
    autocast, precision = runtime.autocast(config, args.device, args.no_autocast)

    def load(seq: str, idx: int) -> dict:
        from gtdebug_capture.head_inputs import frame_path

        return torch.load(frame_path(src, seq, idx), map_location="cpu", weights_only=False)

    def forward(inp: Any, mem: Any, plan: dict | None, n: int) -> tuple[dict, Any]:
        hooks.reset_frame()
        with torch.no_grad(), autocast:
            if plan is None:
                out = fh(inp, mem)
            else:
                with LiveHooks(fh, plan, num_slots=n):
                    out = fh(inp, mem)
            boxes = out[0]
            if plan is not None and plan["disabled"]:
                boxes = boxes._replace(box_logits=silence(boxes.box_logits, sorted(plan["disabled"])))
            head.decoder(boxes)   # same call as head.py (inference) -> the decoder hook records the detections
        return hooks.pop_frame(), out[2]

    # model info from the first saved frame (same fields as the What-if model server)
    seq0 = next(iter(frames))
    rec0 = load(seq0, frames[seq0][0])
    raw0, _ = forward(_to(rec0["inp"], device), _to(rec0["mem"], device), None, 0)
    info = engine_info(config, args, tid, _sd_tasks[tid], hooks, raw0, head)
    n = int(info["num_slots"])
    problem = memory_problem(changes, info, int(getattr(fh, "_num_memory_frames", 1)), bool(getattr(fh._memory_manager, "_reorder_topk", False))
                             if getattr(fh, "_memory_manager", None) is not None else False)
    if problem:
        raise SystemExit(problem)
    norm = P.normalize(changes, info, {}, has_range=False)
    post = P.post_params(norm, info)
    learned_start = next((int(g["start"]) for g in info["slot_groups"] if g["kind"] == "learned"), 0)
    plan_all = plan_replay(norm, info, is_focus=True, base_scores=[0.0] * n, num_query=int(fh._num_query),
                           learned_start=learned_start)
    desc = [P.describe(x) for x in norm]
    temporal = int(info.get("memory_size") or 0) > 0

    # the full run's finished record (its counts); the head-inputs meta only has the rules (written before any frame)
    pf_rec = (orig.get("source") or {}).get("radar_point_filter") or hm.get("radar_point_filter")
    writer = BundleWriter(Path(run_dir), run_id=run_id, forbidden_roots=[layout.reference], overwrite=False, live=True,
                          source={"kind": "head_replay", "from_run": own.from_run, "changes": changes,
                                  "described": desc, "checkpoint": args.checkpoint, "checkpoint_sha256": sha,
                                  "config_name": args.config_name, "radar_accumulation": hm.get("radar_accumulation"),
                                  **({"radar_point_filter": pf_rec} if pf_rec else {}),
                                  "head_inputs": {k: hm.get(k) for k in (
                                      "frames", "fp16", "dtypes", "checkpoint_sha256")}})
    model = dict(orig.get("model") or {})
    model["notes"] = [{"id": "HEAD-REPLAY", "level": "info",
                       "text": f"Head-only re-run of {own.from_run}: " + ("; ".join(desc) or "no changes (parity check)")
                       + ". Encoders, data and cameras come from the full run; only the fusion head and the box "
                       "decoder ran."}, *[n for n in model.get("notes") or [] if isinstance(n, dict)]]
    if post.get("score_threshold") is not None and any(x["op"] == "score_threshold" for x in norm):
        model["score_threshold"] = float(post["score_threshold"])
    writer.update_model(**model)
    for note in notes:   # free text (config, overrides): source.notes, as in a capture
        writer.add_note(str(note))
    top_k = int(post["top_k"]) if any(x["op"] == "top_k" for x in norm) and post.get("top_k") is not None else None
    disabled = set(plan_all["disabled"])
    origin = {s["id"]: s for s in orig.get("sequences") or []}
    par_rows: list[dict] = []
    mem_hits = 0
    t0 = time.time()
    done = 0
    total = sum(len(v) for v in frames.values())
    try:
        for seq, idxs in frames.items():
            writer.begin_sequence(seq, name=(origin.get(seq) or {}).get("name"))
            mem = None
            for k, idx in enumerate(idxs):
                rec = load(seq, idx)
                inp = _to(rec["inp"], device)
                if k == 0 or rec.get("first"):
                    mem = _to(rec["mem"], device)
                if plan_all["zero_all_memory"] and temporal:
                    # not only the content: an emptied query would still start where the object was before
                    mem = fh.memory_manager.initialize_memory_state(1, device)
                if plan_all["ego"] is not None and getattr(inp, "rel_odometry", None) is not None:
                    new_rel, changed = effective_rel((_rel_list(inp), _rel_dt(inp)), plan_all["ego"])
                    if changed and new_rel is not None:
                        inp = inp._replace(rel_odometry=_rel_from(inp, new_rel[0], new_rel[1]))
                raw, mem = forward(inp, mem, plan_all if norm else None, n)
                ego = rec.get("ego") or {}
                frame, tensors = rc.frame_record(raw, rec["gt"], ego.get("ego_pose") or IDENTITY, level, rec["src_idx"],
                                                 temporal=temporal)
                frame["detections"] = post_filter(frame["detections"], disabled=disabled, top_k=top_k)
                for key in ("ego_motion", "rel_ego"):
                    if ego.get(key) is not None:
                        frame[key] = ego[key]
                if disabled and frame.get("memory_selected_slots"):
                    mem_hits += sum(1 for s in frame["memory_selected_slots"] if int(s) in disabled)
                full_frame = src / "frames" / seq / f"{idx:06d}.json"
                if not norm and full_frame.is_file():   # parity check; a run with the recorder keeps only some frames
                    with open(full_frame, encoding="utf-8") as fh_json:
                        par_rows.append(parity(json.load(fh_json).get("detections") or [], frame["detections"]))
                writer.write_frame(seq, idx, timestamp_ns=rec["ts"], frame=frame, tensors=tensors)
                done += 1
                if done in (1, 3) or done % 25 == 0:
                    print(f"head replay: frame {done}/{total} ({seq} {idx}) {done / max(1e-6, time.time() - t0):.1f} "
                          "frames/s", flush=True)
    finally:
        hooks.remove()
        if par_rows:
            ps = parity_summary(par_rows)
            writer.add_note(f"parity check: {json.dumps(ps)}")
            print(f"parity: {ps['verdict']} (max score diff {ps['max_score_diff']}, max centre diff "
                  f"{ps['max_center_diff_m']} m, {ps['detections_only_in_one']} detections in only one)", flush=True)
        if disabled:
            writer.add_note(f"fewer queries: switched-off slots were selected into the memory {mem_hits} times "
                            "(the head chooses its memory from its own scores; 0 = they never carried over)")
        writer.add_note(f"head-only re-run: {done} frames in {time.time() - t0:.1f} s; precision {precision}")
        writer.finalize("finished" if done == total else "failed")
    print(f"bundle written: {run_dir} ({done} frames)")
    print(f"open it: sh commands/60_workbench.sh   then the Detections tab, run {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

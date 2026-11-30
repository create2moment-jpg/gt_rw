"""Validation of the capture adapter on the GPU machine (V1, V2, V3 of docs/architecture/DEBUGGER_DESIGN.md Â§10).

V1  Hooks are side-effect free: the same N frames are run twice through the same model, from the same initial
    temporal state, once without hooks and once with all hooks of the chosen level; every model output (all layers
    of FusionHeadOutput, track ids, decoded top-K boxes, the carried MemoryState) must be bit-identical (default) or
    within --atol. Optionally (--dump) the outputs are saved so that two *processes* can be compared
    (--compare A B), e.g. tracer env on vs off: the tracer is decided at import time, so tracer on/off cannot be
    toggled inside one process.
V2  Shapes of the captured tensors match the expected layout (N slots, L layers, C cameras, M feature maps, K top-k).
V3  The cylindrical projection recomputed by ``geometry`` from the captured 3D sample points equals the normalized
    grid the model passes to ``grid_sample``; the latter is captured with a forward hook on
    ``PositionProjector`` (deformable_cross_attention.py:307-361), whose outputs are passed unchanged to
    ``grid_sample`` in ``_sample_features`` (:687-701). ``_sample_features`` is a staticmethod and cannot be hooked,
    so the hook point is the producer of the grid, not the ``grid_sample`` call itself.

Usage (workspace root, model env active)::

    python -B -m gtdebug_capture.equivalence --checkpoint X.ckpt --frames 8 --level detailed
    python -B -m gtdebug_capture.equivalence --compare runA/_env/v1_outputs.pt runB/_env/v1_outputs.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from . import geometry, safety
from .hooks import level_rank


# ----------------------------------------------------------------------------------------------------------------
# pure helpers (stdlib; unit-testable)
# ----------------------------------------------------------------------------------------------------------------


def expected_shapes(n: int, layers: int, cams: int, maps: int, topk: int, embed: int,
                    points: int = 1, weights: bool = False) -> dict[str, list[int]]:
    """Schema tensor shapes (schemas/README.md table; P > 1 adds the point axis at dim 2, rank rules 1.1).

    With cross-attention weights the capture writes q.layer.xattn_w instead of q.layer.sensor_norm."""
    pt = [points] if points > 1 else []
    exp = {
        "q.slot_type": [n],
        "q.track_id": [n],
        "q.num_misses": [n],
        "q.ref_point": [n, 3],
        "q.layer.score": [layers, n],
        "q.layer.cls": [layers, n],
        "q.layer.center": [layers, n, 3],
        "q.layer.size": [layers, n, 3],
        "q.layer.yaw": [layers, n],
        "q.layer.sample_point": [layers, n, *pt, 3],
        "q.layer.cam_uv": [layers, n, *pt, cams, 2],
        "q.layer.cam_valid": [layers, n, *pt, cams],
        "q.layer.sensor_norm": [layers, n, *pt, maps],
        "q.layer.attn_topk_idx": [layers, n, topk],
        "q.layer.attn_topk_w": [layers, n, topk],
        "q.layer.embedding": [layers, n, embed],
    }
    if weights:
        exp["q.layer.xattn_w"] = exp.pop("q.layer.sensor_norm")
    return exp


def check_shapes(index: dict, expected: dict[str, list[int]]) -> dict:
    """Compare an idx.json ``tensors`` block against expected shapes. Missing tensors are reported, not failures."""
    res = {"ok": True, "mismatch": {}, "missing": [], "checked": 0}
    tensors = index.get("tensors", index)
    for name, shape in expected.items():
        if name not in tensors:
            res["missing"].append(name)
            continue
        res["checked"] += 1
        got = list(tensors[name]["shape"])
        if got != list(shape):
            res["ok"] = False
            res["mismatch"][name] = {"expected": shape, "got": got}
    return res


def grid_projection_diff(sample_points: list, cameras: list[dict], model_grid: list) -> dict:
    """V3: recompute the normalized grid per layer/query/camera and compare with the model's grid.

    sample_points [L][N][3], model_grid [L][N][C][2]. Returns max abs diff and count above 1e-4.
    """
    worst, above, total = 0.0, 0, 0
    worst_at = None
    for l_idx, layer in enumerate(sample_points):
        for q, p in enumerate(layer):
            for c, cam in enumerate(cameras):
                un, vn = geometry.project_vehicle_point(p, cam)["grid"]
                mu, mv = model_grid[l_idx][q][c]
                d = max(abs(un - mu), abs(vn - mv))
                total += 1
                if d > 1e-4:
                    above += 1
                if d > worst:
                    worst, worst_at = d, (l_idx, q, c)
    return {"max_abs_diff": worst, "count_above_1e-4": above, "total": total, "worst_at": worst_at}


def compare_flat(a: dict[str, Any], b: dict[str, Any], atol: float, diff_fn) -> dict:
    """Compare two dicts of named arrays with ``diff_fn(x, y) -> (equal: bool, max_abs: float, shape_ok: bool)``."""
    rep = {"ok": True, "atol": atol, "n_compared": 0, "failures": {}, "only_a": [], "only_b": []}
    rep["only_a"] = sorted(set(a) - set(b))
    rep["only_b"] = sorted(set(b) - set(a))
    if rep["only_a"] or rep["only_b"]:
        rep["ok"] = False
    for k in sorted(set(a) & set(b)):
        equal, max_abs, shape_ok = diff_fn(a[k], b[k])
        rep["n_compared"] += 1
        if not shape_ok or (not equal and not (max_abs <= atol)):
            rep["ok"] = False
            rep["failures"][k] = {"max_abs": max_abs, "shape_ok": shape_ok}
    return rep


# ----------------------------------------------------------------------------------------------------------------
# GPU parts
# ----------------------------------------------------------------------------------------------------------------


def _tensor_diff(x: Any, y: Any) -> tuple[bool, float, bool]:
    import torch

    if x.shape != y.shape:
        return False, math.inf, False
    if torch.equal(x, y):
        return True, 0.0, True
    xf, yf = x.double(), y.double()
    both_nan = torch.isnan(xf) & torch.isnan(yf)
    d = (xf - yf).abs().masked_fill(both_nan, 0.0)
    return False, float(d.max()) if d.numel() else 0.0, True


def flatten_outputs(head_out: Any, decoded: Any, memory_state: Any, prefix: str) -> dict[str, Any]:
    """All model outputs of one frame as name -> CPU tensor."""
    out: dict[str, Any] = {}
    fho = head_out.fusion_head_output
    for field in fho._fields:
        v = getattr(fho, field)
        if v is None:
            continue
        if isinstance(v, tuple):
            for i, t in enumerate(v):
                out[f"{prefix}fho.{field}.{i}"] = t.detach().cpu().clone()
        else:
            out[f"{prefix}fho.{field}"] = v.detach().cpu().clone()
    box3d = getattr(decoded, "box3d", decoded)
    for field in box3d._fields:
        v = getattr(box3d, field)
        if hasattr(v, "detach"):
            out[f"{prefix}dec.{field}"] = v.detach().cpu().clone()
    for field in ("velocity_xy", "acceleration_xy", "yaw_rate", "track_id"):
        if hasattr(decoded, field):
            out[f"{prefix}dec.{field}"] = getattr(decoded, field).detach().cpu().clone()
    if memory_state is not None:
        for field in ("token_embedding", "reference_points", "velocities", "track_indices", "num_misses",
                      "max_track_id"):
            out[f"{prefix}mem.{field}"] = getattr(memory_state, field).detach().cpu().clone()
    return out


def run_pass(ctx: dict, batches: list, hooks: Any | None, explain: Any | None = None) -> tuple[dict, list[dict]]:
    """One pass over ``batches``. With ``explain`` (schema 1.3) every frame is also finished by the explain capture
    (DN / attribution replays included) *before* the model outputs and the carried memory are recorded, so V1 also
    proves that the explain replays leave outputs and temporal state unchanged."""
    import torch

    from xtorch_common.datasets.alliance.new_sequence_check import NewSequenceCheck

    from .run_capture import frame_record, transfer

    module, backend, task_id = ctx["module"], ctx["backend"], ctx["task_id"]
    module._new_sequence_check = NewSequenceCheck()
    outputs: dict[str, Any] = {}
    raws: list[dict] = []
    grad_ctx = torch.no_grad() if ctx.get("no_grad") else torch.inference_mode()
    with grad_ctx, ctx["autocast_factory"]():
        # identical start: reset the temporal state of all batch slots *inside* the pass's grad mode. The previous
        # pass left its memory as inference tensors; resetting them in place outside inference mode raises
        # "Inplace update to inference tensor outside InferenceMode" (memory_manager.reset, 1v5r trifocal run).
        module._reset_temporal_state(torch.ones(1, dtype=torch.bool, device=ctx["device"]))
        for i, batch in enumerate(batches):
            b = transfer(module, _clone_tree(batch), ctx["device"])
            if hooks is not None:
                hooks.reset_frame()
            if explain is not None:
                explain.reset_frame()
            preds = module.predict_step(b, i)
            head_out = preds[backend.name][task_id]
            decoded = ctx["head"].decoder(head_out.fusion_head_output)
            if hooks is not None:
                raw = hooks.pop_frame()
                raws.append(raw)
                if explain is not None:
                    frame, _ = frame_record(raw, [], [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)],
                                            ctx["level"], -1, temporal=int(raw.get("num_memory", 0)) > 0)
                    _, x_checks = explain.finish_frame(raw, frame)
                    raw["_explain_checks"] = x_checks
            mem = backend._previous_temporal_state[task_id]
            outputs.update(flatten_outputs(head_out, decoded, mem, f"f{i:03d}."))
    return outputs, raws


def _clone_tree(batch: Any) -> Any:
    import torch
    import tree

    return tree.map_structure(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, batch)


def main(argv: list[str] | None = None) -> int:
    from .run_capture import (
        attention_mode,
        autocast_context,
        build_config,
        build_inference_module,
        default_run_id,
        iterate_batches,
        load_weights,
        parse_args,
        setup_determinism,
        tracer_env_for,
    )

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--frames", type=int, default=8)
    pre.add_argument("--atol", type=float, default=0.0, help="0 = bit-identical required (1e-6 for relaxed)")
    pre.add_argument("--dump", action="store_true", help="save outputs of the hooked pass for cross-process --compare")
    pre.add_argument("--compare", nargs=2, metavar=("A", "B"))
    known, rest = pre.parse_known_args(argv)

    if known.compare:
        import torch

        a, b = (torch.load(p, map_location="cpu") for p in known.compare)
        rep = compare_flat(a, b, known.atol, _tensor_diff)
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1

    args = parse_args(rest)
    args.max_total_frames = known.frames
    layout = safety.resolve_layout()  # workspace or integrated (gt_workbench/gtdebug.toml)
    ws, reference = layout.output_root, layout.reference
    run_dir = Path(args.out) if args.out else ws / "artifacts" / "runs" / ("equiv_" + default_run_id(args.level))
    pythonpath_roots = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    safety.assert_not_inside_any(run_dir, pythonpath_roots)
    extra_env = tracer_env_for(args, run_dir)
    if args.deterministic:
        extra_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    safety.apply_isolation(run_dir, reference=reference, workspace_root=ws, extra_env=extra_env)
    (run_dir / "_env" / "cwd").mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir / "_env" / "cwd")

    import torch

    from .bundle_writer import encode_tensor
    from .convert import tolist
    from .hooks import CaptureHooks

    config, notes = build_config(args, run_dir, reference)
    setup_determinism(config, args.deterministic)
    module, sd_tasks, backend = build_inference_module(config)
    if args.checkpoint:
        notes.append(json.dumps(load_weights(module, args.checkpoint, args.allow_partial_checkpoint)))
    device = torch.device(args.device)
    module.to(device)
    module.eval()

    from .hooks import find_sparse_heads
    from .profiles import select_tasks
    from .run_capture import check_geometry

    heads = {tid: (path, head) for tid, path, head in find_sparse_heads(backend.model)}
    task_id = select_tasks(list(heads), args.task)[0]  # V1-V3 run on one task (the first selected)
    check_geometry(config, args, notes, [task_id])
    batches = [batch for _, _, batch in iterate_batches(config, args)]
    from .explain import effective_level, flags_from_args

    xflags = flags_from_args(args)
    level = effective_level(args.level)
    hooks = CaptureHooks(backend.model, level=level, attn_topk=args.attn_topk, head=heads[task_id][1],
                         head_path=heads[task_id][0])
    hooks._resolve()
    ctx = {
        "module": module, "backend": backend, "task_id": task_id, "device": device, "head": hooks.head,
        "autocast_factory": lambda: autocast_context(config, args.device, args.no_autocast)[0],
        "level": level, "no_grad": xflags.attrib,
    }

    out_a, _ = run_pass(ctx, batches, None)
    hooks.register()
    explain = None
    if xflags.any():  # V1 with the explain hooks *and* the per-frame explain replays
        from .explain.runtime import ExplainCapture
        from .run_capture import task_config

        explain = ExplainCapture(hooks, xflags, task=sd_tasks[task_id], task_config=task_config(config, task_id),
                                 device=device, verify_loss=True)
        explain.register()
    try:
        out_b, raws = run_pass(ctx, batches, hooks, explain)
    finally:
        hooks.remove()
    out_c, _ = run_pass(ctx, batches, None)  # hooks removed again: also proves remove() restores behaviour

    report: dict[str, Any] = {
        "frames": len(batches),
        "level": args.level,
        "attention": attention_mode(args),
        "notes": notes,
        "hook_points": [p.__dict__ for p in hooks.hook_points],
        "V1_hooks_off_vs_on": compare_flat(out_a, out_b, known.atol, _tensor_diff),
        "V1_off_vs_off_after_remove": compare_flat(out_a, out_c, known.atol, _tensor_diff),
    }
    if known.dump:
        torch.save(out_b, run_dir / "_env" / "v1_outputs.pt")

    # V2 / V3 on the captured raw values
    v2, v3, checks = [], [], []
    from .run_capture import frame_record

    for raw in raws:
        frame, tensors = frame_record(raw, [], [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
                                      level, -1, temporal=int(raw.get("num_memory", 0)) > 0)
        checks.append(frame["capture_checks"])
        idx = {"tensors": {}}
        for name, spec in tensors.items():
            _, shape = encode_tensor(spec[1], spec[0], spec[2] if len(spec) > 2 else None)
            idx["tensors"][name] = {"shape": shape}
        n = int(raw["num_slots"])
        exp = expected_shapes(n, hooks.num_layers, len(raw.get("cameras") or []),
                              len(hooks.meta.feature_maps), args.attn_topk, int(hooks.fusion_head._embed_dim),
                              hooks.num_points, hooks.cross_attn_weights)
        v2.append(check_shapes(idx, exp))
        if (level_rank(level) >= level_rank("detailed") and raw.get("grid_cam_norm") and raw.get("sample_point")
                and hooks.num_points == 1):  # V3 compares one grid row per query (P = 1)
            v3.append(grid_projection_diff([tolist(x) for x in raw["sample_point"]], raw["cameras"],
                                           [tolist(x) for x in raw["grid_cam_norm"]]))
    report["V2_shapes"] = {"ok": all(r["ok"] for r in v2), "per_frame": v2}
    report["V3_projection"] = {
        "ok": all(r["max_abs_diff"] <= 1e-4 for r in v3) if v3 else None,
        "tolerance_normalized": 1e-4,
        "per_frame": v3,
        "note": "float32 (model) vs float64 (geometry.py); differences ~1e-6 expected, clamp boundaries exact",
    }
    report["capture_checks"] = checks
    if explain is not None:  # schema 1.3 per-frame checks, evaluated like explain.report on a bundle
        from .explain.report import evaluate_checks

        x_checks = [raw.get("_explain_checks") or {} for raw in raws]
        report["explain"] = evaluate_checks(x_checks, autocast=not args.no_autocast)
        report["explain"]["per_frame"] = x_checks
    ok = report["V1_hooks_off_vs_on"]["ok"] and report["V1_off_vs_off_after_remove"]["ok"] and report["V2_shapes"]["ok"]
    if report["V3_projection"]["ok"] is False:
        ok = False
    if explain is not None and not report["explain"]["ok"]:
        ok = False
    report["ok"] = ok
    path = run_dir / "equivalence_report.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(f"equivalence report: {path}  ok={ok}")
    return 0 if ok else 1


def attention_topk_from_trace(trace_file: Path | str, num_layers: int, topk: int = 8):
    """Convert a TRACE() HDF5 file (``<INTROSPECTION_OUTPUT_DIR>/process_<pid>_trace.h5``) into per-frame
    head-averaged top-k self-attention ``(idx [L,N,K], w [L,N,K])``.

    Group names are ``<counter:09d>_layer<i>_self_attn_weights`` (transformer.py:181-185, tracer :458). Frames are
    delimited by the untagged ``frame_meta_data`` call (head.py:721), present when the tags include ``no_tags``.
    Used to cross-check the hook-based capture (identical tensor, transformer.py:163-185).
    """
    import h5py
    import numpy as np

    frames = []
    current: dict[int, Any] = {}
    with h5py.File(trace_file, "r") as f:
        for name in sorted(f.keys()):
            label = name.split("_", 1)[1]
            if label == "frame_meta_data":
                if current:
                    frames.append(current)
                current = {}
                continue
            if label.startswith("layer") and label.endswith("_self_attn_weights"):
                li = int(label[len("layer"):].split("_", 1)[0])
                w = np.asarray(f[name]["value"])[0]  # [B, Lq, Lk] -> batch 0
                idx = np.argsort(-w, axis=-1)[..., :topk]
                current[li] = (idx.astype("int32"), np.take_along_axis(w, idx, axis=-1).astype("float32"))
    if current:
        frames.append(current)
    out = []
    for fr in frames:
        if len(fr) != num_layers:
            continue
        out.append((np.stack([fr[i][0] for i in range(num_layers)]), np.stack([fr[i][1] for i in range(num_layers)])))
    return out


if __name__ == "__main__":
    sys.exit(main())

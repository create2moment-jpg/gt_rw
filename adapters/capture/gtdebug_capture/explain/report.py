"""Evaluate the schema-1.3 explain checks of a bundle (stdlib; runs on the workstation or the GPU machine).

    python -B -m gtdebug_capture.explain.report <run_dir> [--autocast]

Two kinds of checks (adapters/capture/EXPLAIN_VALIDATION.md):
- **capture checks** recorded per frame by the capture (``frame.capture_checks.explain``): equivalence of the
  recomputations with the reference functions / the model's own outputs, guards (parameters, memory, gradients).
- **bundle checks** recomputed here from the stored tensors: contribution shares sum to 1 − bias share, cost terms
  + bias sum to the stored total, assignments are one-to-one, top-k / memory counts, code ranges, shapes.
- **schema 1.4** (``gtdebug_capture.schema14``): recorder windows merged and consistent with frame levels and
  ``events.jsonl``, patch tensor shapes / dtypes / validity masks / caps, ego-motion fields, live progress files.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# (fp32 tolerance, autocast tolerance); None = boolean / exact checks below
TOLERANCES = {
    "topk_score_max_abs_diff": (1e-6, 1e-6),
    "box_split_max_abs_diff": (1e-4, 1e-3),
    "matching_rel_cost_gap_vs_scipy": (1e-5, 1e-4),
    "contrib.reconstruct_rel": (1e-4, 3e-2),
    "contrib.full_vs_proj_input_max_abs": (1e-5, 5e-2),
    "dn_clean_vs_main_logits_max_abs": (1e-3, 5e-2),
    "attrib_base_vs_main_score_max_abs": (1e-5, 1e-3),
    "attrib_batched_probe_max_abs": (1e-3, 1e-3),
}
MUST_BE_TRUE = ("mem_boost_verified", "mem_scores_equal_compute_max_scores", "memory_state_unchanged",
                "matching_equals_loss_forward")


def _get(d: dict, dotted: str) -> Any:
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def evaluate_checks(per_frame: Iterable[dict], *, autocast: bool = False) -> dict:
    """Aggregate per-frame capture checks: worst value per tolerance key, failures listed with the frame number."""
    worst: dict[str, float] = {}
    failures: list[str] = []
    seen = 0
    for i, chk in enumerate(per_frame):
        chk = chk or {}
        seen += 1
        for key, (tol32, tolac) in TOLERANCES.items():
            v = _get(chk, key)
            if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            worst[key] = max(worst.get(key, 0.0), float(v))
            tol = tolac if autocast else tol32
            if not (float(v) <= tol):
                failures.append(f"frame {i}: {key} = {v} > {tol}")
        for key in MUST_BE_TRUE:
            v = chk.get(key)
            if v is False or isinstance(v, str):  # a string is an error message from the check
                failures.append(f"frame {i}: {key} is {v!r}")
        if chk.get("grads_written"):
            failures.append(f"frame {i}: gradients written to {chk['grads_written'][:3]}")
    return {"ok": not failures, "frames": seen, "worst": worst, "failures": failures, "autocast": autocast}


# ------------------------------------------------------------------------------------------------ bundle checks
_FMT = {"u8": ("B", 1), "i32": ("i", 4), "f16": ("e", 2), "f32": ("f", 4)}


def _reshape(flat: list, shape: list[int]) -> Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    step = len(flat) // shape[0] if shape[0] else 0
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def read_tensors(run_dir: Path, bin_rel: str, names: Iterable[str] | None = None) -> tuple[dict, dict]:
    idx = json.loads((run_dir / bin_rel.replace(".bin", ".idx.json")).read_text(encoding="utf-8"))
    data = (run_dir / bin_rel).read_bytes()
    want = set(names) if names is not None else None
    out = {}
    for name, meta in idx["tensors"].items():
        if want is not None and name not in want:
            continue
        code, _size = _FMT[meta["dtype"]]
        n = math.prod(meta["shape"])
        flat = list(struct.unpack(f"<{n}{code}", data[meta["offset"]: meta["offset"] + meta["nbytes"]]))
        out[name] = _reshape(flat, meta["shape"])
    return idx, out


def bundle_frame_checks(t: dict, shapes: dict, *, max_detections: int | None = None, memory_size: int | None = None,
                        share_tol: float = 1e-3, cost_rel_tol: float = 2e-2) -> list[str]:
    """Problems found in one frame's explain tensors (empty list = ok)."""
    bad: list[str] = []
    if "q.layer.contrib" in t and "q.layer.contrib_bias" in t:
        worst = 0.0
        for layer_idx, layer in enumerate(t["q.layer.contrib"]):
            for n, shares in enumerate(layer):
                b = t["q.layer.contrib_bias"][layer_idx][n]
                if all(s == 0.0 for s in shares) and b == 0.0:
                    continue  # zero update
                worst = max(worst, abs(sum(shares) + b - 1.0))
        if worst > share_tol:
            bad.append(f"contrib shares + bias share deviate from 1 by {worst:.3g}")
    if "m.cost" in t and "m.bias" in t:
        cost, bias = t["m.cost"], t["m.bias"]
        worst = 0.0
        for layer in cost:
            terms, total = layer[:-1], layer[-1]
            for n, row in enumerate(total):
                for g, tot in enumerate(row):
                    if tot is None or (isinstance(tot, float) and (math.isnan(tot) or math.isinf(tot))):
                        continue
                    s = sum(term[n][g] for term in terms) + bias[n]
                    worst = max(worst, abs(s - tot) / max(1.0, abs(tot)))
        if worst > cost_rel_tol:
            bad.append(f"cost terms + bias differ from the stored total by rel {worst:.3g} (f16 storage)")
    if "m.assign" in t:
        for layer_idx, row in enumerate(t["m.assign"]):
            used = [g for g in row if g >= 0]
            if len(used) != len(set(used)):
                bad.append(f"layer {layer_idx}: a GT row is assigned to more than one slot")
            if "m.gt_rows" in t and used and max(used) >= len(t["m.gt_rows"]):
                bad.append(f"layer {layer_idx}: assigned GT row out of range")
    if "post.topk_keep" in t and max_detections is not None:
        k = sum(t["post.topk_keep"])
        if k != min(max_detections, len(t["post.topk_keep"])):
            bad.append(f"top-k keeps {k} slots, expected {max_detections}")
    if "mem.keep" in t and memory_size:
        if sum(t["mem.keep"]) != memory_size:
            bad.append(f"memory keeps {sum(t['mem.keep'])} slots, expected {memory_size}")
        if "mem.kept_by_boost" in t and any(b and not k for b, k in zip(t["mem.kept_by_boost"], t["mem.keep"], strict=False)):
            bad.append("kept_by_boost set for a slot that is not kept")
    if "trk.decision" in t and any(c not in (0, 1, 2, 3, 4) for c in t["trk.decision"]):
        bad.append("trk.decision has codes outside 0..4")
    if "post.rank" in t:
        n = len(t["post.rank"])
        if sorted(t["post.rank"]) != list(range(n)):
            bad.append("post.rank is not a permutation of 0..N-1")
    if "x.slots" in t and "x.ablate_score" in t:
        s = len(t["x.slots"])
        if shapes.get("x.ablate_score", [s])[0] != s:
            bad.append("x.ablate_score rows != len(x.slots)")
    if "dn.group" in t and "dn.gt_row" in t and len(t["dn.group"]) != len(t["dn.gt_row"]):
        bad.append("dn.group / dn.gt_row lengths differ")
    return bad


def frame_consistency(frame: dict, t: dict) -> list[str]:
    """Cross-checks between explain tensors and the 1.x frame / tensors of the same frame."""
    bad: list[str] = []
    dets = frame.get("detections") or []
    if "post.out_index" in t and dets:
        wrong = [d["id"] for d in dets if t["post.out_index"][int(d["query"])] != int(d["id"])]
        if wrong:
            bad.append(f"post.out_index disagrees with detections[].query for {len(wrong)} detections")
    sel = frame.get("memory_selected_slots")
    if "mem.keep" in t and sel and sorted(i for i, k in enumerate(t["mem.keep"]) if k) != sorted(int(s) for s in sel):
        bad.append("mem.keep differs from memory_selected_slots")
    if "trk.decision" in t and "q.track_id" in t:
        alive = {1, 2, 3}
        wrong = sum(1 for d, tid in zip(t["trk.decision"], t["q.track_id"], strict=False) if (d in alive) != (int(tid) != -1))
        if wrong:
            bad.append(f"trk.decision inconsistent with q.track_id for {wrong} slots")
    return bad


def check_bundle(run_dir: Path | str, *, autocast: bool | None = None, max_frames: int | None = None) -> dict:
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    model = man.get("model", {})
    caps = model.get("capabilities", {})
    max_det = model.get("max_detections")
    mem = caps.get("memory_size")
    if autocast is None:
        autocast = "bf16" in man.get("source", {}).get("notes", "") or "16-mixed" in man.get("source", {}).get(
            "notes", "")
    per_frame_checks, problems, n = [], [], 0
    for seq in man.get("sequences", []):
        for fr in seq["frames"]:
            if max_frames is not None and n >= max_frames:
                break
            n += 1
            frame = json.loads((run_dir / "frames" / seq["id"] / f"{fr['index']:06d}.json").read_text(encoding="utf-8"))
            per_frame_checks.append((frame.get("capture_checks") or {}).get("explain") or {})
            if frame.get("tensors"):
                idx, t = read_tensors(run_dir, frame["tensors"], [*_explain_names(), "q.track_id"])
                shapes = {k: v["shape"] for k, v in idx["tensors"].items()}
                found = bundle_frame_checks(t, shapes, max_detections=max_det, memory_size=mem)
                found += frame_consistency(frame, t)
                for p in found:
                    problems.append(f"{seq['id']}/{fr['index']}: {p}")
    cap = evaluate_checks(per_frame_checks, autocast=autocast)
    from ..schema14 import check_schema14  # schema 1.4: recorder, feature patches, ego motion, live files

    s14 = check_schema14(run_dir, max_frames=max_frames)
    return {"ok": cap["ok"] and not problems and s14["ok"], "schema_version": man.get("schema_version"),
            "capabilities": {k: v for k, v in caps.items() if k.startswith("explain_")},
            "capture_checks": cap, "bundle_problems": problems, "frames": n, "schema_1_4": s14}


def _explain_names() -> list[str]:
    from . import TENSOR_SPECS

    return list(TENSOR_SPECS)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gtdebug_capture.explain.report", description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--autocast", action="store_true", default=None, help="use the autocast tolerances")
    p.add_argument("--max_frames", type=int, default=None)
    a = p.parse_args(argv)
    rep = check_bundle(a.run_dir, autocast=a.autocast, max_frames=a.max_frames)
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

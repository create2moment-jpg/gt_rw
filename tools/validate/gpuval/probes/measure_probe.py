"""S6 probe (W28 / W29): head-input bytes per frame, VRAM per resident frame, replay throughput per batch size and
precision, batched replay vs B = 1, the CUDA-OOM fallback and the VRAM tier under a tiny budget.

Loads the model exactly as the live model server does (``gtdebug_live.model_engine.build_engine``: run_capture's
config build, weights, CaptureHooks, WeightGuard), fills the head-input cache for the first ``--frames`` frames of
the first sequence (the encoders run once per frame), then replays only the fusion head. Weights are checked by the
engine's WeightGuard after the replays (``guard``). Writes only ``--json_out`` and below ``--run_dir``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
MB = 2 ** 20


def _leaves(x: Any, out: list) -> list:
    import dataclasses

    import torch

    if x is None:
        return out
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _leaves(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            _leaves(v, out)
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            _leaves(getattr(x, f.name, None), out)
    return out


def _bytes(entry: dict, half: bool) -> int:
    n = 0
    for t in _leaves([entry.get("inp"), entry.get("mem")], []):
        es = int(t.element_size())
        if half and t.is_floating_point() and es >= 4:
            es = 2
        n += int(t.numel()) * es
    return n


def probe(a: argparse.Namespace) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import capture_argv, isolate  # pyrefly: ignore[missing-import]

    _layout, run_dir = isolate(a.run_dir)
    import torch
    from gtdebug_capture.run_capture import parse_args  # pyrefly: ignore
    from gtdebug_live.hwprofile import autocast_for  # pyrefly: ignore
    from gtdebug_live.model_engine import build_engine  # pyrefly: ignore
    from gtdebug_live.vram_tier import TieredHeadCache, TorchOps, is_oom, oom_retry  # pyrefly: ignore

    args = parse_args(capture_argv(a, ["--sequences", "1", "--max_frames", str(a.frames), "--run_id", "gpuval_s6"]))
    args.output_root_path = run_dir
    args.cache_device = "cpu"
    args.precision_mode = "config"
    t0 = time.monotonic()
    eng, _meta = build_engine(args)
    out: dict[str, Any] = {"config_name": a.config_name, "load_seconds": round(time.monotonic() - t0, 1)}
    dev = eng.device
    # ---- fill the head-input cache (encoders once per frame) ---------------------------------------------------
    seq = None
    from gtdebug_capture.run_capture import iterate_batches, sanitize_seq_id  # pyrefly: ignore

    for name, _idx, _batch in iterate_batches(eng.config, args):
        seq = sanitize_seq_id(name, set())
        break
    if seq is None:
        raise SystemExit("no data frames")
    frames = list(range(a.frames))
    t1 = time.monotonic()
    eng.cache.ensure(seq, frames)
    have = [f for f in frames if (seq, f) in eng.cache.frames]
    out["fill"] = {"seq": seq, "frames": len(have), "seconds": round(time.monotonic() - t1, 1),
                   "chain_ok": eng.cache.chain_ok.get(seq)}
    entries = [eng.cache.frames[(seq, f)] for f in have]
    if not entries:
        raise SystemExit("no head inputs cached")
    # ---- bytes per frame (as cached, fp32, and if stored as fp16) -----------------------------------------------
    b32 = [_bytes(e, False) for e in entries]
    b16 = [_bytes(e, True) for e in entries]
    out["head_input"] = {"fp32_mb": round(sum(b32) / len(b32) / MB, 3), "fp16_mb": round(sum(b16) / len(b16) / MB, 3),
                         "max_fp32_mb": round(max(b32) / MB, 3), "frames": len(entries)}
    ops = TorchOps(dev)
    cuda = dev.type == "cuda" and torch.cuda.is_available()
    # ---- VRAM per resident frame (allocator view) --------------------------------------------------------------
    if cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(dev)
        k = min(len(entries), 8)
        resident = [ops.to_device({"inp": e["inp"], "mem": e["mem"]}) for e in entries[:k]]
        torch.cuda.synchronize(dev)
        per = (torch.cuda.memory_allocated(dev) - base) / k / MB
        out["vram_per_frame_mb"] = {"mean": round(per, 3), "frames": k}
        del resident
        torch.cuda.empty_cache()
    # ---- replay throughput per precision and batch size ---------------------------------------------------------
    precisions = ["fp32", "fp16"] + (["bf16"] if cuda and torch.cuda.is_bf16_supported() else [])
    batches = [int(x) for x in a.batches.split(",") if x.strip()]
    cached = entries[min(1, len(entries) - 1)]
    rep: dict[str, Any] = {}
    for prec in precisions:
        eng.autocast = autocast_for(prec, str(dev))
        row1 = None
        rp: dict[str, Any] = {"rows_per_s": {}, "ms_per_forward": {}, "peak_mb": {}}
        for b in batches:
            rows = [{"slot": None, "spec": None}] * b
            base, raws = 0, []
            try:
                eng._rows_forward(cached, rows)            # warm-up
                if cuda:
                    torch.cuda.synchronize(dev)
                    torch.cuda.reset_peak_memory_stats(dev)
                    base = torch.cuda.memory_allocated(dev)
                t = time.perf_counter()
                for _ in range(a.reps):
                    raws = eng._rows_forward(cached, rows)
                if cuda:
                    torch.cuda.synchronize(dev)
                dt = time.perf_counter() - t
                rp["rows_per_s"][str(b)] = round(b * a.reps / dt, 2)
                rp["ms_per_forward"][str(b)] = round(1000 * dt / a.reps, 2)
                if cuda:
                    peak = (torch.cuda.max_memory_allocated(dev) - base) / MB
                    rp["peak_mb"][str(b)] = round(peak, 1)
                    rp["mb_per_row"] = round(peak / b, 2)
                ls = raws[0]["layer_score"][-1]
                vals = [float(v) for v in (ls.tolist() if hasattr(ls, "tolist") else ls)]
                if b == 1:
                    row1 = vals
                elif row1 is not None:
                    d = max(abs(x - y) for x, y in zip(vals, row1, strict=False))
                    rp["batched_vs_b1_max_abs"] = max(rp.get("batched_vs_b1_max_abs", 0.0), d)
            except Exception as e:
                if is_oom(e):
                    rp["oom_at_batch"] = b
                    if cuda:
                        torch.cuda.empty_cache()
                    break
                raise
        rep[prec] = rp
    out["replay"] = rep
    # ---- CUDA OOM fallback: a real OOM at a large batch, halving until it fits ---------------------------------
    if cuda:
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info(dev)
        chunk = int(free // 3)
        stats: dict[str, Any] = {}
        tried: list[int] = []

        def alloc(bb: int) -> int:
            tried.append(bb)
            x = torch.empty(bb * chunk, dtype=torch.uint8, device=dev)
            n = int(x.numel())
            del x
            return n

        try:
            got = oom_retry(alloc, 8, on_oom=torch.cuda.empty_cache, stats=stats)
            out["oom_fallback"] = {"ok": stats.get("oom_retries", 0) >= 1 and tried[-1] < 8, "tried": tried,
                                   "allocated_mb": round(got / MB), "retries": stats.get("oom_retries", 0)}
        except Exception as e:
            out["oom_fallback"] = {"ok": False, "tried": tried, "error": f"{type(e).__name__}: {e}"[:300]}
        torch.cuda.empty_cache()
        # ---- VRAM tier with a tiny budget: entries demote to host / disk and read back identical ---------------
        fb = max(b32)
        tier = TieredHeadCache(ops, vram_budget_bytes=int(1.5 * fb), host_budget_bytes=int(1.5 * fb),
                               disk_dir=str(run_dir / "tier_probe"), pinned=True)
        src = entries[: min(4, len(entries))]
        for i, e in enumerate(src):
            tier[("t", i)] = {"inp": e["inp"], "mem": e["mem"], "gt": None}
            tier.prefetch(("t", i))
        st = tier.status()
        same = True
        for i, e in enumerate(src):
            got_e = tier[("t", i)]
            for x, y in zip(_leaves([got_e["inp"], got_e["mem"]], []), _leaves([e["inp"], e["mem"]], []), strict=False):
                if not torch.equal(x.detach().cpu(), y.detach().cpu()):
                    same = False
        out["tier_small_budget"] = {"ok": same and (st["disk_mb"] > 0 or st["host_mb"] > 0), "roundtrip_equal": same,
                                    "status": st}
    out["guard"] = eng.guard.check("gpuval S6 end") if eng.guard is not None else None
    out["hw_plan"] = {k: v for k, v in eng.hw.items() if k != "reasons"}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import add_common, guarded_main  # pyrefly: ignore[missing-import]

    add_common(ap)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    return guarded_main(lambda: probe(a), a.json_out)


if __name__ == "__main__":
    sys.exit(main())

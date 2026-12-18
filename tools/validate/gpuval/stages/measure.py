"""S6 W28 / W29 measurements: head-input bytes per frame (fp32 / fp16) per config, VRAM per resident frame, replay
throughput per batch size and precision, the CUDA-OOM fallback, the VRAM tier under a tiny budget. The measured
values are written to ``<out>/hardware.measured.json`` and (unless --no-write-measured) ``config/hardware.measured.json``,
which the hardware policy reads (backend/gtdebug_backend/hardware/policy.py ``apply_measured``)."""
from __future__ import annotations

from pathlib import Path

from .. import measured as M
from ..core import FAIL, INFO, PASS, WARN, Runner, StageCtx
from ..env import WS
from .common import (
    DEFAULT_CONFIG,
    data_argv,
    frames,
    is_1v5r_config,
    model_1v5r,
    opt,
    probe_cmd,
    probe_out,
    read_json,
    work,
)


def _measure(sc: StageCtx, tag: str, config: str, checkpoint: str, last: bool = True) -> dict | None:
    r = sc.runner
    js = probe_out(r, f"s6_measure_{tag}")
    batches = "1,4,16" if r.quick else "1,2,4,8,16,32"
    cmd = probe_cmd(r, "measure_probe.py", js, "--run_dir", str(work(r) / f"_s6_{tag}"),
                    "--frames", str(frames(r, cap=8, quick=4)), "--batches", batches,
                    "--reps", "3" if r.quick else "5", *data_argv(r, config=config, checkpoint=checkpoint))
    sc.run(f"measure_{tag}", cmd, cwd=str(work(r)), timeout_s=sc.remaining() * (0.95 if last else 0.6))
    return read_json(js)


def s6_measure(sc: StageCtx) -> None:
    r = sc.runner
    per: dict[str, dict] = {}
    main = str(opt(r, "config_name") or DEFAULT_CONFIG)
    cfgs: list[tuple[str, str, str]] = [("1v5r" if is_1v5r_config(main) else "gt", main, str(opt(r, "checkpoint")))]
    one = model_1v5r(r)
    if one and one[0] != main:
        cfgs.append(("1v5r", one[0], one[1]))
    gt_cfg, gt_ck = opt(r, "config_gt"), opt(r, "checkpoint_gt")
    if gt_cfg and gt_ck and gt_cfg != main:
        cfgs.append(("gt", str(gt_cfg), str(gt_ck)))   # the largest config bounds the hardware estimates
    for i, (tag, cfg, ck) in enumerate(cfgs):
        doc = _measure(sc, tag, cfg, ck, last=i == len(cfgs) - 1)
        ok = bool(doc and doc.get("ok"))
        sc.ok(f"measure_{tag}", f"measurement probe on {cfg}", ok, value=None if ok else (doc or {}).get("error"),
              detail=((doc or {}).get("traceback") or "")[-1200:])
        if not ok or doc is None:
            continue
        per[cfg] = doc
        hi = doc.get("head_input") or {}
        vr = (doc.get("vram_per_frame_mb") or {}).get("mean")
        sc.number(f"{tag}.head_input_fp32_mb", hi.get("fp32_mb"))
        sc.number(f"{tag}.head_input_fp16_mb", hi.get("fp16_mb"))
        sc.number(f"{tag}.vram_per_frame_mb", vr)
        sc.check(f"W28_bytes_{tag}", f"W28: head-input bytes per frame ({cfg})", INFO,
                 f"fp32 {hi.get('fp32_mb')} MB, fp16 {hi.get('fp16_mb')} MB, VRAM/frame {vr} MB")
        rep = doc.get("replay") or {}
        for prec, rp in rep.items():
            best = max((v for v in (rp.get("rows_per_s") or {}).values()), default=None)
            sc.number(f"{tag}.{prec}.rows_per_s_max", best)
            sc.check(f"W29_replay_{tag}_{prec}", f"W29: replay throughput {prec} ({cfg})", INFO,
                     rp.get("rows_per_s"), detail=f"ms/forward {rp.get('ms_per_forward')}, peak MB {rp.get('peak_mb')}"
                     f", MB/row {rp.get('mb_per_row')}, OOM at {rp.get('oom_at_batch')}", data=rp)
            d = rp.get("batched_vs_b1_max_abs")
            if d is not None:
                tol = 1e-3 if prec == "fp32" else 5e-3
                sc.ok(f"batched_vs_b1_{tag}_{prec}", f"batched rows == B=1 ({prec})", d <= tol, value=d,
                      criterion=f"<= {tol:g}")
        oom = doc.get("oom_fallback")
        if oom is not None:
            sc.ok(f"oom_fallback_{tag}", "CUDA OOM at a large batch -> release + halve until it fits (oom_retry)",
                  oom.get("ok"), value=oom)
        tier = doc.get("tier_small_budget")
        if tier is not None:
            sc.ok(f"tier_small_budget_{tag}", "VRAM tier with a 1.5-frame budget: demotes to host / disk, reads back "
                  "bit-identical", tier.get("ok"), value={k: (tier.get("status") or {}).get(k) for k in
                                                          ("gpu_mb", "host_mb", "disk_mb", "demotions_gpu")})
        g = doc.get("guard") or {}
        sc.ok(f"weights_{tag}", "weights unchanged after the measurement replays (WeightGuard)",
              g.get("weights_unchanged") if g else None, value=g, blocks=True)
    if not per:
        return
    hw = r.shared.get("hardware") or {}
    me = r.shared.get("model_env") or {}
    doc = M.build(per, gpu={"gpus": hw.get("gpus")}, torch_info={"torch": (me.get("torch") or {}).get("version"),
                                                                 "cuda": (me.get("cuda") or {}).get("version")},
                  workspace_commit=(r.shared.get("git") or {}).get("commit"))
    local = M.write(doc, Path(r.out_dir) / M.FILE_NAME)
    sc.number("estimates", doc["estimates"])
    if not doc["estimates"]:
        sc.check("measured_values", "measured values for the hardware policy", WARN, None,
                 detail="no usable numbers (no CUDA?)")
        return
    target = WS / "config" / M.FILE_NAME
    if r.dry_run or opt(r, "no_write_measured"):
        sc.check("measured_values", "measured values written for the hardware policy", INFO, local,
                 detail=f"not copied to {target} (--no-write-measured)")
    else:
        M.write(doc, target)
        r.shared.setdefault("extra_writes", []).append(str(target))
        _policy_reads(sc, target, doc)


def _policy_reads(sc: StageCtx, target: Path, doc: dict) -> None:
    """The policy picks the file up (fresh load in a child, not this process's cached policy)."""
    import json
    import subprocess
    import sys

    code = ("import json,sys; sys.path.insert(0, 'backend'); from gtdebug_backend.hardware import policy as P; "
            "p = P.load_policy(); print(json.dumps({'estimates': p['estimates'], 'measured': p.get('_measured')}))")
    try:
        out = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=str(WS), capture_output=True, text=True,
                             timeout=60).stdout
        got = json.loads(out.strip().splitlines()[-1])
    except Exception as e:
        sc.check("measured_values", "the hardware policy reads the measured values", FAIL, f"{type(e).__name__}: {e}")
        return
    keys = (got.get("measured") or {}).get("keys") or []
    ok = sorted(keys) == sorted(doc["estimates"]) and all(
        abs(got["estimates"][k] - v) < 1e-9 for k, v in doc["estimates"].items())
    sc.check("measured_values", "measured values written and read by the hardware policy", PASS if ok else FAIL,
             str(target), detail=json.dumps(got)[:400])


def plan(r: Runner) -> list[str]:
    return ["probes/measure_probe.py on the main config (1v5r trifocal by default; plus --config-1v5r / --config-gt): build_engine as the live server, cache "
            "N frames, bytes/frame fp32/fp16, VRAM/frame, replay rows/s per batch {1..32} x {fp32, fp16, bf16}, "
            "batched == B=1, real CUDA OOM -> oom_retry, VRAM tier with a tiny budget",
            "write <out>/hardware.measured.json and config/hardware.measured.json (unless --no-write-measured); "
            "check the hardware policy reads it"]


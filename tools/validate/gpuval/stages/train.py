"""S7 training probe (features/training_timeline.md T0-T5): T0 import + registration, T1 toy equivalence (1 GPU and,
with 2 GPUs, DDP), T2 compare of two real deterministic runs when given (--t2-metrics / --t2-ckpt), T3 smoke run
through the change set's launcher only with --with-train (needs --train-args)."""
from __future__ import annotations

import shlex
from pathlib import Path

from .. import bundles as B
from ..core import FAIL, SKIP, WARN, Runner, StageCtx
from ..env import WS
from .common import opt, py, read_json, work

LAUNCHER_DIR = WS / "integration_package" / "changesets" / "training_probe" / "deliver"


def s7_train(sc: StageCtx) -> None:
    r = sc.runner
    cwd = work(r) / "_s7"
    cwd.mkdir(parents=True, exist_ok=True)
    res = sc.run("T0_register", [py(r), "-B", "-c", "from gtdebug_capture.probe import register; print(register())"],
                 timeout_s=300, cwd=str(cwd))
    sc.ok("T0_register", "T0: probe import + CallbackRegistry registration", res.ok, value=res.tail(1)[:200])
    steps = "30" if r.quick else "60"
    res = sc.run("T1_toy", [py(r), "-B", "-m", "gtdebug_capture.probe.equivalence", "toy", "--steps", steps,
                            "--every", "7", "--devices", "1"], cwd=str(cwd), timeout_s=1800)
    sc.ok("T1_toy", "T1: toy training with / without the probe bit-identical (1 GPU)", res.ok,
          value=f"rc={res.returncode}, {res.duration_s:.0f} s", detail=res.tail(8) if not res.ok else "")
    if r.caps.get("gpus2"):
        res = sc.run("T1_toy_ddp", [py(r), "-B", "-m", "gtdebug_capture.probe.equivalence", "toy", "--steps", steps,
                                    "--every", "7", "--devices", "2", "--strategy", "ddp"], cwd=str(cwd),
                     timeout_s=2400)
        sc.ok("T1_toy_ddp", "T1: toy equivalence with DDP on 2 GPUs", res.ok, value=f"rc={res.returncode}",
              detail=res.tail(8) if not res.ok else "")
    else:
        sc.check("T1_toy_ddp", "T1: toy equivalence with DDP on 2 GPUs", SKIP, None, detail="fewer than 2 GPUs")
    m, c = opt(r, "t2_metrics"), opt(r, "t2_ckpt")
    if m and c:
        res = sc.run("T2_compare", [py(r), "-B", "-m", "gtdebug_capture.probe.equivalence", "compare",
                                    "--metrics", *m, "--ckpt", *c], cwd=str(cwd), timeout_s=1800)
        sc.ok("T2_compare", "T2: real runs probe off / on bit-identical (losses, checkpoints)", res.ok,
              value=f"rc={res.returncode}", detail=res.tail(8))
    else:
        sc.check("T2_compare", "T2: real-run equivalence", SKIP, None,
                 detail="needs two deterministic training runs (probe off / on): --t2-metrics A B --t2-ckpt A B")
    if opt(r, "with_train"):
        _t3(sc, cwd)
    else:
        sc.check("T3_smoke", "T3: 2-GPU smoke training with the probe", SKIP, None, detail="--with-train not given")


def _t3(sc: StageCtx, cwd: Path) -> None:
    r = sc.runner
    targs = shlex.split(opt(r, "train_args") or "")
    if not targs:
        sc.check("T3_smoke", "T3: smoke training", FAIL, None, detail="--with-train needs --train-args '<train.py args>'")
        return
    out = work(r) / "trainprobe"
    toml = cwd / "training_probe.toml"
    toml.write_text("[training_probe]\nenabled = true\nevery_n_steps = 100\non_checkpoint = true\n"
                    f"at_train_end = true\noutput_root = {str(out)!r}\ntraining_run_id = \"gpuval_t3\"\n"
                    "sequences = \"2\"\nframes_per_sequence = 4\nwarmup_frames = 4\n", encoding="utf-8")
    env = r.child_env()
    env["PYTHONPATH"] = str(LAUNCHER_DIR) + (";" if __import__("os").name == "nt" else ":") + env.get("PYTHONPATH", "")
    cmd = [py(r), "-B", "-m", "gt_workbench_train_probe", *targs, "--overrides", "trainer.max_steps=300",
           f"trainer.callbacks.GtWorkbenchProbe.config_file={toml}"]
    res = sc.run("T3_smoke", cmd, cwd=str(cwd), env=env)
    idx = read_json(out / "_trainprobe" / "gpuval_t3" / "index.json") or {}
    steps = idx.get("steps") or idx.get("probes") or []
    sc.ok("T3_smoke", "T3: 300-step training with the probe: 3+ probe bundles, index written", res.ok and
          len(steps) >= 3, value=f"rc={res.returncode}, {len(steps)} probe steps", fail_status=FAIL if not res.ok
          else WARN)
    opened = [B.open_with_store(p) for p in sorted(out.glob("gpuval_t3__*"))[:3]]
    if opened:
        sc.ok("T3_bundles_open", "T3: probe bundles open in the backend store", all(o["ok"] for o in opened),
              value=f"{sum(o['ok'] for o in opened)}/{len(opened)}")


def plan(r: Runner) -> list[str]:
    return ["python -B -c 'from gtdebug_capture.probe import register; print(register())' (T0)",
            "python -B -m gtdebug_capture.probe.equivalence toy --steps 60 --every 7 [--devices 2 --strategy ddp] (T1)",
            "(with --t2-metrics/--t2-ckpt) equivalence compare (T2)",
            "(with --with-train --train-args ...) gt_workbench_train_probe, max_steps=300, probe every 100 (T3)"]


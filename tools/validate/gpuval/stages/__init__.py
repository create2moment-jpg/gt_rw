"""The stage list S0-S8 + the final integrity stage, with time boxes and A6000 duration estimates (minutes).

Estimates assume the A6000 48 GB / 128 GB / NVMe target, ``--frames 20`` and the tiny_test split; budgets are the
time boxes (about 2.5x the estimate) after which a stage's children are killed and the next stage starts.
"""
from __future__ import annotations

from ..core import Stage
from . import capture, data, host, live, measure, train, workbench

ALL_NEEDS_MODEL = ("torch", "cuda", "checkpoint", "reference", "data")


def build() -> list[Stage]:
    return [
        Stage("S0", "environment", host.s0_environment, budget_min=75, quick_budget_min=75, dry_ok=True,
              estimate_min=2, quick_estimate_min=2,
              plan=lambda r: ["hardware report (backend/gtdebug_backend/hardware)", "probes/model_env.py (torch, CUDA, "
                              "cuDNN, lightning, scipy, hungarian_cuda, reference packages)",
                              "integrity.py manifest --no-hash -> run-local snapshot; verify --quick (before)",
                              "disk class of out / work roots, git commit, checkpoint sha256"],
              describe="hardware, torch/CUDA/cuDNN, GPUs, free VRAM, reference config, integrity snapshot, disks, git"),
        Stage("S1", "data (Loomy, frame spacing, F-58, 250-box cap, F-94)", data.s1_data, budget_min=30,
              quick_budget_min=15, needs=("torch", "reference", "data"), plan=data.plan, estimate_min=6,
              quick_estimate_min=3,
              describe="config loads, N frames iterate, dt histogram, EgoMotionData, check_lidar_nan, box cap, F-94"),
        Stage("S2", "capture equivalence (V1-V3) + bundles", capture.s2_capture, budget_min=45, quick_budget_min=25,
              needs=ALL_NEEDS_MODEL, plan=capture.plan_s2, estimate_min=12, quick_estimate_min=8,
              describe="hooks on/off bit-identical at standard + detailed, captures open through the store API"),
        Stage("S3", "explain (E0-E7)", capture.s3_explain, budget_min=75, quick_budget_min=40, needs=ALL_NEEDS_MODEL,
              plan=capture.plan_s3, estimate_min=25, quick_estimate_min=15,
              describe="scores/top-k, matching == loss assignment, contributions 1e-4, DN, attribution, rollout"),
        Stage("S4", "recorder / patches / ego (R0-R6, P0-P5)", capture.s4_recorder, budget_min=90,
              quick_budget_min=40, needs=ALL_NEEDS_MODEL, plan=capture.plan_s4, estimate_min=30, quick_estimate_min=10,
              describe="recorder off by default, ego sources + consistency, triggers, memory cap, live following, "
                       "Ctrl-C, patches, contact sheet (manual)"),
        Stage("S5", "live model server (L0-L6)", live.s5_live, budget_min=60, quick_budget_min=30,
              needs=ALL_NEEDS_MODEL, plan=live.plan, estimate_min=20, quick_estimate_min=8,
              describe="bind / Host / output-root refusals, baseline == capture, ablations, stride, batched == B=1, "
                       "OOM path, Server-Timing gpu_*, timing per precision"),
        Stage("S6", "W28/W29 measurements", measure.s6_measure, budget_min=30, quick_budget_min=20,
              needs=ALL_NEEDS_MODEL, plan=measure.plan, estimate_min=10, quick_estimate_min=6,
              describe="head-input MB/frame fp32/fp16, VRAM/frame, rows/s per batch x precision, OOM retry, tier; "
                       "writes config/hardware.measured.json"),
        Stage("S7", "training probe (T0-T3)", train.s7_train, budget_min=30, quick_budget_min=15,
              needs=("torch", "lightning"), plan=train.plan, estimate_min=5, quick_estimate_min=3,
              describe="registration, toy equivalence 1 GPU (+ DDP on 2), optional real-run compare / smoke run"),
        Stage("S8", "workbench smoke at scale", workbench.s8_workbench, budget_min=30, quick_budget_min=20,
              dry_ok=True, plan=workbench.plan, estimate_min=8, quick_estimate_min=6,
              describe="backend on a free port, bundles over HTTP, frame-switch probe, Server-Timing, guard, RSS"),
        Stage("S9", "final integrity (reference + checkpoint unchanged)", host.s9_final, budget_min=65, final=True,
              dry_ok=True, estimate_min=1, quick_estimate_min=1,
              plan=lambda r: ["integrity.py verify --quick vs the S0 snapshot", "checkpoint sha256 unchanged"],
              describe="reference unchanged by the run (also after Ctrl-C), checkpoint file unchanged"),
    ]


def estimate(stages: list[Stage], quick: bool) -> float:
    return sum((s.quick_estimate_min if quick and s.quick_estimate_min is not None else s.estimate_min)
               for s in stages)

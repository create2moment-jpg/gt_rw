"""Synthetic Lightning-style training logs for the Training & Loss tab (deterministic, stdlib only).

    py -3.13 -I -B tools\\synth\\make_synthetic_training_log.py                 # all scenarios -> artifacts/training/
    py -3.13 -I -B tools\\synth\\make_synthetic_training_log.py --scenario gt_imbalance --out artifacts/training
    py -3.13 -I -B tools\\synth\\make_synthetic_training_log.py --list

Each scenario writes ``<out>/<name>/csv/<experiment>/version_0/metrics.csv`` (the layout of Lightning's CSVLogger,
reference runner, S6 in integrations/gtwb_integ_ref/SOURCES.md) plus ``<name>/training_meta.json`` (config constants, injected
effects). Column names follow the real logger: ``train_<task>/<subloss>/{unweighted_loss, weighted_loss,
weighted_loss_no_reg, uncertainty_weight_log_sigma}``, ``train_total_loss``, ``lr-AdamW`` in separate rows
(LearningRateMonitor), ``*_epoch`` rows at epoch ends, optionally ``grad_2.0_norm_total`` (instrumented runs).

The simulation (not the real model; numbers are illustrative):
- each sub-loss decays from L0 to a floor with LR-weighted progress, multiplicative log-normal batch noise and
  optional spikes / zero batches / scale jumps;
- the log-sigmas are optimised by AdamW (betas 0.9/0.999, eps 1e-5, decoupled weight decay 0.01) on the exact
  UW objective ``W (L / (c e^{2s} + 1e-10) + s)`` (``uncertainty_weighted_task_loss.py:196-200``);
- the global gradient norm is ``sqrt(G_net^2 + sum g_s^2)`` with ``G_net ~ kappa * sum eff_i L_i^0.8``; global norm
  clipping (``gradient_clip_val``) scales every gradient incl. the log-sigma gradients before Adam;
- LR = SequentialLR(LinearLR 0.1 -> 1 over T_w, cosine to 0.001 lr over all estimated steps) (``RT/:1595-1607``).

Scenarios: gt_reference (F-04 fixed, grad norm logged), gt_short_warmup (warmup = int(0.15 * release epoch
length) as implemented, F-04; post-warmup spikes; NaN-gradient warnings in a text log), gt_imbalance (log-sigmas
optimised with 1% LR plus a 6x jump of the DN box loss at 40% of training), r1v5r_reference (SD task weight 42 +
occupancy 12.2, camera centerness often 0, clipping always active, F-83).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True

SD = "multiviewbox3d_embd"   # SD task id (inference, see profiles.SD_TASK_ID)
C_CLS, C_REG = 1.0, 2.0


def _sd_fusion(layers=4):
    out = []
    for l in range(layers):
        out += [(f"d{l}_loss_cls", C_CLS, 1.5, 2.2, 0.62 - 0.05 * l, 0.10, 1.0, 0.0),
                (f"d{l}_loss_bbox", C_REG, 1.5, 5.5, 1.25 - 0.10 * l, 0.12, 0.9, 0.0),
                (f"d{l}_dn_loss_cls", C_CLS, 1.5, 1.1, 0.42 - 0.02 * l, 0.12, 1.3, 0.0),
                (f"d{l}_dn_loss_bbox", C_REG, 1.5, 3.2, 0.75 - 0.05 * l, 0.12, 1.2, 0.0)]
    return out


# (name, c, post_uw_weight, L0, floor, noise sigma, rate multiplier, zero fraction)
_CAMERA = [("camera_head_0_class_loss", C_CLS, 0.5, 1.0, 0.35, 0.12, 1.0, 0.0),
           ("camera_head_0_bbox_l1_loss", C_REG, 0.5, 0.8, 0.25, 0.12, 1.0, 0.0),
           ("camera_head_0_bbox_giou_loss", C_REG, 0.5, 0.9, 0.40, 0.10, 0.9, 0.0),
           ("camera_head_0_centerness_loss", C_CLS, 0.5, 0.6, 0.50, 0.08, 0.6, 0.45),
           ("camera_head_0_center_loss", C_REG, 0.5, 0.5, 0.20, 0.12, 1.0, 0.0)]
_RADAR = [("radar_head_objectness_loss", C_CLS, 1.0, 0.5, 0.18, 0.10, 1.0, 0.0),
          ("radar_head_class_loss", C_CLS, 1.0, 0.9, 0.40, 0.12, 0.9, 0.0),
          ("radar_head_delta_center_xy_loss", C_REG, 1.0, 1.2, 0.50, 0.12, 1.0, 0.0),
          ("radar_head_delta_front_xy_loss", C_REG, 1.0, 1.4, 0.60, 0.12, 1.0, 0.0),
          ("radar_head_z_center_loss", C_REG, 1.0, 0.30, 0.12, 0.10, 1.1, 0.0),
          ("radar_head_width_loss", C_REG, 1.0, 0.25, 0.10, 0.10, 1.1, 0.0),
          ("radar_head_height_loss", C_REG, 1.0, 0.20, 0.08, 0.10, 1.1, 0.0)]
# Occupancy names are illustrative (the real ones come from get_subloss_name in the occupancy config).
_OCC = []
for _head in ("mid", "near"):
    _OCC += [(f"{_head}_semantic_loss", C_CLS, 1.0, 1.6, 0.55, 0.10, 1.0, 0.0),
             (f"{_head}_visibility_loss", C_CLS, 1.0, 0.7, 0.30, 0.10, 1.0, 0.0),
             (f"{_head}_height_loss", C_REG, 1.0, 0.9, 0.35, 0.10, 1.0, 0.0),
             (f"{_head}_height_gradient_edge_aware_loss", C_REG, 1.0, 0.4, 0.20, 0.10, 0.9, 0.0),
             (f"{_head}_motion_loss", C_REG, 1.0, 0.3, 0.12, 0.12, 0.9, 0.0)]
_OCC += [("refinement_height_loss", C_REG, 1.0, 0.8, 0.30, 0.10, 1.0, 0.0),
         ("refinement_semantic_loss", C_CLS, 1.0, 1.4, 0.50, 0.10, 1.0, 0.0)]

GT_REGISTERED = 4 * 5 * 1.5 + 7 * 1.0           # SD/task.py:833-913 with 4 layers, no camera head -> 37
V5_REGISTERED = 4 * 5 * 1.5 + 5 * 0.5 + 7 * 1.0  # one camera head -> 39.5

SCENARIOS = {
    "gt_reference": {
        "profile": "gt", "description": "GT-like, F-04 fixed (warmup = 15% of the GT epoch), grad norm logged",
        "epoch_length": 12500, "epochs": 8, "log_every": 250, "warmup": "own", "log_grad": True,
        "spike_rate": 2e-5, "sigma_lr_scale": 1.0, "kappa": 3.0, "seed": 11},
    "gt_short_warmup": {
        "profile": "gt", "description": "GT-like as implemented: warmup = int(0.15 * release epoch length 5078) = 761 "
                                        "steps (6% of the GT epoch, F-04); spike cluster after warmup; NaN warnings",
        "epoch_length": 12500, "epochs": 8, "log_every": 250, "warmup": "release", "release_epoch_length": 5078,
        "log_grad": False, "spike_rate": 2e-5, "post_warmup_spike_rate": 1e-3, "spike_decay": 0.995, "sigma_lr_scale": 1.0,
        "kappa": 3.0, "seed": 12, "nan_log": True},
    "gt_imbalance": {
        "profile": "gt", "description": "GT-like with an imbalance: log-sigmas optimised at 1% of the LR (e.g. a separate "
                                        "param group) and the DN box loss jumping 6x at 40% of training",
        "epoch_length": 12500, "epochs": 8, "log_every": 250, "warmup": "own", "log_grad": True,
        "spike_rate": 2e-5, "sigma_lr_scale": 0.01, "kappa": 3.0, "seed": 13,
        "jump": {"kind": "dn_loss_bbox", "at_frac": 0.4, "factor": 6.0}},
    "r1v5r_reference": {
        "profile": "1v5r", "description": "1v5r-like: SD (task weight 42; fusion + 1 camera head + radar head) and "
                                          "occupancy (12.2); camera centerness often exactly 0; clipping always active",
        "epoch_length": 10000, "epochs": 8, "log_every": 500, "warmup": "own", "log_grad": True,
        "spike_rate": 3e-5, "sigma_lr_scale": 1.0, "kappa": 3.0, "seed": 21},
}


def _sublosses(profile: str):
    """[(task, name, c, W, L0, floor, sigma, rate, zero_frac)], task weights."""
    if profile == "gt":
        subs = [(SD, n, c, 1.0 * w / GT_REGISTERED, *rest) for n, c, w, *rest in _sd_fusion()]
        return subs, {SD: 1.0}
    sd = _sd_fusion() + _CAMERA + _RADAR
    subs = [(SD, n, c, 42.0 * w / V5_REGISTERED, *rest) for n, c, w, *rest in sd]
    subs += [("occupancy", n, c, 12.2 * w / len(_OCC), *rest) for n, c, w, *rest in _OCC]
    return subs, {SD: 42.0, "occupancy": 12.2}


def lr_at(t: int, lr0: float, t_w: int, total: int, min_ratio: float = 1e-3) -> float:
    if t < t_w:
        return lr0 * (0.1 + 0.9 * t / t_w)
    eta_min = lr0 * min_ratio
    return eta_min + (lr0 - eta_min) * (1 + math.cos(math.pi * (t - t_w) / total)) / 2


def generate(out_root: str, scenario: str, seed: int | None = None, epoch_length: int | None = None,
             epochs: int | None = None, log_every: int | None = None, quiet: bool = False) -> str:
    sc = dict(SCENARIOS[scenario])
    if epoch_length:
        sc["epoch_length"] = epoch_length
        if sc.get("release_epoch_length"):
            sc["release_epoch_length"] = max(10, int(epoch_length * 5078 / 12500))
    if epochs:
        sc["epochs"] = epochs
    if log_every:
        sc["log_every"] = log_every
    rnd = random.Random(sc["seed"] if seed is None else seed)
    E, n_ep, every = sc["epoch_length"], sc["epochs"], sc["log_every"]
    total = E * n_ep
    t_w = int(0.15 * (sc["release_epoch_length"] if sc["warmup"] == "release" else E))
    t_w = max(1, t_w)
    lr0, wd, clip, eps = 1e-3, 0.01, 1.0, 1e-5
    subs, task_weights = _sublosses(sc["profile"])
    n = len(subs)
    rate_unit = 5.0 / (0.55 * total)       # progress ~5 'time constants' over the run
    p = [0.0] * n
    s = [0.0] * n
    m = [0.0] * n
    v = [0.0] * n
    b1, b2 = 0.9, 0.999
    jump = sc.get("jump")
    spike_amp = 0.0
    nan_lines = []
    out_dir = os.path.join(out_root, scenario)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    csv_dir = os.path.join(out_dir, "csv", f"synthetic_{scenario}", "version_0")
    os.makedirs(csv_dir)
    rows: list[dict] = []
    keys: list[str] = []
    seen: set[str] = set()

    def add(row):
        rows.append(row)
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)

    ep_sum, ep_n = 0.0, 0
    for t in range(total):
        lr = lr_at(t, lr0, t_w, total)
        # spikes (global): one process, decaying amplitude
        rate = sc["spike_rate"]
        if sc.get("post_warmup_spike_rate") and t_w <= t <= t_w + 0.4 * E:
            rate = sc["post_warmup_spike_rate"]
        if rnd.random() < rate:
            spike_amp = max(spike_amp, 1.0 + rnd.lognormvariate(0.3, 0.6))
            if sc.get("nan_log") and spike_amp > 3.5:
                nan_lines.append(f"[rank0] step {t}: WARNING There are invalid gradients for: "
                                 f"['head._fusion_head._decoder.layers.3.ffn.weight']")
        spike = 1.0 + 0.6 * spike_amp
        spike_amp *= sc.get("spike_decay", 0.97)
        L = [0.0] * n
        eff = [0.0] * n
        for i, (task, name, c, W, L0, floor, sig, rmult, zf) in enumerate(subs):
            mu = floor + (L0 - floor) * math.exp(-p[i])
            if jump and t >= jump["at_frac"] * total and name.endswith(jump["kind"]) and name.startswith("d"):
                mu *= jump["factor"]
            if zf and rnd.random() < zf:
                x = 0.0
            else:
                x = mu * math.exp(sig * rnd.gauss(0, 1) - 0.5 * sig * sig) * spike
            L[i] = x
            eff[i] = W * math.exp(-2 * s[i]) / c
            p[i] += (lr / lr0) * rate_unit * rmult
        g_net = sc["kappa"] * sum(e * (l ** 0.8) for e, l in zip(eff, L)) * math.exp(0.25 * rnd.gauss(0, 1)) * spike
        gs = [W * (1.0 - 2.0 * l * math.exp(-2 * si) / c) for (_, _, c, W, *_), l, si in zip(subs, L, s)]
        g_tot = math.sqrt(g_net * g_net + sum(g * g for g in gs))
        scale = min(1.0, clip / g_tot) if g_tot > 0 else 1.0
        lr_s = lr * sc["sigma_lr_scale"]
        bc1, bc2 = 1 - b1 ** (t + 1), 1 - b2 ** (t + 1)
        for i in range(n):
            g = gs[i] * scale
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            s[i] -= lr_s * wd * s[i]
            s[i] -= lr_s * (m[i] / bc1) / (math.sqrt(v[i] / bc2) + eps)
        # epoch bookkeeping and logging (batch_idx % log_every == 0, training_module.py:370)
        weighted = [W * (l / (c * math.exp(2 * si) + 1e-10) + si) for (_, _, c, W, *_), l, si in zip(subs, L, s)]
        ep_sum += sum(weighted)
        ep_n += 1
        epoch = t // E
        if (t % E) % every == 0:
            row = {"epoch": epoch, "step": t, "train_total_loss": round(sum(weighted), 7)}
            per_task_nr: dict[str, float] = {}
            per_task_L: dict[str, float] = {}
            tot_nr = 0.0
            for (task, name, c, W, *_), l, si, wl in zip(subs, L, s, weighted):
                nr = W * l / (c * math.exp(2 * si) + 1e-10)
                base = f"train_{task}/{name}"
                row[f"{base}/weighted_loss"] = round(wl, 7)
                row[f"{base}/unweighted_loss"] = round(l, 7)
                row[f"{base}/weighted_loss_no_reg"] = round(nr, 7)
                row[f"{base}/uncertainty_weight_log_sigma"] = round(si, 7)
                per_task_nr[task] = per_task_nr.get(task, 0.0) + nr
                per_task_L[task] = per_task_L.get(task, 0.0) + l
                tot_nr += nr
            for task in per_task_nr:
                row[f"train_{task}/weighted_task_loss_no_reg"] = round(per_task_nr[task], 7)
                row[f"train_{task}/unweighted_task_loss"] = round(per_task_L[task], 7)
            row["train_unweighted_total_loss"] = round(sum(L), 7)
            row["train_weighted_total_loss_no_reg"] = round(tot_nr, 7)
            if sc["log_grad"]:
                row["grad_2.0_norm_total"] = round(g_tot, 6)
            add(row)
            add({"step": t, "lr-AdamW": lr})             # LearningRateMonitor logs separately
        if (t + 1) % E == 0:
            add({"epoch": epoch, "step": t, "train_total_loss_epoch": round(ep_sum / max(1, ep_n), 7)})
            ep_sum, ep_n = 0.0, 0

    with open(os.path.join(csv_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(csv_dir, "hparams.yaml"), "w", encoding="utf-8") as f:
        f.write(f"# synthetic scenario {scenario}\n")
    if nan_lines:
        with open(os.path.join(out_dir, "train.log"), "w", encoding="utf-8") as f:
            f.write("\n".join(nan_lines) + "\n")
    meta = {
        "synthetic": True, "scenario": scenario, "profile": sc["profile"], "description": sc["description"],
        "generator": "tools/synth/make_synthetic_training_log.py", "seed": sc["seed"] if seed is None else seed,
        "task_weights": task_weights,
        "trainer": {"epoch_length": E, "max_epochs": n_ep, "gradient_clip_val": clip, "log_every_n_steps": every,
                    "learning_rate": lr0, "weight_decay": wd, "warmup_iters": t_w, "expected_warmup_frac": 0.15,
                    "min_lr_ratio": 1e-3, "release_epoch_length": sc.get("release_epoch_length")},
        "injections": {k: sc[k] for k in ("jump", "sigma_lr_scale", "post_warmup_spike_rate", "nan_log") if k in sc},
        "nan_warnings_written": len(nan_lines),
        "note": "Simulated values; they illustrate the analyses and say nothing about the real model.",
    }
    with open(os.path.join(out_dir, "training_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    if not quiet:
        print(f"{scenario}: {total} steps, {len(rows)} rows, {n} sub-losses -> {os.path.relpath(out_dir, WS)}")
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "training"))
    ap.add_argument("--scenario", action="append", choices=sorted(SCENARIOS), help="repeatable; default all")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epoch-length", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for k, v in SCENARIOS.items():
            print(f"{k:18s} {v['description']}")
        return 0
    for sc in a.scenario or list(SCENARIOS):
        generate(a.out, sc, a.seed, a.epoch_length, a.epochs, a.log_every, a.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Runtime check for finding F-58: does a NaN lidar ``delta_t`` invalidate every lidar point?

Static trace (docs/ground_truth/11_findings.md, F-58):
  Loomy lidar loader fills delta_t with NaN (xtorch_common/.../alliance/loader/lidar.py:234-235)
  -> LidarBevEncoder passes [x, y, z, intensity, delta_t] (multimodal_encoder.py:518-522)
  -> xtorch PointPillarsVoxelizer marks a point invalid if ANY channel is NaN (pointpillars_voxelizer.py:131,359).

What this script does (read-only towards the reference, same isolation as run_capture):
  1. Data stage: builds the config's Loomy predict loader exactly like run_capture, reads N frames and reports,
     over real (non-padded) lidar points, the NaN fraction of every feature channel.
  2. Voxelizer stage: builds the config's own lidar voxelizer from ``encoder_params_ref_lidar`` (no checkpoint,
     no full model) and counts valid points and occupied pillars
       a) as-is, and
       b) with NaN delta_t replaced by 0.0 (what-if; the tfrecord loader path already uses 0.0, lidar.py:197).
  3. Prints a verdict and writes ``artifacts/checks/<id>/report.json``.

Run on the model machine (PYTHONPATH set as for run_capture, see adapters/capture/README.md):

    python -B -m gtdebug_capture.check_lidar_nan --data_root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth_loomy --frames 5

No GPU is needed (CPU is fine). Exit code: 0 = F-58 not reproduced, 2 = confirmed, 3 = likely/partial,
4 = inconclusive.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import safety

DEFAULT_CONFIG = "sparse_detection_temporal_ground_truth_loomy"   # lidar-only check (F-58): stays on the GT config
EXIT = {"NOT_REPRODUCED": 0, "CONFIRMED": 2, "LIKELY": 3, "PARTIAL": 3, "INCONCLUSIVE": 4, "ANOMALOUS": 5}
# |delta_t| above this (seconds) is implausible for a single lidar sweep (PointPillars normalises over +-0.1 s,
# F-93). The Loomy branch builds delta_t with np.full_like(intensity, nan, dtype=intensity.dtype): if intensity is
# an integer dtype, NaN is cast unsafely to an integer (platform dependent, often 0), so "finite but wrong" is possible.
DELTA_T_PLAUSIBLE_ABS_S = 1.0


# ---------------------------------------------------------------------------------------------------------------
# Pure (stdlib) part: aggregation and verdict. Unit-tested in tests/capture/test_check_lidar_nan.py.
# ---------------------------------------------------------------------------------------------------------------

def aggregate(frames: list[dict]) -> dict:
    """Sum per-frame counters into run totals and fractions.

    Each frame dict may hold: real_points, nan_per_channel (list[int], one per feature channel),
    invalid_any_nan, and optionally the voxelizer counters valid_points_as_is, occupied_pillars_as_is,
    valid_points_filled, occupied_pillars_filled.
    """
    tot: dict[str, Any] = {"frames": len(frames), "real_points": 0, "invalid_any_nan": 0, "nan_per_channel": []}
    # delta_t value statistics over finite values of real points (optional per frame)
    dts = [f for f in frames if f.get("dt_finite", 0)]
    tot["dt_finite"] = sum(int(f.get("dt_finite", 0)) for f in frames)
    tot["dt_zero"] = sum(int(f.get("dt_zero", 0)) for f in frames)
    tot["dt_min"] = min((f["dt_min"] for f in dts), default=None)
    tot["dt_max"] = max((f["dt_max"] for f in dts), default=None)
    vox_keys = ("valid_points_as_is", "occupied_pillars_as_is", "valid_points_filled", "occupied_pillars_filled")
    have_vox = bool(frames) and all(k in f for f in frames for k in vox_keys)
    for k in vox_keys:
        if have_vox:
            tot[k] = 0
    for f in frames:
        tot["real_points"] += int(f.get("real_points", 0))
        tot["invalid_any_nan"] += int(f.get("invalid_any_nan", 0))
        ch = list(f.get("nan_per_channel", []))
        if len(tot["nan_per_channel"]) < len(ch):
            tot["nan_per_channel"] += [0] * (len(ch) - len(tot["nan_per_channel"]))
        for i, v in enumerate(ch):
            tot["nan_per_channel"][i] += int(v)
        if have_vox:
            for k in vox_keys:
                tot[k] += int(f[k])
    rp = tot["real_points"]
    tot["nan_fraction_per_channel"] = [round(v / rp, 6) if rp else None for v in tot["nan_per_channel"]]
    tot["invalid_fraction"] = round(tot["invalid_any_nan"] / rp, 6) if rp else None
    tot["voxelizer_stage"] = have_vox
    return tot


def verdict(tot: dict, delta_t_channel: int = 1) -> tuple[str, str]:
    """(code, explanation). ``delta_t_channel`` is the index of delta_t among the feature channels."""
    rp = tot.get("real_points", 0)
    if not rp:
        return "INCONCLUSIVE", "no real lidar points in the inspected frames (check data_root / split / modality)"
    fr = tot.get("nan_fraction_per_channel", [])
    if delta_t_channel >= len(fr):
        return "INCONCLUSIVE", f"lidar features have {len(fr)} channel(s); no delta_t channel at index {delta_t_channel}"
    dnan = fr[delta_t_channel] or 0.0
    if dnan == 0.0:
        lo, hi = tot.get("dt_min"), tot.get("dt_max")
        if lo is not None and hi is not None and max(abs(lo), abs(hi)) > DELTA_T_PLAUSIBLE_ABS_S:
            return "ANOMALOUS", (f"delta_t is finite but implausible (min {lo:g}, max {hi:g} s): likely the unsafe NaN->"
                                 "integer cast in the Loomy lidar loader (np.full_like with the intensity dtype). "
                                 "Points stay valid but the delta_t feature is garbage")
        zero = tot.get("dt_zero", 0)
        fin = tot.get("dt_finite", 0)
        extra = f" ({zero}/{fin} values are exactly 0)" if fin else ""
        return "NOT_REPRODUCED", ("delta_t is finite and plausible for all real points" + extra +
                                  ": F-58 does not fire on this data path")
    if tot.get("voxelizer_stage"):
        as_is, filled = tot["valid_points_as_is"], tot["valid_points_filled"]
        if as_is == 0 and filled > 0:
            return "CONFIRMED", (f"delta_t NaN for {dnan:.1%} of real points; the voxelizer keeps 0 valid points as-is "
                                 f"vs {filled} with delta_t=0.0 ({tot['occupied_pillars_filled']} pillars): "
                                 "the lidar BEV input is empty")
        if filled > 0 and as_is < filled:
            return "PARTIAL", (f"delta_t NaN for {dnan:.1%} of real points; voxelizer keeps {as_is} valid points "
                               f"as-is vs {filled} with delta_t=0.0")
        return "NOT_REPRODUCED", (f"delta_t NaN for {dnan:.1%} of real points but the voxelizer keeps {as_is} "
                                  "valid points as-is: NaN delta_t does not invalidate points in this voxelizer")
    if dnan >= 0.999:
        return "LIKELY", ("delta_t NaN for all real points; voxelizer stage not run (unsupported voxelizer type or "
                          "--no_voxelizer), so invalidation itself is not measured")
    return "PARTIAL", f"delta_t NaN for {dnan:.1%} of real points; voxelizer stage not run"


# ---------------------------------------------------------------------------------------------------------------
# Model-environment part (torch / reference imports only below, after isolation)
# ---------------------------------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gtdebug_capture.check_lidar_nan", description=__doc__.split("\n")[0])
    p.add_argument("--config_name", default=DEFAULT_CONFIG)
    p.add_argument("--data_root", help="local Loomy dataset base path (default: the config's local dataset)")
    p.add_argument("--dataset_name", default=None)
    p.add_argument("--split", default="TINY_VAL", help="xtorch Usage member (TINY_VAL = tiny_test)")
    p.add_argument("--frames", type=int, default=5, help="number of frames to inspect")
    p.add_argument("--lidar_id", default="REF_LIDAR", help="InputDataId of the lidar stream")
    p.add_argument("--no_voxelizer", action="store_true", help="data stage only")
    p.add_argument("--environment", default="none")
    p.add_argument("--allow-local-geometry", dest="allow_local_geometry", action="store_true")
    p.add_argument("--run_mode", default="long")
    p.add_argument("--overrides", nargs="*", default=[])
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--allow_data_read_from_reference", action="store_true")
    p.add_argument("--split_sha", "--split-sha", dest="split_sha", action="append", default=None,
                   help="evaluate only recordings of these Loomy split SHAs (split_hash; full or a unique prefix of >= 7 chars); comma-separated or repeated. The config's own recording filters stay in force")
    p.add_argument("--out", default=None, help="report dir (default <workspace>/artifacts/checks/f58_<timestamp>)")
    a = p.parse_args(argv)
    # fields expected by run_capture.build_config / iterate_batches
    a.sequences, a.max_frames, a.max_total_frames = None, None, a.frames
    return a


def _to_tensor(x: Any) -> Any:
    import torch

    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _build_voxelizer(config: Any) -> tuple[Any, str]:
    """The config's own lidar voxelizer, or (None, reason)."""
    from xtorch.nn.encoders.voxelizers.pointpillars_voxelizer import PointPillarsVoxelizer, PointPillarsVoxelizerParams

    params = getattr(config.training_config, "encoder_params_ref_lidar", None)
    if params is None:
        return None, "config has no encoder_params_ref_lidar (no lidar encoder)"
    vp = getattr(params, "voxelizer_params", None)
    if not isinstance(vp, PointPillarsVoxelizerParams):
        return None, f"voxelizer params type {type(vp).__name__ if vp is not None else type(params).__name__} not supported here"
    return PointPillarsVoxelizer(vp), f"PointPillarsVoxelizer(num_of_input_features_for_voxelizer={vp.num_of_input_features_for_voxelizer})"


def _voxel_counts(vox: Any, pts_feats: Any) -> tuple[int, int]:
    """(valid points, occupied pillars) using the same functions as PointPillarsVoxelizer.forward (:350-356)."""
    import torch
    from xtorch.nn.encoders.voxelizers.pointpillars_voxelizer import voxelizer as vox_fn

    extent = torch.cat([vox._voxel_space.volume.lower_coord, vox._voxel_space.volume.upper_coord])
    size = vox._voxel_space.cell_size
    res = vox_fn(pts_feats.clone().float(), extent.to(pts_feats.device), size.to(pts_feats.device))
    counts = res.num_points_per_voxel_id
    return int(counts.sum().item()), int((counts > 0).sum().item())


def frame_stats(points: Any, features: Any, vox: Any | None, delta_t_channel: int) -> dict:
    import torch

    points, features = _to_tensor(points).float(), _to_tensor(features).float()
    real = torch.isfinite(points).all(dim=-1)  # padded slots are NaN in xyz (lidar.py:246)
    feats_real = features[real]
    st = {
        "slots": int(real.numel()),
        "real_points": int(real.sum().item()),
        "nan_per_channel": [int(torch.isnan(feats_real[:, c]).sum().item()) for c in range(features.shape[-1])],
        "invalid_any_nan": int(torch.isnan(feats_real).any(dim=-1).sum().item()) if feats_real.numel() else 0,
    }
    if delta_t_channel < features.shape[-1] and feats_real.numel():
        dt = feats_real[:, delta_t_channel]
        dt = dt[torch.isfinite(dt)]
        st["dt_finite"] = int(dt.numel())
        st["dt_zero"] = int((dt == 0).sum().item())
        if dt.numel():
            st["dt_min"], st["dt_max"] = float(dt.min().item()), float(dt.max().item())
    if vox is not None:
        cat = torch.cat([points, features], dim=-1)
        st["valid_points_as_is"], st["occupied_pillars_as_is"] = _voxel_counts(vox, cat)
        filled = features.clone()
        if delta_t_channel < filled.shape[-1]:
            ch = filled[..., delta_t_channel]
            filled[..., delta_t_channel] = torch.where(torch.isnan(ch) & real, torch.zeros_like(ch), ch)
        st["valid_points_filled"], st["occupied_pillars_filled"] = _voxel_counts(vox, torch.cat([points, filled], dim=-1))
    return st


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = safety.resolve_layout()
    ws, reference = layout.output_root, layout.reference
    run_dir = Path(args.out) if args.out else ws / "artifacts" / "checks" / f"f58_{dt.datetime.now():%Y%m%dT%H%M%S}"
    safety.assert_output_allowed(run_dir, reference=reference, workspace_root=ws)
    safety.assert_not_inside_any(run_dir, [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    safety.apply_isolation(run_dir, reference=reference, workspace_root=ws, extra_env={})
    (run_dir / "_env" / "cwd").mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir / "_env" / "cwd")

    import torch  # noqa: F401  (after isolation)
    from xcontract.data.definitions.inputs import InputDataId
    from xcontract.data.definitions.usage import ValueKey

    from .run_capture import build_config, iterate_batches

    safety.assert_bytecode_disabled()
    config, notes = build_config(args, run_dir, reference)
    lidar_id = InputDataId[args.lidar_id]
    delta_t_channel = 1  # features = [intensity, delta_t] (lidar.py:235, definitions.LIDAR_FEATURES_TO_LOAD)

    vox, vox_info = (None, "skipped (--no_voxelizer)") if args.no_voxelizer else _build_voxelizer(config)
    notes.append(f"voxelizer: {vox_info}")

    frames: list[dict] = []
    for seq, idx, batch in iterate_batches(config, args):
        if lidar_id not in batch:
            notes.append(f"{seq}:{idx}: no {lidar_id.name} in batch (keys: {[str(k) for k in batch]})")
            continue
        data = batch[lidar_id][ValueKey.DATA]
        if type(data).__name__ == "VoxelizedPointCloud":
            notes.append(f"{seq}:{idx}: pre-voxelized lidar input; F-58 path not used")
            continue
        from xtorch.data.definitions.bev import LidarPointCloudData  # same wrapper as multimodal_encoder.py:516

        lp = LidarPointCloudData(*data)
        st = frame_stats(lp.point_cloud, lp.point_features, vox, delta_t_channel)
        st.update(seq=seq, frame=idx, feature_channels=int(_to_tensor(lp.point_features).shape[-1]))
        frames.append(st)
        print(f"{seq}:{idx}  real={st['real_points']}  nan/channel={st['nan_per_channel']}"
              + (f"  valid as-is={st['valid_points_as_is']} filled={st['valid_points_filled']}" if vox else ""),
              flush=True)

    tot = aggregate(frames)
    code, why = verdict(tot, delta_t_channel)
    report = {"finding": "F-58", "verdict": code, "explanation": why, "config_name": args.config_name,
              "checked": dt.datetime.now().isoformat(timespec="seconds"), "totals": tot, "frames": frames,
              "notes": notes}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nF-58 verdict: {code}\n  {why}\n  report: {run_dir / 'report.json'}")
    return EXIT[code]


if __name__ == "__main__":
    sys.exit(main())

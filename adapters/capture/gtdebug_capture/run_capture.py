"""Capture schema-v1 debug bundles from the reference GT model (GPU machine).

Run from the workspace root (never from inside the reference)::

    python -B -m gtdebug_capture.run_capture --checkpoint /path/model.ckpt --level detailed --max_frames 20

Isolation is applied before torch or any reference module is imported (see ``safety.apply_isolation``).

How the model is built (mirrors the reference evaluation path, ``multimodal/evaluate.py:40-114``):

1. config: ``load_raw_config(MULTIMODAL_CONFIGS, PipelineStep.EVALUATE_TORCH, io_settings, config_name)``
   (``xtorch_common/config/config_manager.py:242-270``), then the *same* override order as
   ``load_config_with_overrides`` (``:273-327``: environment -> run mode -> dotlist), ``OmegaConf.to_object`` and
   ``finalize()``. We do not call ``load_config_with_overrides`` itself because it parses ``sys.argv`` and writes
   ``outputs/composed_config.yaml`` relative to the cwd; we save the composed config into the run dir instead.
   Default environment: **none** (no environment override). The LOCAL override
   (``configs/model/sparse_detection_temporal_ground_truth/overrides/environment.py:100-137``) shrinks the BEV
   layout without updating the head detection range (finding F-33) and is refused unless --allow-local-geometry.
   Default run mode: ``long`` (the GT registry has no LONG override, ``overrides/registry.py:25-32``), i.e. the
   geometry of real runs. Local data is selected with the same dotlist the owner's evaluate_locally.py uses
   (``loomy_data_config.use_local_dataset=True`` + local_dataset_basepath/name/version).
2. module: ``MultiModalUseCaseInferenceModule(config, *trainable_tasks_and_dependencies(), dont_build_metrics=True)``
   (``modules/training.py:602-731``); torch backend = ``MultiModalTorchTemporalBackend`` with state carry-over.
3. weights: ``xtorch.training.checkpoint.load`` + ``filter_out_loss_fn`` + ``apply_state_dict(...,
   IGNORE_MISSING_OR_UNEXPECTED_NAMES)`` (as evaluate.py:89-114 via LightningRunner and
   loomy_browser/inference_backends.py:57-64).
4. loop: what Lightning ``Trainer.predict`` does per batch: ``eval()`` mode, ``torch.inference_mode()``, autocast per
   ``config.trainer.precision`` (bf16-mixed in release_temporal/model.py:1579), batch transfer hooks of the
   module, then ``predict_step`` (temporal reset on new sequence, ``xtorch/inference/temporal_inference_module.py:
   60-73``).

Why per-layer outputs are available: ``LightningModule.eval()`` -> ``StatefulModule.train(False)`` sets
``_inference=False`` (``xtorch/nn/module.py:51-55``), so the module state is EVALUATION, not INFERENCE.
``SparseDetectionHead.forward`` then returns the full ``SparseDetectionHeadOutput`` with all L layers
(``head.py:635-666``) instead of decoded boxes. The decoded top-K detections are produced by calling the head's own
``InferenceBoxDecoder`` on that output -- the identical call the INFERENCE path makes (``head.py:636``) and the
metrics make (``metrics/access_functions.py:228``).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import functools
import hashlib
import json
import logging
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import (
    CAPTURE_CODE_VERSION,
    DEFAULT_CONFIG,
    config_snapshot,
    loomy_sampling,
    perf_gate,
    ref_lidar,
    safety,
    scene_source,
    surround,
)
from . import radar_frames as RF
from . import radar_point_filter as RPF
from .bundle_writer import BundleWriter
from .explain import EXPLAIN_LEVEL, SCHEMA_VERSION_EXPLAIN, effective_level, flags_from_args
from .hooks import LEVELS, level_rank
from .perf_gate import prof_of

ATTENTION_ONLY_TAG = "+gtdebug_no_trace_calls"  # activates the tracer without matching any TRACE() tag


# ----------------------------------------------------------------------------------------------------------------
# small stdlib helpers (unit-tested)
# ----------------------------------------------------------------------------------------------------------------


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def latest_baseline_manifest_sha256(workspace_root: Path) -> str | None:
    cfg = safety.load_reference_config(workspace_root)
    d = workspace_root / cfg.get("integrity", {}).get("baseline_dir", "integrity/manifests")
    metas = sorted(d.glob("*.meta.json"))
    if not metas:
        return None
    with open(metas[-1], encoding="utf-8") as fh:
        return json.load(fh).get("manifest_sha256")


def sanitize_seq_id(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(name))[:80].strip("._") or "seq"
    cand, k = base, 1
    while cand in taken:
        k += 1
        cand = f"{base}_{k}"
    taken.add(cand)
    return cand


def default_run_id(level: str) -> str:
    return dt.datetime.now().strftime("%Y%m%dT%H%M%S") + f"_capture_{level}"


def _radar_guard(fn: Any, *a: Any) -> None:
    """Run a radar-knob check; its error ends the capture with a clear message."""
    try:
        fn(*a)
    except (RF.RadarFramesError, RPF.RadarPointFilterError) as e:
        raise SystemExit(str(e)) from e


def non_negative_int(text: str) -> int:
    """argparse type: a whole number >= 0."""
    try:
        v = int(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from e
    if v < 0:
        raise argparse.ArgumentTypeError(f"{v} is negative (0 = off)")
    return v


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gtdebug_capture.run_capture", description=__doc__.split("\n")[0])
    p.add_argument("--config_name", default=DEFAULT_CONFIG,
                   help="any MULTIMODAL_CONFIGS name with a sparse-detection task; default the 1v5r trifocal config "
                        "(camera + radar). The lidar GT config stays supported: --config_name "
                        "sparse_detection_temporal_ground_truth_loomy")
    p.add_argument("--task", action="append", default=None,
                   help="sparse-detection task id to capture (repeatable; default: all SparseDetectionHeads). "
                        "With more than one task each gets its own bundle <out>__<task_id>")
    p.add_argument("--profiles", default=None, help="capture profiles TOML (default adapters/capture/profiles.toml)")
    p.add_argument("--checkpoint", help="torch .ckpt to load (required unless --random_weights)")
    p.add_argument("--random_weights", action="store_true", help="skip checkpoint loading (plumbing tests only)")
    p.add_argument("--split", default="TINY_VAL", help="xtorch Usage member for the predict split (TINY_VAL = tiny_test)")
    p.add_argument("--data_root", help="local Loomy dataset base path (default: the config's local_dataset_base_path)")
    p.add_argument("--dataset_name", default=None, help="local dataset name (default from config)")
    p.add_argument("--allow_data_read_from_reference", action="store_true",
                   help="allow reading the local dataset in place inside the reference checkout")
    p.add_argument("--sequences", default=None,
                   help="comma-separated sequence names to keep, or an integer = first N sequences")
    p.add_argument("--max_frames", type=int, default=None, help="max frames per sequence (from its start)")
    p.add_argument("--max_total_frames", type=int, default=None)
    p.add_argument("--shard", default=None,
                   help="i/N: only recordings of shard i of N (stable CRC32 of the recording name); N parallel captures "
                        "with shards 0..N-1 cover the data once without reading the same recording twice "
                        "(gtdebug_capture.run_parallel)")
    p.add_argument("--split_sha", "--split-sha", dest="split_sha", action="append", default=None,
                   help="evaluate only recordings of these Loomy split SHAs (split_hash; full or a unique prefix of >= 7 chars); comma-separated or repeated. The config's own recording filters stay in force")
    p.add_argument("--progress-every", "--progress_every", dest="progress_every", type=int, default=1,
                   help="print a timestamped progress line every N frames (0 = phases only)")
    p.add_argument("--max-wall-s", "--max_wall_s", dest="max_wall_s", type=float, default=None,
                   help="wall-clock cap in seconds: stop cleanly before the next frame once exceeded; the bundle "
                        "is finalized with the frames so far and a note (W31 guard)")
    p.add_argument("--idle-stop-batches", "--idle_stop_batches", dest="idle_stop_batches", type=non_negative_int,
                   default=DEFAULT_IDLE_STOP_BATCHES,
                   help="stop reading data when every wanted recording was seen, none is running in a batch slot and no "
                        "frame was kept for this many batches in a row (frames with --batch 1; 0 = never). Needed "
                        "when a wanted recording is shorter than --max_frames: the loader would otherwise read the "
                        "whole rest of the split for nothing. The bundle gets a note when this stops the run")
    p.add_argument("--level", choices=(*LEVELS, EXPLAIN_LEVEL), default="standard",
                   help="explain = detailed + every --explain-* flag (schema 1.3)")
    g = p.add_argument_group("explain (schema 1.3, docs/architecture/EXPLAIN_DESIGN.md §2)")
    g.add_argument("--explain-logits", dest="explain_logits", action="store_true",
                   help="raw logits/quality per layer + top-k funnel, memory selection, track decisions")
    g.add_argument("--explain-matching", dest="explain_matching", action="store_true",
                   help="Hungarian assignment and per-term costs with the model's own loss matcher (needs GT)")
    g.add_argument("--explain-contrib", dest="explain_contrib", action="store_true",
                   help="exact per-feature-map contributions, sampling OOB and feature stats")
    g.add_argument("--explain-dn", dest="explain_dn", action="store_true",
                   help="separate no-grad DN replay of the fusion head (needs GT and DN enabled in the config)")
    g.add_argument("--explain-attrib", dest="explain_attrib", action="store_true",
                   help="head-only replays: ablations, gradient x input, attention rollout for selected slots")
    g.add_argument("--explain-top", dest="explain_top", type=int, default=64,
                   help="attribution: max FP slots per frame (TPs: max(1, K // 4))")
    g.add_argument("--explain-chunk", dest="explain_chunk", type=int, default=8,
                   help="attribution: ablation rows per batched head replay (1 = sequential)")
    p.add_argument("--out", default=None, help="run dir (default <workspace>/artifacts/runs/<run_id>)")
    p.add_argument("--run_id", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--environment", default="none", help="none | AZURE | KUBERNETES | LOCAL (LOCAL needs flag)")
    p.add_argument("--allow-local-geometry", dest="allow_local_geometry", action="store_true",
                   help="permit LOCAL overrides / bev_layout != detection_range (sampling artefacts, F-33)")
    p.add_argument("--run_mode", default="long", help="short | medium | long")
    p.add_argument("--overrides", nargs="*", action="extend", default=[],
                   help="extra key=value config overrides (applied last; repeated --overrides accumulate)")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--batch", type=int, default=1,
                   help="frames per model forward, one sequence per batch slot (the reference's eval batch_size_val: "
                        "each slot is its own stream, the model keeps and resets memory per slot). 1 = one frame "
                        "per forward. Levels minimal..full; explain, --recorder, --patches and --save-head-inputs need "
                        "1 (batch_blockers)")
    p.add_argument("--save-head-inputs", dest="save_head_inputs", action="store_true",
                   help="also save the fusion-head input of every frame (<run>/head_inputs/, head_inputs.py) for "
                        "head-only re-runs (gtdebug_live.head_replay); several MB per frame")
    p.add_argument("--reference-metrics", dest="reference_metrics", action="store_true",
                   help="also run the task's own DetectionMetric (nuScenes protocol, per FOV sector) on the captured "
                        "frames and write the numbers to manifest.reference_metrics (reference_metrics.py); needs ground "
                        "truth (skipped for --source scene); one process (a parallel merge drops it)")
    p.add_argument("--head-inputs-fp16", dest="head_inputs_fp16", action="store_true",
                   help="store the saved head inputs as fp16 (half the size; no bit-exact parity with the full run)")
    p.add_argument("--radar-frames-per-sensor", dest="radar_frames_per_sensor", type=RF.argparse_k, default=None, metavar="K",
                   help=f"radar scans per sensor the model's voxelizer keeps (integer {RF.K_MIN}..{RF.K_MAX}; default: the model's "
                        "own value, 6 = training). Sets the voxelizer instance attribute in process, no reference file is "
                        "changed (decision 0008). K>6 is outside training; K<6 is a sensitivity probe; a K above the scans "
                        "left after the latency cut changes nothing. Recorded in manifest source.radar_accumulation")
    p.add_argument("--radar-point-filter", dest="radar_point_filter", type=RPF.argparse_spec, default=None, metavar="RULES",
                   help="experimental: drop radar points before the model sees them (decision 0012). Rules "
                        "'FIELD OP NUMBER & ... ; ...' (a point is dropped when any rule matches), e.g. "
                        "'is_static == 1 & z < -0.3 ; rcs < -20', or presets (static_below_ground, static_weak, "
                        "static_side, old_scans). ANDed into the voxelizer's own mask, in process (no reference file "
                        "changed). Recorded with the dropped counts in manifest source.radar_point_filter")
    p.add_argument("--print-eval-batch", dest="print_eval_batch", action="store_true",
                   help="build the config only, print the config's eval batch_size_val (run_parallel --parallel auto) "
                        "and exit; no model, no data")
    p.add_argument("--attention", choices=["auto", "off", "hooks", "trace"], default="auto",
                   help="self-attention capture: hooks = tracer activated with a no-op tag, weights read by hooks; "
                        "trace = also write TRACE() HDF5 for tags attention,tracking (large)")
    p.add_argument("--attn_topk", type=int, default=8)
    p.add_argument("--deterministic", action="store_true", help="cudnn deterministic, no benchmark")
    p.add_argument("--no_autocast", action="store_true", help="ignore config.trainer.precision (debug only)")
    p.add_argument("--allow-partial-checkpoint", "--allow_partial_checkpoint", dest="allow_partial_checkpoint",
                   action="store_true", help="load despite missing/unexpected/mismatched keys (reported in notes)")
    p.add_argument("--profile", default=None, metavar="MODE",
                   help="performance profiling: off (default) | L0 (host-side timing + an automatic report in "
                        "<bundle>/profile/, docs/architecture/PROFILING_DESIGN.md). Overrides env GTDEBUG_PROFILE and "
                        "the workbench setting perf.mode. L1 / L2 are accepted but measured as L0 for now")
    p.add_argument("--config-snapshot", dest="config_snapshot", default=None, metavar="PATH",
                   help="workbench configuration to record in the manifest (source.config; config_snapshot.py). Run Control "
                        "names it in env GTDEBUG_CONFIG. A record only: it changes nothing in the run")
    p.add_argument("--no-model", "--no_model", dest="no_model", action="store_true",
                   help="sensor export (schema 1.2): points as loaded by the Loomy data module + GT, no checkpoint, "
                        "no model (gtdebug_capture.sensor_export)")
    p.add_argument("--max_lidar_points", type=int, default=120000,
                   help="--no-model: stride-subsample lidar to at most this many points per frame (0 = all)")
    p.add_argument("--lidar_dtype", choices=["f32", "f16"], default="f16",
                   help="lidar point dtype (--no-model, --sensor-points)")
    p.add_argument("--sensor-points", "--sensor_points", dest="sensor_points", action="store_true",
                   help="model capture: also store the lidar / radar point clouds of every frame (s0.<sensor>.points, "
                        "as --no-model), so the Sensor Player shows queries and detections on the real points "
                        "(--max_lidar_points caps lidar)")
    from . import cameras as _cameras
    from . import loomy_sampling as _sampling
    from . import patches as _patches
    from . import recorder as _recorder
    from . import ref_lidar as _ref_lidar
    from . import scene_source as _scene
    from . import surround as _surround

    _recorder.add_cli(p)
    _patches.add_cli(p)
    _cameras.add_cli(p)
    _sampling.add_cli(p)   # --loomy-shuffle / --loomy-seed: random recordings for the player (loomy_sampling.py)
    _ref_lidar.add_cli(p)   # --with-lidar: reference lidar in a --no-model export is opt-in (ref_lidar.py)
    _surround.add_cli(p)   # --surround-cameras: the 4 TV cameras as display-only views (surround.py)
    _scene.add_cli(p)   # --source scene: raw .scene recordings, no Loomy (decision 0005)
    a = p.parse_args(argv)
    if a.max_frames is not None and a.max_frames < 0:   # only -1 = no limit per sequence (0 stays 0 frames, as before)
        if a.max_frames != -1:
            p.error("--max_frames: only -1 (no limit: every selected recording is read to its end) or a number >= 0")
        a.max_frames = None
    return a


def batch_blockers(args: argparse.Namespace) -> list[str]:
    """Why this capture cannot run several frames per forward (empty = it can). These parts replay or keep state
    for one frame / one sequence at a time; run_parallel runs several processes for them instead."""
    out: list[str] = []
    if getattr(args, "source", "loomy") == "scene":
        out.append("--source scene: a scene is one temporal stream (batch size 1)")
    if getattr(args, "no_model", False):
        out.append("--no-model (sensor export, no model)")
    if flags_from_args(args).any():
        out.append("explain (--level explain / --explain-*): per-frame head replays")
    try:
        rcfg, pcfg = schema14_options(args)
    except SystemExit:
        rcfg = pcfg = None
    if rcfg is not None and rcfg.enabled:
        out.append("--recorder: trigger windows per sequence")
    if pcfg is not None and pcfg.enabled:
        out.append("--patches")
    if getattr(args, "save_head_inputs", False):
        out.append("--save-head-inputs: head-only re-runs replay one frame")
    if getattr(args, "reference_metrics", False):
        out.append("--reference-metrics: the evaluator is fed the whole forward batch, not the kept slots")
    return out


def schema14_options(args: argparse.Namespace) -> tuple[Any, Any]:
    """(RecorderConfig, PatchConfig) from the CLI; both disabled by default. Raises SystemExit on invalid flags."""
    from .patches import config_from_args as patch_cfg
    from .recorder import RecorderConfigError
    from .recorder import config_from_args as rec_cfg

    try:
        rec, pat = rec_cfg(args), patch_cfg(args)
    except (RecorderConfigError, ValueError, OSError) as e:
        raise SystemExit(f"invalid recorder / patch options: {e}") from e
    level = effective_level(args.level)
    if rec.enabled and level_rank(level) < level_rank("standard"):
        raise SystemExit("--recorder needs --level standard or above (triggers read standard-level tensors)")
    if pat.enabled and level_rank(level) < level_rank("detailed"):
        raise SystemExit("--patches needs --level detailed, full or explain (sampling points)")
    if rec.enabled:  # fail fast on unknown triggers / bad custom import paths
        from .recorder.triggers import build_triggers

        try:
            build_triggers(rec.triggers)
        except (ValueError, ImportError, AttributeError) as e:
            raise SystemExit(f"invalid --trigger: {e}") from e
    return rec, pat


def point_tensors(clouds: dict) -> dict:
    """``s0.<sensor>.points`` tensors (dtype, rows, [K, F]) of ``batch_clouds`` output (as the --no-model export)."""
    out = {}
    for sid, spec in clouds.items():
        dtype, rows = spec[0], spec[1]
        width = len(rows[0]) if rows else (int(spec[2]) if len(spec) > 2 else 0)
        out[f"s0.{sid}.points"] = (dtype, rows if rows else [], [len(rows), width])
    return out


def needs_points(rec: Any, pat: Any) -> bool:
    """Point clouds from the batch are extracted only when a 1.4 feature uses them."""
    if pat.enabled:
        return True
    if not rec.enabled:
        return False
    ids = [t for t, _ in rec.triggers] or ["unsupported_birth"]
    return any(t in ("unsupported_birth", "sensor_disagreement", "custom") for t in ids)


def attention_mode(args: argparse.Namespace) -> str:
    if args.attention == "auto":
        if getattr(args, "explain_attrib", False):  # attention rollout needs the self-attention weights
            return "hooks"
        return "hooks" if level_rank(effective_level(args.level)) >= level_rank("detailed") else "off"
    return args.attention


def tracer_env_for(args: argparse.Namespace, run_dir: Path) -> dict[str, str]:
    mode = attention_mode(args)
    if mode == "off":
        return {}
    # "+no_tags" keeps the untagged frame delimiter TRACE(frame_meta_data) (head.py:721) in the file
    tags = ATTENTION_ONLY_TAG if mode == "hooks" else "+no_tags,tracking,attention"
    return safety.tracer_environment(run_dir, tags)


# ----------------------------------------------------------------------------------------------------------------
# GPU-machine parts (torch / reference imports happen only below, after isolation)
# ----------------------------------------------------------------------------------------------------------------


CONFIG_EVAL_BATCH: int | None = None   # the config's own eval batch_size_val, read by build_config


def build_config(args: argparse.Namespace, run_dir: Path, reference: Path) -> tuple[Any, list[str]]:
    """Compose the run config like load_config_with_overrides, without argv parsing or cwd writes."""
    from omegaconf import OmegaConf
    from xcontract.training.run_mode import RunMode
    from xtorch_common.config.config_manager import IOSettings, load_raw_config
    from xtorch_common.environment import RuntimeEnvironment
    from xtorch_common.pipeline import PipelineStep
    from xtorch_usecases.multimodal.configs.config_collection import MULTIMODAL_CONFIGS

    try:   # --loomy-shuffle / --loomy-seed conflicts (seed range, scene source): stop before the heavy work
        loomy_sampling.check_args(args, scene=scene_source.is_scene(args))
    except loomy_sampling.SamplingError as e:
        raise SystemExit(f"--loomy-shuffle / --loomy-seed: {e}") from e
    notes: list[str] = []
    io = IOSettings(input_folder=run_dir / "_env" / "input", output_folder=run_dir / "_env" / "outputs",
                    gather_folders=[])
    config, registry = load_raw_config(MULTIMODAL_CONFIGS, PipelineStep.EVALUATE_TORCH, io, args.config_name)
    config.config_name = args.config_name

    env_name = str(args.environment).upper()
    if env_name != "NONE":
        env = RuntimeEnvironment(env_name)
        if env == RuntimeEnvironment.LOCAL and not args.allow_local_geometry:
            raise SystemExit("refusing --environment LOCAL: LocalRunOverrides shrink bev_layout but not the head "
                             "detection range (F-33). Use --allow-local-geometry to override.")
        ov = registry.get(env)
        if ov is not None:
            config = ov.override(config)
        notes.append(f"environment override: {env_name} ({'applied' if ov is not None else 'none registered'})")
    else:
        notes.append("environment override: none")
    run_mode = RunMode(str(args.run_mode).lower())
    ov = registry.get(run_mode)
    if ov is not None:
        config = ov.override(config)
    notes.append(f"run_mode: {run_mode.value} ({'override applied' if ov is not None else 'no override registered'})")

    scene = scene_source.is_scene(args)
    # a scene run reads no Loomy dataset: no local-dataset switch and no data paths (decision 0005)
    dotlist = [] if scene else ["loomy_data_config.use_local_dataset=True"]
    if args.data_root and not scene:
        dotlist.append(f"loomy_data_config.local_dataset_basepath={args.data_root}")
    if args.dataset_name and not scene:
        dotlist.append(f"loomy_data_config.local_dataset_name={args.dataset_name}")
    dotlist += list(args.overrides)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(dotlist))
    notes.append("dotlist overrides: " + " ".join(dotlist))
    config = OmegaConf.to_object(config)
    config.finalize()
    if scene:
        progress(f"config {args.config_name} built; data: raw recording (scene source, no Loomy dataset)")
    else:
        progress(f"config {args.config_name} built; {describe_data_source(config)}")
    if loomy_sampling.requested(args):   # off by default: the config's shuffle level and seed are untouched
        try:
            sampling_notes, args.loomy_sampling = loomy_sampling.apply(config, args)
        except (loomy_sampling.SamplingError, ImportError, AttributeError, KeyError) as e:
            raise SystemExit(f"--loomy-shuffle / --loomy-seed: {type(e).__name__}: {e}") from e
        for n in sampling_notes:
            notes.append(n)
            progress(n)
    if ref_lidar.drops(args) and not scene:   # sensor export: the reference lidar is not loaded unless --with-lidar
        for n in ref_lidar.drop_lidar(config):
            notes.append(n)
            progress(n)
    if surround.enabled(args):   # display only: re-adds the TV loader, TV optional (surround.py); not for a scene source
        try:
            if scene:
                raise surround.SurroundError("needs a Loomy dataset (the scene source has no TV loader)")
            for n in surround.apply(config):
                notes.append(n)
                progress(n)
        except (surround.SurroundError, ImportError, AttributeError, KeyError, NotImplementedError) as e:
            raise SystemExit(f"--surround-cameras: {type(e).__name__}: {e}") from e
    shas = split_shas(args)
    shard = shard_arg(args)
    if not scene:   # always (Loomy): the filter also notes each recording's split SHA for "recompute this sequence"
        from . import split_filter

        args._split_map_dir = str(run_dir / "_env" / "split_map")
        note = split_filter.install(config, shas, shard, map_dir=args._split_map_dir)
        if shas or shard:
            notes.append(note)
        if note:
            progress(f"data filter: {note}")

    # eval-path adjustments (same as loomy_browser/utilities.py:485-487 and inference_backends.py:49-51)
    from xcontract.data.definitions.usage import Usage

    ldc = config.loomy_data_config
    global CONFIG_EVAL_BATCH
    CONFIG_EVAL_BATCH = int(getattr(ldc, "batch_size_val", 0) or 0) or None
    if scene:
        return _finish_scene_config(config, args, run_dir, notes, ldc)
    bsz = max(1, int(getattr(args, "batch", 1) or 1))
    notes.append(f"config eval batch_size_val: {CONFIG_EVAL_BATCH}; this capture: {bsz} frame(s) per forward"
                 + (" (one sequence per batch slot)" if bsz > 1 else ""))
    ldc.batch_size_val = bsz
    if bsz > 1:
        # the last batches are padded with dummy frames (skipped by the capture) instead of dropping the unfinished
        # recordings of the other slots (drop_last=True would cut up to B-1 recording tails)
        if hasattr(ldc, "drop_last"):
            ldc.drop_last = False
            notes.append("batched capture: loomy_data_config.drop_last=False (recording tails kept, dummy frames "
                         "of the last batches skipped)")
        else:
            notes.append("batched capture: the data config has no drop_last; recording tails may be dropped")
    ldc.num_workers_val = args.num_workers
    ldc.dataset_split = Usage[args.split]
    config.eval_config.eval_onnx_model_file = None
    config.eval_config.qnn_backend = None
    config.eval_config.eval_torch_model = True

    data_path = Path(str(ldc.get_effective_dataset_basepath()))
    notes.append(f"dataset: {data_path} name={ldc.get_effective_dataset_name()} split={args.split}")
    if safety.is_inside(data_path, reference) and not args.allow_data_read_from_reference:
        raise SystemExit(f"local dataset {data_path} is inside the reference; copy it into the workspace and pass "
                         "--data_root, or pass --allow_data_read_from_reference (read-only, verify integrity after)")

    with open(run_dir / "_env" / "composed_config.yaml", "w", encoding="utf-8") as fh:
        fh.write(OmegaConf.to_yaml(OmegaConf.structured(config), resolve=True))
    return config, notes


def _finish_scene_config(config: Any, args: argparse.Namespace, run_dir: Path, notes: list[str], ldc: Any) -> tuple[Any, list[str]]:
    """The scene branch of :func:`build_config`: the eval-path adjustments that do not touch a Loomy dataset.

    ``loomy_data_config.batch_size_val`` stays 1: the temporal training module sizes its state from it and the scene
    batches have batch size 1 (sequence_runner_helpers.py:70). Debug data logging off, as the runner does (:184)."""
    from omegaconf import OmegaConf

    if ldc is not None:
        ldc.batch_size_val = 1
    config.enable_debug_data_logging = False
    config.eval_config.eval_onnx_model_file = None
    config.eval_config.qnn_backend = None
    config.eval_config.eval_torch_model = True
    notes.append("data source: raw recording (scene), read by the reference sequence-runner reader; no Loomy dataset, "
                 "no ground truth; batch 1, one datamodule per scene (decision 0005)")
    with open(run_dir / "_env" / "composed_config.yaml", "w", encoding="utf-8") as fh:
        fh.write(OmegaConf.to_yaml(OmegaConf.structured(config), resolve=True))
    return config, notes


def task_config(config: Any, task_id: str) -> Any:
    """``config.task_configs.<task_id>`` (TaskConfigs fields are named like the task ids, configs/run.py:172-178)."""
    tc = getattr(config.task_configs, task_id, None)
    if tc is None:
        raise SystemExit(f"config has no task_configs.{task_id}")
    return tc


def task_layout(tc: Any) -> Any:
    """The layout the head's detection range is built from: ``fusion_bev_layout or bev_layout``
    (configs/model/sparse_detection_temporal/task_config.py:241, 376-383)."""
    return getattr(tc, "fusion_bev_layout", None) or tc.bev_layout


def check_geometry(config: Any, args: argparse.Namespace, notes: list[str], task_ids: list[str]) -> None:
    """Guard (F-33), per task: its BEV layout must match its head detection range used for lidar/radar sampling."""
    from .profiles import geometry_problem, layout_xy, range_xy

    for tid in task_ids:
        tc = task_config(config, tid)
        det_xy = range_xy(tc.head_config.fusion_head_params.detection_range.as_tuple())
        msg = geometry_problem(tid, layout_xy(task_layout(tc)), det_xy)
        if msg is None:
            notes.append(f"geometry check ok ({tid}): bev layout xy == detection_range xy {det_xy}")
            continue
        if not args.allow_local_geometry:
            raise SystemExit("refusing to capture: " + msg + ". Pass --allow-local-geometry to override.")
        print("WARNING: " + msg, file=sys.stderr)
        notes.append("WARNING geometry mismatch accepted: " + msg)


def load_weights(inference_module: Any, checkpoint: str, allow_partial: bool) -> dict:
    from xtorch.training.checkpoint import StateDictApplicationOptions, apply_state_dict, load
    from xtorch_usecases.multimodal.common.checkpoint_loading import filter_out_loss_fn

    """Strict by default: any missing / unexpected key or shape/dtype mismatch aborts unless allow_partial.

    (The Loomy Browser loader additionally ignores shape mismatches, inference_backends.py:59-64; evaluate.py
    ignores missing/unexpected names. Silent partial loads would make captures meaningless, so we refuse.)
    """
    ckpt = load(checkpoint, map_location="cpu")
    ckpt["state_dict"] = filter_out_loss_fn(ckpt["state_dict"])
    target = inference_module.state_dict()
    src = ckpt["state_dict"]
    missing = sorted(set(target) - set(src))
    unexpected = sorted(set(src) - set(target))
    mismatched = sorted(
        k for k in set(target) & set(src)
        if hasattr(src[k], "shape") and (tuple(src[k].shape) != tuple(target[k].shape) or src[k].dtype != target[k].dtype)
    )
    report = {"model_keys": len(target), "checkpoint_keys": len(src),
              "missing": len(missing), "unexpected": len(unexpected), "shape_or_dtype_mismatch": len(mismatched),
              "missing_examples": missing[:20], "unexpected_examples": unexpected[:20],
              "mismatch_examples": mismatched[:20]}
    if (missing or unexpected or mismatched) and not allow_partial:
        raise SystemExit("checkpoint does not match the model exactly (use --allow-partial-checkpoint to load "
                         f"anyway): {json.dumps(report, indent=1)}")
    options = StateDictApplicationOptions.IGNORE_MISSING_OR_UNEXPECTED_NAMES if allow_partial else None
    if mismatched and allow_partial:
        options = options | StateDictApplicationOptions.IGNORE_SHAPE_AND_DTYPE_MISMATCHES
    apply_state_dict(target=inference_module, checkpoint=ckpt, options=options)
    return report


def build_inference_module(config: Any) -> tuple[Any, dict[str, Any], Any]:
    """(module, {task_id: SparseDetectionTask}, backend). Other task types are built too (the model needs them)."""
    from xtorch_usecases.multimodal.modules.training import MultiModalUseCaseInferenceModule
    from xtorch_usecases.multimodal.tasks.sparse_detection.task import SparseDetectionTask

    tasks, deps = config.multi_task_collection().trainable_tasks_and_dependencies()
    module = MultiModalUseCaseInferenceModule(config, tasks, task_dependencies=deps, dont_build_metrics=True)
    sd_tasks = {t.identifier(): t for t in tasks if isinstance(t, SparseDetectionTask)}
    if not sd_tasks:
        raise SystemExit(f"config {config.config_name!r} has no sparse-detection task "
                         f"(tasks: {[t.identifier() for t in tasks]}); other heads are not supported (decision 0002)")
    return module, sd_tasks, module.backends[0]


def autocast_context(config: Any, device: str, disabled: bool) -> Any:
    import torch

    precision = str(getattr(config.trainer, "precision", "32"))
    if disabled or not device.startswith("cuda"):
        return contextlib.nullcontext(), precision
    if "bf16" in precision:
        return torch.autocast("cuda", dtype=torch.bfloat16), precision
    if precision.startswith("16"):
        return torch.autocast("cuda", dtype=torch.float16), precision
    return contextlib.nullcontext(), precision


def setup_determinism(config: Any, deterministic: bool) -> None:
    import torch

    mm = getattr(config.trainer, "float32_matmul_precision", None)
    if mm is not None:
        torch.set_float32_matmul_precision(mm)  # as xtorch/training/runner.py:141-146
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = bool(getattr(config.trainer, "benchmark", False))


STATUS_EVERY_S = 30.0
STALL_S = 60.0
STALL_BATCHES = 32


def short_id(name: str) -> str:
    """Last 14 characters of a recording name (the distinguishing end of a long path-like id)."""
    return name if len(name) <= 14 else "~" + name[-13:]


def slots_text(state: dict) -> str:
    """Per batch slot: <recording short id>/<piece> (piece 1 = the main sequence), '-' when the slot is empty."""
    cells = []
    for b in sorted(state["slot_part"]):
        part = state["slot_part"][b]
        if part is None:
            cells.append("-")
            continue
        m = PART_RE.match(part)
        cells.append(f"{short_id(m.group(1) if m else part)}/{m.group(2) if m else 1}")
    return " ".join(cells) or "-"


def vram_text() -> str:
    """'VRAM alloc/reserved' when CUDA is already initialised (never initialises it), else ''."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized() and torch.cuda.is_available():
            return (f" | VRAM {torch.cuda.memory_allocated() / 2**30:.1f}/"
                    f"{torch.cuda.memory_reserved() / 2**30:.1f} GB")
    except Exception:   # a diagnostics line must never end the run
        return ""
    return ""


def shortfalls(rec_kept: dict, wanted: list[str], max_frames: int | None,
               running: set[str] | frozenset[str] = frozenset()) -> list[tuple[str, int]]:
    """(recording, frames kept) of the wanted recordings that did not reach --max_frames (pure). Recordings that
    still run in a batch slot are left out: they are not over yet."""
    if max_frames is None:
        return []
    return [(r, rec_kept.get(r, 0)) for r in wanted if r not in running and rec_kept.get(r, 0) < max_frames]


def drops_of(drops: dict[str, int] | None, rec: str) -> int:
    """Frames Loomy reported dropped from recording ``rec`` (exact name; else a prefix match either way)."""
    if not drops:
        return 0
    if rec in drops:
        return drops[rec]
    return sum(n for d, n in drops.items() if d.startswith(rec) or rec.startswith(d))


def shortfall_text(kept: int, planned: int | None, shorts: list[tuple[str, int]], max_frames: int | None,
                   limit: int = 5, drops: dict[str, int] | None = None) -> str:
    """'292/300 frames: recording X had only 22 frames (short by 8 of --max_frames 30); ...' ('' without any)."""
    if not shorts or max_frames is None:
        return ""
    head = f"{kept}/{planned} frames: " if planned is not None else f"{kept} frames: "
    def one(r: str, n: int) -> str:
        d = drops_of(drops, r)
        extra = f"; Loomy reported {d} dropped frames of this recording" if d else ""
        if n:
            return f"recording {short_id(r)} had only {n} frames (short by {max_frames - n} of --max_frames {max_frames}{extra})"
        return f"recording {short_id(r)} gave no frame (short by {max_frames}{extra})"

    parts = [one(r, n) for r, n in shorts[:limit]]
    more = f"; and {len(shorts) - limit} more" if len(shorts) > limit else ""
    return head + "; ".join(parts) + more


def status_line(c: dict, slots: str, done: int, wanted: int | None, elapsed_s: float, vram: str = "",
                short: str = "", dropped: int = 0) -> str:
    """The periodic [status] line (c: read / kept / not_selected / padded / beyond counters)."""
    fps = c["kept"] / elapsed_s if elapsed_s > 0 else 0.0
    # done < 0: not knowable yet (all frames, and the loader may still come back to a recording: no_limit_stop_ok)
    w = (f"{done}/{wanted}" if done >= 0 else f"?/{wanted} (known at the end)") if wanted is not None else "-"
    return (f"[status] read {c['read']} frames (kept {c['kept']}, not selected {c['not_selected']}, "
            f"padded {c['padded']}, beyond max_frames {c['beyond']}) | slots: {slots} | wanted recordings: "
            f"done {w} | fps (kept) {fps:.2f}{vram}" + (f" | Loomy reported {dropped} dropped frames" if dropped else "")
            + (f" | short: {short}" if short else ""))


def status_now(c: dict, slots: str, done: int, wanted: int | None, t0: float, short: Any = None,
               dropped: Any = None) -> str:
    """status_line with the elapsed time, VRAM, shortfalls and loader drops read now (called only when due)."""
    return status_line(c, slots, done, wanted, time.monotonic() - t0, vram_text(), short() if short else "",
                       dropped() if dropped else 0)


def slots_status(state: dict, args: Any, keep_names: set[str] | None, keep_count: int | None, wanted: int | None,
                 t0: float, short: Any = None, dropped: Any = None) -> str:
    chosen = set(state["seen"][:keep_count]) if keep_count is not None else set(keep_names or ())
    n_done = len({r for r in chosen if recording_done(state, args, r)})
    return status_now(slot_counts(state), slots_text(state), n_done, wanted, t0, short, dropped)


def stall_why(all_seen: bool, running: bool, idle_k: int) -> str:
    """Why nothing is kept right now (pure)."""
    if all_seen and not running:
        stop = (f"the idle stop triggers after {idle_k} batches" if idle_k > 0
                else "the idle stop is off (--idle-stop-batches 0)")
        return f"all wanted recordings seen, none in a slot: reading the rest of the split; {stop}"
    if running:
        return ("a wanted recording is running in a slot but its frames are not kept (beyond --max_frames, or "
                "--max_total_frames reached)")
    return "waiting for the next wanted recording to come up in the loader order"


NO_LIMIT_DONE = "all frames of the selected sequences"   # no --max_frames: every selected recording was read to its end
STOP_REASONS = ("max_frames reached", NO_LIMIT_DONE, "total frame cap", "idle stop", "wall cap", "end of data", "stopped by user",
                "failed")


def stop_reason(args: Any, exc_type: Any = None) -> str:
    """Why the run ended (one of STOP_REASONS)."""
    if getattr(args, "user_stopped", False) or (exc_type is not None and issubclass(exc_type, KeyboardInterrupt)):
        return "stopped by user"
    if exc_type is not None:
        return "failed"
    if getattr(args, "idle_stopped", None):
        return "idle stop"
    if getattr(args, "wall_capped_s", None) is not None:
        return "wall cap"
    if getattr(args, "total_capped", False):
        return "total frame cap"
    if getattr(args, "finished_early", False):
        return "max_frames reached" if getattr(args, "max_frames", None) is not None else NO_LIMIT_DONE
    return "end of data"


NO_DROP_COUNT = "loader drop count not available with data workers (the warning is logged in the worker processes)"


def summary_line(c: dict, reason: str, wall_s: float, short: str = "", dropped: int = 0,
                 drops_note_text: str = "") -> str:
    return (f"[summary] read {c['read']} frames: kept {c['kept']}, not selected {c['not_selected']}, padded "
            f"{c['padded']}, beyond max_frames {c['beyond']} | stop reason: {reason} | wall {wall_s:.1f} s"
            + (f" | Loomy reported {dropped} dropped frames" if dropped else "")
            + (f" | {drops_note_text}" if drops_note_text else "") + (f" | {short}" if short else ""))


def slots_shortfall_text(state: dict, keep_names: set[str] | None, keep_count: int | None, planned: int | None,
                         max_frames: int | None, final: bool, args: Any = None) -> str:
    """Shortfall text of the batched read; while running only recordings no slot holds are listed. Empty when the
    run ended on --max_total_frames (the missing frames are then by design)."""
    if getattr(args, "total_capped", False):
        return ""
    wanted = list(state["seen"][:keep_count]) if keep_count is not None else sorted(keep_names or ())
    running = set() if final else {r for r in state["slot_rec"].values() if r}
    drops = getattr(getattr(args, "loomy_drops", None), "counts", None)
    return shortfall_text(state["total"], planned, shortfalls(state["rec_kept"], wanted, max_frames, running),
                          max_frames, drops=drops)


class Diag:
    """Minimal built-in diagnostics of the data read (stdout lines only, independent of --profile; injectable clock).

    ``tick`` returns the lines due now: a [status] line every ``every_s``, and ONE ``WARNING [stall]`` per stall
    episode (no frame kept for ``stall_s`` s or ``stall_batches`` batches; the episode ends with the next kept frame)
    or per batch that came after a loader gap of ``stall_s`` s."""

    def __init__(self, every_s: float = STATUS_EVERY_S, stall_s: float = STALL_S,
                 stall_batches: int = STALL_BATCHES, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        self.every_s, self.stall_s, self.stall_batches = every_s, stall_s, stall_batches
        self.t0 = self.last_status = self.last_kept_t = self.resumed_t = t
        self.started = False   # the stall clocks start at the first batch, not at the data setup
        self.kept = 0
        self.idle_batches = 0
        self.stalled = False
        self.counts: dict = {"read": 0, "kept": 0, "not_selected": 0, "padded": 0, "beyond": 0}

    def resumed(self, now: float | None = None) -> None:
        """Call when the loop asks the loader for the next batch (so model time is not counted as loader time)."""
        self.resumed_t = time.monotonic() if now is None else now

    def tick(self, kept_total: int, status_fn: Any, why_fn: Any, now: float | None = None,
             busy: bool = False) -> list[str]:
        """``busy``: a wanted recording is running (its frames beyond the budget are expected): not a stall."""
        t = time.monotonic() if now is None else now
        lines: list[str] = []
        if not self.started:
            self.started = True
            self.last_kept_t = self.last_status = self.resumed_t = t
        gap = t - self.resumed_t
        if gap >= self.stall_s:
            lines.append(f"WARNING [stall] the loader produced no batch for {gap:.0f} s")
        if kept_total != self.kept:
            self.kept, self.last_kept_t, self.idle_batches, self.stalled = kept_total, t, 0, False
        elif busy:
            self.last_kept_t, self.idle_batches = t, 0
        else:
            self.idle_batches += 1
        if not self.stalled and (t - self.last_kept_t >= self.stall_s or self.idle_batches >= self.stall_batches):
            self.stalled = True
            lines.append(f"WARNING [stall] no frame kept for {t - self.last_kept_t:.0f} s / {self.idle_batches} "
                         f"batches: {why_fn()}")
        if t - self.last_status >= self.every_s:
            self.last_status = t
            lines.append(status_fn())
        return lines


DEFAULT_IDLE_STOP_BATCHES = 64
SKIP_REPORT_S = 30.0


def skip_line(skipped: int) -> str:
    """The progress line while data is read and nothing is kept."""
    return (f"reading data, nothing to keep for the selected sequences: {skipped} frames skipped since the last "
            "kept frame")


class SkipHeartbeat:
    """Throttle for skip_line: ``due(now)`` is True at most once per ``every_s`` seconds (injectable clock)."""

    def __init__(self, every_s: float = SKIP_REPORT_S, now: float | None = None) -> None:
        self.every_s = every_s
        self.last = time.monotonic() if now is None else now

    def due(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        if t - self.last >= self.every_s:
            self.last = t
            return True
        return False

    def reset(self, now: float | None = None) -> None:
        self.last = time.monotonic() if now is None else now


def idle_stop_ready(idle: int, k: int, all_wanted_seen: bool, wanted_running: bool) -> bool:
    """Idle stop (pure): K > 0, K batches in a row without a kept frame, every wanted recording seen and none of
    them running in a batch slot. Conservative: a late piece of a wanted recording after K idle batches is not
    expected (the loader streams a recording's pieces together)."""
    return k > 0 and idle >= k and all_wanted_seen and not wanted_running


def idle_stop_note(args: Any) -> str | None:
    """Bundle note when the capture stopped by idleness (None otherwise)."""
    info = getattr(args, "idle_stopped", None)
    if not info:
        return None
    return (f"stopped by idleness (--idle-stop-batches {info['k']}): every selected recording had been read, none "
            f"was running and no frame was kept for {info['k']} consecutive batches ({info['skipped']} frames "
            f"skipped); the bundle holds all frames kept until then. A selected recording shorter than --max_frames "
            "or with frames dropped from the recording ends the run this way; raise --idle-stop-batches (0 = off) "
            "when pieces of a selected recording are expected later in the data")


def shortfall_note(args: Any) -> str | None:
    """Information-only bundle note: selected recordings that gave fewer frames than --max_frames (frames can be
    dropped from a recording or skipped in inference; not an error, the exit code is unchanged)."""
    diag = getattr(args, "run_diag", None)
    if getattr(args, "total_capped", False):
        return None
    text = diag[2]() if diag is not None else ""
    return f"info: {text}" if text else None


def stopped_note(args: Any) -> str | None:
    """Bundle note when the capture was stopped by the user (SIGINT / SIGTERM; None otherwise)."""
    if not getattr(args, "user_stopped", False):
        return None
    return ("stopped by the user (Stop in Run Control / SIGTERM / Ctrl-C): the bundle holds the frames captured "
            "until then")


def install_stop_handler(args: Any, signal_mod: Any = signal) -> dict[int, Any]:
    """SIGTERM -> KeyboardInterrupt in the main thread, so the capture's ``finally`` finalizes the bundle (Run
    Control's Stop sends SIGINT, then SIGTERM, to the group). Idempotent: a second signal only sets the flag.
    Returns the previous handlers {signum: handler} to restore (empty when not in the main thread)."""
    if threading.current_thread() is not threading.main_thread():
        return {}

    def _on_term(_sig: int, _frame: Any) -> None:
        already = bool(getattr(args, "user_stopped", False))
        args.user_stopped = True
        if not already:
            raise KeyboardInterrupt

    return {signal_mod.SIGTERM: signal_mod.signal(signal_mod.SIGTERM, _on_term),
            signal_mod.SIGINT: signal_mod.getsignal(signal_mod.SIGINT)}


def flag_only_handlers(args: Any, signal_mod: Any = signal) -> None:
    """While the capture finalizes, SIGINT / SIGTERM only set the stop flag (they must not cut the finalize)."""
    if threading.current_thread() is not threading.main_thread():
        return

    def _flag(_sig: int, _frame: Any) -> None:
        args.user_stopped = True

    for sig in (signal_mod.SIGINT, signal_mod.SIGTERM):
        signal_mod.signal(sig, _flag)


def restore_handlers(old: dict[int, Any], signal_mod: Any = signal) -> None:
    for sig, h in old.items():
        if h is not None:
            signal_mod.signal(sig, h)


def safe_print(*a: Any, **k: Any) -> None:
    """print that never raises (a dead log pipe after Stop must not cut the finalize)."""
    with contextlib.suppress(OSError, ValueError):
        print(*a, **k)


def safe_progress(msg: str) -> None:
    with contextlib.suppress(OSError, ValueError):
        progress(msg)


DROP_LOGGER = "xtorch_extensions.datasets.loomy.iterator"
DROP_RE = re.compile(r"^(\d+) frames were dropped out of the recording \((.*)\)$", re.S)


class LoomyDropWatch(logging.Handler):
    """Read-only listener on the Loomy iterator's logger: counts the frames it reports as dropped per recording
    (message format of the reference iterator.py: "<N> frames were dropped out of the recording (<name>)"; it warns
    only when the drops are at least half of the grabber's frames). It must not change what the console shows: when
    the logger had no handler before (the warning reached stderr through logging.lastResort), each record is handed
    to lastResort again."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.counts: dict[str, int] = {}
        self.passthrough = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            m = DROP_RE.match(record.getMessage())
            if m:
                self.counts[m.group(2)] = self.counts.get(m.group(2), 0) + int(m.group(1))
            if self.passthrough and logging.lastResort is not None and not self._others(record):
                logging.lastResort.handle(record)
        except Exception:   # a diagnostics listener never disturbs the logging call
            return

    def _others(self, record: logging.LogRecord) -> bool:
        """Another handler would show this record now (e.g. root logging configured after attach): then lastResort
        must stay silent, as without this listener. Decided per record."""
        c: logging.Logger | None = logging.getLogger(record.name)
        while c is not None:
            if any(h is not self and record.levelno >= h.level for h in c.handlers):
                return True
            if not c.propagate:
                return False
            c = c.parent
        return False

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def attach(self) -> None:
        logger = logging.getLogger(DROP_LOGGER)
        self.passthrough = not logger.hasHandlers()
        logger.addHandler(self)

    def detach(self) -> None:
        logging.getLogger(DROP_LOGGER).removeHandler(self)


def drops_total(args: Any) -> int:
    w = getattr(args, "loomy_drops", None)
    return int(w.total) if w is not None else 0


def end_text(args: Any, exc_type: Any = None) -> str:
    """The [summary] line text ('' without a data read)."""
    run_diag = getattr(args, "run_diag", None)
    if run_diag is None:
        return ""
    short = "" if getattr(args, "total_capped", False) else run_diag[2]()
    text = summary_line(run_diag[0](), stop_reason(args, exc_type), time.monotonic() - run_diag[1].t0, short,
                        drops_total(args), NO_DROP_COUNT if getattr(args, "drops_unavailable", False) else "")
    sstats = getattr(args, "surround_stats", None)   # --surround-cameras only
    return text + (f" | {sstats.text()}" if sstats is not None else "")


def end_summary(args: Any, exc_type: Any = None) -> None:
    """Print the [summary] line (never raises)."""
    with contextlib.suppress(Exception):
        text = end_text(args, exc_type)
        if text:
            safe_progress(text)


def frame_shuffled(config: Any) -> bool:
    """True when the Loomy data config shuffles at FRAME level (read defensively; recordings are then interleaved)."""
    with contextlib.suppress(Exception):
        v = getattr(getattr(config, "loomy_data_config", None), "shuffle_level", None)
        return v is not None and str(getattr(v, "value", v)).lower() == "frame"
    return False


def idle_disabled_note(args: Any) -> str | None:
    return getattr(args, "idle_disabled_note", None)


def disable_idle_on_shuffle(config: Any, args: Any) -> int:
    """The idle stop assumes recordings arrive one after the other: off for FRAME shuffling. Returns K in force."""
    k = int(getattr(args, "idle_stop_batches", 0) or 0)
    if k > 0 and frame_shuffled(config):
        args.idle_disabled_note = ("idle stop disabled: the Loomy data config shuffles at FRAME level, frames of "
                                   "a selected recording can come at any time")
        args.idle_stop_batches = 0
        progress(args.idle_disabled_note)
        return 0
    return k


def active_iterators(config: Any) -> int:
    """Number of Loomy task iterators the capture runs (``sanitize_iterators``: those with an enabled task; all of them when the
    enabled tasks cannot be matched to the iterators). Read defensively; -1 when unknown."""
    try:
        its = dict(config.loomy_data_config.iterator_configs)
    except Exception:   # not a Loomy config / no iterators: unknown
        return -1

    def ids(c: Any) -> set[str]:
        return {str(x) for x in (c.get("task_identifiers", ()) if isinstance(c, dict) else c.task_identifiers)}
    try:
        enabled = {str(t) for t in config.multi_task_collection().enabled_task_to_config}
        hit = [n for n, c in its.items() if enabled & ids(c)]
    except Exception:   # enabled tasks cannot be matched: count them all
        hit = []
    return len(hit) if hit else len(its)


def no_limit_stop_ok(config: Any, args: Any = None) -> bool:
    """Without --max_frames a selected recording is over once the loader moved on to another one. That holds with exactly ONE
    iterator config: several (e.g. an occupancy task next to the detection task) go through RoundRobinBalancingIterator
    (iterator.py:436-490) which interleaves their pieces, so a recording can come back later (then the data is read to its end and
    the idle stop ends the run). With FRAME shuffling recordings interleave too."""
    if frame_shuffled(config):
        return False
    n = active_iterators(config)
    if n != 1:
        if args is not None and not getattr(args, "no_limit_note_done", False):
            args.no_limit_note_done = True
            progress(f"no frame limit: {n if n >= 0 else 'an unknown number of'} Loomy iterator configs are active, so a recording "
                     "can come back after another one started (pieces are interleaved): the data is read to its end and the "
                     "idle stop (--idle-stop-batches) ends the run, not 'all frames of the selected sequences'")
        return False
    return True


def names_finished(keep_names: set[str] | None, per_seq: dict[str, int], max_frames: int | None) -> bool:
    """Batch 1: every selected sequence (given by name) has its --max_frames frames."""
    return bool(keep_names) and max_frames is not None and all(per_seq.get(n, 0) >= max_frames for n in keep_names)


def iterate_batches(config: Any, args: argparse.Namespace):
    """Yield (seq_name, source_frame_idx, batch) in loader order, applying sequence/frame filters."""
    if scene_source.is_scene(args):   # raw recordings: one datamodule per scene (scene_source.py)
        yield from scene_source.iterate_scene_batches(config, args,
                                                      sidecar_sink=getattr(args, "radar_debug_sink", None))
        return
    from xcontract.data.definitions.inputs import InputDataId
    from xcontract.data.definitions.usage import ValueKey
    from xtorch_usecases.multimodal.modules.data import get_data_module

    prof = prof_of(args)
    progress("creating the data module")
    with prof.phase("data_module_create"):
        dm = get_data_module(config)
    progress(f"Loomy data setup (split {args.split}): opening the dataset index (remote data can take minutes "
             "before the first frame)")
    t_setup = time.monotonic()
    with prof.phase("dm_setup"):
        dm.setup("predict")
    progress(f"data setup done in {time.monotonic() - t_setup:.1f} s; waiting for the first batch")
    keep_names: set[str] | None = None
    keep_count: int | None = None
    if args.sequences:
        if args.sequences.isdigit():
            keep_count = int(args.sequences)
        else:
            keep_names = {s.strip() for s in args.sequences.split(",") if s.strip()}
    seen: list[str] = []
    per_seq: dict[str, int] = {}
    total = 0
    idle = 0
    skipped = 0
    skip_hb = SkipHeartbeat()
    diag = Diag()
    cnt = {"read": 0, "kept": 0, "not_selected": 0, "padded": 0, "beyond": 0}
    wanted_n = len(keep_names) if keep_names is not None else keep_count
    planned_b1 = plan_total(wanted_n, args.max_frames, getattr(args, "max_total_frames", None))

    def short_text(running: frozenset[str] = frozenset()) -> str:
        wanted = sorted(keep_names) if keep_names is not None else seen[:keep_count or 0]
        if getattr(args, "total_capped", False):
            return ""
        return shortfall_text(cnt["kept"], planned_b1, shortfalls(per_seq, wanted, args.max_frames, running),
                              args.max_frames, drops=getattr(getattr(args, "loomy_drops", None), "counts", None))

    args.run_diag = (functools.partial(dict, cnt), diag, short_text)
    idle_k = disable_idle_on_shuffle(config, args)
    to_end = args.max_frames is None and no_limit_stop_ok(config, args)   # no limit: a recording is over when the loader leaves it
    drops_now = functools.partial(drops_total, args)
    t_mark = time.monotonic()
    first_batch = True
    cap = getattr(args, "max_wall_s", None)
    t_start = time.monotonic()
    n_seq = keep_count if keep_count is not None else (len(keep_names) if keep_names is not None else None)
    planned = plan_total(n_seq, args.max_frames, getattr(args, "max_total_frames", None))
    progress(plan_text(n_seq, args.max_frames, planned))
    loader: Any = dm.predict_dataloader()
    if int(getattr(args, "num_workers", 0) or 0) > 0:
        # W33: workers may interleave sequences; the datamodule hook (stateful odometry) and the temporal model need
        # them one at a time and in order -> re-order before prepare_batches (ordering.py)
        from .ordering import ordered_by_sequence

        def _meta(b: Any) -> Any:
            return b[InputDataId.FRAME_META][ValueKey.DATA]

        progress(f"data workers: {args.num_workers}; frames are put back in sequence order before the model")
        loader = ordered_by_sequence(loader, seq_of=lambda b: str(_meta(b).sequence_name[0]),
                                     idx_of=lambda b: int(_meta(b).frame_idx[0]), max_frames=args.max_frames,
                                     on_note=progress)
    try:
        for batch in prepare_batches(dm, loader):
            if first_batch:   # worker start-up and the first read are data wait, not skip
                t_mark, first_batch = time.monotonic(), False
            if wall_cap_reached(t_start, cap):
                args.wall_capped_s = round(time.monotonic() - t_start, 1)
                print(f"--max-wall-s {cap:g}: stopping after {total} frames ({args.wall_capped_s} s)", flush=True)
                break
            meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
            seq_name = str(meta.sequence_name[0])
            frame_idx = int(meta.frame_idx[0])
            prof.count("frames.read")
            cnt["read"] += 1
            if seq_name not in seen:
                seen.append(seq_name)
            if keep_names is not None and seq_name not in keep_names:
                if to_end and keep_names <= set(seen):   # every selected recording was read and the loader left the last one
                    args.finished_early = True
                    break
                prof.count("frames.discarded.sequence_not_selected")
                cnt["not_selected"] += 1
                wanted_here = False
            elif keep_count is not None and seen.index(seq_name) >= keep_count:
                if len(seen) > keep_count and all(per_seq.get(s, 0) >= (args.max_frames if args.max_frames is not None
                                                                         else (0 if to_end else 1 << 62))
                                                  for s in seen[:keep_count]):
                    prof.count("frames.discarded.after_last_selected_sequence")
                    args.finished_early = True
                    break
                prof.count("frames.discarded.sequence_not_selected")
                cnt["not_selected"] += 1
                wanted_here = False
            elif args.max_frames is not None and per_seq.get(seq_name, 0) >= args.max_frames:
                # frames must stay contiguous from the sequence start (temporal state); stop a sequence after N frames
                prof.count("frames.discarded.over_max_frames")
                cnt["beyond"] += 1
                wanted_here = True
            else:
                wanted_here = None   # kept
            all_seen = (keep_names <= set(seen)) if keep_names is not None else (
                keep_count is not None and len(seen) >= keep_count)
            here = f"{short_id(seq_name)}/1"
            n_done = -1 if args.max_frames is None and not to_end else sum(
                1 for q in (keep_names if keep_names is not None else seen[:keep_count or 0])
                if (per_seq.get(q, 0) >= args.max_frames if args.max_frames is not None
                    else (q in seen and q != seq_name)))
            running = wanted_here is True
            for line in diag.tick(total, functools.partial(status_now, cnt, here, n_done, wanted_n, diag.t0,
                                                  functools.partial(short_text, frozenset({seq_name})), drops_now),
                                  functools.partial(stall_why, all_seen, running, idle_k), busy=running):
                print(line, flush=True)
            if wanted_here is not None:
                idle += 1
                skipped += 1
                now_m = time.monotonic()
                prof.skip(now_m - t_mark)   # reading that kept nothing: the profiler's own stage "skip"
                t_mark = now_m
                if skip_hb.due():
                    progress(skip_line(skipped))
                diag.resumed()   # the loader DID produce this frame (skipped): not a loader stall
                if names_finished(keep_names, per_seq, args.max_frames):
                    args.finished_early = True
                    break
                if idle_stop_ready(idle, idle_k, all_seen, wanted_here):
                    args.idle_stopped = {"k": idle_k, "skipped": skipped}
                    progress(f"stopping: every selected recording was read and no frame was kept for {idle} "
                             f"consecutive frames ({skipped} skipped); --idle-stop-batches {idle_k}")
                    break
                continue
            idle = 0
            skipped = 0
            skip_hb.reset()
            per_seq[seq_name] = per_seq.get(seq_name, 0) + 1
            total += 1
            cnt["kept"] = total
            every = int(getattr(args, "progress_every", 1) or 0)
            if total == 1 or (every > 0 and total % every == 0):
                el = time.monotonic() - t_start
                k = list(per_seq).index(seq_name) + 1   # kept sequences in the order they were reached
                progress(frame_text(total, planned, seq_name, frame_idx, k, n_seq, per_seq[seq_name], args.max_frames,
                                    el))
            yield seq_name, frame_idx, batch
            t_mark = time.monotonic()
            diag.resumed()
            if args.max_total_frames is not None and total >= args.max_total_frames:
                args.total_capped = True
                break
            if names_finished(keep_names, per_seq, args.max_frames):
                args.finished_early = True
                break
        if total == 0 and split_shas(args):
            progress(f"no frames: no recording of split {args.split} matches split SHA(s) "
                     f"{','.join(split_shas(args))} (check the split / dataset version, or use a longer SHA "
                     "prefix); the split-filter lines above show the recordings before / after")
    finally:
        with contextlib.suppress(Exception):
            dm.teardown("predict")


def frame_valid(batch: Any, n: int) -> list[bool]:
    """Per batch slot: a real frame (False = a dummy the loader pads the last batches with, FRAME_META valid)."""
    from xcontract.data.definitions.inputs import InputDataId
    from xcontract.data.definitions.usage import ValueKey

    entry = batch[InputDataId.FRAME_META]
    v = entry.get(ValueKey.VALID) if hasattr(entry, "get") else None
    if v is None:
        return [True] * n
    vals = v.reshape(-1).tolist() if hasattr(v, "reshape") else (list(v) if isinstance(v, (list, tuple)) else [v])
    vals = [bool(x) for x in vals]
    if len(vals) == 1:
        vals = vals * n
    return (vals + [True] * n)[:n]


class SlotOrderError(RuntimeError):
    """A batch slot went back in its sequence: the temporal model would see frames out of order."""


PART_RE = re.compile(r"^(.*) \(part (\d+)\)$")


def part_name(recording: str, k: int) -> str:
    """The bundle sequence name of piece k (>= 2) of a recording (see select_slots)."""
    return f"{recording} (part {k})"


def recording_of(name: str) -> str:
    """The recording a bundle sequence name belongs to ("R (part 2)" -> "R")."""
    m = PART_RE.match(name)
    return m.group(1) if m else name


def select_slots(state: dict, names: list[str], idxs: list[int], valid: list[bool], args: argparse.Namespace,
                 keep_names: set[str] | None, keep_count: int | None) -> list[tuple[int, str, int]]:
    """The (slot, bundle sequence, frame) of one batch to keep, applying the filters per slot (pure: unit-tested).

    The loader cuts a recording into pieces at frame-index gaps and may run two pieces of one recording in two slots
    at the same time (each piece starts with a memory reset). A piece that starts while another piece of its
    recording is still running in another slot, or that starts below frames already written, is written as its own
    bundle sequence "R (part k)" (own frame counter, ego chain and --max_frames budget); otherwise a piece continues
    the recording's sequence, as with one frame per forward.

    ``state``: seen (recordings in the order first reached), per_seq (kept frames per bundle sequence), done
    (recordings whose main sequence reached --max_frames; see recording_done for the pieces rule), rec_kept
    (kept frames per recording, all pieces), idle / skipped (batches / frames since the last kept frame), slot_rec /
    slot_part / slot_last (per slot), parts
    (pieces per recording), last_src (last source frame per bundle sequence), new_parts (names created), total.
    Frames that are not kept still went through the model (the batch runs as a whole); they are not written."""
    out: list[tuple[int, str, int]] = []
    for b, (s, i, ok) in enumerate(zip(names, idxs, valid, strict=False)):
        prev = state["slot_rec"].get(b)
        if not ok:   # a dummy frame: the slot's stream ended
            state["padded"] += 1
            state["slot_rec"][b] = None
            state["slot_part"][b] = None
            continue
        if prev == s:
            if i <= state["slot_last"].get(b, -1):
                raise SlotOrderError(f"batch slot {b}: sequence {s} frame {i} after frame {state['slot_last'][b]}")
            part = state["slot_part"][b]
        else:   # the slot starts a piece of recording s
            elsewhere = any(r == s for o, r in state["slot_rec"].items() if o != b)
            last = state["last_src"].get(s)
            if elsewhere or (last is not None and i <= last):
                state["parts"][s] = state["parts"].get(s, 1) + 1
                part = part_name(s, state["parts"][s])
                state["new_parts"].append(part)
            else:
                part = s
        state["slot_rec"][b], state["slot_part"][b], state["slot_last"][b] = s, part, i
        state["read"] += 1
        if s not in state["seen"]:
            state["seen"].append(s)
        if keep_names is not None and s not in keep_names:
            state["not_selected"] += 1
            continue
        if keep_count is not None and state["seen"].index(s) >= keep_count:
            state["not_selected"] += 1
            continue
        if args.max_frames is not None and state["per_seq"].get(part, 0) >= args.max_frames:
            state["beyond"] += 1
            continue
        mt = getattr(args, "max_total_frames", None)
        if mt is not None and state["total"] >= mt:
            state["beyond"] += 1
            continue
        state["per_seq"][part] = state["per_seq"].get(part, 0) + 1
        state["rec_kept"][s] = state["rec_kept"].get(s, 0) + 1
        state["last_src"][part] = i
        state["total"] += 1
        if args.max_frames is not None and part == s and state["per_seq"][part] >= args.max_frames:
            state["done"].add(s)   # the recording's own sequence is full (as --max_frames with one frame per forward)
        out.append((b, part, i))
    return out


def new_slot_state() -> dict:
    return {"seen": [], "per_seq": {}, "done": set(), "slot_rec": {}, "slot_part": {}, "slot_last": {},
            "parts": {}, "last_src": {}, "new_parts": [], "total": 0, "rec_kept": {}, "idle": 0, "skipped": 0,
            "read": 0, "padded": 0, "not_selected": 0, "beyond": 0}


def recording_done(state: dict, args: Any, rec: str) -> bool:
    """A recording is done when its main sequence reached --max_frames, or when the frames kept over its main
    sequence and all "(part k)" pieces reach --max_frames and no slot holds it any more (no piece is running)."""
    if rec in state["done"]:
        return True
    mf = getattr(args, "max_frames", None)
    if mf is None:   # no limit: over once it was read and no slot holds it any more (frame shuffling: never, read to the end)
        return bool(getattr(args, "no_limit_stop", True)) and rec in state["seen"] \
            and all(r != rec for r in state["slot_rec"].values())
    return (mf is not None and state["rec_kept"].get(rec, 0) >= mf
            and all(r != rec for r in state["slot_rec"].values()))


def slots_finished(state: dict, args: argparse.Namespace, keep_names: set[str] | None,
                   keep_count: int | None) -> bool:
    """Nothing more can be kept: stop reading data. A recording counts as finished when its main sequence reached
    --max_frames, or the frames over its pieces reached it and no slot holds it (recording_done; never because a slot
    merely moved on: another piece may still come; a recording that never gets there ends by idle_stop_reached);
    without --max_frames the data is read to the end, as with one frame per forward."""
    mt = getattr(args, "max_total_frames", None)
    if mt is not None and state["total"] >= mt:
        return True
    wanted: set[str] | None = None
    if keep_names is not None:
        wanted = set(keep_names)
    elif keep_count is not None and len(state["seen"]) >= keep_count:
        wanted = set(state["seen"][:keep_count])
    return wanted is not None and all(recording_done(state, args, r) for r in wanted)


def wanted_recording(state: dict, rec: str, keep_names: set[str] | None, keep_count: int | None) -> bool:
    """Whether the selection (--sequences) wants this recording (everything when there is no selection)."""
    if keep_names is not None:
        return rec in keep_names
    if keep_count is not None:
        return rec in state["seen"][:keep_count]
    return True


def wanted_status(state: dict, keep_names: set[str] | None, keep_count: int | None,
                  args: Any = None) -> tuple[bool, bool]:
    """(every wanted recording seen, a wanted recording that is not done runs in a slot)."""
    if keep_names is not None:
        all_seen = keep_names <= set(state["seen"])
    else:
        all_seen = keep_count is not None and len(state["seen"]) >= keep_count
    running = any(r is not None and wanted_recording(state, r, keep_names, keep_count)
                  and not recording_done(state, args, r) for r in state["slot_rec"].values())
    return all_seen, running


def wanted_running(state: dict, keep_names: set[str] | None, keep_count: int | None) -> bool:
    """A wanted recording runs in a slot (done or not): its frames beyond the budget are expected, not a stall."""
    return any(r is not None and wanted_recording(state, r, keep_names, keep_count)
               for r in state["slot_rec"].values())


def slot_counts(state: dict) -> dict:
    return {"read": state["read"] + state["padded"], "kept": state["total"], "not_selected": state["not_selected"],
            "padded": state["padded"], "beyond": state["beyond"]}


def slots_why(state: dict, args: Any, keep_names: set[str] | None, keep_count: int | None, idle_k: int) -> str:
    return stall_why(*wanted_status(state, keep_names, keep_count, args), idle_k)


def idle_stop_reached(state: dict, args: argparse.Namespace, keep_names: set[str] | None,
                      keep_count: int | None) -> bool:
    """Pure: the batched read has nothing left to keep. Needs a selection; see idle_stop_ready."""
    if keep_names is None and keep_count is None:
        return False
    all_seen, running = wanted_status(state, keep_names, keep_count, args)
    return idle_stop_ready(state["idle"], int(getattr(args, "idle_stop_batches", 0) or 0), all_seen, running)


def note_batch(state: dict, n_valid: int, n_kept: int) -> None:
    """Track consecutive batches without a kept frame (and the frames skipped meanwhile)."""
    if n_kept:
        state["idle"] = 0
        state["skipped"] = 0
    else:
        state["idle"] += 1
        state["skipped"] += n_valid


def iterate_slots(config: Any, args: argparse.Namespace):
    """--batch B > 1: yield (batch, [(slot, seq_name, source_frame_idx), ...]) in loader order. Each slot is one
    sequence stream (the reference's meta-batching), filters apply per slot; batches without a kept frame are not
    run through the model."""
    from xcontract.data.definitions.inputs import InputDataId
    from xcontract.data.definitions.usage import ValueKey
    from xtorch_usecases.multimodal.modules.data import get_data_module

    bsz = int(args.batch)
    prof = prof_of(args)
    progress("creating the data module")
    with prof.phase("data_module_create"):
        dm = get_data_module(config)
    progress(f"Loomy data setup (split {args.split}): opening the dataset index (remote data can take minutes "
             "before the first frame)")
    t_setup = time.monotonic()
    with prof.phase("dm_setup"):
        dm.setup("predict")
    progress(f"data setup done in {time.monotonic() - t_setup:.1f} s; waiting for the first batch "
             f"({bsz} sequences side by side in one forward)")
    keep_names: set[str] | None = None
    keep_count: int | None = None
    if args.sequences:
        if args.sequences.isdigit():
            keep_count = int(args.sequences)
        else:
            keep_names = {s.strip() for s in args.sequences.split(",") if s.strip()}
    state = new_slot_state()
    cap = getattr(args, "max_wall_s", None)
    t_start = time.monotonic()
    n_seq = keep_count if keep_count is not None else (len(keep_names) if keep_names is not None else None)
    planned = plan_total(n_seq, args.max_frames, getattr(args, "max_total_frames", None))
    progress(plan_text(n_seq, args.max_frames, planned))
    every = int(getattr(args, "progress_every", 1) or 0)
    last_report = 0
    skip_hb = SkipHeartbeat()
    diag = Diag()
    disable_idle_on_shuffle(config, args)
    args.no_limit_stop = args.max_frames is not None or no_limit_stop_ok(config, args)
    wanted_n = len(keep_names) if keep_names is not None else keep_count
    args.run_diag = (functools.partial(slot_counts, state), diag,
                     functools.partial(slots_shortfall_text, state, keep_names, keep_count, planned, args.max_frames,
                                       True, args))
    short_now = functools.partial(slots_shortfall_text, state, keep_names, keep_count, planned, args.max_frames,
                                  False, args)
    drops_now = functools.partial(drops_total, args)
    t_mark = time.monotonic()
    first_batch = True
    try:
        for batch in prepare_batches(dm, dm.predict_dataloader()):
            if first_batch:   # worker start-up and the first read are data wait, not skip
                t_mark, first_batch = time.monotonic(), False
            if wall_cap_reached(t_start, cap):
                args.wall_capped_s = round(time.monotonic() - t_start, 1)
                print(f"--max-wall-s {cap:g}: stopping after {state['total']} frames ({args.wall_capped_s} s)",
                      flush=True)
                break
            meta = batch[InputDataId.FRAME_META][ValueKey.DATA]
            names = [str(x) for x in meta.sequence_name][:bsz]
            fi = meta.frame_idx
            idxs = [int(x) for x in (fi.reshape(-1).tolist() if hasattr(fi, "reshape") else list(fi))][:bsz]
            valid = frame_valid(batch, len(names))
            try:
                slots = select_slots(state, names, idxs, valid, args, keep_names, keep_count)
            except SlotOrderError as e:
                raise SystemExit(f"batched capture: {e}; run with --batch 1") from e
            prof.count("frames.read", len(valid))
            prof.count("frames.discarded.padded_dummy", len(valid) - sum(valid))
            prof.count("frames.discarded.not_kept", max(0, sum(valid) - len(slots)))
            note_batch(state, sum(valid), len(slots))
            for line in diag.tick(state["total"],
                                  functools.partial(slots_status, state, args, keep_names, keep_count, wanted_n,
                                                    diag.t0, short_now, drops_now),
                                  functools.partial(slots_why, state, args, keep_names, keep_count,
                                                    int(getattr(args, "idle_stop_batches", 0) or 0)),
                                  busy=wanted_running(state, keep_names, keep_count)):
                print(line, flush=True)
            if slots:
                skip_hb.reset()
            else:
                now_m = time.monotonic()
                prof.skip(now_m - t_mark)   # reading that kept nothing: the profiler's own stage "skip"
                t_mark = now_m
                if skip_hb.due():
                    progress(skip_line(state["skipped"]))
            while state["new_parts"]:
                progress(f"{state['new_parts'].pop(0)}: a piece of a recording cut by a frame gap runs in another "
                         "batch slot at the same time; written as its own sequence")
            if slots:
                total = state["total"]
                if last_report == 0 or (every > 0 and total // every > last_report // every):
                    _b, s, i = slots[-1]
                    k = state["seen"].index(recording_of(s)) + 1
                    progress(frame_text(total, planned, s, i, k, n_seq, state["per_seq"][s], args.max_frames,
                                        time.monotonic() - t_start) + f" [{len(slots)}/{bsz} slots]")
                    last_report = total
                yield batch, slots
                t_mark = time.monotonic()
            diag.resumed()
            if slots_finished(state, args, keep_names, keep_count):
                mt = getattr(args, "max_total_frames", None)
                if mt is not None and state["total"] >= mt:
                    args.total_capped = True
                else:
                    args.finished_early = True
                break
            if idle_stop_reached(state, args, keep_names, keep_count):
                k = int(args.idle_stop_batches)
                args.idle_stopped = {"k": k, "skipped": state["skipped"]}
                progress(f"stopping: every selected recording was read, none is running and no frame was kept for "
                         f"{state['idle']} consecutive batches ({state['skipped']} frames skipped); "
                         f"--idle-stop-batches {k}")
                break
        if state["total"] == 0 and split_shas(args):
            progress(f"no frames: no recording of split {args.split} matches split SHA(s) "
                     f"{','.join(split_shas(args))}")
    finally:
        with contextlib.suppress(Exception):
            dm.teardown("predict")


_T0 = time.monotonic()


def split_map_dir(args: argparse.Namespace) -> Path:
    """Where the recording filter notes name -> split SHA (inside the run's ``_env``, read back before the finalize)."""
    return Path(getattr(args, "_split_map_dir", "") or "")


def tag_split_shas(writer: Any, map_dir: Path) -> int:
    """Put ``split_sha`` on every sequence of ``writer`` whose recording the filter noted; returns how many got one."""
    from . import split_filter

    mapping = split_filter.load_map(map_dir)
    n = 0
    for seq in writer._sequences.values():
        h = split_filter.split_of(str(seq.get("name") or seq["id"]), mapping)
        if h:
            seq["split_sha"] = h
            n += 1
    return n


def split_shas(args: argparse.Namespace) -> list[str]:
    """The --split_sha values (comma-separated or repeated), checked; [] when not given."""
    from .split_filter import parse_shas

    try:
        return parse_shas(getattr(args, "split_sha", None))
    except ValueError as e:
        raise SystemExit(f"--split_sha: {e}") from e


def shard_arg(args: argparse.Namespace) -> tuple[int, int] | None:
    from .split_filter import parse_shard

    try:
        return parse_shard(getattr(args, "shard", None))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def plan_total(n_seq: int | None, max_frames: int | None, max_total: int | None) -> int | None:
    """Frames this capture will process, when known (sequences x frames, capped by --max_total_frames)."""
    t = n_seq * max_frames if n_seq is not None and max_frames is not None else None
    if max_total is not None:
        t = max_total if t is None else min(t, max_total)
    return t


def plan_text(n_seq: int | None, max_frames: int | None, planned: int | None) -> str:
    seqs = f"{n_seq} sequence(s)" if n_seq is not None else "all sequences of the split"
    frames = f"up to {max_frames} frames each" if max_frames is not None else "all their frames"
    return f"plan: {seqs}, {frames}" + (f" = up to {planned} frames" if planned is not None else "")


def frame_text(total: int, planned: int | None, seq: str, frame_idx: int, k: int, n_seq: int | None,
               in_seq: int, max_frames: int | None, elapsed_s: float) -> str:
    """One progress line: overall frame (of planned), sequence k (of n), frame within the sequence (of max)."""
    def of(a: int, b: int | None) -> str:
        return f"{a}/{b}" if b is not None else str(a)
    rate = total / elapsed_s if elapsed_s > 0 else 0.0
    eta = ""
    if planned is not None and rate > 0 and planned > total:
        eta = f", ~{(planned - total) / rate:.0f} s left"
    return (f"frame {of(total, planned)}: {seq}/{frame_idx} (sequence {of(k, n_seq)}, frame {of(in_seq, max_frames)} "
            f"of it; {elapsed_s:.0f} s since setup, {rate:.2f} frames/s{eta})")


def progress(msg: str) -> None:
    """Timestamped, flushed progress line (seen live in the console and in commands/ run logs)."""
    print(f"[capture {time.strftime('%H:%M:%S')} +{time.monotonic() - _T0:7.1f}s] {msg}", flush=True)


def describe_data_source(config: Any) -> str:
    """Which dataset Loomy will read, straight from the built config (no path is decided here)."""
    lc = getattr(config, "loomy_data_config", None)
    if lc is None:
        return "data: no loomy_data_config"
    local = bool(getattr(lc, "use_local_dataset", False))
    if local:
        return (f"data: LOCAL {getattr(lc, 'local_dataset_basepath', '?')} "
                f"(dataset {getattr(lc, 'local_dataset_name', '?')})")
    return (f"data: REMOTE {getattr(lc, 'dataset_basepath', '?')} (dataset {getattr(lc, 'dataset_name', '?')}, "
            f"versions {getattr(lc, 'dataset_version', '?')})")


def wall_cap_reached(t_start: float, cap_s: float | None, now: float | None = None) -> bool:
    """True once ``cap_s`` seconds (monotonic) passed since ``t_start``; ``None`` / <= 0 = no cap."""
    if not cap_s or cap_s <= 0:
        return False
    return (time.monotonic() if now is None else now) - t_start >= cap_s


def wall_cap_note(args: Any) -> str | None:
    """Bundle note when ``iterate_batches`` stopped on ``--max-wall-s`` (None otherwise)."""
    t = getattr(args, "wall_capped_s", None)
    if t is None:
        return None
    return (f"stopped by the wall-clock cap --max-wall-s {args.max_wall_s:g} after {t} s: the bundle holds the "
            "frames captured until then (the run is complete up to that frame)")


# The datamodule of the batches being iterated (set by iterate_batches / prepare_batches). Lightning calls a batch
# transfer hook on the DATAMODULE when the datamodule overrides it, else on the LightningModule (trainer connector
# precedence). The Loomy datamodule overrides on_before_batch_transfer to run the stateful RelativeOdometryProcessor
# (xtorch_common/datasets/loomy/data_module.py:84-86, 498-505), which adds InputDataId.REL_ODOM; without it the
# temporal heads fail with KeyError REL_ODOM (sparse_detection/head.py:737).
_ACTIVE_DM: Any = None


def hook_owner(datamodule: Any, module: Any, name: str) -> Any:
    """The object whose ``name`` hook Lightning would call: the datamodule if it overrides it, else the module."""
    if datamodule is not None and is_overridden_hook(datamodule, name):
        return datamodule
    return module


def is_overridden_hook(obj: Any, name: str) -> bool:
    """True if ``type(obj).name`` is defined below the Lightning base classes (i.e. overridden by user code)."""
    for klass in type(obj).__mro__:
        if name in klass.__dict__:
            mod = klass.__module__ or ""
            return not (mod.startswith("lightning") or mod.startswith("pytorch_lightning"))
    return False


def prepare_batches(datamodule: Any, batches: Any) -> Any:
    """Apply the datamodule's on_before_batch_transfer exactly once per batch, in loader order (it is stateful:
    relative odometry vs the previous frame). Batches stay on the CPU; ``transfer`` does the rest."""
    global _ACTIVE_DM
    _ACTIVE_DM = datamodule
    apply = is_overridden_hook(datamodule, "on_before_batch_transfer")
    for batch in batches:
        yield datamodule.on_before_batch_transfer(batch, 0) if apply else batch


def transfer(module: Any, batch: Any, device: Any, datamodule: Any = None) -> Any:
    """Lightning's batch transfer sequence (on_before_batch_transfer -> transfer_batch_to_device -> on_after), with
    Lightning's datamodule-over-module hook precedence. A datamodule on_before_batch_transfer has already been applied
    once per batch by prepare_batches (it is stateful), so it is not repeated here (equivalence passes call transfer
    twice per frame)."""
    dm = datamodule if datamodule is not None else _ACTIVE_DM
    if hook_owner(dm, module, "on_before_batch_transfer") is module:
        batch = module.on_before_batch_transfer(batch, 0)
    batch = hook_owner(dm, module, "transfer_batch_to_device").transfer_batch_to_device(batch, device, 0)
    return hook_owner(dm, module, "on_after_batch_transfer").on_after_batch_transfer(batch, 0)


def has_label_key(batch: Any) -> bool:
    """Does the batch carry the box label task entry (a frame whose labels were lost has none, see surround.py)?"""
    from xtorch_common.datasets.alliance.factory import BOX_3D_RELEASE_TASK_ID

    return BOX_3D_RELEASE_TASK_ID in batch


def extract_gt(batch: Any, b: int = 0) -> tuple[list[dict], int]:
    from xcontract.data.definitions.usage import ValueKey
    from xtorch_common.datasets.alliance.factory import BOX_3D_RELEASE_TASK_ID

    from .convert import gt_records, tolist

    if BOX_3D_RELEASE_TASK_ID not in batch:
        return [], 0
    g = batch[BOX_3D_RELEASE_TASK_ID][ValueKey.DATA]
    src = g.source_labels[b] if isinstance(g.source_labels, (list, tuple)) and g.source_labels else None
    if src is not None and not isinstance(src, (list, tuple)):
        src = None
    recs = gt_records(
        class_ids=tolist(g.box_class_ids[b].cpu()),
        centers=tolist(g.box_center[b].float().cpu()),
        dims_lwh=tolist(g.box_dimension[b].float().cpu()),
        rotations=tolist(g.box_rotations[b].float().cpu()),
        mask=tolist(g.box_mask[b].bool().cpu()),
        track_ids=tolist(g.per_sequence_track_id[b].cpu()),
        velocities=tolist(g.box_velocity_xy[b].float().cpu()),
        source_labels=src,
    )
    ts = g.timestamp_ns
    ts_val = int(ts.reshape(-1)[b]) if hasattr(ts, "reshape") and ts.numel() else 0
    return recs, ts_val


def frame_record(raw: dict, gt: list[dict], ego_pose: list | None, level: str, source_frame_idx: int,
                 temporal: bool = True) -> tuple[dict, dict]:
    from .convert import aux_records, build_tensors, detection_records, project_sample_points, tolist

    cams = raw.get("cameras") or []
    frame = {
        "ego_pose": ego_pose,
        "cameras": [dict(c, image=None) for c in cams],
        "gt": gt,
        "detections": detection_records(raw["detections"]) if raw.get("detections") else [],
        # without temporal memory there is no memory selection (schema 1.1: null)
        "memory_selected_slots": (tolist(raw.get("memory_selected_slots")) or []) if temporal else None,
        "dn": None,
        "source_frame_idx": source_frame_idx,
        "capture_checks": {
            "memory_selection_verified": raw.get("memory_selection_verified"),
            "detection_query_verified": (raw.get("detections") or {}).get("query_verified"),
        },
    }
    if raw.get("aux_camera") is not None:
        frame["aux_detections"] = aux_records(raw["aux_camera"], cams)
    cam_uv = cam_valid = None
    if level_rank(level) >= level_rank("detailed") and raw.get("sample_point") and cams:
        pts = [tolist(x) for x in raw["sample_point"]]
        cam_uv, cam_valid, grid = project_sample_points(pts, cams)  # rank rules: [L][N]([P])[C]...
        single_point = bool(pts and pts[0]) and not isinstance(pts[0][0][0], (list, tuple))
        if raw.get("grid_cam_norm") and single_point:  # V3 inline (P = 1 only): recomputed vs grid_sample input
            worst = 0.0
            for l_idx, g_model in enumerate(raw["grid_cam_norm"]):
                gm = tolist(g_model)
                for q, row in enumerate(grid[l_idx]):
                    for c, (un, vn) in enumerate(row):
                        worst = max(worst, abs(un - gm[q][c][0]), abs(vn - gm[q][c][1]))
            frame["capture_checks"]["v3_grid_max_abs_diff"] = worst
    tensors = build_tensors(raw, level, cam_uv=cam_uv, cam_valid=cam_valid)
    return frame, tensors


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    probe = bool(getattr(args, "print_eval_batch", False))   # run_parallel --parallel auto: config only, then exit
    scene_problems = scene_source.scene_args_problems(args)
    if scene_problems:
        raise SystemExit(("--source scene: " if scene_source.is_scene(args) else "") + "; ".join(scene_problems))
    try:
        args.config_record = config_snapshot.resolve(getattr(args, "config_snapshot", None), os.environ)
    except config_snapshot.SnapshotError as e:
        raise SystemExit(f"--config-snapshot: {e}") from e
    if args.no_model and not probe:  # sensor export through the data module only (no checkpoint, no hooks)
        with contextlib.suppress(perf_gate.PerfModeError):   # a bad mode value only matters where profiling applies
            if perf_gate.resolve_mode(args.profile, os.environ)[0] != "off":
                print("note: --profile does not apply to --no-model sensor exports (they keep their own timing line)",
                      file=sys.stderr)
        if getattr(args, "radar_frames_per_sensor", None) is not None:
            raise SystemExit("--radar-frames-per-sensor needs the model (not --no-model): the knob acts on the model's voxelizer")
        if getattr(args, "radar_point_filter", None):
            raise SystemExit("--radar-point-filter needs the model (not --no-model): it acts on the model's voxelizer")
        from .sensor_export import export_main
        return export_main(args)
    try:   # profiling mode: --profile > GTDEBUG_PROFILE (the workbench setting perf.mode) > off; invalid -> stop now
        prof_mode, prof_origin = perf_gate.resolve_mode(args.profile, os.environ)
    except perf_gate.PerfModeError as e:
        raise SystemExit(str(e)) from e
    if not args.checkpoint and not args.random_weights and not probe:
        raise SystemExit("--checkpoint is required (or --random_weights for plumbing tests)")
    bsz = max(1, int(getattr(args, "batch", 1) or 1))
    if bsz > 1 and not probe:
        why = batch_blockers(args)
        if why:
            raise SystemExit(f"--batch {bsz} is not possible with: {'; '.join(why)}. Use --batch 1 (run_parallel "
                             "runs several captures side by side for these)")
    xflags = flags_from_args(args)  # schema 1.3 explain flags (all off unless requested)
    hook_level = effective_level(args.level)
    rcfg, pcfg = schema14_options(args)  # schema 1.4 recorder / patches (off unless requested)
    keep_points = bool(getattr(args, "sensor_points", False))
    with_points = needs_points(rcfg, pcfg) or keep_points
    from . import cameras as cam_mod

    try:  # camera images + calibration (cameras.py): default on at --level standard and above
        cam_opts = cam_mod.options_from_args(args, default_on=level_rank(hook_level) >= level_rank("standard"))
    except cam_mod.CameraExportError as e:
        raise SystemExit(f"invalid camera image options: {e}") from e
    surround_on = surround.enabled(args)
    if surround_on:   # off by default; the TV entries never reach the model (split_tv in the batch loop)
        try:
            surround.check_args(args, scene=scene_source.is_scene(args))
        except surround.SurroundError as e:
            raise SystemExit(f"--surround-cameras: {e}") from e
        cam_opts = surround.camera_options(args, cam_opts)
        args.surround_stats = surround.SurroundStats()

    # --- isolation (before any torch / reference import) ---------------------------------------------------------
    layout = safety.resolve_layout()  # workspace or integrated (gt_workbench/gtdebug.toml)
    ws, reference = layout.output_root, layout.reference
    run_id = args.run_id or default_run_id(args.level)
    run_dir = Path(args.out) if args.out else ws / "artifacts" / "runs" / run_id
    safety.assert_output_allowed(run_dir, reference=reference, workspace_root=ws)
    pythonpath_roots = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    safety.assert_not_inside_any(run_dir, pythonpath_roots)
    extra_env = tracer_env_for(args, run_dir)
    if args.deterministic:
        extra_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env = safety.apply_isolation(run_dir, reference=reference, workspace_root=ws, extra_env=extra_env)
    cwd = run_dir / "_env" / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(cwd)  # anything the stack writes relative to cwd (e.g. "outputs/") lands in the run dir
    prof = perf_gate.NULL if probe else perf_gate.make_profiler(
        prof_mode, prof_origin, os.environ, run_id=run_id, shard=getattr(args, "shard", None), batch=bsz,
        workers=getattr(args, "num_workers", None), level=args.level, config_name=args.config_name,
        data_source=scene_source.source_of(args))
    args.perf = prof   # the data generators read it (prof_of)

    import torch

    from .convert import EgoPoseTracker, cover_classes, max_detection_class, normalise_gt_classes
    from .hooks import CaptureHooks

    safety.assert_bytecode_disabled()
    prof.lap("import_torch")
    config, notes = build_config(args, run_dir, reference)
    prof.lap("config")
    if getattr(args, "print_eval_batch", False):   # run_parallel --parallel auto: the config's eval batch only
        print("GTDEBUG_EVAL_BATCH " + json.dumps({"batch_size_val": CONFIG_EVAL_BATCH,
                                                  "config_name": args.config_name}), flush=True)
        return 0
    scene_plan = None
    if scene_source.is_scene(args):   # validate the scenes now (before the model loads); data_formats errors too
        scene_plan = scene_source.ensure_plan(config, args, reference)
        notes.append(f"scene source ({scene_plan.origin} data config): {len(scene_plan.specs)} scene(s): "
                     f"{[s.scene_id for s in scene_plan.specs][:10]}")
        notes.extend(scene_plan.notes)   # e.g. "radar debug fields off: ... common_transforms" (shown in the Radar attributes tab)
        if scene_plan.radar_debug is not None:
            args.radar_debug_sink = scene_source.SidecarHolder()
    prof.lap("scene_plan")
    notes.append(f"attention capture: {attention_mode(args)}; tracer env: {sorted(extra_env)}")
    setup_determinism(config, args.deterministic)
    module, sd_tasks, backend = build_inference_module(config)
    prof.lap("model_build")
    ckpt_sha = None
    if args.checkpoint:
        notes.append("checkpoint load report: " + json.dumps(load_weights(module, args.checkpoint,
                                                                            args.allow_partial_checkpoint)))
        prof.lap("checkpoint_load")
        ckpt_sha = sha256_file(args.checkpoint)
        prof.lap("checkpoint_hash")
    device = torch.device(args.device)
    module.to(device)
    module.eval()
    prof.lap("to_device")
    model = backend.model
    knob = getattr(args, "radar_frames_per_sensor", None)
    try:   # the radar scans-per-sensor knob (decision 0008): set on the built model, before any frame; recorded always
        radar_acc = RF.apply(model, knob)
    except RF.RadarFramesError as e:
        raise SystemExit(str(e)) from e
    notes.append(f"radar scans per sensor (voxelizer): {radar_acc['voxelizer_frames_per_sensor']} ({radar_acc['status']}; "
                 f"model default {radar_acc['model_default']}; instances {radar_acc['instances']})")
    if radar_acc["overridden"]:
        print(f"WARNING: radar scans per sensor set to {knob} (model default {radar_acc['model_default']}): "
              "outside the training setting, the scores are a what-if, not a reproduction", file=sys.stderr)
    pfilter = None
    if getattr(args, "radar_point_filter", None):   # experimental radar point filter (decision 0012), before any frame
        try:
            pfilter = RPF.PointFilter(RPF.parse(args.radar_point_filter), RPF.column_map()).install(RF.find(model))
        except (RPF.RadarPointFilterError, ImportError) as e:
            raise SystemExit(f"--radar-point-filter: {e}") from e
        notes.append(f"radar point filter: drop {args.radar_point_filter} (instances {pfilter.instances})")
        print(f"WARNING: radar point filter '{args.radar_point_filter}': radar points are removed before the model, "
              "the scores are a what-if, not a reproduction", file=sys.stderr)
    autocast, precision = autocast_context(config, args.device, args.no_autocast)
    notes.append(f"precision: {precision} (autocast {'off' if args.no_autocast else 'as trainer'}); "
                 f"deterministic={args.deterministic}; device={args.device}")

    # --- tasks: every SparseDetectionHead of the model, one bundle each (decision 0002) ------------------------------
    from .hooks import all_task_heads, find_sparse_heads
    from .profiles import bundle_dir, load_profiles, match_profile, select_tasks, unsupported_tasks

    heads = {tid: (path, head) for tid, path, head in find_sparse_heads(model)}
    try:
        selected = select_tasks(list(heads), args.task)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    unsupported = unsupported_tasks(all_task_heads(model), heads)
    missing = [t for t in selected if t not in sd_tasks]
    if missing:
        raise SystemExit(f"heads {missing} have no SparseDetectionTask in the task collection")
    check_geometry(config, args, notes, selected)
    multi = len(selected) > 1
    profile_name, profile_notes = match_profile(args.config_name, load_profiles(args.profiles))
    notes.append(f"capture profile: {profile_name} ({len(profile_notes)} notes); tasks: {selected}; "
                 f"unsupported: {[u['task_id'] for u in unsupported]}")

    from xtorch.nn.module import ModuleState

    from .patches.torch_glue import detect_image_type

    image_hint = detect_image_type(model)  # the model's camera input type (Yuv420Adapter); used for float tensors
    caps: dict[str, dict] = {}
    for tid in selected:
        path, head = heads[tid]
        out_dir = bundle_dir(run_dir, tid, multi)
        safety.assert_output_allowed(out_dir, reference=reference, workspace_root=ws)
        safety.assert_not_inside_any(out_dir, pythonpath_roots)
        hooks = CaptureHooks(model, level=hook_level, attn_topk=args.attn_topk, head=head, head_path=path)
        points = hooks.register()
        if hooks.head.module_state != ModuleState.EVALUATION:
            raise SystemExit(f"head {tid} is in {hooks.head.module_state}, expected EVALUATION (per-layer outputs)")
        explain = None
        if xflags.any():
            from .explain.attrib import param_sha256
            from .explain.runtime import ExplainCapture

            explain = ExplainCapture(hooks, xflags, task=sd_tasks[tid], task_config=task_config(config, tid),
                                     device=device)
            explain.register()
            points = hooks.hook_points
        tap = None
        if pcfg.enabled:
            from .patches.torch_glue import PatchTap

            tap = PatchTap(hooks, model)
            tap.register()
            points = hooks.hook_points
        schema = SCHEMA_VERSION_EXPLAIN if explain is not None else None
        if rcfg.enabled or pcfg.enabled:
            from .patches import SCHEMA_VERSION_14

            schema = SCHEMA_VERSION_14
        writer = BundleWriter(
            out_dir, run_id=f"{run_id}__{tid}" if multi else run_id,
            forbidden_roots=[reference, *pythonpath_roots], overwrite=False,
            schema_version=schema, live=rcfg.enabled or bool(getattr(args, "live_progress", False)),
            io_observer=prof.io_observer(),
            source={
                "kind": "capture",
                "config_name": args.config_name,
                "task_id": tid,
                "profile": profile_name,
                "unsupported_tasks": unsupported,
                "checkpoint": args.checkpoint,
                "checkpoint_sha256": ckpt_sha,
                "reference_baseline_manifest_sha256": (latest_baseline_manifest_sha256(layout.config_root)
                                                        if layout.config_root else None),
                "capture_level": args.level,
                "split": None if scene_plan is not None else args.split,
                "split_shas": split_shas(args) or None,
                "shard": getattr(args, "shard", None),
                "capture_code_version": CAPTURE_CODE_VERSION,
                "radar_accumulation": dict(radar_acc),
                **({"radar_point_filter": pfilter.record()} if pfilter is not None else {}),
                "notes": "",
                **config_snapshot.source_field(args),
                **({"profile": {"mode": prof_mode, "origin": prof_origin}} if prof_mode != "off" else {}),
                **({"data": scene_source.scene_provenance(scene_plan, args)} if scene_plan is not None else {}),
                **({"sampling": args.loomy_sampling} if getattr(args, "loomy_sampling", None) else {}),
            },
        )
        for n in notes:
            writer.add_note(n)
        if not caps:
            prof.attach(Path(writer.run_dir) / "profile")   # raw files + report go next to the first bundle
        with open(run_dir / "_env" / f"hook_points__{tid}.json", "w", encoding="utf-8") as fh:
            json.dump([p.__dict__ for p in points], fh, indent=1)
        cam_exp = cam_mod.CameraExporter(cam_opts, writer.add_note, hint=image_hint)
        sink = cam_mod.image_sink(writer, cam_exp)  # writes the frame's camera images, then the frame
        caps[tid] = {"hooks": hooks, "writer": writer, "task": sd_tasks[tid], "counters": {}, "temporal": True,
                     "explain": explain, "tap": tap, "recorder": None, "prev_sel": None, "cameras": cam_exp,
                     "sink": sink}
        if rcfg.enabled:
            from .recorder.core import FlightRecorder
            from .recorder.triggers import build_triggers, profile_defaults

            caps[tid]["recorder"] = FlightRecorder(rcfg, build_triggers(rcfg.triggers, profile_name), sink=sink,
                                                   event_sink=writer.write_event)
            for trig_id, trig_params in profile_defaults(profile_name).items():
                writer.add_note(f"trigger {trig_id}: profile {profile_name} defaults {trig_params} (provisional, not "
                                f"calibrated on this model's data; explicit --trigger parameters win)")
            writer.add_note(f"flight recorder: {json.dumps(rcfg.manifest_params())}, triggers "
                            f"{[t.id for t in caps[tid]['recorder'].triggers]}")
            if with_points and scene_plan is not None and scene_plan.radar_debug is not None:   # radar clouds held as lists in the ring
                warn = caps[tid]["recorder"].ring_budget_warning(100_000, 16)
                if warn:
                    writer.add_note(warn)
                    print(f"WARNING: {warn}", file=sys.stderr, flush=True)
        if explain is not None:
            writer.add_note(f"explain flags: {json.dumps(xflags.as_dict())}")
            if xflags.dn or xflags.attrib:
                caps[tid]["param_sha256_start"] = param_sha256(hooks.head)

    prof.lap("hooks_setup")
    saver = None
    saver_tid = next(iter(caps))
    if getattr(args, "save_head_inputs", False):   # W28: head-only re-runs (head_inputs.py, gtdebug_live.head_replay)
        from .head_inputs import HeadInputSaver

        fh_mod = getattr(caps[saver_tid]["hooks"].head, "_fusion_head", None)
        if fh_mod is None:
            raise SystemExit("--save-head-inputs: the sparse-detection head has no _fusion_head")
        saver = HeadInputSaver(Path(caps[saver_tid]["writer"].run_dir), fh_mod,
                               meta={"run_id": caps[saver_tid]["writer"].run_id, "task_id": saver_tid,
                                     "config_name": args.config_name, "checkpoint": args.checkpoint,
                                     "checkpoint_sha256": ckpt_sha, "split": args.split,
                                     "overrides": list(args.overrides), "level": args.level,
                                     "data_root": args.data_root, "dataset_name": args.dataset_name,
                                     "data_source": scene_source.source_of(args),
                                     "radar_accumulation": dict(radar_acc),
                                     "radar_point_filter": pfilter.record() if pfilter is not None else None},
                               fp16=bool(getattr(args, "head_inputs_fp16", False))).register()
        caps[saver_tid]["writer"].add_note(
            "head inputs saved per frame (head_inputs/): head-only re-runs with commands/27_head_replay.sh")
    refm: dict[str, Any] = {}
    if getattr(args, "reference_metrics", False):   # phase C: the reference's own evaluator on the same outputs
        from . import reference_metrics as RM

        def rm_note(text: str) -> None:
            progress(text)
            for c2 in caps.values():
                c2["writer"].add_note(text)

        refm = RM.attach(caps, args, notes=rm_note)
    taken: set[str] = set()
    seq_ids: dict[str, str] = {}
    from xcontract.data.definitions.inputs import InputDataId

    from .egomotion import FrameEgo

    first_head = next(iter(caps.values()))["hooks"].head
    em_key_head = getattr(getattr(first_head, "_data_hook", None), "_em_key", None)

    ego_source = scene_source.ego_source_of(args)

    def new_ego() -> Any:
        e = FrameEgo(fallback=EgoPoseTracker(),  # schema 1.4: EgoMotionData from the batch, model rel chain fallback
                     preferred_keys=[getattr(InputDataId, "ODOM", None)], source=ego_source)
        if em_key_head is not None:
            e.preferred.insert(0, em_key_head)
        return e

    egos: dict[int, Any] = {}       # per batch slot: the ego pose chain of the slot's sequence
    slot_seq: dict[int, str] = {}   # per batch slot: its current sequence
    ego_missing_noted = False
    sensor_specs: dict[str, Any] = {}
    debug_holder = getattr(args, "radar_debug_sink", None)
    if bsz > 1:
        for c in caps.values():
            c["writer"].add_note(f"batched capture: {bsz} sequences per forward (one per batch slot); timing lines "
                                 "are per forward")
    prof.lap("extras_setup")
    old_handlers: dict[int, Any] = {}
    drop_watch = LoomyDropWatch()
    batches = prof.instrument_iter(iterate_slots(config, args) if bsz > 1
                                   else ((b_, [(0, s_, i_)]) for s_, i_, b_ in iterate_batches(config, args)))
    t0 = time.time()
    n_frames = 0
    max_gt_cls = -1  # largest GT / detection class id seen; model.classes is extended to cover it (subclass ids)
    # attribution needs autograd for gradient x input on the head replays: no_grad gives the same numerics as
    # inference_mode but keeps the cached head inputs usable by autograd (EXPLAIN_VALIDATION.md, E0)
    grad_ctx = torch.no_grad() if xflags.attrib else torch.inference_mode()
    from .timing import FrameTimer

    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    timer = FrameTimer(sync=torch.cuda.synchronize if cuda else None)
    every_t = max(1, int(getattr(args, "progress_every", 1) or 1)) * 5
    radar_check = RF.install_run_check(RF.find(model)) if knob is not None or pfilter is not None else None
    try:
        old_handlers.update(install_stop_handler(args))
        if int(getattr(args, "num_workers", 0) or 0) == 0:
            args.loomy_drops = drop_watch
            drop_watch.attach()
        else:   # the warning is logged in the worker processes: nothing to count here
            args.drops_unavailable = True
        with grad_ctx, autocast:
            for batch_idx, (batch, slots) in enumerate(batches):
                prof.begin_forward(batch_idx, len(slots))
                timer.start_frame()
                for b, seq_name, _src in slots:
                    if seq_name not in seq_ids:
                        seq_ids[seq_name] = sanitize_seq_id(seq_name, taken)
                        for c in caps.values():
                            c["writer"].begin_sequence(seq_ids[seq_name], name=seq_name)
                    if seq_name != slot_seq.get(b):
                        egos[b] = egos.get(b) or new_ego()
                        egos[b].reset()
                        slot_seq[b] = seq_name
                        for c in caps.values():
                            c["prev_sel"] = None
                prof.mark("other")   # sequence bookkeeping
                tv_held = surround.split_tv(batch) if surround_on else {}   # TV stays on the host, not in the forward
                batch = transfer(module, batch, device)
                timer.mark("h2d")
                prof.mark("transfer")
                for c in caps.values():
                    c["hooks"].reset_frame()
                    if bsz > 1:
                        c["hooks"].set_slots([b for b, _, _ in slots])
                    if c["explain"] is not None:
                        c["explain"].reset_frame()
                    if c["tap"] is not None:
                        c["tap"].reset_frame()
                present, prevox = RF.radar_batch_state(batch) if radar_check is not None and batch_idx == 0 else (False, False)
                if radar_check is not None and batch_idx == 0:
                    _radar_guard(RF.refuse_prevoxelized, True, ["radar"] if prevox else [])
                try:
                    preds = module.predict_step(batch, batch_idx)  # one forward; every task's hooks fire
                except RPF.RadarPointFilterError as e:   # e.g. a rule on a column the radar tensor lacks: a clean stop
                    raise SystemExit(str(e)) from e
                timer.mark("forward")
                prof.mark("forward")
                if radar_check is not None and batch_idx == 0:
                    if not present:   # no radar-named input in the batch: the run check proves nothing, say so
                        msg = ("radar settings (scans per sensor / point filter): no radar input found in the first batch; the "
                               "voxelizer call count could not be checked, the setting may have no effect")
                        print(f"WARNING: {msg}", file=sys.stderr)
                        for c_ in caps.values():
                            c_["writer"].add_note(msg)
                    _radar_guard(radar_check.assert_ran, present)
                    if pfilter is not None:
                        _radar_guard(pfilter.assert_ran, present)
                    radar_check.close()
                for tid, c in caps.items():  # same call as head.py:636 -> decoder hook (every slot)
                    c["hooks"].head.decoder(preds[backend.name][tid].fusion_head_output)
                for tid, rm in refm.items():   # the reference evaluator, fed as InferenceMetricContainer.update does
                    with caps[tid]["hooks"].suspended():
                        rm.update(preds[backend.name], batch)
                prof.mark("decode")
                for b, seq_name, src_idx in slots:
                    ego = egos[b]
                    ego.missing_noted = ego_missing_noted
                    gt, ts = extract_gt(batch, b)
                    max_gt_cls = max(max_gt_cls, normalise_gt_classes(gt))
                    ego_fields: dict | None = None
                    ego_checks: dict = {}
                    pindex, kinds, clouds = None, {}, {}
                    debug_out: dict = {}
                    if with_points:
                        from .points import PointIndex
                        from .sensor_export import batch_clouds

                        clouds = batch_clouds(batch, config, sensor_specs,
                                              lambda n: [c2["writer"].add_note(n) for c2 in caps.values()],
                                              args.max_lidar_points, args.lidar_dtype if keep_points else "f32", b=b,
                                              radar_debug=debug_holder.current if debug_holder else None,
                                              debug_out=debug_out)
                        pindex = {k: PointIndex(v[1]) for k, v in clouds.items()}
                        kinds = {k: sensor_specs[k]["kind"] for k in clouds if sensor_specs.get(k)}
                    sid = seq_ids[seq_name]
                    cam_views = None  # decoded + encoded once per frame, shared by the tasks
                    radar_pts = {k: v[1] for k, v in clouds.items() if kinds.get(k) == "radar"} or None
                    prof.mark("extract")
                    for tid, c in caps.items():
                        hooks, writer = c["hooks"], c["writer"]
                        raw = hooks.pop_frame(b if bsz > 1 else None)
                        if raw.get("batch_size", 1) != bsz:
                            raise SystemExit(f"the model ran {raw.get('batch_size')} frames per forward, expected {bsz}")
                        if ego_fields is None:  # the ego pose is the same for all tasks (schema 1.4 ego motion)
                            ego_fields, ego_checks = ego.frame_fields(batch, ts, model_rel=raw.get("rel_ego_pose"),
                                                                      model_dt_s=raw.get("rel_dt_s"), b=b)
                            if ego.key is None and not ego.missing_noted:
                                for c2 in caps.values():
                                    c2["writer"].add_note("ego motion: no EgoMotionData in the batch; ego_pose chained "
                                                          "from the model's rel_odometry (EgoPoseTracker)")
                                ego.missing_noted = ego_missing_noted = True
                            if not ts and ego_fields.get("ego_motion"):
                                ts = int(ego_fields["ego_motion"]["timestamp_ns"])
                        if n_frames == 0:
                            for dn in (debug_holder.notes if debug_holder is not None else []):
                                writer.add_note(dn)
                            c["temporal"] = int(raw.get("num_memory", 0)) > 0
                            writer.update_model(**model_fields(config, args, tid, c["task"], hooks, raw, profile_notes))
                            if rcfg.enabled or pcfg.enabled:
                                thr = getattr(task_config(config, tid), "eval_objectness_threshold", None)
                                if thr is not None:
                                    writer.update_model(score_threshold=float(thr))
                        frame, tensors = frame_record(raw, gt, ego_fields.get("ego_pose"), hook_level, src_idx,
                                                      temporal=c["temporal"])
                        # detections carry raw label ids too (subclasses with predict_subclasses): cover them at once,
                        # so a manifest flushed mid-capture already opens in the workbench
                        max_gt_cls = max(max_gt_cls, max_detection_class(frame["detections"]))
                        if max_gt_cls >= len(writer.model.get("classes") or []):
                            writer.model["classes"] = cover_classes(writer.model.get("classes") or [], max_gt_cls)
                        for k in ("ego_motion", "rel_ego"):
                            if ego_fields.get(k) is not None:
                                frame[k] = ego_fields[k]
                        frame["capture_checks"]["ego"] = ego_checks
                        prof.mark("frame_record")
                        if c["explain"] is not None:  # schema 1.3 (after the decoder call: hooks have all fired)
                            x_tensors, x_checks = c["explain"].finish_frame(raw, frame)
                            tensors.update(x_tensors)
                            frame["capture_checks"]["explain"] = x_checks
                        if c["tap"] is not None:  # schema 1.4 feature patches
                            tensors.update(patch_tensors(pcfg, c["tap"], raw, frame, tensors, writer.model, pindex,
                                                         kinds, sensor_specs))
                        prof.mark("explain")
                        if cam_opts.enabled:  # after explain / patches: they index the model cameras (C axis)
                            if cam_views is None:
                                cam_views = c["cameras"].extract(surround.merge_tv(batch, tv_held), b)
                                if surround_on:
                                    for warn in (args.surround_stats.observe([v.id for v in cam_views]),
                                                 args.surround_stats.observe_label(has_label_key(batch))):
                                        if warn:
                                            safe_print(warn, file=sys.stderr)
                                            for c2 in caps.values():
                                                c2["writer"].add_note(warn)
                            else:
                                c["cameras"].adopt(cam_views)
                            cams, pending, cam_checks = c["cameras"].frame(cam_views, gt, radar_pts,
                                                                           model_cameras=frame.get("cameras") or [])
                            frame["cameras"] = cams
                            frame[cam_mod.PENDING_KEY] = pending
                            frame["capture_checks"]["cameras"] = cam_checks
                        prof.mark("cameras")
                        if keep_points:  # schema 1.2 sensor tensors next to the model's (Sensor Player)
                            tensors.update(point_tensors(clouds))
                            if debug_out:   # MI-T-01: raw radar fields next to s0.radar.points (display only)
                                from .sensor_export import debug_tensors

                                tensors.update(debug_tensors(debug_out))
                            frame["sensor_stats"] = {"points": {k: len(v[1]) for k, v in clouds.items()}}
                        idx = c["counters"].get(sid, 0)
                        c["counters"][sid] = idx + 1
                        if saver is not None and tid == saver_tid:
                            saver.write(sid, idx, seq_name=seq_name, src_idx=src_idx, gt=gt, ts=ts, ego=ego_fields)
                        if c["recorder"] is not None:  # schema 1.4 flight recorder decides what is written
                            from .recorder.triggers import context_from_capture

                            ctx = context_from_capture(sid, idx, ts, frame, tensors, writer.model,
                                                       prev_memory_selected=c["prev_sel"], points=pindex,
                                                       sensor_kinds={k: v["kind"] for k, v in sensor_specs.items()
                                                                     if v} | kinds)   # the capture's sensors
                            c["prev_sel"] = frame.get("memory_selected_slots")
                            c["recorder"].push(ctx, frame, tensors, timestamp_ns=ts)
                        else:
                            c["sink"](sid, idx, timestamp_ns=ts, frame=frame, tensors=tensors)
                        prof.mark("sink")
                        if (n_frames + 1) % 10 == 0:
                            writer.flush_manifest()
                        prof.mark("manifest_flush")
                        del raw, frame, tensors
                    n_frames += 1
                del preds, batch
                timer.end_frame()
                prof.end_forward()
                if batch_idx + 1 in (1, 3) or (batch_idx + 1) % every_t == 0:   # per forward
                    progress(timer.line())
                timer.t = timer.clock()   # the progress print is not data wait
    finally:
        exc_type = sys.exc_info()[0]
        failed = exc_type is not None
        flag_only_handlers(args)   # a second Stop must not cut the finalize
        drop_watch.detach()
        try:
            if exc_type is not None and issubclass(exc_type, KeyboardInterrupt):
                args.user_stopped = True
            if radar_check is not None:
                radar_check.close()
            if saver is not None:
                saver.remove()
                saver.flush()
                safe_progress(f"head inputs saved: {saver.frames} frames, {saver.bytes / 1e9:.2f} GB")
            prof.lap_start()   # what follows is the teardown phase (final drains, manifest fields, finalize)
            for tid_, c in caps.items():
                c["hooks"].remove()
                if tid_ in refm and not failed:
                    res = refm[tid_].finish(   # under the grad context the metric states were fed in (inference tensors)
                        context=lambda: torch.no_grad() if xflags.attrib else torch.inference_mode())
                    c["writer"].set_extra("reference_metrics", res)
                    c["writer"].add_note("reference metrics written to manifest.reference_metrics: sectors "
                                         f"{sorted(res['sectors'])}" + (f"; errors {sorted(res['errors'])}" if res.get("errors") else ""))
                if c["recorder"] is not None:
                    c["writer"].source["recorder"] = c["recorder"].finish()
                if c["tap"] is not None:
                    c["tap"].remove()
                    c["writer"].update_model(**patch_manifest_fields(pcfg, c["tap"], c["writer"].model, sensor_specs))
                ex = c["explain"]
                if ex is not None:
                    c["writer"].update_model(**ex.manifest_fields(c["writer"].model.get("capabilities", {})))
                    if "param_sha256_start" in c:
                        from .explain.attrib import param_sha256

                        end = param_sha256(c["hooks"].head)
                        same = end == c["param_sha256_start"]
                        c["writer"].add_note(f"explain parameter guard: sha256 start == end: {same} ({end[:16]})")
                        if not same:
                            safe_print("ERROR: head parameters changed during the explain capture", file=sys.stderr)
                c["writer"].update_model(camera_export=c["cameras"].manifest())
                if keep_points and sensor_specs:
                    c["writer"].update_model(sensors=[v for v in sensor_specs.values() if v])
                c["cameras"].finish_notes()
                if surround_on:
                    c["writer"].add_note(args.surround_stats.text())
                c["writer"].add_note(f"frames captured: {n_frames} in {time.time() - t0:.1f}s")
                if debug_holder is not None:
                    c["writer"].add_note(
                        f"radar debug fields (MI-T-01): {debug_holder.frames_with_fields} of {debug_holder.frames} frames "
                        "carried raw radar fields beyond the model's"
                        + ("" if debug_holder.frames_with_fields else " (the raw radar dict has none, or the names asked "
                           "for are not in it: run commands/18_scene_probe.sh); s0.radar.debug not written"))
                if timer.frames:
                    c["writer"].add_note(timer.summary_text())
                    with contextlib.suppress(OSError):
                        timer.write(Path(c["writer"].run_dir) / "_env" / "timing.json")
                cap_note = wall_cap_note(args)
                if cap_note:
                    c["writer"].add_note(cap_note)
                short_note = shortfall_note(args)   # lists the loader drops per recording; none = no extra note
                for extra_note in (idle_stop_note(args), idle_disabled_note(args) if short_note else None,
                                   stopped_note(args), short_note):
                    if extra_note:
                        c["writer"].add_note(extra_note)
                c["writer"].model["classes"] = cover_classes(c["writer"].model.get("classes") or [], max_gt_cls)
                with contextlib.suppress(Exception):   # best effort: a missing split SHA only hides "recompute this sequence"
                    tag_split_shas(c["writer"], split_map_dir(args))
                if pfilter is not None:   # the dropped counts of the whole run
                    c["writer"].source["radar_point_filter"] = pfilter.record()
                    c["writer"].add_note(f"radar point filter dropped {pfilter.dropped} of {pfilter.model_kept} radar points "
                                         f"the model would have used (share {pfilter.record()['dropped_share'] or 'n/a'}); rules: "
                                         f"{pfilter.record()['spec']}")
                c["writer"].finalize("failed" if failed else "finished")
            end_summary(args, exc_type)   # after the finalize: a dead log pipe cannot skip it
            prof.lap("teardown")
            prof.finish(failed)   # report + console summary after the teardown; notes go to stderr / the profile, not the bundle
        finally:
            drop_watch.detach()
            restore_handlers(old_handlers)
    if timer.frames:
        safe_progress(timer.summary_text())
    for tid, c in caps.items():
        safe_print(f"bundle written: {c['writer'].run_dir} (task {tid}, {n_frames} frames)")
    safe_print(f"env redirected: {sorted(env)}")
    safe_print("NEXT: run `py -I -B tools/integrity/integrity.py verify` against the reference checkout.")
    return 0


def _lidar_radar_sensors(kinds: dict) -> tuple[list[str], list[str]]:
    return ([k for k, v in kinds.items() if v == "lidar"], [k for k, v in kinds.items() if v == "radar"])


def patch_tensors(pcfg: Any, tap: Any, raw: dict, frame: dict, tensors: dict, model: dict, pindex: dict | None,
                  kinds: dict, sensor_specs: dict) -> dict:
    """Schema 1.4 ``p.*`` tensors of one frame and task (RECORDER_PATCHES_DESIGN.md §2)."""
    from .convert import tolist
    from .patches import select_slots
    from .patches.extract import build_patch_tensors

    thr = pcfg.score_thr if pcfg.score_thr is not None else float(model.get("score_threshold") or 0.3)
    prio = tensors.get("x.slots")
    slots = select_slots(frame.get("detections") or [], score_thr=thr, max_slots=pcfg.max_slots,
                         priority=tolist(prio[1]) if prio is not None else (), num_slots=raw.get("num_slots"))
    sp = [tolist(x) for x in raw.get("sample_point") or []]
    images, fmaps = tap.frame_inputs(frame.get("cameras") or [])
    br = model.get("bev_range") or {}
    bev = (br["x"][0], br["y"][0], br["z"][0], br["x"][1], br["y"][1], br["z"][1]) if br else None
    rr = model.get("radar_detection_range")   # recorded from the head (profiles.radar_range_from_detection_range)
    radar_bev = (rr[0][0], rr[1][0], bev[2], rr[0][1], rr[1][1], bev[5]) if rr and bev else bev
    ranges = {"lidar": tuple(raw.get("lidar_detection_range") or ()) or bev, "radar": radar_bev}
    lidar_ids, radar_ids = _lidar_radar_sensors(kinds)
    radar_fields = [f["name"] for f in sensor_specs[radar_ids[0]]["fields"]] if radar_ids else []
    pindex = pindex or {}
    return build_patch_tensors(pcfg, slots=slots, sample_points=sp, cameras=frame.get("cameras") or [],
                               feature_maps=model.get("feature_maps") or [], images=images, fmaps=fmaps,
                               det_ranges=ranges, lidar=[pindex[k] for k in lidar_ids if k in pindex],
                               radar=pindex.get(radar_ids[0]) if radar_ids else None, radar_fields=radar_fields)


def patch_manifest_fields(pcfg: Any, tap: Any, model: dict, sensor_specs: dict) -> dict:
    """``manifest.model`` additions of a patch capture (capabilities.feature_patches, patches)."""
    from .patches import bytes_per_frame

    kinds = {k: v["kind"] for k, v in sensor_specs.items() if v}
    lidar_ids, radar_ids = _lidar_radar_sensors(kinds)
    fields = [f["name"] for f in sensor_specs[radar_ids[0]]["fields"]] if radar_ids else []
    caps = dict(model.get("capabilities") or {})
    caps["feature_patches"] = True
    info = pcfg.manifest(radar_fields=fields, lidar_sensors=lidar_ids, radar_sensors=radar_ids,
                         rgb_conversion=tap.rgb_conversion, point_index=0)
    info["image_source"] = tap.image_source
    info["image_type"] = tap.image_type
    info["max_bytes_per_frame"] = bytes_per_frame(pcfg, int(model.get("num_layers") or 1),
                                                  len(model.get("cameras") or []),
                                                  len(model.get("feature_maps") or []), len(fields))
    return {"capabilities": caps, "patches": info}


def model_fields(config: Any, args: argparse.Namespace, task_id: str, task: Any, hooks: Any, raw: dict,
                 notes: list[dict]) -> dict:
    """manifest.model for one task: architecture from the instantiated head + the first frame (schema 1.1)."""
    from .convert import classes_from_mapping
    from .profiles import (
        fov_ranges_from_task_config,
        fov_sector_cameras,
        label_stream_from_streams,
        model_info_from_params,
        radar_range_from_detection_range,
        slot_groups,
    )

    tc = task_config(config, task_id)
    head = hooks.head
    radar_input = getattr(tc, "radar_data_id", None) is not None
    self_attn = bool(raw.get("attn_topk_idx"))
    try:
        info = model_info_from_params(head._params, radar_input=radar_input, runtime_num_slots=int(raw["num_slots"]),
                                      self_attention=self_attn)
    except ValueError as e:  # trust the runtime layout, say so
        info = model_info_from_params(head._params, radar_input=radar_input, self_attention=self_attn)
        info["slot_groups"] = slot_groups(int(raw.get("num_radar", 0)), int(raw["num_learned"]),
                                          int(raw["num_memory"]))
        info["capabilities"]["radar_queries"] = int(raw.get("num_radar", 0)) > 0
        print(f"WARNING ({task_id}): {e}; using the runtime slot layout", file=sys.stderr)
    # the hooks see what actually runs; prefer them over the configuration where both exist
    info["num_layers"] = hooks.num_layers
    info["capabilities"]["cross_attn_weights"] = hooks.cross_attn_weights
    info["capabilities"]["num_sampling_points"] = hooks.num_points
    info["capabilities"]["camera_heads"] = len(getattr(head, "_camera_heads", ()) or ()) > 0
    info["embed_dim"] = int(hooks.fusion_head._embed_dim)
    # schema 1.5 (optional, radar-aware): the reference's metric FOV sectors, the GT stream, the radar sampling range
    extra: dict = {}
    fov = fov_ranges_from_task_config(tc)
    if fov:
        extra["fov_metric_ranges_deg"] = fov
        sc = fov_sector_cameras(list(fov), [str(c.get("id")) for c in hooks.meta.cameras or [] if isinstance(c, dict)])
        if sc:   # explicit sector -> camera ids: the readers prefer it over matching the names (camera_fc1_0 vs fc1)
            extra["fov_sector_cameras"] = sc
    stream = label_stream_from_streams(getattr(getattr(config, "loomy_data_config", None), "input_stream_configs", None))
    if stream:
        extra["label_stream"] = stream
    rrange = radar_range_from_detection_range(
        tc.head_config.fusion_head_params.detection_range.as_tuple(), radar_input)
    if rrange:
        extra["radar_detection_range"] = rrange
    if getattr(hooks.meta, "radar_proposals", None):   # the radar heatmap proposals were captured (r.prop.*)
        extra["radar_proposals"] = dict(hooks.meta.radar_proposals)
    return {
        **info,
        **extra,
        "config_name": args.config_name,
        "task_id": task_id,
        "classes": classes_from_mapping(task._build_class_names_to_ids()),
        "bev_range": _bev_range(config, task_id),
        "cameras": hooks.meta.cameras,
        "feature_maps": hooks.meta.feature_maps,
        "notes": notes,
    }


def _bev_range(config: Any, task_id: str = "sparse_detection") -> dict:
    det = task_config(config, task_id).head_config.fusion_head_params.detection_range.as_tuple()
    return {"x": [float(det[0]), float(det[3])], "y": [float(det[1]), float(det[4])],
            "z": [float(det[2]), float(det[5])]}


if __name__ == "__main__":
    sys.exit(main())

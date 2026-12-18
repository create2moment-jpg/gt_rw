# gtdebug capture adapter

Runs **next to** a Loomy sparse-detection model on a Linux GPU machine and writes schema-1.1 debug bundles
(`schemas/README.md`) into `artifacts/runs/<run_id>/`. The model can be the GT config or any other config with a
`SparseDetectionHead`, such as `release_temporal_*` or `sparse_detection_*` (decision 0002). The bundles are then
copied to the workstation and opened with `backend/` + `frontend/`.

## Config-agnostic capture (decision 0002)

- **One bundle per sparse-detection task.**
  - The capture walks the instantiated model and finds every `SparseDetectionHead`
    (`hooks.find_sparse_heads`).
  - It maps each head to its task id through `TemporalMultiTaskModel.task_heads`, a ModuleDict keyed by
    `task.identifier()`, e.g. `sparse_detection`, `sparse_detection_camera_only`
    (`xtorch/nn/models/temporal_multi_task.py:48-53, 90-93`).
  - `--task ID` (repeatable) selects tasks; the default is all sparse tasks.
  - With more than one task, each bundle goes to `<out>__<task_id>` (run id `<run_id>__<task_id>`). The shared
    `_env/` (composed config, `hook_points__<task_id>.json`, cwd) stays in `<out>`.
  - All tasks are captured from the **same forward pass**.
- **Unsupported tasks:** every other head in `task_heads` (occupancy, lanes, ...) goes to
  `manifest.source.unsupported_tasks` as `[{task_id, reason}]` and is skipped.
- **Architecture comes from the model, not from constants** (`profiles.model_info_from_params` plus the hooks):
  - **Slot groups** in the model's slot order `[radar R | learned Q | memory TR]`:
    - Radar queries are prepended (`SD/fusion_head.py:842-844`) and memory tokens appended (`:1327-1332`).
    - Q = `fusion_head_params.num_queries`.
    - TR = `memory_num_tokens` if `temporal_mode`, else 0 (`:676`).
    - R = the runtime count, N − Q − TR, checked against `num_radar_queries` / `use_radar_queries` and the task
      having a radar input.
  - **Capabilities:**
    - `temporal_memory` / `memory_size` from TR.
    - `num_sampling_points` from `cross_attn_num_points`; `cross_attn_weights` from `cross_attn_compute_weights`
      (both read from the instantiated `_cross_attn` modules).
    - `radar_queries` from R > 0; `camera_heads` from `num_camera_heads` / `_camera_heads`.
    - `subclasses` from `predict_subclasses`.
    - `self_attention`: the top-K was captured (tracer active).
  - **Other fields:** layers, embed dim, classes, BEV range (the task's own detection range), cameras and feature maps.
  - `config_name`, `task_id` and `head_type: "sparse_fusion"` go into `manifest.model`; `task_id` also into
    `manifest.source`.
- **Notes are data** (`adapters/capture/profiles.toml`):
  - Profiles are keyed by fnmatch config-name patterns; the first match wins, and no match gives profile `default`
    with no notes.
  - The GT patterns carry F-10, F-12, F-13 and F-32.
  - The notes go to `manifest.model.notes`, and the profile name to `manifest.source.profile`.
  - Override the file with `--profiles path.toml`.
- **Rank rules (schema 1.1):** with P > 1 sampling points the per-point tensors keep the point axis at dim 2:
  - `q.layer.sample_point [L,N,P,3]`
  - `cam_uv [L,N,P,C,2]`
  - `cam_valid [L,N,P,C]`
  - `sensor_norm [L,N,P,M]`
  - `xattn_w [L,N,P,M]`

  With P = 1 they keep the 1.0 shapes.
- **Cross-attention weights:** when `compute_weights` is on, the features are weighted and summed, so the reducer
  is not called and there is no `sensor_norm` (`SD/deformable_cross_attention.py:603-605`). The hook reads the
  output of `_attention_predictor` instead (`[B, Lq, P*M, H]`, `:383-466, 640`). It averages over heads and
  decodes the index as k = p·M + m, the same point-major order as the features it multiplies (`:601-604, 645-649`).
- **Without temporal memory:** `memory_selected_slots` is `null`, and `q.track_id`/`q.num_misses` are not written.
- **`aux_detections`:** taken from the camera focal heads (`FocalHeadOutput`, `SD/camera_head.py:40-56`). These run
  in EVALUATION state (`SD/head.py:403`).
  - Per view, the top 10 cells with score ≥ 0.3 are kept, where score = sigmoid(max class logit) · sigmoid(centerness).
  - `box2d` = `[u_min, v_min, u_max, v_max]` pixels from the normalized (cx, cy, w, h).
  - `camera_id` = `<camera type>_<view>`.
  - `cls` is the focal head's class index (not mapped to `model.classes`).
  - These are for display only.
- **Geometry guard (F-33), per task:** each task's `fusion_bev_layout or bev_layout` (the layout its detection
  range is built from, `configs/model/sparse_detection_temporal/task_config.py:241, 376-383`) must equal
  `task_configs.<task>.head_config.fusion_head_params.detection_range` in xy.

**Two ways to run it** (`safety.resolve_layout()` picks the mode automatically):
- *Workspace mode*: from this workspace, as described below.
- *Integrated mode*: inside the GT project at `gt_workbench/gtdebug_capture/`, delivered by the
  `capture_adapter` integration patch (`integration_package/changesets/capture_adapter/`). Settings come from
  `gt_workbench/gtdebug.toml`. The project is protected from writes, and outputs go below an output root outside
  it. After changing this package, rebuild that patch.

The pure-stdlib parts (`safety`, `bundle_writer`, `geometry`, `convert`, and the helpers in
`run_capture` / `equivalence`) are unit-tested on any machine:

```
py -3.13 -I -B tests\capture\run_tests.py        # from the workspace root (Windows)
python3 -I -B tests/capture/run_tests.py         # from the workspace root (Linux)
```

`hooks.py`, `run_capture.main` and `equivalence.main` need torch and the model environment. They have **not been
run** (this PC has no torch); everything below the "GPU machine" line is written against the reference code but
unverified until V1-V3 pass there.

## Package layout

| File | Purpose | Needs torch |
|---|---|---|
| `gtdebug_capture/safety.py` | reference path from `config/reference_project.toml`, output/cwd guards, env redirection | no |
| `gtdebug_capture/bundle_writer.py` | manifest, frame JSON, `.bin` + `.idx.json` (8-byte aligned, u8/i32/f16/f32), PNG pass-through | no |
| `gtdebug_capture/geometry.py` | cylindrical projection mirroring the model, validity rule, yaw/size conversions | no |
| `gtdebug_capture/convert.py` | raw captures -> frame records and schema tensors (rank rules), aux detections; ego-pose accumulation | no |
| `gtdebug_capture/profiles.py` | capture profiles (notes by config pattern), slot groups / capabilities from head params, task selection, bundle naming, generic geometry guard | no |
| `profiles.toml` | notes per config-name pattern (GT findings) | - |
| `gtdebug_capture/hooks.py` | `CaptureHooks`: read-only forward hooks | yes (lazy) |
| `gtdebug_capture/run_capture.py` | CLI: build model like evaluate.py, temporal loop, write bundle | yes (lazy) |
| `gtdebug_capture/equivalence.py` | V1 (hooks on/off), V2 (shapes), V3 (projection vs grid_sample input); with `--level explain` also the explain replays and the loss-forward assignment check | yes (lazy) |
| `gtdebug_capture/explain/` | schema 1.3 explain capture (EXPLAIN_DESIGN §2): `scoring`, `matching`, `contrib`, `dn`, `attrib` (pure bookkeeping + lazy torch glue), `runtime` (hooks, per-frame finishing), `report` (bundle checks, stdlib) | glue only (lazy) |
| `EXPLAIN_VALIDATION.md` | GPU-machine checklist for the explain capture (E0-E7), the recorder / patches (R, P) and camera images (C) | - |
| `gtdebug_capture/recorder/` | schema 1.4 flight recorder: `__init__` (config, CLI, TOML), `triggers` (all triggers, config-agnostic), `core` (ring buffer, windows, in-order emission) | no |
| `gtdebug_capture/patches/` | schema 1.4 feature patches: `__init__` (config, CLI, specs, slot selection, size bound), `extract` (crops, fm / BEV / radar patches), `torch_glue` (image + native feature-map taps, YUV->RGB) | glue only (lazy) |
| `gtdebug_capture/egomotion.py` | ego pose / motion / relative pose from the batch `EgoMotionData`, consistency with the model's rel_odometry | no |
| `gtdebug_capture/cameras.py` | camera images + calibration from the batch `MultiViewFrameData` (ids, loader-adjusted intrinsics, downscale, YUV/RGB -> RGB8, JPEG/PNG, projection check); `--no-model` and model captures | glue only (lazy) |
| `gtdebug_capture/points.py` | point grid index, points-in-box counts (triggers, patches) | no |
| `gtdebug_capture/schema14.py` | schema 1.4 bundle checks (recorder, patches, ego, live files); part of `explain.report` | no |

## Setup on the GPU machine

1. Copy this workspace to the GPU machine (e.g. `~/GT_Research_Workspace`). The reference checkout stays where it
   is and is **read-only**. If its path differs from `config/reference_project.toml` (it will on Linux), export
   `GTDEBUG_REFERENCE_PATH=/path/to/reference` so all isolation checks use the local checkout.
2. Create a **workspace-owned** virtualenv with the reference's requirements, e.g.
   `python3.12 -m venv ~/GT_Research_Workspace/.venv && . .venv/bin/activate` and install the reference's
   dependency set (torch, pytorch-lightning 2.6.1, omegaconf, h5py, dm-tree, ... as listed by the reference's
   requirement files). **Do not** `pip install -e` the reference: an editable install writes `*.egg-info`/build
   files into the reference tree.
3. Make the reference packages importable read-only through `PYTHONPATH` (source dirs only):
   ```
   REF=/path/to/reference
   export PYTHONPATH=$REF/xtorch_usecases/src:$REF/xtorch/src:$REF/xtorch_common/src:$REF/xtorch_extensions/src:$REF/xcontract/src:$REF/xusecases/src:$REF/loomy/src:$REF/loomy_usecases/src:$REF/evil/src:~/GT_Research_Workspace/adapters/capture
   export PYTHONDONTWRITEBYTECODE=1
   ```
   These are all `*/src` dirs present in the reference. `xhelpers` (imported by `xtorch/inference/inference_module.py`)
   and the top-level `conversion` package (imported by the Loomy Browser only, not by this adapter) are **not** in the
   reference tree; they must come from the model environment's installed packages. Unresolved: where they live.
4. Copy the local Loomy test data into the workspace instead of reading it in place (recommended):
   `cp -r $REF/xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy ~/GT_Research_Workspace/artifacts/data/`
   Reading in place requires `--allow_data_read_from_reference`; it is untested whether the Loomy loader writes
   index caches next to the data.
5. `python -I -B tools/integrity/integrity.py verify` against the reference **before and after** every capture.

## Raw-recording source (`--source scene`, decision 0005)
`gtdebug_capture/scene_source.py` reads `.scene` recordings through the reference's sequence reader (lazy imports; one
`CassandraSceneDataModule` per scene, batch 1, one worker). `run_capture` dispatches to it in `build_config` and
`iterate_batches`; the manifest gets `source.data` (`schemas/README.md`) and `capture_version` 0.6.0. Flags:
`--source scene --scene <abs .scene|.yaml> [--scene_root --scene_start --scene_every_n --syscal --odometry_source
--radar_source --mock_calstorage --camera_timesync --camera_context --radar-debug-fields]`. `python -m
gtdebug_capture.scene_source --probe --scene <path>` lists what the reader finds (`commands/18_scene_probe.sh`). Tests use
stdlib fakes of the reference classes (`tests/capture/test_scene_source.py`, includes the bit-identity test of the debug
sidecar). Not yet run on a real recording; see `features/model_capture.md`.

## Commands

```
cd ~/GT_Research_Workspace
# DEFAULT SETUP = the online 1v5r trifocal config (1 camera + 5 radars, no lidar): no --config_name needed.
# 1v5r on remote Loomy data (Azure), standard level, first 20 frames of 2 sequences
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/trifocal.ckpt \
    --overrides loomy_data_config.use_local_dataset=False --split TEST --sequences 2 \
    --level standard --max_frames 20
# 1v5r on a mirrored split (commands/16_mirror_split.sh) or a raw recording (--scene, no Loomy: decision 0005)
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/trifocal.ckpt --data_root ~/mirror/<split> --level detailed
# explain level (radar 32 | learned 256 | memory 192 slot groups, contributions over FC1 + radar)
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/trifocal.ckpt --level explain --sequences 2 --max_frames 40
# the lidar GT config stays fully supported (offline lidar smoke test on the reference test data, F-58, GT explain):
# pass it explicitly
python -B -m gtdebug_capture.run_capture --config_name sparse_detection_temporal_ground_truth_loomy \
    --checkpoint /ckpts/gt.ckpt \
    --data_root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth_loomy --split TINY_VAL \
    --level standard --max_frames 20
# detailed level incl. self-attention top-8 (tracer activated with a no-op tag), deterministic kernels
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/trifocal.ckpt --level detailed \
    --sequences 2 --max_frames 30 --deterministic
# a release multitask config: both sparse heads, one forward pass
#   -> artifacts/runs/rel1__sparse_detection and artifacts/runs/rel1__sparse_detection_camera_only
python -B -m gtdebug_capture.run_capture --config_name release_temporal_loomy_trifocal --checkpoint /ckpts/rel.ckpt \
    --data_root ... --level detailed --max_frames 20 --run_id rel1
# only the camera-only head of that config (single bundle, no suffix)
python -B -m gtdebug_capture.run_capture --config_name release_temporal_loomy_trifocal --checkpoint /ckpts/rel.ckpt \
    --data_root ... --task sparse_detection_camera_only --level standard
# V1/V2/V3 report (writes artifacts/runs/equiv_<id>/equivalence_report.json, no bundle; first selected task)
python -B -m gtdebug_capture.equivalence --checkpoint /ckpts/gt.ckpt --data_root ... --level detailed \
    --frames 8 --deterministic --dump
# tracer on vs off across processes (the tracer is fixed at import time)
python -B -m gtdebug_capture.equivalence ... --attention off --dump --out artifacts/runs/eq_off
python -B -m gtdebug_capture.equivalence ... --attention hooks --dump --out artifacts/runs/eq_on
python -B -m gtdebug_capture.equivalence --compare artifacts/runs/eq_off/_env/v1_outputs.pt artifacts/runs/eq_on/_env/v1_outputs.pt
```

Main options: `--config_name` (default `sparse_detection_temporal_1v5r_loomy_trifocal`, the 1v5r trifocal setup;
`sparse_detection_temporal_1v5r_loomy` is the mono variant and `sparse_detection_temporal_ground_truth_loomy` the lidar
GT config; any registry name with a sparse-detection task), `--task` (repeatable, default all sparse tasks), `--profiles`, `--checkpoint`,
`--split` (xtorch `Usage` member; `TINY_VAL` = `tiny_test`), `--sequences` (names or a count), `--max_frames`
(per sequence, contiguous from the start so the temporal state is correct), `--max_total_frames`, `--level`,
`--out` (default `<workspace>/artifacts/runs/<run_id>`), `--device`, `--environment` (default `none`),
`--run_mode` (default `long`), `--overrides k=v ...`, `--attention auto|off|hooks|trace`,
`--allow-local-geometry`, `--allow-partial-checkpoint`.

## 1v5r specifics (schema 1.5, capture profile `online_1v5r`)

- **Manifest** (`manifest.model`, all optional, `schema_version` 1.5.0 when present; `schemas/README.md` "Schema 1.5"):
  `fov_metric_ranges_deg` (the reference's per-sector metrics, `fc1` and `radar-only` on 1v5r), `fov_sector_cameras` (which model camera ids belong to each sector: sector `fc1` is the camera `camera_fc1_0`), `label_stream` (the Loomy
  GT stream, read from the label loader of the config), `radar_detection_range` (the head detection range the radar
  features are sampled with, `SD/head.py:480-483`). A lidar GT config has no FOV sectors and no radar range, but it does write `label_stream`, so new GT bundles are also `1.5.0` (additive fields only; every reader accepts 1.1-1.5).
- **Profile notes** (`adapters/capture/profiles.toml`, name `online_1v5r`, pattern `*1v5r*`): F-10 (one camera: 69% of the
  azimuth only radar sees), F-61 (decode 256, memory 192), F-56 / F-57 (dropout guard, no dropout at B = 1), F-114, F-112
  (radar proposals parked at the origin), CF-R-9 (60 vs 55.8 deg), F-74. Every ID is checked against
  `docs/ground_truth/11_findings.md` / `docs/online_1v5r/02_configuration_reference.md` by `tests/capture/test_default_setup.py`.
- **Recorder trigger defaults per profile:** on `online_1v5r`, `unsupported_birth` counts RADAR points only
  (`sensors=radar`, `min_points=3`). **Provisional**: the value is the lidar GT one carried over, not calibrated on 1v5r;
  calibrate it on the A6000 run (backlog W37). Any `--trigger unsupported_birth:sensors=...` wins; GT keeps all sensors.
- **GT stays supported:** pass `--config_name sparse_detection_temporal_ground_truth_loomy`. The lidar-only checks
  (`check_lidar_nan`, F-58) always default to the GT config.

## Runtime check for F-58 (lidar `delta_t` NaN; lidar GT config only)

Finding F-58 (`docs/ground_truth/11_findings.md`) says the Loomy lidar loader sets `delta_t = NaN`, and that the PointPillars voxelizer then drops every point with any NaN channel. This check measures whether that actually happens. It needs the model environment, but **no checkpoint and no GPU**:

```bash
python -B -m gtdebug_capture.check_lidar_nan --data_root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth_loomy --frames 5
```

- **Data and loader:** the same config build and Loomy predict loader as `run_capture` (`--config_name`, `--split`, `--environment`, `--overrides` work the same way).
- **Reported for each frame:**
  - real (non-padded) lidar points
  - NaN count per feature channel (`[intensity, delta_t]`)
  - valid points and occupied pillars from the config's own `PointPillarsVoxelizer`, both as loaded and with NaN `delta_t` replaced by 0.0
- **Verdict:**

| Verdict | Exit code |
|---|---|
| `NOT_REPRODUCED` | 0 |
| `CONFIRMED` | 2 |
| `LIKELY` / `PARTIAL` | 3 |
| `INCONCLUSIVE` | 4 |

- **Report:** written to `artifacts/checks/f58_<timestamp>/report.json`.
- **Options:**
  - `--no_voxelizer`: data stage only.
  - `--lidar_id`: another lidar stream, default `REF_LIDAR`.

## How the model is run

- **Config**: `load_raw_config(MULTIMODAL_CONFIGS, PipelineStep.EVALUATE_TORCH, ...)` then the same override order
  as `load_config_with_overrides` (environment -> run mode -> dotlist), `to_object`, `finalize()`
  (`xtorch_common/config/config_manager.py:242-327`). Not calling `load_config_with_overrides` directly avoids its
  `sys.argv` parsing and its write of `outputs/composed_config.yaml` into the cwd; the composed config goes to
  `<run>/_env/composed_config.yaml`.
  - Environment: **none by default**. The GT `LocalRunOverrides`
    (`configs/model/sparse_detection_temporal_ground_truth/overrides/environment.py:100-137`) changes the BEV
    layout/loader/encoder layouts to 1 m, x[-32,96], y[-64,64] but not the head detection range (finding F-33);
    lidar sampling normalizes with the detection range (`head.py:520-523`, `deformable_cross_attention.py:346-359`).
    `--environment LOCAL` is refused unless `--allow-local-geometry`. `AZURE`/`KUBERNETES` can be chosen; for the GT
    registry only `KUBERNETES` has an override and it only rewrites a dataset path.
  - Run mode: `long` by default (the GT registry has overrides for SHORT and MEDIUM only,
    `overrides/registry.py:25-32`), so the geometry is that of real runs.
  - Local data: dotlist `loomy_data_config.use_local_dataset=True` (+ `local_dataset_basepath`/`name` when given),
    the same switches the owner's `tmp/scripts_collection/.../evaluate_locally.py` uses. Then
    `batch_size_val=1`, `num_workers_val=--num_workers`, `dataset_split=Usage[--split]`, torch backend only.
  - **Geometry guard** (per selected task): the run is refused when `task_configs.<task>.fusion_bev_layout or
    bev_layout` xy differs from that task's `head_config.fusion_head_params.detection_range` xy (override:
    `--allow-local-geometry`, recorded as a warning).
  - Environment, run mode, dotlist, dataset path, precision and the checkpoint key report are written to
    `manifest.source.notes`.
- **Module**: `MultiModalUseCaseInferenceModule(config, *trainable_tasks_and_dependencies(), dont_build_metrics=True)`
  (as `evaluate.py:53-56`), torch backend `MultiModalTorchTemporalBackend` (`modules/training.py:710-718`).
- **Weights**: `xtorch.training.checkpoint.load` + `filter_out_loss_fn` + `apply_state_dict`. Strict by default:
  any missing/unexpected key or shape/dtype mismatch aborts (`--allow-partial-checkpoint` loads anyway and records
  the report). The Loomy Browser loader silently ignores such mismatches; evaluate.py ignores missing/unexpected.
- **Loop** (what `Trainer.predict` does): `module.eval()`, `torch.inference_mode()`, autocast per
  `config.trainer.precision` (`bf16-mixed`, `release_temporal/model.py:1579`), `float32_matmul_precision` as the
  runner (`xtorch/training/runner.py:141-146`), the module's batch-transfer hooks, then `predict_step` (temporal reset
  on a new sequence, `xtorch/inference/temporal_inference_module.py:60-73`; state carried by the backend,
  `xtorch/inference/backend.py:203-219`).
- **Per-layer outputs (EVAL vs INFERENCE)**: `eval()` goes through `StatefulModule.train(False)`, which sets
  `_inference=False` (`xtorch/nn/module.py:51-55`), so the head is in `EVALUATION` state (checked at start-up) and
  returns `SparseDetectionHeadOutput` with all 4 layers (`head.py:635-666`). In `INFERENCE` state (ONNX/QNN path,
  `infer()`) only decoded boxes are returned. The capture calls the head's own `InferenceBoxDecoder` on the
  fusion-head output, which is exactly the INFERENCE-path call (`head.py:636`) and what metrics do
  (`metrics/access_functions.py:228`); detections are therefore the same top-256 without threshold (F-01).

## Hook points

All hooks are `register_forward_hook` (one `register_forward_pre_hook`), return `None`, `.detach()` and copy small
results to CPU per frame; the buffer is cleared every frame (`reset_frame`/`pop_frame`). Paths are relative to the
single `SparseDetectionHead` (`SD/head.py:121`); `SD/` = `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/`.
The resolved paths and classes of a run are written to `<run>/_env/hook_points.json`.

| Attribute path | Class | Source | Captures | Level |
|---|---|---|---|---|
| `_data_hook` | `MultiModalDataHook` | `SD/head.py:704-745` | relative ego pose (ego-pose chain), feature-map list/order; at `full` channel-L2-norm maps of camera/lidar backbone outputs (pre-embedding) | minimal / full |
| `_fusion_head` | `FusionHead` | `SD/fusion_head.py:879-1166` | `track_indices` [N]; per-layer score (sigmoid of max logit), cls (raw label id, offset reverted like `:258-259`), center, size = exp(log lwh), yaw = atan2(sin, cos) | minimal / standard |
| `_fusion_head._memory_manager` (kwargs) | `MemoryManager` | `SD/memory_manager.py:416-496` | `memory_selected_slots` recomputed as `topk(scores, 256)` (`:462-469`) from the forward kwargs and **verified** against the output memory reference points; `num_misses` after update; `max_track_id` | minimal |
| `_fusion_head._position_rescaler` | `PositionRescaler` | `SD/fusion_head.py:97-100, 991` | metric reference points [N,3] (same for all layers, F-13) | standard |
| `_fusion_head._transformer_decoder` | `TransformerDecoder` | `SD/transformer.py:271-320` | per-layer output embeddings (fp16), before `nan_to_num` (`fusion_head.py:1005-1006`) | full |
| `..._layers.{i}._hybrid_attn` | `MultiheadAttentionWithSkipConnection` | `SD/transformer.py:163-179` | head-averaged self-attention -> top-8 idx/weights | detailed (tracer active) |
| `..._layers.0._cross_attn` (kwargs) | `MultiModalAndLevelDeformableAttention` | `SD/deformable_cross_attention.py:553-614` | camera models actually used for sampling: R, t, fu, fv, u0, v0, image size; lidar detection range | minimal |
| `..._layers.{i}._cross_attn._position_predictor` | `PositionPredictor` | `SD/deformable_cross_attention.py:185-200` | 3D sampling point per query (P=1) | detailed |
| `..._layers.{i}._cross_attn._position_projector` | `PositionProjector` | `SD/deformable_cross_attention.py:307-361` | normalized grids per camera = `grid_sample` input (V3) | detailed |
| `..._layers.{i}._cross_attn._reducer` (pre-hook) | `ReduceConv1x1` | `SD/deformable_cross_attention.py:606-610` | L2 norm of each feature map's sampled 512-d vector (input layout `[B, P*M*C, 1, L]`, channel `p*M*C + m*C + c`) | detailed |
| `_decoder` (kwargs) | `InferenceBoxDecoder` | `SD/fusion_head.py:571-592` | decoded top-256; slot index recomputed with `_compute_scores_indices_labels_keep_slot` (`:126-178`) and verified against decoded centres | minimal |
| `..._layers.{i}._cross_attn._attention_predictor` | `AttentionPredictor` | `SD/deformable_cross_attention.py:383-466, 640` | head-averaged cross-attention weights `[Lq, (P,) M]` (only when `compute_weights`; replaces the reducer hook) | detailed |
| `_camera_heads.{k}` | `FocalHead` | `SD/head.py:403-419`, `SD/camera_head.py:40-56` | top-10 2D focal detections per view -> `aux_detections` (only with camera heads) | minimal |

With several sparse tasks there is one `CaptureHooks` per head; the paths are relative to that head and written to
`<out>/_env/hook_points__<task_id>.json`. The position predictor keeps all P points (`[Lq, P, 3]`), and the reducer
pre-hook keeps `[Lq, P, M]` when P > 1.

Self-attention weights are only returned when `need_weights=is_tracer_active()` is true (`SD/transformer.py:174`).
In eval mode the attention runs through `SlicedMultiheadAttention._forward_inference`
(`xtorch/nn/blocks/sliced_multihead_attention.py:393-476`) whether or not weights are requested; `need_weights`
only adds the stack/mean of the per-head matrices, so outputs should be unaffected (to be confirmed by the
cross-process V1 compare). `--attention hooks` (default at `detailed`/`full`) activates the tracer with
`INTROSPECTION_OUTPUT_DIR=<run>/introspection` and `INTROSPECTION_TAGS=+gtdebug_no_trace_calls`: no TRACE() call
matches, so nothing is written and the weights reach the hook. `--attention trace` uses
`+no_tags,tracking,attention` (keeps the untagged `frame_meta_data` delimiter) and the tracer writes
`<run>/introspection/process_<pid>_trace.h5`; `equivalence.attention_topk_from_trace` converts it into per-frame
head-averaged top-K for cross-checking. The tracer is configured at import time, so the env vars are set before any
`xtorch_usecases` import.

## Capture levels and size per frame

N = 1152 slots, L = 4, C = 5 cameras, M = 7 feature maps, K = 8, E = 512.

| Level | Adds | Tensor bytes / frame | Frame JSON |
|---|---|---|---|
| minimal | frame meta, ego pose, cameras, GT, top-256 detections, memory-selected slots | 0 | ~60-90 KB |
| standard | `q.slot_type/track_id/num_misses/ref_point`, `q.layer.score/cls/center/size/yaw` | ~176 KB | same |
| detailed | `q.layer.sample_point/cam_uv/cam_valid/sensor_norm/attn_topk_idx/attn_topk_w` | ~0.86 MB | same |
| full | `q.layer.embedding` (f16, 4.7 MB), `fm.<id>` u8 maps (<= 192x384 each, <= 0.5 MB total), `x.layer.grid_cam_norm` (extra, 0.18 MB) | ~6 MB | same |

1000 frames at `detailed` ~ 0.9 GB, at `full` ~ 6 GB. GPU/CPU memory is bounded: one frame is held at a time.

### Schema 1.4 (recorder, patches, live following)

- `--recorder`: frames are decided in order once no future trigger can reach them; the ring buffer holds at most
  `pre` frames and `--recorder-max-mb` (in-memory estimate; numpy `nbytes`, 32 B per python scalar). Background
  frames keep only the standard tensors (~176 KB). Disk per run ~ (window frames x level size) + (other frames x
  176 KB or 0).
- `--patches`: bound per frame in `manifest.model.patches.max_bytes_per_frame` (S x L x (C x (3R^2 + 17) + M x
  (r^2 + 11) + r^2 + 4KF + 4) + 4S bytes); point clouds are taken from the batch like `--no-model` (lidar
  stride-subsampled to `--max_lidar_points`).
- Live files: `progress.json` replaced per frame, `frames.jsonl` / `events.jsonl` appended; all other files are
  `.part` + rename (rename retried while a Windows reader holds the target).
- Ego motion: `EgoMotionData` from the batch (no manual input); `EgoPoseTracker` chaining of the model's
  rel_odometry stays the fallback.

## Safety measures

- Reference path from `config/reference_project.toml` (or `$GTDEBUG_REFERENCE_PATH` when the configured path does
  not exist on the machine); output dir must be inside the workspace, not inside/containing the reference, and not
  inside any `PYTHONPATH` entry; cwd must be outside the reference and is switched to `<run>/_env/cwd`.
- Before torch or reference imports: `sys.dont_write_bytecode = True`, `PYTHONDONTWRITEBYTECODE=1`,
  `PYTHONPYCACHEPREFIX`, `TMPDIR/TMP/TEMP`, `TORCH_HOME`, `HF_HOME`, `XDG_CACHE_HOME`, `MPLCONFIGDIR`,
  `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `NUMBA_CACHE_DIR`, `WANDB_DIR` (+ `WANDB_MODE=disabled`),
  `HYDRA_RUN_DIR`, `LIGHTNING_LOGS_DIR`, `INTROSPECTION_OUTPUT_DIR` all point into `<run>/_env/` or `<run>/introspection/`.
  `IOSettings` input/output folders point into `<run>/_env/`. No Lightning `Trainer` is created (no logger,
  checkpoint or callback directories).
- No monkeypatching; only forward (pre-)hooks returning `None`; hooks removed in `finally`.
- The bundle writer refuses forbidden roots and existing bundles; files are written atomically.
- Run `tools/integrity/integrity.py verify` before and after (the script prints a reminder; it does not run it).

## Known limitations and unresolved questions

1. **Nothing GPU-side has been executed.** Attribute paths, kwargs names and tensor layouts were read from the code;
   V1-V3 must pass before bundles are trusted.
2. **LOCAL geometry (F-33)**: captures made with `--environment LOCAL` or a bev_layout/detection-range mismatch show
   lidar sampling artefacts that do not exist in real runs; refused by default.
3. **Data path / Loomy caches**: whether the Loomy loader writes cache/index files next to the dataset was not
   verified; copy the data into the workspace (setup step 4).
4. **Memory selection** is not exposed by the reference; it is recomputed in the MemoryManager hook with the same
   `topk` call and verified per frame (`capture_checks.memory_selection_verified`). With score ties the recomputation
   could in principle pick different slots; the verification flags this.
5. **Detection slot index** is not returned by the decoder; recomputed with the decoder's own helper and verified
   (`capture_checks.detection_query_verified`).
6. **TV camera identity**: camera ids are `<InputDataId value>_<index>` in the model's order (CameraOrder:
   TV, FC1, SCF, RCW; per-type index as in the backbone output). Which TV index is front/rear/left/right was not
   resolved from the code. Feature-map ids are `<camera_id>_s<stride>` and `lidar_s<stride>` (lidar order = non-None
   `MultiStrideFeatures` fields, `head.py:515`).
7. **Feature-map norms (`fm.*`)** are computed on the backbone outputs as seen by the head (64 channels, before the
   lidar 64->512 embedder and before the camera embedder applied after sampling). Not the 512-d maps that are sampled.
8. **Ego pose** is the chain of `relative_ego_poses` (curr_T_last) with the first frame of each sequence as world;
   the absolute `odometry.ego_poses` layout was not verified, so it is not used.
9. **GT**: taken from `batch[BOX_3D_RELEASE_TASK_ID]` without the metric BEV/camera filters; ignore boxes =
   masked-out boxes with non-zero size (`utils/bbox.py:356-357`); `manual` is a guess from `source_labels` (string
   contains "manual") and `None` when unavailable. GT velocity is not masked by `box_motion_mask`.
10. **Size order**: `FusionHeadOutput` documents `log(l), log(w), log(h)` (`fusion_head.py:285-286`) while the
    `PredictionHead` docstring says `log(w), log(l), log(h)` (`:1445`). The GT encoding is `log(l,w,h)`
    (`box3d.py:101-128`), so l,w,h is assumed.
11. **Yaw edge case**: per-layer yaw uses `atan2(sin, cos)`; the decoder's quaternion path differs only for an exactly
    zero (sin, cos) vector (gives +pi/2), see `geometry.yaw_from_model_orientation`.
12. **Attention keys**: top-K indices refer to the key sequence of the hybrid attention; in eval (no DN, 1 memory
    frame) that is exactly the 1152 slots. Training-mode/DN captures are not supported.
13. **Precision**: the loop reproduces Lightning's autocast from `config.trainer.precision`; captured floats are
    converted to f32 (bf16 values under autocast are stored as f32).
14. **Track death**: the tracker kills a track when `num_misses > 4`, i.e. on the 5th consecutive low-score frame;
    `q.num_misses` is the post-update counter, so 5 means the track died this frame. Eviction from the top-256
    memory (F-32) is a second, implicit death mechanism visible through `memory_selected_slots`.
15. `--sequences N` only stops early once all N sequences are complete; otherwise the loader is read to the end.
16. Batch size must be 1 (enforced).
17. Camera images + calibration (`cameras.py`, `--images`) are tested with fakes only; first GPU run: `EXPLAIN_VALIDATION.md` C.
18. **Config-agnostic parts are unverified on a GPU as well.** Multi-task discovery, the radar count, P > 1 hooks,
    `_attention_predictor` weights and the camera focal-head decoding are written against the code only.
19. **Release configs as built today** use `cross_attn_compute_weights=False` and P = 1
    (`configs/model/sparse_detection_temporal/task_config.py:338`). Their bundles therefore carry `sensor_norm`,
    not `xattn_w`. The P > 1 / weights paths are exercised by the synthetic `release` profile and the unit tests
    only.
20. **With `compute_weights` on** there is no `sensor_norm`, because the reducer is skipped. Per-sensor norms of the
    weighted path would need hooks on the embedders, which are shared across layers; not done.
21. **V3** (grid vs projection) is only checked for P = 1.
22. **Focal-head score** = sigmoid(max class) · sigmoid(centerness) is an approximation chosen here. The reference's
    own 2D decoding was not traced. The focal class ids are not mapped to the 3D class list. The radar auxiliary head
    (`_radar_head`) is not exported to `aux_detections` (limitation).
23. **Radar slot count:** taken from the runtime N − Q − TR. A config with dynamic radar query counts would change N
    per frame; this is not supported (the schema has a fixed N per run).

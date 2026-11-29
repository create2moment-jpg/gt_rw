# gtdebug capture adapter

Runs **next to** the reference GT model on a Linux GPU machine and writes schema-v1 debug bundles
(`schemas/README.md`) into `artifacts/runs/<run_id>/`. The bundles are then copied to the workstation and
opened with `backend/` + `frontend/`.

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
| `gtdebug_capture/convert.py` | raw captures -> frame records and schema tensors; ego-pose accumulation | no |
| `gtdebug_capture/hooks.py` | `CaptureHooks`: read-only forward hooks | yes (lazy) |
| `gtdebug_capture/run_capture.py` | CLI: build model like evaluate.py, temporal loop, write bundle | yes (lazy) |
| `gtdebug_capture/equivalence.py` | V1 (hooks on/off), V2 (shapes), V3 (projection vs grid_sample input) | yes (lazy) |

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

## Commands

```
cd ~/GT_Research_Workspace
# bundle, standard level, first 20 frames of every tiny_test sequence
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/gt.ckpt \
    --data_root ~/GT_Research_Workspace/artifacts/data/dyo_ground_truth_loomy --split TINY_VAL \
    --level standard --max_frames 20
# detailed level incl. self-attention top-8 (tracer activated with a no-op tag), deterministic kernels
python -B -m gtdebug_capture.run_capture --checkpoint /ckpts/gt.ckpt --data_root ... --level detailed \
    --sequences 2 --max_frames 30 --deterministic
# V1/V2/V3 report (writes artifacts/runs/equiv_<id>/equivalence_report.json, no bundle)
python -B -m gtdebug_capture.equivalence --checkpoint /ckpts/gt.ckpt --data_root ... --level detailed \
    --frames 8 --deterministic --dump
# tracer on vs off across processes (the tracer is fixed at import time)
python -B -m gtdebug_capture.equivalence ... --attention off --dump --out artifacts/runs/eq_off
python -B -m gtdebug_capture.equivalence ... --attention hooks --dump --out artifacts/runs/eq_on
python -B -m gtdebug_capture.equivalence --compare artifacts/runs/eq_off/_env/v1_outputs.pt artifacts/runs/eq_on/_env/v1_outputs.pt
```

Main options: `--config_name` (default `sparse_detection_temporal_ground_truth_loomy`), `--checkpoint`,
`--split` (xtorch `Usage` member; `TINY_VAL` = `tiny_test`), `--sequences` (names or a count), `--max_frames`
(per sequence, contiguous from the start so the temporal state is correct), `--max_total_frames`, `--level`,
`--out` (default `<workspace>/artifacts/runs/<run_id>`), `--device`, `--environment` (default `none`),
`--run_mode` (default `long`), `--overrides k=v ...`, `--attention auto|off|hooks|trace`,
`--allow-local-geometry`, `--allow-partial-checkpoint`.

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
  - **Geometry guard**: the run is refused when `task_configs.sparse_detection.bev_layout` xy differs from
    `head_config.fusion_head_params.detection_range` xy (override: `--allow-local-geometry`, recorded as a warning).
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
17. PNG camera images are not exported by `run_capture` yet (the writer supports pass-through).

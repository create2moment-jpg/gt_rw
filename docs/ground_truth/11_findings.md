# Findings register

Code-grounded issues found during discovery. Paths: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `RT/` = `MM/configs/model/release_temporal/model.py`.

**Status**
- **Confirmed**: hand-verified at the cited lines in this workspace session.
- **Reported**: found by a discovery agent; not yet hand-verified.
- **Hypothesis**: the mechanism is confirmed, but the effect on quality needs an experiment.

**Category**: BUG (code contradicts evident intent), CFG (configuration issue), ARCH (architectural limitation), DOC (stale or misleading docs), PERF.

Nothing here has been changed in the reference. Fixes are proposals (see `docs/decisions/`).

## Summary

| ID | Cat | Title | Status | Impact (hypothesis) |
|---|---|---|---|---|
| F-01 | CFG | Head decodes top-256 although task sets `max_num_detections=300` | Confirmed | Recall ceiling in crowded scenes; torch savers vs ONNX disagree |
| F-02 | BUG | `dn_class_average_factor=0.22` never passed to `FusionHeadLoss` | Confirmed | DN cls loss ~4.5x weaker than intended |
| F-04 | CFG | LR warmup sized from release epoch length, frozen before GT changes it | Confirmed | Warmup ~6% of one GT epoch instead of 15% |
| F-10 | ARCH | Out-of-view camera samples contribute `ReLU6(calib_embed)` instead of 0 | Confirmed mechanism | Constant per-camera bias; visibility not explicit; possible FP source |
| F-11 | ARCH | TV deformed-cylinder cameras projected as plain cylinders | Reported | Systematic sampling offset for TV views |
| F-12 | ARCH | One sampling point per query, unweighted sum over sensors | Confirmed | Weak localisation for large/near objects; no sensor reliability weighting |
| F-13 | ARCH | No iterative reference refinement; all layers sample at the learned initial point | Confirmed | Sampling never moves toward the object; ±10 m delta clip |
| F-21 | CFG | Focal params differ between matching (α .25, γ 2) and loss (α .4, γ 1) | Confirmed | Matching/loss objectives misaligned |
| F-30 | CFG | ~66% of DN queries are negatives (per-axis threshold incl. z) | Confirmed | DN mostly trains rejection, little positive refinement |
| F-32 | ARCH | Active tracks evicted when leaving top-256 memory (`prioritise_tracks=False`) | Confirmed mechanism | Track fragmentation and ID switches in dense scenes |
| F-05 | CFG | `data_config.sequence_length`, `sampling_step_size` are dead for Loomy | Reported | Misleading; no runtime effect |
| F-06 | CFG | Radar layout settings inconsistent (unused in default; LOCAL override drops ×4) | Reported | Only affects 5v5r1l/local runs |
| F-07 | CFG | Redundant or contradictory settings (temporal flags, val limits, csv logging, background_id) | Reported | Maintainability |
| F-08 | DOC | Misleading docstrings ("stride-4", "ONNX disabled", "depth configs", "not used") | Reported | Misleads readers |
| F-03 | CFG | Camera-head `use_jumbo_hungarian` ineffective (camera loss disabled) | Reported | None |
| F-14 | ARCH | Learned reference points unconstrained (no sigmoid/clamp) | Reported | Queries may drift out of range |
| F-15 | PERF | Dead modules/params (`_radar_feature_projector`, `_query_type_embed_radar`, `_alphas`, radar embedder) | Reported | DDP unused-param risk, memory |
| F-16 | BUG (latent) | Weight/feature layout mismatch if `compute_weights=True` and P>1 | Reported | Breaks if someone enables weighted attention |
| F-17 | PERF | Unused UNet strides; 64->512 conv on full stride-4 lidar map; camera GT built though unused; per-subloss `.item()`; CUDA sync in matcher | Reported | Throughput |
| F-18 | ARCH | FFN BatchNorm over DN + padded tokens; NaN rows hidden by `nan_to_num` | Reported | Train/inference statistic mismatch |
| F-20 | ARCH | `memory_num_frames=1` forced by ONNX | Reported | Temporal context = previous frame only |
| F-22 | BUG (latent) | Enabling quality/token-halting losses KeyErrors in UW loss | Reported | Blocks experiments |
| F-23 | BUG | DN loss ignores `batch_mask` and `sample_weights` | Reported | Invalid frames still give DN loss |
| F-24 | BUG (minor) | Ignore mask uses zero-padded ignore boxes | Reported | Preds near origin may be ignored |
| F-25 | BUG | `gt_filter` centre match uses `abs(sum(diff))`, `.item()` on multi-match | Reported | Wrong/missed ghost filtering |
| F-26 | BUG | In-place mutation of shared GT tensors; training ghost filter applied at eval | Reported | Eval GT differs from raw GT |
| F-27 | CFG | Weight decay on log-sigmas, norms, biases | Reported | UW weights pulled toward 1 |
| F-28 | CFG | `backprop_for_n_states` has no effect (memory detached) | Reported | No temporal gradient |
| F-29 | ARCH | First-frame rule `max_track_id == -1`; cost bias on all memory slots incl. empty | Reported | Matching bias semantics unclear |
| F-31 | BUG | Finetune checkpoint precedence; `str(None)` before assert | Reported | Wrong checkpoint loaded silently |
| F-33 | CFG | LOCAL override changes lidar/radar layouts but not head `detection_range` / metric configs, so local runs sample at wrong positions (`02_configuration_reference.md` §3) | Reported | **Local debugging runs are not representative** |
| F-34 | CFG | KUBERNETES path-rewrite regex does not match the default GT dataset URL | Reported | Reads from blob or fails |
| F-35 | - | (unused ID) | - | - |
| F-36 | CFG | Post-UW normalisation cancels most of `uw_fusion_head_loss_weight=1.5` | Reported | Intended layer-count compensation absent |
| F-37 | PERF | Lightweight variant keeps jumbo Hungarian although 640 < 1024 | Reported | 10-15% matcher slowdown |
| F-38 | CFG | `optimizer_epsilon` ignored on the AdamW path | Reported | CLI override no effect |
| F-39 | CFG | `visualization_score_threshold` unused (image writer off) | Reported | None |
| F-40 | PERF | Decoder activation checkpointing always on, also on H200 | Reported | Speed |
| F-41 | CFG | Local `train_epoch_length` from release frame count | Reported | Local long runs only |
| F-42 | CFG | Finetune `perform_online_eval=False` not step-gated | Reported | May affect evaluate steps |
| F-43 | CFG | `DYO_OFFLINE_CHECK_VAL_EVERY_N_EPOCH` unused constant | Reported | None |
| F-44 | CFG | `image_logging_frequency` not consumed by sparse detection callbacks (note 04; `02` lists generic consumers) | Reported | None |
| F-45 | BUG (minor) | `TrackIdManager` mutates `max_track_id` in place despite `in_place=False` (`03_module_reference.md`) | Reported | State aliasing in replay/debugging |
| F-46 | ARCH | Memory queries receive no query-type embedding (learned queries do) (`03_module_reference.md`) | Reported | Self-attention must infer slot type from content |
| F-47 | ARCH | Velocity compensation uses a 3x2 pose block, also shifting predicted z (`03_module_reference.md`) | Reported | Small z drift of propagated queries |
| F-48 | PERF | ~1.84 M frozen `ReduceConv1x1` weights per layer; folded FFN weights (`03_module_reference.md`) | Reported | Memory only |
| F-49 | BUG | Negative DN queries still receive motion L1 loss toward the source GT's motion (`06_training_and_losses.md`; `SD/fusion_head_loss.py:817-822,1187-1189`) | Reported (code confirmed by agent) | Wrong motion supervision on 66% of DN queries |
| F-50 | ARCH | Decoder layers activation-checkpointed; FFN BatchNorm running stats may update twice per step (`SD/transformer.py:223-227`) | Reported (double update unverified) | BN statistics bias |
| F-51 | DOC | Introspection docstring claims per-process subfolder; code writes `process_<pid>_trace.h5` (`12` §5) | Reported | Tooling confusion |
| F-52 | DEBUG | Tag filter `+tracking,attention` drops the untagged `frame_meta_data` delimiter; use `+no_tags,tracking,attention` or `all` (`12` §5) | Reported | Traces without frame boundaries |
| F-53 | DEBUG | Loomy Browser loads checkpoints tolerating name/shape mismatches without failing (`12`) | Reported | Wrong checkpoint looks like a weak model |
| F-54 | EVAL | Detection metric, tracking metric and evil use different matching distances (`12` §3.3) | Reported | TP/FP labels depend on the tool |
| F-55 | EVAL | No persisted artifact carries per-detection TP/FP or the query slot (`12` §4) | Reported | Motivates the workbench |
| F-56 | BUG | Radar-dropout guard `radar_dropout.all()` (`SD/head.py:446`) can never be true for batch ≥ 2, because `ModalityDropout` always keeps the minimum-draw sample (`SD/head.py:930`). The radar head runs on zeroed radar features for dropped samples, and its proposals enter the query pool; the code comment (`:443-445`) says this pollutes training. Affects configs with radar head + radar queries (1v5r), not default GT | **Confirmed** (found independently by two design-study agents; hand-verified) | Polluted radar queries in 1v5r training |
| F-57 | BUG | At batch size 1, modality dropout never drops: the only sample is the minimum and is excluded (`SD/head.py:930`) | **Confirmed** | No dropout regularisation at B=1 (e.g. small-GPU or debug runs) |
| F-58 | BUG (**critical if confirmed**) | **Loomy lidar `delta_t` is all NaN, which can invalidate every lidar point.** See the details below the table | **Statically traced end-to-end; runtime confirmation pending (top priority)** | Lidar contributes nothing to GT if it holds |
| F-59 | BUG | Radar loader keeps only the first 100k points; a test PCD has 115,188 (`docs/sensors/radar.md`) | Reported | Silent radar truncation |
| F-60 | CFG | Most radar fields present in the data are never loaded (SNR, quality flags, raw radial velocity, ambiguity); `RADAR_FEATURES_TO_LOAD` = radial_velocity_over_ground, rcs, delta_t, device_role, device_model (`xtorch_common/.../alliance/definitions.py:62-67`) | Reported | Unused radar information (1v5r) |

**F-58 details.** The chain:

1. **Loader:** the Loomy branch of `AllianceLidarPointCloudLoader._load` builds the features as `[intensity, NaN]`, i.e. `delta_t = NaN` for every point (`xtorch_common/src/xtorch_common/datasets/alliance/loader/lidar.py:234-235`). The tfrecord branch deliberately uses `0.0` "for the cases where delta_t is missing" (`:197`).
2. **Loomy config:** REF_LIDAR uses this loader with `load_from_loomy=True` (`xtorch_common/src/xtorch_common/datasets/loomy/config/input.py:475-482`).
3. **Encoder:** `LidarBevEncoder` concatenates xyz with both features (`MM/components/multimodal_encoder.py:518-522`). `LidarEncoder` passes them to `xtorch` `PointPillarsVoxelizer` (`MM/components/lidar/lidar_encoder.py:20,134-143`).
4. **Voxeliser:** it concatenates `[x, y, z, intensity, delta_t]` (`xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py:355`). It marks a point invalid if any channel is NaN (`:131`), so the point is not counted in any pillar, and it zeroes the features of invalid points (`:359-372`).
5. **No sanitising:** no `nan_to_num`/`fillna` in the dataset, augmenter, module or lidar code paths (grep).

**Consequence if confirmed:** every Loomy lidar point is invalid, so the lidar BEV input is empty in training and evaluation of the default GT config.

**Confirm in about a minute on the model machine:**
- `torch.isnan(batch[REF_LIDAR].point_features[..., 1]).float().mean()`, or
- the number of valid points or occupied pillars at the voxeliser.

The planned sensor explorer (S0/S1 statistics) would show it directly.

**Counter-evidence to check:** a well-performing lidar-only GT run would imply something fills `delta_t` that this trace missed.

**Owner context (2026-11-29):** `delta_t` is not intended as a feature for DYO GT yet, which is why it is NaN; radar does use it.

**Follow-up check:** intent and code path differ.
- **GT voxeliser:** GT selects `LidarVoxelizerType.PointPillarsVoxelizer` (`GT/model.py:410`). `UnetLidarEncoderParams.voxelizer_params` builds `PointPillarsVoxelizerParams(volume, feature_map_size_xy)` with defaults (`MM/components/lidar/definitions.py:116-120`).
- **Default:** `num_of_input_features_for_voxelizer = 5  # x,y,z,intensity,delta_t`, and 10 internal features including `delta_t` (`xtorch/src/xtorch/nn/encoders/voxelizers/definitions.py:183-184`).
- **Pixor, not PointPillars:** the comment "delta t is there but not used in voxelizer" belongs to the **Pixor** params (`:159`, default 4).
- **PointPillars forward:** it asserts 2 feature channels, concatenates `delta_t` (`pointpillars_voxelizer.py:342-355`) and invalidates any point with a NaN in any channel (`:131,359`).

So "not used" does not hold for this path: the NaN `delta_t` reaches the validity check. **Status unchanged (runtime confirmation pending), but the static case is stronger.**

**Fix options if confirmed (proposal, needs approval):**
1. **Loader:** fill missing `delta_t` with `0.0`, as the tfrecord path already does (`lidar.py:197`).
2. **Voxeliser:** compute the validity mask on xyz (+ intensity) only.
3. **Config:** set `num_of_input_features_for_voxelizer=4` and drop the `delta_t` column before the voxeliser.

Option 1 is the smallest and matches existing behaviour.

**Runtime check script (2026-11-29):** `python -B -m gtdebug_capture.check_lidar_nan --data_root <dataset copy> --frames 5` on the model machine (see `adapters/capture/README.md`, "Runtime check for F-58"). It needs no checkpoint and no GPU, prints `CONFIRMED` / `NOT_REPRODUCED` / `PARTIAL` / `LIKELY` / `INCONCLUSIVE`, and writes `artifacts/checks/f58_*/report.json`. Update this entry with its result.

Prior owner work (`docs/research/discovery/05_prior_owner_work.md`): large vehicles predicted ~1.1 m too long on hand-picked tracks (possibly a release model, no root cause); owner's newer GT work is a 1V5R radar variant on an unmerged branch; the GT combined metric is detection-only.

Notes from `04`/`07` (not findings): the 256 decoded boxes are exactly the 256 tokens selected into memory (same top-k), so "born but not kept" only arises in the 300-box saver path; tracks scoring in [0.25, 0.35) coast without accumulating misses; track death happens at `num_misses > 4` (5th low-score frame).

ID ranges: F-01..F-32 discovery notes; F-33..F-43 assigned in `02_configuration_reference.md` §3 (authoritative detail there); F-44 onward assigned here. New docs must take the next free ID from this table.

## Details (confirmed)

### F-01: top-256 vs 300 detections
- `GT/model.py:225` sets `config.task_configs.sparse_detection.max_num_detections = 300`.
- `SD/head.py:208-209`: `InferenceBoxDecoder(max_num_detections=params.max_detections, ...)`, where `params` is the head config; `TC/:454` sets `max_detections=256`, never overridden for GT.
- Effect: torch inference-mode and ONNX outputs hold at most 256 boxes; savers that re-decode raw outputs use 300 (`SD/task.py:732,952`). The two eval paths can differ.
- Test: count frames with ≥ 256 GT objects in range; compare recall with K=256 vs 300 on the same raw outputs (debugger can re-decode).

### F-02: DN class normalisation not applied
- Intended: `TC/:499` `dn_class_average_factor=0.22`.
- Construction `SD/task.py:621-637` passes 15 arguments, not `dn_class_average_factor`; the constructor default is 1.0 (`SD/fusion_head_loss.py:191,246`), used at `:1190`.
- Effect: DN classification loss = ΣFL / (1.0·M) instead of / (0.22·M), so about 4.5x smaller than configured (before uncertainty weighting, which partly re-scales per subloss).
- Fix proposal: forward the field (one line). Needs retraining to measure.

### F-04: warmup frozen from release schedule
- `RT/:1600,1605`: `total_iters=int(0.15 * trainer_config.train_epoch_length)` and the same milestone, evaluated when the release config is built (release epoch length ≈ 650k/(16·W)).
- GT later sets `config.trainer.train_epoch_length` (`GT/model.py:378`) but never rebuilds `lr_scheduler_config`, so the integers stay.
- Effect (inference): warmup ≈ 0.15·650k/16 ≈ 6.1k steps per worker vs a GT epoch of 600k/6 = 100k steps per worker, so ≈ 6% of one epoch (≈ 0.8% of 8 epochs).

### F-10: camera out-of-view leak
- `SD/deformable_cross_attention.py:687-701`: `embedder(grid_sample(feature_map, positions, padding_mode="zeros"))`; invalid projections get u = 1.1 (outside the image, so zero sample) (`:268-292`, reported).
- `SD/head.py:790-791`: `CameraEmbedder` = `ReLU6(conv1x1(x) + calib_embed)`. For x = 0: `ReLU6(calib_embed)`, generally non-zero.
- Fixed-sum aggregation (`:606-610`) adds this vector for every camera that cannot see the query.
- Hypothesis: the decoder cannot distinguish "camera sees empty road" from "camera cannot see this point" except through the learned constant; may contribute to FPs/FNs at FOV borders. Test: per-camera visibility mask on sampled features (experiment variant), FP rate vs number of cameras seeing the box.

### F-12: single point, unweighted sum
- `TC/:338,431` `cross_attn_compute_weights=False`; num points default 1 (`SD/sparse_detection_parameters.py:55`, reported).
- `SD/deformable_cross_attention.py:603-610`: without weights, features go to a fixed `ReduceConv1x1` sum.
- Effect: each query sees one bilinear sample per feature map per layer. No learned per-sensor or per-level weighting.

### F-13: no iterative refinement
- `SD/fusion_head.py:1464-1468`: every layer's position = the same `reference_points` + clipped delta. The decoder is called with the same reference tensor for all layers (`:991,1001`, reported).
- Effect: sampling location in layer l does not use layer l−1's box. Common in DETR variants to refine (Deformable DETR "iterative bounding box refinement").

### F-21: matching vs loss focal parameters
- Matching: `focal_loss_cost(preds, target_ids, alpha=0.25, gamma=2.0)` defaults (`xtorch_extensions/src/xtorch_extensions/matching/hungarian_matcher.py:318`), passed without args (`SD/fusion_head_loss.py:252`).
- Loss: α = 0.4, γ = 1.0 (`SD/definitions.py:648-649`, passed at `SD/task.py:627-628`).

### F-30: DN negatives dominate
- `SD/denoising.py:291-304`: `unit_offsets ~ U[-1,1]^3`, background if `max_i |u_i| > 0.7`.
- P(positive) = 0.7³ = 0.343, so 65.7% of DN queries become negatives.
- Note: z noise is included; for flat objects the z offset scale is small in metres but counts equally in the threshold.

### F-32: implicit track death via memory eviction
- `SD/fusion_head.py:1226-1230`: only with `prioritise_tracks=True` are active-track scores boosted before top-k; GT uses False (`TC/:415`).
- `SD/memory_manager.py:462-463`: `topk(scores, k=256)` over all 1152 queries.
- Effect: an active track whose score drops below the 256th score is removed from memory and its ID is gone, even if it is within `miss_tolerance`. `TrackIdManager` death rules are then not the only death mechanism.
- Test: count track terminations where `num_misses ≤ 4` (eviction) vs `> 4` (explicit death); correlate with ID switches.

# Findings register

Code-grounded issues found during discovery. Paths: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `RT/` = `MM/configs/model/release_temporal/model.py`.
From F-61 onward also: `R1/` = `MM/configs/model/release_temporal_1v5r/model.py`, `S1/` = `MM/configs/model/sparse_detection_temporal_1v5r/model.py`, `QD/` = `MM/configs/model/sparse_detection_temporal/definitions.py`, `RFT/` = `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py`, `ADEF/` = `xtorch_common/src/xtorch_common/datasets/alliance/definitions.py`, `XT/` = `xtorch/src/xtorch/`, `PPV/` = `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py`, `RPV/` = `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`, `DLE/` = `MM/components/lidar/deep_lidar_encoder.py`.

**Status**
- **Confirmed**: hand-verified at the cited lines in this workspace session.
- **Reported**: found by a discovery agent; not yet hand-verified.
- **Hypothesis**: the mechanism is confirmed, but the effect on quality needs an experiment.
- **Rejected**: a candidate (or sub-claim) that does not hold; kept in the *Rejected candidates* table so it is not re-raised.

**Category**: BUG (code contradicts evident intent), CFG (configuration issue), ARCH (architectural limitation), DOC (stale or misleading docs), PERF, EVAL, QNN.

**Consumer** (F-61 onward): the Impact cell starts with `GT` (DYO ground-truth model), `1v5r` (online camera-radar model) or `both`.

Nothing here has been changed in the reference. Fixes are proposals (see `docs/decisions/`).

## Triage (2026-11-29)

Open issues ranked by expected impact. Ranking is a judgement on the mechanism; no issue below has a measured effect yet.

**Top 10 for DYO ground-truth quality**

1. **F-58**: Loomy lidar `delta_t = NaN` may invalidate every lidar point. If it holds, lidar contributes nothing; run the 1-minute runtime check first.
2. **F-94**: camera weight init is `None` unless an AzureML env var is set; the TV init uses ReLU6 while GT uses ReLU. GT cameras may train from scratch.
3. **F-02**: DN classification loss is about 4.5x weaker than configured (`dn_class_average_factor` never passed).
4. **F-32**: active tracks are evicted when they drop out of the top-256 memory. Causes fragmentation and ID switches in dense scenes. A fix must account for F-66.
5. **F-01**: the head decodes top-256 although the task asks for 300. Sets a recall ceiling in crowded scenes.
6. **F-10**: cameras that cannot see a query still add `ReLU6(calib_embed)`. Constant bias; possible FPs/FNs at FOV borders.
7. **F-13**: no iterative reference refinement; all layers sample at the initial point (±10 m clip).
8. **F-49**: negative DN queries get motion L1 toward the source GT's motion. Wrong motion supervision on about 66% of DN queries.
9. **F-04**: LR warmup is about 6% of one GT epoch instead of 15%.
10. **F-85**: the ignore-box radial tolerance is 15% of range, so at 192 m an ignore box silences unmatched predictions over a ±28.8 m radial window. This may hide far-range FPs from the loss.

**Top 5 for 1v5r**

1. **F-56**: the radar-dropout guard can never fire at B ≥ 2. Radar proposals from zeroed features enter the query pool.
2. **F-61**: 1v5r decodes 256 boxes but keeps only 192 in memory. Up to 64 boxes per frame are output once and never propagated, so their IDs flicker.
3. **F-62**: the radar auxiliary-head loss ignores radar dropout and `valid_frame`, so it trains on zeroed features against full BEV GT.
4. **F-64**: on radar dropout, out-of-camera-FOV GT is deleted (not ignored) for 11 steps while memory carries the tracks. Radar-only tracks become hard negatives.
5. **F-69**: the `fc1_mrr_crr` eval radar set omits `MRR_FRONT`. On Gen7 data the variant drops the front radar and masks GT accordingly.

## Summary

| ID | Cat | Title | Status | Impact (hypothesis) |
|---|---|---|---|---|
| F-01 | CFG | Head decodes top-256 although task sets `max_num_detections=300` | Confirmed | Recall ceiling in crowded scenes; torch savers vs ONNX disagree |
| F-02 | BUG | `dn_class_average_factor=0.22` never passed to `FusionHeadLoss` | Confirmed | DN cls loss ~4.5x weaker than intended |
| F-04 | CFG | LR warmup sized from release epoch length, frozen before GT changes it. Same pattern in S1 (1v5r SD-only): release 650k vs own 678,296 frames, about 4% (`RT/:1600-1605`; `MM/configs/model/sparse_detection_temporal/model.py:194-196`; training C8). R1 builds its own schedule (`R1/:502-518`), so not affected | Confirmed | Warmup ~6% of one GT epoch instead of 15%; S1 negligible |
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
| F-17 | PERF | Unused UNet strides; 64->512 conv on full stride-4 lidar map; camera GT built though unused; per-subloss `.item()`; CUDA sync in matcher. Extension (encoders #2, verified): `LidarEncoder` always builds the UNet decoder down to stride 2 (`backbone_strides = [2, 4, 8, 16, 32]`, `MM/components/lidar/lidar_encoder.py:77`; `MM/components/lidar/lidar_unet.py:106-125`) although GT samples only s4/s32; ~0.14 TMAC/sample at s2 (derived). Further host syncs: F-84 | Reported (stride-2 part Confirmed) | Throughput |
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
| F-56 | BUG | Radar-dropout guard `radar_dropout.all()` (`SD/head.py:446`) can never be true for batch ≥ 2, because `ModalityDropout` always keeps the minimum-draw sample (`SD/head.py:930`). The radar head runs on zeroed radar features for dropped samples, and its proposals enter the query pool; the code comment (`:443-445`) says this pollutes training. Affects configs with radar head + radar queries (1v5r), not default GT | **Confirmed** (found independently by three design studies: queries CF-1, fusion C-1, training C1; hand-verified again 2026-11-29). The loss side of the same case is F-62 | Polluted radar queries in 1v5r training |
| F-57 | BUG | At batch size 1, modality dropout never drops: the only sample is the minimum and is excluded (`SD/head.py:930`) (also fusion C-2) | **Confirmed** | No dropout regularisation at B=1 (e.g. small-GPU or debug runs) |
| F-58 | BUG (**critical if confirmed**) | **Loomy lidar `delta_t` is all NaN, which can invalidate every lidar point.** See the details below the table | **Hypothesis: likely benign for integer intensity (unsafe NaN->int cast, typically 0); delta_t value unverified; see details** | Lidar contributes nothing to GT if it holds |
| F-59 | BUG | Radar loader keeps only the first 100k points; a test PCD has 115,188 (`docs/sensors/radar.md`) | Reported | Silent radar truncation |
| F-60 | CFG | Most radar fields present in the data are never loaded (SNR, quality flags, raw radial velocity, ambiguity); `RADAR_FEATURES_TO_LOAD` = radial_velocity_over_ground, rcs, delta_t, device_role, device_model (`xtorch_common/.../alliance/definitions.py:62-67`) | Reported | Unused radar information (1v5r) |
| F-61 | CFG | 1v5r decodes top-256 (`TC/:454`) but memory keeps 192 tokens (`R1/:359`, `S1/:387`). The decoded set is not the memory set, so IDs born on decoded ranks 193-256 are output once and never propagated. In GT k = M = 256, so this does not occur (queries CF-2, training C9). See details | **Confirmed** | 1v5r: one-frame ID flicker and lost tracks in dense scenes; breaks the "decoded = memory" invariant used in `04`/`07` |
| F-62 | BUG | The radar auxiliary-head loss ignores radar dropout and `valid_frame`: `self._radar_head_loss(preds.radar_head_output, ground_truth.bev)` gets no mask (`SD/loss.py:146-152`). With F-56, dropped samples are trained to predict all BEV GT from zeroed features (1v5r CF-R-4, training C1 loss part). See details | **Confirmed** (impact unmeasured) | 1v5r: radar head learns a prior from empty input; noisier radar proposals |
| F-63 | ARCH | Radar analogue of F-10. Dropped radar is zeroed before `_radar_embedder` (`ConvBnAct2d`, so a zero map becomes a constant `ReLU6(BN(0))` map). The 1v5r post-sampling projector `Conv2d(64, 256)` has a bias (`SD/head.py:169-176,440-441,481-485`). So dropped radar adds a constant map, and zero (out-of-range) samples add the projector bias, not 0 (fusion C-3) | Hypothesis | 1v5r (and GT `_5v5r1l`): "no radar" is encoded as a learned constant; possible FP/FN bias in radar-dropout and out-of-range regions |
| F-64 | ARCH | On radar dropout, out-of-camera-FOV GT is **removed**, not turned into ignore boxes (`SD/head.py:795-826`, applied at `:561-566` and again in `SD/loss.py:86-94`). The dropout is held for 11 steps (`TC/:444`) while temporal memory carries the radar-supported tracks (training C2). See details | Hypothesis | 1v5r: tracks of radar-only objects become hard negatives during simulated outages |
| F-65 | CFG | `steady_dropout_iterations=11` (`TC/:444`) vs 10-frame training sequences (`RT/:983-988`). The dropout pattern is tied to the forward-call count and the batch slot (`SD/head.py:927-945`), so it switches mid-sequence and carries across sequence boundaries. Intent unknown (queries CF-6) | **Confirmed** | both: GT uses the same `ModalityDropout` with p=0.1 (default droppable = all active modalities, not overridden in `GT/model.py`); 1v5r drops radar only. Temporal context mixes dropped and undropped frames |
| F-66 | ARCH (latent) | With `prioritise_tracks=True`, memory uses `topk(boosted, sorted=False)` and passes `selection_indices`, which bypasses `reorder_topk` (`SD/memory_manager.py:462-469`; `SD/fusion_head.py:1226-1230`). The decoder's raw-score top-k then no longer equals the memory set (queries CF-3) | **Confirmed** (flag off today) | both: any F-32 fix via `prioritise_tracks` changes analysis assumptions (decoded = memory, slot stability) |
| F-67 | CFG | 1v5r analogue of F-01, with a larger gap. Task `max_num_detections=100` (`TC/:285`) drives the torch savers/publishers (`SD/task.py:309-310,732,952-975`); head `max_detections=256` drives ONNX/QNN and the detection metric. Correction to `12` §3.1: the detection metric re-decodes through `head.decoder` (256, `SD/metrics/access_functions.py:228`; `SD/head.py:208-213`), not the task-level value (1v5r CF-R-8, training C3) | **Confirmed** | 1v5r: published/saved boxes (≤100) differ from QNN and metric boxes (≤256) |
| F-68 | EVAL | Prediction FOV filtering uses `RadarDropoutInfo` only for torch `SparseDetectionHeadOutput`; the QNN/ONNX tuple path gets `dropout_info=None` (`SD/metrics/access_functions.py:71-76,111,232`). GT is masked in the loader (`RFT/:304-314`) (1v5r CF-R-3) | Hypothesis | 1v5r: under radar-subset eval variants, torch and QNN KPIs are not comparable (QNN can get extra FPs in unsensed sectors) |
| F-69 | BUG (eval) | `RADARS_IN_FC1_MRR_CRR` ("without both corner-front radars") lists LRR5/LRR front and rear and the rear corners but **not `MRR_FRONT`** (`RFT/:54-61`), while `FC1_MRR_CRF` and `FC1_MRR` include it (`:64-70,81-85`) (1v5r CF-R-1). See details | **Confirmed** (code; Gen7 ID semantics live in external `data_formats`) | 1v5r: on Gen7 data the `fc1_mrr_crr` eval drops front-radar points and masks GT to the wrong FOV set |
| F-70 | CFG (dead) | `fusion_head_params.radar_fov_transformation_parameter` is set by every eval variant (`R1/:986-992`) but read nowhere; its only definition is `SD/sparse_detection_parameters.py:231` (repo-wide grep) (1v5r CF-R-2) | **Confirmed** | 1v5r: none (misleading) |
| F-71 | CFG | `use_weighted_loss=True` adds a `fence_scenes` `LossWeightGroup` with `split_hashes=[]` (`S1/:221-228`). `get_sample_weight` matches nothing, so all weights are 1.0 and `compute_sample_weights` returns `None` (`MM/utils/sample_weights.py`): a no-op (1v5r CF-R-6, training C4) | **Confirmed** | 1v5r: the "weighted loss" option has no effect |
| F-72 | DOC/CFG | S1 trifocal issues (1v5r CF-R-7):<br>- The comment "Start from monofocal 1V5R config (not the 2-camera trifocal)" sits above a call to the trifocal builder (`S1/:281-282`).<br>- TV filtering is duplicated, with the tuple `(CAMERA_TV, CAMERA_TV)` (`S1/:205-219,384-386,406-413`).<br>- The trifocal getter accepts `**kwargs` but does not forward them (`S1/:266-282`).<br>- The `probabilities` dict is unused (`R1/:898-908`). | **Confirmed** | 1v5r: none known; misleading |
| F-73 | EVAL (minor) | Camera FOV constant `FOV_FC1` = ±60° for GT masking (`RFT/:129-131`) vs ±55.8° for sector metrics (`S1/:400-403`, `R1/:369-375`) (1v5r CF-R-9) | **Confirmed** | 1v5r: boxes at 55.8-60° fall between the "fc1" and "radar-only" conventions |
| F-74 | DOC/PERF | The `radar_head_grid_downsample_factor=2` comment says the head grid matches the radar encoder's native 2 m quarter-res map, "so the upsampler is an identity" (`TC/:289-295`). 1v5r feeds `RADAR_HALF_RES` (1 m, `R1/:345`, `S1/:238`), so the `nn.Upsample(size=...)` in `SD/bev_auxiliary_head.py:57-61` resizes about 2x down (1v5r CF-R-5) | **Confirmed** (code/shape; QNN op mapping unverified) | 1v5r: a Resize op that the comment says is absent; small latency |
| F-75 | QNN | `QUANT_OVERRIDES_CAMERA_FC1` omits the 16-bit `_cross_attn/_cam_embedder` regex present in `QUANT_OVERRIDES_CAMERA_FC1_TV` (`QD/:155-158,162-170`). The radar post-sampling projector (64→256, `SD/head.py:172-176`) has no explicit override (1v5r CF-R-10) | Reported (needs an exported graph) | 1v5r: possible 8-bit camera-embedder activations on QNN |
| F-76 | PERF | Hybrid self-attention mask materialised as a `[B·heads, P+N, P+N]` bool tensor via `repeat_interleave` (`SD/denoising.py:451-457`). GT worst case ≈ 640 MB per step (B=6, 8 heads, P≈2500 DN, N=1152; derived) (queries CF-4) | **Confirmed** (mechanism; peak by derivation) | GT mainly: peak memory; 1v5r smaller |
| F-77 | ARCH | Predicted acceleration and yaw rate are trained and exported (`SD/fusion_head.py:1468-1474`), but memory propagation is constant-velocity only (`:1550-1563`). Memory content is the raw last-layer embedding, not conditioned on ego motion or Δt (`:1322-1324`) (queries CF-5; see sensors H-1/I-04) | **Confirmed** (design observation) | both: propagated reference points lag for accelerating or turning objects |
| F-78 | DOC/ARCH (latent) | The quality-loss docstring says quality losses "only train the quality head" (`SD/fusion_head_loss.py:853-856`). `QualityHead` receives non-detached `output_queries` (`SD/fusion_head.py:1019`), so quality gradients reach the decoder (fusion C-4) | **Confirmed** (quality head off by default) | both: relevant only if the quality head is enabled |
| F-79 | CFG (latent) | Inconsistent defaults for the weighted cross-attention path. Layer params: `cross_attn_compute_weights=True`, `avoid_softmax=True` (`SD/sparse_detection_parameters.py:55-56,64`). Module defaults: `compute_weights=True`, `avoid_softmax=False`, `num_deformed_points=13`, `bias=1.0` (`SD/deformable_cross_attention.py:476-490`). Switching `compute_weights` swaps the fixed-sum reducer for the weighted path (`:603-610`). The claimed M·P scale factor is not re-derived here (fusion C-5; related F-16) | **Confirmed** (defaults); scale factor Reported | both: trap for anyone enabling weighted attention (F-12 fix) |
| F-80 | DOC | Docstring and comment drift:<br>- `PositionPredictor` says "single coordinates ... separate quantization ranges", but the code uses one `Linear(C, 3P)` (`SD/deformable_cross_attention.py:165-182`, fusion C-6).<br>- `PredictionHead` gives the size order (log w, log l, log h), but targets are (l, w, h) (`SD/fusion_head.py:1445`; `MM/utils/bbox.py:366-379`, fusion C-7).<br>- The radar window comment says [-0.6, -0.08], but the value is `[-0.6, 0.0]` (`ADEF/:70-79`, encoders #9).<br>- "BxNx4 (x,y,z,i)" and "feature is 9D", but the code uses 5 inputs and 10 features (`MM/components/lidar/lidar_encoder.py:121`; `PPV/:282`, encoders #15). | **Confirmed** | both: misleads readers; the size-order docstring can mislead debugging of l/w swaps |
| F-81 | PERF | 1v5r FFN width 2048 = 8x C (C = 256). The dataclass default `ffnn_intermediate_dims=2048` (`SD/sparse_detection_parameters.py:57`) is never adapted in `TC`/`R1`/`S1`; about 63% of decoder MACs (derived) (fusion C-8) | **Confirmed** (config); MAC share derived | 1v5r: latency budget spent on the FFN rather than on sampling points |
| F-82 | ARCH (latent) | Token halting saves no compute: halted tokens are only masked as keys, and their outputs are restored with `torch.where` after the FFN (`SD/transformer.py:150,204-207`; `XT/nn/blocks/skip_attention.py:153-165`) (fusion C-9) | **Confirmed** (feature off) | both: enabling it would not reduce latency |
| F-83 | CFG | R1 sparse-detection `loss_weight=42.0` (`R1/:349`) scales all SD gradients (and the UW regulariser). With `gradient_clip_val=1.0` over all params incl. log-sigmas (`R1/:471`), clipping is likely active most steps, so absolute task weights act only through relative gradient shares (training C5) | Hypothesis (needs grad-norm logs) | 1v5r: effective LR and SD/occupancy balance differ from what the weights suggest |
| F-84 | PERF | Host syncs per step beyond F-17 (training C6):<br>- `box_sizes=num_valid_per_frame.tolist()` (`SD/fusion_head_loss.py:335`).<br>- CPU `end_indices` in the matcher (`xtorch_extensions/src/xtorch_extensions/matching/hungarian_matcher.py:213-216`); may overlap F-17's "CUDA sync in matcher".<br>- A NaN guard that concatenates all gradients every step (`MM/modules/training.py:255-256`). | **Confirmed** | both: throughput |
| F-85 | CFG | Ignore-box radial tolerance `relative_r_ignore_tolerance=0.15` (default, not overridden; `SD/fusion_head_loss.py:192,604-607`). At 192 m an ignore box silences unmatched predictions within ±28.8 m radially (plus the 1 m transverse tolerance). The tolerance was designed for camera depth error but applies to the lidar GT model too (training C7). See details | Hypothesis | GT (also 1v5r): far-range FPs near ignore boxes are not penalised; the GT model may learn far-range FPs |
| F-86 | ARCH | The MAPE "attention" softmax runs over **channels**, not over the points of a pillar (`PPV/:367-368`, `dim=-1` on [B, N, C]; `MM/components/pointcloud/nn/encoders/efficient_pillar_scatter.py:353-354`, `dim=1` on [B, C, N, M]). The attention term is then scatter-**summed** over points on top of the max and halved (`PPV/:381-384`), so pillar features scale with point density (encoders #1) | Hypothesis | both (GT UNet lidar; 1v5r radar EPS): density-dependent features; may not match the FastPillars MAPE design |
| F-87 | BUG (latent) | `DeepLidarEncoder` `zero_out_intensity` on pre-voxelised input does `voxel_features_enc[..., INTENSITY] *= 0`. The last dim is `num_points_per_voxel * in_channels` (asserted in `MM/components/pointcloud/nn/encoders/deep_pointcloud_encoder.py:176`), so only one element (the first point slot) is zeroed (`DLE/:236-242`) (encoders #3) | **Confirmed** | GT DLE variant: intensity leaks on the export/pre-voxelised path. GT's DLE variant sets `zero_out_intensity=False` today (`GT/model.py:601-606`) |
| F-88 | ARCH | DLE keeps at most 80,000 pillars (`MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:63`), with points prioritised by intensity (`DLE/:187-195`) (encoders #4) | Reported (cap and sort key verified; truncation frequency needs occupancy statistics) | GT DLE variant: possible truncation of dense near range; low-reflectivity objects dropped first |
| F-89 | CFG | `DeepLidarEncoderParams` has no `use_activation_checkpointing`/`qat`; the checkpointing field exists only on `UnetLidarEncoderParams` (`MM/components/lidar/definitions.py:71-90,124-139`). `get_deep_lidar_encoder_config` is called without either (`MM/components/multimodal_encoder.py:480-489`) (encoders #5) | **Confirmed** | GT DLE variant: ignores the GPU memory policy (`GT/model.py:257-259`) |
| F-90 | CFG (dead) | `RadarEncoderParams.normalization_feature_statistics` and `resolution_scale` (`xtorch_common/src/xtorch_common/config/radar/definitions.py:49-52`) have no consumer (repo-wide grep); the encoder uses module constants (encoders #6) | **Confirmed** | both (1v5r; GT `_5v5r1l`): config edits silently have no effect |
| F-91 | BUG (minor) | Empty or all-NaN radar cloud: `numel()==0` takes the `else` branch, so the generation becomes 7, although the comment says "fall back to 0". Mixed generations also map to 7 (`RPV/:183-193`) (encoders #7) | **Confirmed** | both (radar configs): wrong latency rule for mixed fleets; harmless for empty clouds |
| F-92 | CFG | The online radar latency rule and the past-only window `[-0.6, 0]` (`RPV/:206-235`) also apply to the offline GT `_5v5r1l`. The rule drops points newer than -80 ms for Gen5 (`ADEF/:93-96`); the LUT is hard-coded (`RPV/:113`) with no offline override (encoders #8) | Hypothesis | GT (`_5v5r1l` only): the offline GT model discards the freshest and all future radar evidence |
| F-93 | CFG (latent) | Lidar `delta_t` normalisation range is ±0.1 s, unclamped, in the UNet path (`PPV/:26-31`) vs ±1.0 s in DLE (`MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:26-30`) (encoders #10) | **Confirmed** | GT: matters once `delta_t` is filled (F-58 fix or multi-sweep input); values then leave [-1, 1] in the UNet path |
| F-94 | CFG (env) | Camera weight init (`weight_init_fc1/tv_experiment_or_path`) is `None` unless `AZUREML_DATAREFERENCE_ingest_init` is set (`MM/configs/train.py:66-93`). The TV init is described as a ReLU6 model, while GT's camera backbones use `activation_function="relu"` (`GT/model.py:266-282`). The FC1 init is described as "bifocal" and loaded via pickle with `strict=True` (`MM/components/camera/vision_multiview_camera_backbone.py:245-252`) (encoders #11) | **Hypothesis (mechanism hand-verified 2026-11-29: both defaults are evaluated at import time from `os.environ.get("AZUREML_DATAREFERENCE_ingest_init")`, `train.py:76,90`; whether GT jobs set it is unknown)**. Check: the training log or the composed config's `weight_init_*` values, or print `MultiModalTrainingConfig().weight_init_tv_experiment_or_path` in the job environment | GT: cameras may train from scratch, or from weights trained with a different non-linearity |
| F-95 | ARCH (unused path) | The torchvision `ResNetEncoder` maps all 5 strides through one shared `conv_align_torchresnet_to_out`. It freezes BN affine params via `requires_grad=False`, but the running stats still update in train mode (`MM/components/camera/vision_multiview_camera_backbone.py:285-305,443-447`) (encoders #12) | **Confirmed** | both: none today (ResNet not selected); trap for backbone studies |
| F-96 | PERF | Activation checkpointing wraps only the YOLO backbone forward (`XT/nn/backbones/image/yolo_v4_tiny/yolo_v4_tiny.py:346-348`), not the BiFPN neck and output convs (encoders #13) | Reported (neck not traced) | GT: memory at large TV resolutions |
| F-97 | ARCH | Radar z is normalised over `3·[zmin, zmax]` (±15 m), with a TODO "seems to not fit well for z yet" (`RPV/:126-128`). Real radar z occupies a narrow band of [0, 1] (encoders #14; `docs/sensors/radar.md` §0.2) | **Confirmed** | both (radar configs): compressed z dynamic range |

**F-58 details.** The chain:

1. **Loader:** the Loomy branch of `AllianceLidarPointCloudLoader._load` builds the features as `[intensity, NaN]`, i.e. `delta_t = NaN` for every point (`xtorch_common/src/xtorch_common/datasets/alliance/loader/lidar.py:234-235`). The tfrecord branch deliberately uses `0.0` "for the cases where delta_t is missing" (`:197`).
2. **Loomy config:** REF_LIDAR uses this loader with `load_from_loomy=True` (`xtorch_common/src/xtorch_common/datasets/loomy/config/input.py:475-482`).
3. **Encoder:** `LidarBevEncoder` concatenates xyz with both features (`MM/components/multimodal_encoder.py:518-522`). `LidarEncoder` passes them to `xtorch` `PointPillarsVoxelizer` (`MM/components/lidar/lidar_encoder.py:20,134-143`).
4. **Voxeliser:** it concatenates `[x, y, z, intensity, delta_t]` (`xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py:355`). It marks a point invalid if any channel is NaN (`:131`), so the point is not counted in any pillar, and it zeroes the features of invalid points (`:359-372`).
5. **No sanitising:** no `nan_to_num`/`fillna` in the dataset, augmenter, module or lidar code paths (grep).

**Consequence if confirmed:** every Loomy lidar point is invalid, so the lidar BEV input is empty in training and evaluation of the default GT config.

**Also affects the DLE variant (from `docs/sensors/lidar.md` §0.1, verified 2026-11-29):** `LidarPypillarsVoxelizer` uses the same any-NaN validity mask (`MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:144-145`). The loader also drops the per-point PCD `timestamp` that could fill `delta_t` (`docs/sensors/README.md`). Once `delta_t` is filled, see F-93 for the normalisation range.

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

**Counter-evidence (2026-11-29, DD-01 candidate DD01-C1):** the Loomy branch builds the column with `np.full_like(intensity, np.nan, dtype=intensity.dtype)` (`lidar.py:235`), and intensity is an **unsigned integer in all 30 test PCDs**. NaN cannot be stored in an integer array: numpy casts it unsafely, with a "invalid value encountered in cast" warning, to a platform-dependent integer, typically 0. The features are then copied into a float32 array (`lidar.py:249-250`). So for real points `delta_t` is most likely a finite value, not NaN, and only padding rows (NaN in xyz anyway) are invalid.
- **Revised assessment:** F-58 **probably does not fire** for integer-intensity PCDs.
- **Remaining risks:**
  - **Not 0:** the value is undefined behaviour. If it is not 0 (e.g. 2³¹), the normalised `delta_t` feature is garbage.
  - **Float intensity:** any dataset whose PCD intensity is float still gets real NaN.
  - **Wrong intent:** relying on an unsafe cast is fragile either way.
- **Status:** changed to **Hypothesis (likely benign for uint intensity; value unverified)**. The check script now reports the `delta_t` value distribution and returns `ANOMALOUS` (exit 5) for finite but implausible values.

**Runtime check script (2026-11-29):** `python -B -m gtdebug_capture.check_lidar_nan --data_root <dataset copy> --frames 5` on the model machine (see `adapters/capture/README.md`, "Runtime check for F-58"). It needs no checkpoint and no GPU, prints `CONFIRMED` / `NOT_REPRODUCED` / `PARTIAL` / `LIKELY` / `INCONCLUSIVE`, and writes `artifacts/checks/f58_*/report.json`. Update this entry with its result.

Prior owner work (`docs/research/discovery/05_prior_owner_work.md`): large vehicles predicted ~1.1 m too long on hand-picked tracks (possibly a release model, no root cause); owner's newer GT work is a 1V5R radar variant on an unmerged branch; the GT combined metric is detection-only.

Notes from `04`/`07` (not findings): the 256 decoded boxes are exactly the 256 tokens selected into memory (same top-k), so "born but not kept" only arises in the 300-box saver path; tracks scoring in [0.25, 0.35) coast without accumulating misses; track death happens at `num_misses > 4` (5th low-score frame). The "decoded = memory" equality holds for GT (k = M = 256) but not for 1v5r (k = 256, M = 192; F-61), nor with `prioritise_tracks=True` (F-66).

ID ranges: F-01..F-32 discovery notes; F-33..F-43 assigned in `02_configuration_reference.md` §3 (authoritative detail there); F-44 onward assigned here. F-61..F-97 were merged on 2026-11-29 from the candidate sections of the six design studies (`docs/design_study/{queries_temporal,fusion_decoder,training,1v5r,encoders}/README.md`) and `docs/sensors/*.md`, and re-verified at the cited lines. The candidate-to-F-id mapping is in the table below. New docs must take the next free ID from this table (next free: F-98).

### Candidate merge map (2026-11-29)

| Source | Candidate | F-id |
|---|---|---|
| queries_temporal | CF-1 / CF-2 / CF-3 / CF-4 / CF-5 / CF-6 | F-56 / F-61 / F-66 / F-76 / F-77 / F-65 |
| fusion_decoder | C-1 / C-2 / C-3 / C-4 / C-5 / C-6 / C-7 / C-8 / C-9 | F-56 / F-57 / F-63 / F-78 / F-79 / F-80 / F-80 / F-81 / F-82 |
| training | C1 / C2 / C3 / C4 / C5 / C6 / C7 / C8 / C9 | F-56 + F-62 / F-64 / F-67 / F-71 / F-83 / F-84 / F-85 / F-04 / F-61 |
| 1v5r | CF-R-1 … CF-R-10 | F-69 / F-70 / F-68 / F-62 / F-74 / F-71 / F-72 / F-67 / F-73 / F-75 |
| encoders §5 | #1 … #15 | F-86 / F-17 / F-87 / F-88 / F-89 / F-90 / F-91 / F-92 / F-80 / F-93 / F-94 / F-95 / F-96 / F-97 / F-80 |
| sensors | `lidar.md` §0.1 (DLE NaN mask), `README.md` (timestamp dropped) | F-58 (extended) |
| sensors | `radar.md` §0.2: truncation / unused fields / z normalisation / latency rule | F-59 / F-60 / F-97 / F-92 (no new issue) |

### Rejected candidates

These sub-claims do not hold as stated. Where the rest of the issue holds, the parent keeps its F-id.

| Source | Claim | Why rejected | Parent |
|---|---|---|---|
| encoders #11 | Loading the bifocal FC1 init into a monofocal topology could be a *silent* difference | The pickle path loads with `strict=True` (`MM/components/camera/vision_multiview_camera_backbone.py:245-252`), so a key/shape mismatch raises instead of passing silently. Only the activation mismatch (ReLU6 vs ReLU) can be silent | F-94 |
| encoders #4 | "With `zero_out_intensity` in the point path the DLE sort key is constant" | Does not apply to the GT DLE variant: it sets `zero_out_intensity=False` (`GT/model.py:601-606`). It would hold only for a DLE config that also zeroes intensity | F-88 |
| 1v5r CF-R-6 | Caveat "unless consumers treat empty `split_hashes` as all" | `get_sample_weight` uses `any(...)` over the hashes, so an empty list matches nothing (`MM/utils/sample_weights.py`). The no-op stands and the caveat is withdrawn | F-71 |

No whole candidate was rejected: every candidate reproduced at the cited lines (within a few lines).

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

## Details (F-61 onward, verified 2026-11-29)

### F-61: 1v5r decode-k (256) ≠ memory size (192)
- `TC/:454` `max_detections=256`; `R1/:359` and `S1/:387` set `memory_num_tokens = 192`.
- `SD/fusion_head.py:161`: the decoder takes `topk(max_num_detections)` over all queries on raw scores. `SD/memory_manager.py:462-463`: memory takes `topk(scores, k=192)` over the same scores.
- Effect: decoded ranks 193-256 can be born and get an ID (`TrackIdManager` runs on all queries), but they are not propagated. They are output for one frame, and the next frame starts them again from a learned query (new ID).
- Test: per frame, count decoded boxes with score ≥ 0.35 that are not in the memory set; count ID births whose ID never appears in a later frame.

### F-62: radar aux-head loss on dropped samples
- `SD/loss.py:146-152`: `self._radar_head_loss(preds.radar_head_output, ground_truth.bev)`. No `batch_mask`, no dropout mask; compare the camera-head loss at `:140-142`, which passes `batch_mask` and `sample_weights`.
- `SD/head.py:439-452`: features are zeroed per dropped sample, and the head still runs (the `.all()` guard, F-56).
- Effect: for p = 0.1 of samples (held 11 steps, F-65), the head is trained to predict the full BEV GT from a constant input. It learns a data prior, and the decoded proposals (F-56) are a prior map, not radar evidence.
- Fix sketch: mask the radar loss per sample with `~radar_dropout & valid_frame`.

### F-63: radar "no data" is a constant, not zero
- `SD/head.py:169-170`: `_radar_embedder = ConvBnAct2d(.., act="relu6")`, applied to the full map before sampling (`:481`). A zeroed map gives `ReLU6(BN(conv(0)))`, the same vector in every cell.
- `:172-176`: with `radar_embed_dim=64 ≠ embed_dim=256` (1v5r, `R1/:354`), the post-sampling projector is `nn.Conv2d(64, 256, 1)` with the default bias. Grid samples outside the map (zero padding) give that bias.
- Same family as F-10 (camera). Test: sampled radar feature norm vs `radar_dropout` and vs in/out of radar range.

### F-64: GT deleted, not ignored, on radar dropout
- `SD/head.py:795-826`: `filter_fusion_gt_to_camera_fov` keeps only camera-visible boxes for dropped samples ("removed entirely (not converted to ignore boxes)"). It is applied in the head (`:561-566`) and in the loss (`SD/loss.py:86-94`).
- `TC/:444`: the dropout is held for 11 forward calls (F-65), and memory tokens of radar-supported objects outside the FC1 FOV keep being propagated and scored.
- Hypothesis: those memory queries are matched to nothing and pushed to background during the outage. The model learns to kill tracks when radar drops, instead of coasting. Test: compare track survival of out-of-FOV objects in a simulated outage at eval, with and without ignore-box conversion.

### F-65: steady dropout period vs sequence length
- `SD/head.py:927-945`: a new random dropout pattern is drawn when `_steady_dropout_counter >= steady_dropout_iterations` (11, `TC/:444`); the counter increments once per forward.
- Training sequences are 10 frames (`RT/:983-988`, `default=10`). The 11-step pattern is not aligned with sequence starts, and it is per batch slot, so a slot can switch modality state mid-sequence and carry it into the next sequence.
- GT: same module with `modality_dropout_prob=0.1` (`TC/:173`); `GT/model.py` does not override the dropout params, so camera or lidar can be dropped.

### F-67: 1v5r saver/publisher top-100 vs head top-256
- `TC/:285` `max_num_detections=100`, used by `extract_tracked_box3d_decoding` (`SD/task.py:309-310`) and the publishers (`:952-975`). Head `max_detections=256` (`TC/:454`) is used by `InferenceBoxDecoder` (`SD/head.py:208-213`) and by the metric access functions (`SD/metrics/access_functions.py:228`).
- Effect: saved/published predictions hold at most 100 boxes; QNN output and metrics hold up to 256. Debugging from saved predictions can miss boxes that the metric counted.

### F-69: `fc1_mrr_crr` radar set omits MRR_FRONT
- `RFT/:54-61` `RADARS_IN_FC1_MRR_CRR` = [LRR5_FRONT, LRR_FRONT, LRR5_REAR, LRR_REAR, CR_REAR_LEFT, CR_REAR_RIGHT]. `RADARS_IN_FC1_MRR_CRF` (`:64-70`) and `RADARS_IN_FC1_MRR` (`:81-85`) both include `MRR_FRONT`.
- `RADAR_FOV_GEN7` (`:100-106`) has `MRR_FRONT` and no LRR. On Gen7 data the `fc1_mrr_crr` variant therefore keeps no front radar, and GT is masked to FC1 + rear corners (`:304-314`).
- Fix sketch: add `RadarId.MRR_FRONT`. Check the Gen7 IDs in `data_formats` first.

### F-85: ignore radial tolerance at long range
- `SD/fusion_head_loss.py:604-607`: `r_tolerance = max(0.15·r_ignore, 1 m)`, and a prediction matches an ignore box if `|r_ignore − r_pred| < r_tolerance` and it is within the transverse tolerance (`transverse_ignore_tolerance_m=1.0`, `:193`). Neither value is passed by the task, so the defaults apply.
- At r = 100 m the radial window is ±15 m, at 192 m ±28.8 m. Unmatched predictions in that window are excluded from the background loss.
- Hypothesis: the lidar GT model is not penalised for far-range FPs along the ray of an ignore box. Test: FP rate at > 100 m within vs outside the ignore windows; retrain with a range-capped tolerance.

### F-86: MAPE softmax over channels
- `PPV/:367-368`: `softmax(self._mape_dense(point_features), dim=-1)` on [B, N, C], so the weights sum to 1 over channels for each point. Then `scatter_reduce(.., "amax")` followed by `scatter_reduce(.., attention_features, "sum")` onto the same tensor, then `/ 2` (`:381-384`). The pillar value is `(max + Σ_points w·f) / 2`.
- `MM/components/pointcloud/nn/encoders/efficient_pillar_scatter.py:353-354`: the same softmax, over `dim=1` (C).
- Effect: the sum term grows with the number of points per pillar, so dense near-range pillars get larger values than sparse far ones for the same surface. Whether this departs from the intended MAPE (FastPillars: attention over points) needs checking against the paper. Test: pillar feature norm vs point count.

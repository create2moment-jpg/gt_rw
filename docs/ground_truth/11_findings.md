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
| F-33 | CFG | `image_logging_frequency` not consumed by sparse detection | Reported | None |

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

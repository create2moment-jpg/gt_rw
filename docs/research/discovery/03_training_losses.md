# Discovery notes 03: Training, targets, matching, losses

Read-only static analysis. `MM/`=`xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/`=`MM/tasks/sparse_detection/`, `GT/`=GT config dir, `TC/`=`MM/configs/model/sparse_detection_temporal/task_config.py`, `RT/`=`MM/configs/model/release_temporal/model.py`. "(inference)" = not directly read.

## 1. Targets
- Converter `ada_data_to_sparse_detection_converter` + `GroundTruthBoxFilter` (`MM/modules/data.py:96-98`), inside `LoomyDataModule`. Range filtering only in loader via `AllianceBevBox3dLoaderConfig(bev_layout=GT layout)` (`TC/:136-154`); `MAX_BOX_COUNT=250` (`SD/definitions.py:30`).
- Pipeline (`SD/data_converter.py:55-183`): ghost box removal by `(sequence, track_id)` or exact centre (`SD/gt_filter.py:180-252`, zeroed in place -> padding); class offset removed, motion zeroed where invalid (`SD/gt_builder.py:98-111`); camera GT built per camera (`gt_builder.py:169-295`, wasted since focal heads off); fusion GT (`MM/utils/bbox.py:312-398`) yaw = atan2(R10,R00); 16-d box `[x,y,z, log l, log w, log h, sin, cos, 3 lights, vx, vy, ax, ay, yaw_rate]` (`xtorch/src/xtorch/nn/heads/object_detection/box3d.py:24-38`); ignore boxes = mask false + non-zero dims.
- Ignore in loss (`SD/fusion_head_loss.py:553-671`): radial within max(15% r, 1 m) and transverse ~1 m; or centre inside an ignore box. Only zeroes cls loss of unmatched predictions (`:742`).

## 2. Matching
- Cost `C = 2.0·FocalCost + 1.0·Σ_{k<8} w_k|p_k-g_k| + bias`, w = (0.5,0.5,0.25×6) on x,y,z,log lwh,sin,cos; motion not in cost (`fusion_head_loss.py:84,110-117,247-255`; `xtorch_extensions/src/xtorch_extensions/matching/hungarian_matcher.py:173-188`). Focal cost α=0.25, γ=2 (`hungarian_matcher.py:317-345`).
- Jumbo Hungarian CUDA kernel (compiled, source not in repo) up to 2880 workers, 10-15% slower (`hungarian_matcher.py:60-61,216-252`).
- One-to-one, each decoder layer matched independently (`fusion_head_loss.py:449-483`). No one-to-many.
- **Tracked queries**: no ID-based assignment; memory queries re-enter Hungarian with additive bias −1.25 on the last 256 slots (`TC/:500`; `SD/task.py:631-632`; `fusion_head_loss.py:366-388`), skipped when `max_track_id == -1` (`SD/memory_manager.py:158-165`).

## 3. Losses (per layer d0..d3)
- M = Σ matched sample weights, clamped ≥1, per layer, not all-reduced (inference). Sample weights None for GT.
- Classification: torchvision sigmoid focal α=0.4 γ=1.0; `loss_cls = 2.0·ΣFL / (class_average_factor·M)` (`fusion_head_loss.py:733-749`); one-hot targets (no varifocal/IoU-aware).
- Box: SmoothL1 β=0.3 on xyz; L1 on log lwh and sin/cos; no IoU loss, no direct yaw loss; lights computed with weight 0; motion L1 normalized by valid count; weights (0.5,0.5,0.25,0.25×5,0,0,0,0.25×5) (`:756-836`).
- Quality / projection / sparsity losses off. "Sum hard entropy" is an inference-only active-learning output, not a loss.
- Camera head loss disabled (`TC/:502-503`; `SD/task.py:640`).
- DN loss: same `_compute_losses`, weight 1.0 (`fusion_head_loss.py:1162-1196`).
- Aggregation: `uncertainty_weighted`, per subloss `w_task·w̃·(L/(c·e^{2s}) + s)`, c=1 cls / 2 reg; `w̃ = 1.5 / 37` (`xtorch/src/xtorch/losses/multi_task/uncertainty_weighted_task_loss.py:35-38,196-200`; `SD/task.py:833-913`).

## 4. Denoising
10 groups, noise_scale 1.0, noise_trans 0.0, threshold 0.7 (`TC/:436-442`); centres only; background if max|u| > 0.7 per axis incl. z -> P(positive) = 0.7³ = 0.343, ~66% negatives (`SD/denoising.py:252-306`). Negatives get only cls loss.

## 5. Temporal training loop
`training_step` in `xtorch/src/xtorch/training/temporal_training_module.py:166-200`. One frame per step per slot; sequences of 10; `NewSequenceCheck` reset (`MM/modules/training.py:441-490`). State detached every step (`:186-192`); memory always detached -> no BPTT regardless of `backprop_for_n_states`. Activation checkpointing on encoders only.

## 6. Optimization
AdamW (model + loss params incl. log-sigmas), eps 1e-5, wd 0.01 on all params (`MM/modules/training.py:333-341`); lr 1e-3; SequentialLR(linear warmup int(0.15·release epoch len), CosineAnnealingWarmRestarts T_0=total steps, T_mult 4); grad clip 1.0; bf16-mixed; matmul precision "high"; up to 10 NaN grads/epoch tolerated (`training.py:247-271`); DDP static_graph (`MM/train.py:122`); no EMA.

## 7. Checkpoints
`get_train_checkpoint_path` (`MM/train.py:209-258`): CCT -> `checkpoints_pretrained` (falls back to `last.ckpt`) -> `config.train_checkpoint` -> single-camera init. Weights-only load, `strict_loading=False` (`RT/:1651`).

## 8. Data
`dyo_ground_truth` train v13 / val v14; 5% manual / 95% auto via two weighted iterators at recording level (`GT/data_filters.py:141-206,323-354`). No geometric train augmentation for Loomy; inherited radar dropout transform; in-model modality dropout p=0.1 (`SD/head.py:892-946`); shuffle FRAME over 40 recordings.

## 9. Findings (training)
- **F-02** `dn_class_average_factor=0.22` never forwarded (`TC/:499` vs `SD/task.py:621-637`): DN cls loss ~4.5x smaller than intended.
- **F-21** focal params differ between matching (α .25 γ 2) and loss (α .4 γ 1).
- **F-22** enabling quality or token halting would KeyError in the uncertainty-weighted loss (`SD/task.py:846-870`; `uncertainty_weighted_task_loss.py:186`).
- **F-23** DN loss skips `batch_mask` and `sample_weights` (`fusion_head_loss.py:1180-1193`; `SD/head.py:555`).
- **F-24** ignore mask uses padded ignore boxes (`fusion_head_loss.py:1035,590-622`) -> predictions near origin may be ignored (minor).
- **F-25** gt_filter centre match: `abs(sum(diff))` not a norm; tolerance 1e-5; `.item()` breaks on multiple matches; frame of `x_world` vs `box_center` unclear (`SD/gt_filter.py:203-205`).
- **F-26** in-place mutation of shared batch tensors (`gt_filter.py:250`; `gt_builder.py:109-111`); training ghost filter also applied at eval (inference).
- **F-04** warmup sized from release epoch length; cosine never reaches min (`learning_rate_scheduler.py:85-89`).
- **F-27** weight decay on log-sigmas, norms and biases (`training.py:334-340`).
- **F-28** `backprop_for_n_states` no effect (memory detached).
- **F-29** `is_first_frame = max_track_id == -1`; memory cost bias applied to every memory slot, active or not (`memory_manager.py:165`; `fusion_head_loss.py:387`).
- **F-30** ~66% DN negatives due to per-axis threshold incl. z.
- **F-17b** performance: per-subloss `.item()` each step; CUDA stream sync in matcher (`hungarian_matcher.py:255`); unused camera GT with CPU occlusion.
- **F-31** finetune checkpoint precedence: `checkpoints_pretrained` overrides config `train_checkpoint` (`MM/train.py:231-243`); `str(None)` before assert (`GT/model.py:702-704`).

# Discovery notes 01: Configuration chain

Source: read-only static analysis (Read/Grep/Glob) of the reference project. Paths relative to the reference root.
Aliases: `MM/`=`xtorch_usecases/src/xtorch_usecases/multimodal/`, `GT/`=`MM/configs/model/sparse_detection_temporal_ground_truth/`, `SDT/`=`MM/configs/model/sparse_detection_temporal/`, `RT/`=`MM/configs/model/release_temporal/`, `SD/`=`MM/tasks/sparse_detection/`, `XC/`=`xtorch_common/src/xtorch_common/`.
"(inference)" = not directly read; to be verified.

## 1. Registration and entry points
- GT builders imported in `MM/configs/config_collection.py:175-204`, registered in `_SPARSE_DETECTION_GT_CONFIGS` (`:339-380`) via `_make_config(builder, override_registry_sparse_detection_temporal_ground_truth())`; merged into `MULTIMODAL_CONFIGS` (`:432-440`). Default config: `release_temporal_loomy_trifocal` (`:442`).
- Names: `sparse_detection_temporal_ground_truth_loomy` (main), `_lightweight`, `_5v5r1l`, `sparse_detection_temporal_finetune_ground_truth_loomy`, `..._finetune_..._lightweight`, `..._loomy_dle` (actually FC1+Innoviz DLE), `_fc1_innoviz`, `..._finetune_..._fc1_innoviz`, `_lidar_only`, `_camera_only`.
- Override registry `GT/overrides/registry.py:25-32`: SHORT/MEDIUM run modes from release; LOCAL -> GT `LocalRunOverrides`; KUBERNETES -> GT `KubernetesRunOverride`.
- Loading: `XC/config/config_manager.py` `load_config_with_overrides` (`:273-327`); CLI `--config_name --run_mode --environment --input_folder --output_folder --overrides k=v` (`:89-152`). `--run_mode` defaults SHORT locally / LONG remotely (`:109`). Order: build -> env override -> run-mode override -> CLI dotlist -> `finalize()`.
- Entry scripts (hard-coded PipelineStep): `MM/train.py:54` (TRAIN), `MM/evaluate.py:37-38` (EVALUATE_TORCH), `MM/onnx_evaluate.py:31`, `MM/export.py:99`, `MM/convert.py:406`, `MM/scripts/sequence_runner_torch.py:109` (VISUALIZATION_TORCH). AML: `MM/pipelines/pipeline_creator.py:252,271,775,916,960`.
- Train command: `python -m xtorch_usecases.multimodal.train --config_name sparse_detection_temporal_ground_truth_loomy [--run_mode long] [--overrides ...]` (example `MM/scripts/README.md:47-48`).
- `PipelineStep.PRETRAIN` is never passed by a multimodal entry point -> PRETRAIN branches in `GT/model.py:353,466-467,693` are dead (inference).
- `get_pipeline_step_specific_setting` `XC/helpers.py:177-229`; `is_*` sets `XC/pipeline.py:86-138`.

## 2. Base chain
- L0 `RT/model.py:get_run_config_loomy` (`:1352-1852`): full release multitask. Trainer: grad clip 1.0, bf16-mixed (`:1568,1579`); `loss_aggregation="uncertainty_weighted"`; temporal flags (`:1670-1673`); radar `FixedRadarDropoutConfig` common transform (`:1051`).
- L1 `SDT/model.py:get_run_config_loomy` (`:232-281`): `model=SPARSE_DETECTION_TEMPORAL`, sparse_detection only; `_adapt_train_and_eval_settings` (`:173-229`).
- L2 `GT/model.py:get_run_config_loomy_temporal_gt` (`:235-469`): YOLOV4TINY TV{S16:64}/FC1{S8:64}; task config with `evil_config_selection_name="ground_truth"`; GT label stream; batch 6 (h200 10)/val 8; iterator 5% manual / 95% auto for TRAIN; 8 epochs x 600k frames; UNet PointPillars lidar (4,32)x64; radar layout x4 coarser; `_sparse_task_head_gt_overrides`; ONNX-only eval, QNN off.
- Variants: 5v5r1l (+radar, `:472-491`), lidar_only (`:494-535`), camera_only (`:538-563`), fc1_innoviz (`:812-884`), dle (`:566-608`, DeepLidarEncoder strides (2,8) @0.25 m), finetune (`:611-712`, 3 ep x 100k, lr 1e-4), lightweight (`:715-777`, 512 queries, 128 memory, lidar (4,)), finetune_lightweight (`:780-806`).

## 3. Task config (`SDT/task_config.py`)
- `get_metric_configs` (`:77-107`): per-class detection range = int(x_max); BinConfig 5 m bins, working_point 0.3; `TrackingEvalConfig(min_threshold=0.3, dump_matching=True, filter_predictions_in_ignore_regions=True)`.
- `get_sparse_detection_task_stream_config` (`:113-157`): `AllianceBevBox3dLoaderConfig`, `max_box_count=MAX_BOX_COUNT`.
- `get_sparse_detection_temporal_task_config` (`:160-322`): visualization_score_threshold 0.35; eval_objectness_threshold 5e-5; max_num_detections 100 (GT -> 300); gt_filter_path `sign_bridge_ghosts_in_training.json` (`:321`); modality_dropout_prob 0.1.
- `_get_head_config` (`:325-457`) base: 256 queries, embed 256, temporal_mode True, memory_num_frames 1, memory_num_tokens 64, tracker thresholds 0.35/0.25, miss tolerance 4, decoder 4 layers, `cross_attn_compute_weights=False`, denoising 10 groups scale 1.0, z range +-5, `max_detections=256` (`:454`), uw_fusion_head_loss_weight 1.5.
- `_get_loss_config` (`:491-514`): fusion `dn_class_average_factor=0.22`, `memory_query_cost_bias=-1.25`; focal weights 2/5/2/10.

## 4. Config dataclasses
- `MultiModalRunConfig` `MM/configs/run.py:217-249`; `TaskConfigs` `:173-213`.
- `SparseDetectionTaskConfig` `SD/task.py:170-258`; `required_encoder_strides` `:260-268`.
- `SD/sparse_detection_parameters.py`: `TransformerDecoderLayerParams` (`:19-64`; 8 heads, FFN 2048, cross points 1, avoid_softmax True, use_checkpoint True), `TransformerDecoderParams` (`:67-93`), `FusionHeadParams` (`:146-231`; num_radar_queries 32, detection_range +-51.2), `SparseDetectionHeadParams` (`:273-319`; assert queries+memory+radar >= max_detections).
- `SD/definitions.py`: `FusionHeadLossConfig` (`:597-657`; class weight 2.0, dn weight 1.0, focal alpha 0.4 gamma 1.0), `FocalHeadLossConfig` (`:660-691`), `LossConfig` (`:694-708`).
- `MultiModalTrainingConfig` `MM/configs/train.py:46-147`; parent temporal defaults `xtorch/src/xtorch/training/temporal_training_module.py:47-48`.

## 5. Parameter consumption and FINDINGS
| Parameter | Consumed at | Note |
|---|---|---|
| embed_dim 512 | `SD/fusion_head.py:671,690,707,716-719`; `SD/head.py:167-177`; `SD/transformer.py:54,65-88` | two copies, both set |
| memory_num_frames 1 | `fusion_head.py:675,688,742` | ONNX comment consistent |
| memory_num_tokens 256 | `fusion_head.py:676`; `head.py:211`; `task.py:460,632,734` | |
| num_queries 896 | `fusion_head.py:672,721` | |
| num_layers 4 | `transformer.py:256` | |
| drop_last_decoder_layers 0 | `transformer.py:262,300` | no-op (equals default) |
| cross_attn_num_* | `transformer.py:69-72` -> `MultiModalAndLevelDeformableAttention` | |
| lidar_in_channels | `head.py:177` | lidar embedder built even when lidar is off (inference) |

Findings (to be verified and documented with evidence):
- **F-01 `max_num_detections` mismatch**: task 300 (savers/publishers `task.py:310,732,952,963,975,1032`) vs head `max_detections=256` (`task_config.py:454` -> `head.py:209`) never overridden: decoder and ONNX output at most 256.
- **F-02 `dn_class_average_factor=0.22` not forwarded** (`task_config.py:499` vs construction `task.py:621-637`): FusionHeadLoss uses default 1.0 (`fusion_head_loss.py:191,246,1190`). Likely bug.
- **F-03 camera `use_jumbo_hungarian` ineffective**: camera loss disabled (`task_config.py:503`, `task.py:640`).
- **F-04 stale LR warmup**: GT never rebuilds `lr_scheduler_config`; warmup = int(0.15 x release epoch length) (`RT/model.py:1600,1605`), about 0.8% of the 8-epoch GT run (inference). Finetune-lightweight milestones computed before batch reset (`GT/model.py:670-688` vs `:739-742`).
- **F-05 dead fields**: `data_config.sequence_length`, `sampling_step_size` (`GT/model.py:337-338`) only read by legacy `CombinedDataModule`; Loomy module always used (`MM/modules/data.py:55-73`).
- **F-06 radar layout**: x4 coarser radar layout unused in default modality set (no RADAR, `GT/definitions.py:56-62`); LOCAL override sets radar = lidar layout (`GT/overrides/environment.py:134-135`), contradicting `GT/model.py:421`; crop layout still release (`RT/model.py:1394-1405`).
- **F-07 redundant or contradictory settings**: temporal flags set twice; `limit_val_batches`/`check_val_every_n_epoch` set twice (`GT/model.py:391,393,466-467`); csv logging justified by online eval but online val disabled for TRAIN; `background_id` from DEFAULT label def while classes from DYO_GT (SDT `:207`).
- **F-08 misleading docs**: `GT/model.py:249` "stride-4" (actually (4,32)); `:251` "ONNX conversion disabled" (ONNX active); `:248` "simplified depth configs" (none); `GT/data_filters.py:113,162` "not used" (used); `_loomy_dle` registry name is FC1+Innoviz; DLE resets `zero_out_intensity=False` undoing Innoviz `True` (`GT/model.py:605` vs `:822`).
- **F-09** `lidar_only` keeps default `LABEL_DYO` `loomy_loader_config` (low impact, inference). `gt_filter_path` inherited from release dataset (inference: may not fit DYO-GT).

## 6. Geometry, labels, data
- `GROUND_TRUTH_BEV_LAYOUT` `MM/configs/geometry.py:124-131`: x [-96,192], y [-48,48], 0.125 m -> 2304 x 768 cells (inference). Innoviz `:133-140`: x [0,296].
- Labels: `boxes_generic_extended_vru_veh_only_5class` v1.0.2, background "Label" (`XC/datasets/combined/definitions.py:16,23-27`); class names loaded at runtime (`XC/datasets/common/bev_box3d_loader.py:86-88`); label-set file not in repo (open question).
- Modality sets `GT/definitions.py:46-103` (default `LIDAR_FC1_TV` = cameras TV+FC1, REF_LIDAR, REL_ODOM, TEMPORAL_STATE).
- Dataset `dyo_ground_truth` train v13 / val v14 / test v14 (`GT/definitions.py:117-132`).

## 7. Optimizer / scheduler
- AdamW over model + loss params, eps hard-coded 1e-5 (`MM/modules/training.py:333-341`); per-step scheduler (`:387-398`).
- lr 1e-3, wd 0.01, LinearLR 0.1->1.0 then CosineAnnealingWarmRestarts T_0 = total steps, T_mult 4, min ratio 0.001 (`RT/model.py:1592-1608`, `XC/config/learning_rate_scheduler.py:51-90,141-147`).

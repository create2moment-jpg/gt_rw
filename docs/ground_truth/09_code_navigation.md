# 09 Code navigation guide

Concept → where it lives in the reference project → where it is explained here. Paths: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `XT/` = `xtorch/src/xtorch/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`. Line numbers are as of the baseline manifest `integrity/manifests/baseline_20261129T022019`.

## Concept map

| Concept | Code | Config key(s) | Doc |
|---|---|---|---|
| GT config builder | `GT/model.py:235` `get_run_config_loomy_temporal_gt` | `--config_name sparse_detection_temporal_ground_truth_loomy` | 02 |
| Head overrides (512, 896, 256, 4 layers) | `GT/model.py:187-232` | `task_configs.sparse_detection.head_config.fusion_head_params.*` | 02 |
| Config registry | `MM/configs/config_collection.py:339-380` | | 02 |
| Config loading + overrides | `xtorch_common/src/xtorch_common/config/config_manager.py:273-327` | `--environment`, `--run_mode`, `--overrides k=v` | 02 |
| Entry points | `MM/train.py:54`, `MM/evaluate.py:37`, `MM/onnx_evaluate.py:31`, `MM/export.py:99`, `MM/scripts/sequence_runner_torch.py:109` | | 02 |
| LightningModule | `MM/modules/training.py:174` `MultiModalUseCaseTrainingModule` | | 03 |
| Model assembly | `MM/modules/training.py:136-171` → `XT/nn/models/temporal_multi_task.py:56-83` | | 03 |
| Encoders | `MM/components/multimodal_encoder.py:620,713-784` | `training_config.camera_backbone_configs`, `encoder_params_ref_lidar`, `radar_encoder_params` | 03, 05 |
| Sparse detection task | `SD/task.py:170-258` (config), `:591-607` (head), `:615-660` (loss), `:714-817` (callbacks) | `task_configs.sparse_detection.*` | 03, 06, 12 |
| Head forward | `SD/head.py:527-666` | | 03 |
| Camera / calibration embedding | `SD/head.py:748-792` | | 05 |
| Fusion head | `SD/fusion_head.py:662` | `fusion_head_params.*` | 03, 04 |
| Learned queries | `SD/fusion_head.py:715-746,921-929` | `num_queries` | 04 |
| Temporal alignment (memory → queries) | `SD/fusion_head.py:1243-1362`, motion model `:1525-1587` | `memory_num_tokens`, `memory_num_frames` | 04 |
| Memory selection | `SD/memory_manager.py:416-496` | `reorder_topk`, `prioritise_tracks` (`SD/fusion_head.py:1226`) | 04, 07 |
| Track IDs | `XT/nn/heads/object_detection/track_id_manager.py:60-101`; call `SD/fusion_head.py:1175-1241` | tracker thresholds `TC/:421-423` | 07 |
| Decoder | `SD/transformer.py:111-311` | `decoder_params.*`, `layer_params.*` | 03 |
| Cross-attention / sampling | `SD/deformable_cross_attention.py:171-200` (offsets), `:203-292` (camera projection), `:345-359` (BEV), `:469-614` (module), `:687-701` (sampling) | `cross_attn_*` | 05 |
| Prediction head | `SD/fusion_head.py:1365-1485` | | 03 |
| Decoding | `SD/fusion_head.py:126-486`, `SD/head.py:208-213` | head `max_detections` (`TC/:454`) | 07 |
| Denoising | `SD/denoising.py:46,252-459`; call `SD/fusion_head.py:950-976,1023-1075` | `denoising_params` `TC/:436-442` | 04, 06 |
| Targets | `SD/data_converter.py:55-183`, `SD/gt_builder.py`, `MM/utils/bbox.py:312-398`, `SD/gt_filter.py` | `gt_filter_path` | 06 |
| Loss + matching | `SD/fusion_head_loss.py` (`:247-255` matcher, `:449-483` per layer, `:673-840` terms, `:1162-1196` DN); `XE/matching/hungarian_matcher.py` | `loss_config.fusion_head_loss.*` | 06 |
| Loss aggregation | `XT/losses/multi_task/uncertainty_weighted_task_loss.py`; `SD/task.py:833-913` | `loss_aggregation` | 06 |
| Temporal training loop | `XT/training/temporal_training_module.py:84-200,244-269` | `enable_temporal_training`, `backprop_for_n_states` | 06 |
| Optimizer / scheduler | `MM/modules/training.py:333-398`; `xtorch_common/.../learning_rate_scheduler.py` | `lr_scheduler_config` | 02, 06 |
| Inference backends | `XT/inference/backend.py`, `XT/inference/temporal_inference_module.py`, `XE/onnx/inference_backend.py:217-232` | | 07 |
| Metrics | `SD/metrics/detection_metric.py`, `SD/metrics/detection_matcher.py:242-499`, `XE/metrics/tracking/tracking.py` | `metric_configs` | 12 |
| evil | `evil/src/evil/config/configs/prototypes/dynamic_objects/offline_ground_truth.yml` | `evil_config_selection_name="ground_truth"` | 12 |
| Introspection tracer | `MM/scripts/introspection/introspection_tracer.py` | env `INTROSPECTION_OUTPUT_DIR`, `INTROSPECTION_TAGS` | 12 |
| Loomy Browser | `MM/scripts/loomy_browser/` | | 12 |
| Local test data | `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy` | `LocalRunOverrides` (beware F-33) | 12 |

## How do I...

**Run training or evaluation (on the model machine).**
`python -m xtorch_usecases.multimodal.train --config_name sparse_detection_temporal_ground_truth_loomy --run_mode long`. Use `evaluate` for torch eval and `onnx_evaluate` for ONNX. Do not use `--environment local` for geometry-sensitive debugging (F-33).

**Capture a debug bundle.**
See `adapters/capture/README.md`. Capture runs from the workspace against the read-only reference on `PYTHONPATH`, and writes to `artifacts/runs/<id>`.

**Inspect a detection, an FP or a query.**
Start the workbench (`backend/README.md`), open the run, and use the FP/FN Investigation tab.

**Change the number of queries or memory tokens (experiment).**
Use the CLI dotlist `--overrides task_configs.sparse_detection.head_config.fusion_head_params.num_queries=...`. Keep `num_queries + memory_num_tokens (+ radar queries) ≥ max_detections` (`SD/sparse_detection_parameters.py:311-314`), and the jumbo Hungarian for > 1024 predictions.

**Try a config-only fix such as P0-5 `prioritise_tracks`.**
Override `...fusion_head_params.prioritise_tracks=true` at evaluation time. No retraining is needed (`ROADMAP.md`).

**Add a capture point.**
Add a hook in `adapters/capture/gtdebug_capture/hooks.py`, add the tensor to `schemas/README.md` (minor version bump), and consume it in the backend and frontend. Never edit the reference.

**Propose a change to the reference.**
Write `docs/decisions/NNNN-title.md` (why, files, diff in `integration_package/patches/`, benefits/risks, non-invasive alternative) and wait for explicit approval (PROJECT_RULES §4).

## Documentation index

| # | File |
|---|---|
| 00 | `00_DOCUMENTATION_PLAN.md` |
| - | `PHASE1_DISCOVERY_REPORT.md` |
| 01 | `01_architecture_overview.md` |
| 02 | `02_configuration_reference.md` |
| 03 | `03_module_reference.md` |
| 04 | `04_query_lifecycle.md` |
| 05 | `05_feature_extraction_and_sampling.md` |
| 06 | `06_training_and_losses.md` |
| 07 | `07_inference_and_tracking.md` |
| 08 | `08_tensor_reference.md` |
| 09 | `09_code_navigation.md` (this file) |
| 10 | `10_glossary.md` |
| 11 | `11_findings.md` |
| 12 | `12_evaluation_and_visualization_infra.md` |
| R | `../research/ROADMAP.md`, `../research/discovery/01-05` |
| D | `../architecture/DEBUGGER_DESIGN.md`, `../architecture/OPERATING_MODES.md`, `../../schemas/README.md` |

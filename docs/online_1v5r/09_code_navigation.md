# 09 Code navigation guide: online 1v5r

This page maps each concept to where it lives in the reference project and where it is explained here. Aliases are as in `01_architecture_overview.md` (`MM/`, `SD/`, `V5/`, `RT5/`, `SDT/`, `TC/`, `QD/`, `RT/`, `PAR/`, `MME/`, `LNM/`, `INP/`, `RFT/`), plus `CC/` = `MM/configs/config_collection.py`, `XC/` = `xtorch_common/src/xtorch_common/`, `XT/` = `xtorch/src/xtorch/`. Line numbers were read on 2026-11-29.

Shared-head concepts (fusion head internals, DN, matching, memory and tracker code) are listed in `../ground_truth/09_code_navigation.md`. This page lists only what differs for 1v5r, or where 1v5r adds a config key.

Recipes are static guidance. **Nothing here was executed.** The reference project is read-only from this workspace: run commands only on the model machine, and propose changes through `docs/decisions/` (see GT 09).

## Concept map

| Concept | Code | Config key(s) | Doc |
|---|---|---|---|
| 1v5r SD builders (mono / trifocal) | `V5/model.py:244` `get_run_config_loomy`; `V5/model.py:266` `get_run_config_loomy_trifocal` | `--config_name sparse_detection_temporal_1v5r_loomy[_trifocal]` | 02 §1 |
| 1v5r modification pipeline | `V5/model.py:175-241` `_apply_1v5r_modifications` | - | 02 §1.2 |
| TV removal (modalities, num_cams, backbones) | `V5/model.py:315-325` `_apply_1v5r_common_training_config` | `training_config.enabled_input_modalities`, `num_cams`, `camera_backbone_configs` | 02 §2.1 |
| TV removal (loader streams) | `V5/model.py:406-413` `_remove_topview_input_streams` (repeated inline at `:215-219`) | `loomy_data_config.input_stream_configs` | 02 §2.7 |
| SD head edits (radar queries, 64-d radar embed, TR 192, dropout, FOV metrics, quant overrides) | `V5/model.py:366-403` `_apply_1v5r_sparse_detection_config`; duplicate in `RT5/model.py:351-375` | `task_configs.sparse_detection.head_config.fusion_head_params.*`, `...fov_metric_ranges_deg`, `...quantization_overrides` | 02 §2.1-2.4 |
| Single-camera restriction | `TC/:460-484` `restrict_to_single_camera` | `camera_data_ids`, `head_config.camera_strides`, `loss_config.camera_head_loss.camera_strides` | 02 §2.1 |
| Radar resolution + FPN crop | `V5/model.py:238-239`; crop rule `MM/components/pointcloud/nn/encoders/lh5_fpn.py:345-356`; id map `MME/:334-339` | `task_configs.sparse_detection.radar_data_id`, `training_config.radar_encoder_params.crop_feature_map_from_level` | 02 §2.3 |
| QNN convert inputs | `V5/model.py:328-363` (`_apply_1v5r_convert_config`, `_build_1v5r_inputs_config`); lists `V5/model.py:118-140`; `RT/definitions.py:85-109` | `convert_config.inputs_config` | 02 §2.6 |
| ONNX input/output names | `V5/model.py:74-103,231-236`; sub-mappings `LNM/:103-202,326-347,430-436` | `export_config.layer_name_mappings`, `export_config.overwrite_output_names` | 02 §2.8 |
| Trifocal crops and shapes | `V5/model.py:287-291`; `MM/configs/camera_backbone.py:110-147`; views `XC/config/input_configs.py:25-32,96-162` | `convert_config.target_shapes`, `target_crops` | 01 §Sensors |
| Trifocal quant-key rename | `RT/model.py:1306-1320` `adapt_quantization_overrides_to_trifocal(fc1_idx=0)`, called at `V5/model.py:310` | `quantization_overrides` keys `input_*_2` | 02 §2.6 |
| Quantisation override dictionaries | `QD/:28-185` (`QUANT_OVERRIDES_BASE`, `_CAMERA_FC1`, `_RADAR`, `_RADAR_QUERIES`) | `task_configs.sparse_detection.quantization_overrides` | 02 §2.6 |
| SD base builders | `SDT/model.py:232` / `:284`; shared helper `:173-229` | - | 02 §1.2 |
| Task / head / loss defaults | `TC/:160-322`, `:325-457`, `:491-514` | `task_configs.sparse_detection.*` | 02 §2 |
| Release base (deprecated mono / trifocal) | `RT/model.py:1352` / `:355`; loomy data `:940-1055` | trainer, LR, loader, convert, eval | 02 §1.2 |
| Registry | `CC/:295-337` (S1), `CC/:261-293` (RT5) | - | 02 §5 |
| Override registry (SD) | `SDT/overrides/registry.py:24-31`; SHORT `SDT/overrides/run_mode.py:21-50`; env `RT/overrides/environment.py:39-211` | `--run_mode`, `--environment` | 02 §1.3 |
| Radar encoder | `MME/:762-776` `RadarBevEncoder`; DRO FPN `lh5_fpn.py:202-227`; voxeliser `MM/components/radar/deep_radar_encoder.py` (per design study) | `training_config.radar_encoder_params.*` | 02 §2.3 |
| Radar embedder + projector | `SD/head.py:169-176,481-485` | `fusion_head_params.radar_embed_dim` | 02 §2.3 |
| Radar aux head + grid | `SD/head.py:180-182,218-239,439-499`; `SD/bev_auxiliary_head.py`; grid `SD/task.py:543-555` | `head_config.radar_head_params.*`, `radar_head_grid_downsample_factor`, `loss_config.radar_head_loss_enabled` | 02 §2.3 |
| Radar queries | `SD/head.py:184-189,241-319`; prepend `SD/fusion_head.py:932-941` | `use_radar_queries`, `num_radar_queries`, `radar_query_score_threshold`, `radar_query_roi_pooling` | 02 §2.3; 04 (planned) |
| Modality dropout (head) | `SD/head.py:215,557-566,892-946`; params `PAR/:121-142` | `fusion_head_params.modality_dropout_params.*` | 02 §2.4 |
| Radar sensor subsets (loader) | `RFT/:44-131` (lists, FOV tables), `:209-316` (transform), `:404-440` (`FixedRadarDropout`); default in `RT/model.py:1051` | `loomy_data_config.common_transforms` | 01 §Sensors; 02 §2.3 |
| Radar subset eval configs (RT5) | `RT5/model.py:950-1034` | `--config_name release_temporal_loomy_trifocal_1v5r_eval_fc1_*` | 02 §5 |
| Prediction FOV filter (torch metrics) | `SD/fusion_head.py:495-521,616-658`; `SD/metrics/access_functions.py:71-76` | via `RadarDropoutInfo` model input (`RFT/:256-269`) | 11 (CF-R-3) |
| FOV sector metrics | `SD/task.py:241,253-258,1380-1395` | `task_configs.sparse_detection.fov_metric_ranges_deg` | 02 §2.8 |
| QNN input converter (dataloader) | `RT/model.py:1261-1303` `add_qnn_converter_to_common_transforms`; `MM/common/data/qnn_input_converter.py:124-223`; radar voxelisation `MM/common/data/vision_multiview_transforms.py:354-383` | `loomy_data_config.common_transforms` (EVALUATE_QNN) | 11 (1V-C1, 1V-C9) |
| QNN embedded eval jobs | `MM/configs/evaluate.py:308-360`; built `RT/model.py:1711-1724` / `:762-775`; trimmed `SDT/model.py:218-219` | `eval_config.qnn_embedded_*_configs` | 11 (1V-C2) |
| Partitions and Bazel targets | `SDT/model.py:259-270,322-335` | `export_config.model_partition`, `publish_config.deployment_to_bazel_mapping` | 02 §2.8 |
| Entry points | `MM/train.py:54`, `MM/evaluate.py:38`, `MM/onnx_evaluate.py:31`, `MM/export.py:99`, `MM/convert.py:406`, `MM/qnn_evaluate.py:35`, `MM/qnn_profile.py:19`, `MM/quantization_check.py:40`, `MM/publish.py:345` | `--config_name`, `--run_mode`, `--environment`, `--input_folder`, `--output_folder`, `--overrides` (`XC/config/config_manager.py:89-152`) | below |
| Integration test (trifocal only) | `xtorch_usecases/tests/xtorch_usecases_tests/multimodal/models/sparse_detection_temporal/test_integration_1v5r.py:39-120` | - | below |
| Local test data | `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/release_multitask` (`RT/model.py:255,973-981`) | `LocalRunOverrides` | 02 §1.3 |

## How do I...

All commands are for the model machine. Paths come from the code; none were run.

**Train.**
`python -m xtorch_usecases.multimodal.train --config_name sparse_detection_temporal_1v5r_loomy_trifocal --run_mode long`
- Always pass `--config_name`: the default is the release config (`CC/:440`).
- `--run_mode short` is the smoke-test size used by the integration test (`test_integration_1v5r.py:50-58`).
- On Kubernetes, check the dataset path. S1 is not rewritten to `/mnt/ada/...` (1V-C3), so you may need `--overrides loomy_data_config.dataset_basepath=...` (inference).

**Evaluate in torch.**
`python -m xtorch_usecases.multimodal.evaluate --config_name <name> --input_folder <train_out> --output_folder <eval_out>` (`MM/evaluate.py:38`; test `:61-78`).
- Outputs include `..._fov_fc1` and `..._fov_radar-only` detection metrics (`SD/task.py:1380-1395`).
- Torch savers keep top-100 (`TC/:285`), not 256 (F-01).

**Export and evaluate ONNX.**
1. `python -m xtorch_usecases.multimodal.export --config_name <name> --input_folder <train_out> --output_folder <export_out>` (`MM/export.py:99`; test `:81-95`). EXPORT uses CONVERT-step settings unless EXPORT is named (`XC/helpers.py:227-228`), so the batch and voxeliser follow the convert values.
2. `python -m xtorch_usecases.multimodal.onnx_evaluate --config_name <name> ...` (`MM/onnx_evaluate.py:31`). ONNX emits top-256.

**Convert to QNN and evaluate or profile.**
1. `python -m xtorch_usecases.multimodal.convert --config_name <name> --input_folder <export_out> --output_folder <convert_out>` (`MM/convert.py:406`; test `:98-114`).
   - Expect 3 subgraphs (SPARSE_DETECTION, RADAR, CAMERA), CPU + HTP backends, 3 SOCs and 665 calibration samples (02 §2.6).
   - The radar voxeliser is off for convert (`RT/model.py:1386`). Voxels come from the dataloader converter.
2. `python -m xtorch_usecases.multimodal.qnn_evaluate ...` (`MM/qnn_evaluate.py:35`).
3. `python -m xtorch_usecases.multimodal.qnn_profile ...` (`MM/qnn_profile.py:19`). DT_FLOW forces val batch 1 when profiling (`RT/overrides/environment.py:204-211`).
- For RT5 eval variants, do not trust QNN KPIs until 1V-C1 is resolved.
- To check that each quantisation key matches a node, see DC-R-08 (no tool exists).

**Switch mono ↔ trifocal.**
Change only `--config_name` (`..._1v5r_loomy` vs `..._1v5r_loomy_trifocal`). They are separate builders, not a flag: `is_trifocal` is internal (`V5/model.py:179`). The two variants differ in more than the camera (02 §5, delta table):
- base builder (mono is deprecated)
- FC1 loss stride (32 vs 16)
- loader streams
- convert `skip_inference`
- quant key slots (`_0` vs `_2`)
- ONNX names

Checkpoints are not interchangeable: the camera backbone topology differs (`RT/model.py:1675-1677` vs `:702-713`; inference).

**Change the radar set.**
- **Evaluate on a subset (no retraining):** use the RT5 eval configs, e.g. `--config_name release_temporal_loomy_trifocal_1v5r_eval_fc1_mrr` (`CC/:277-291`). They replace the loader `FixedRadarDropoutConfig` for evaluate steps only (`RT5/model.py:976-985`). Caveats: CF-R-1 (`fc1_mrr_crr` list), CF-R-3 (QNN metrics not FOV-filtered), 1V-C1 (QNN gets all radars).
- **S1 has no subset configs.** A subset would need a builder change that swaps `loomy_data_config.common_transforms` (the radar FOV entry in `RT/model.py:1051`) with `RT5/model.py:950-961` `update_common_transforms_for_radar_variant`. A list of dataclass transforms is not practical to change with `--overrides` (inference). Propose it via `docs/decisions/`.
- **Train with random sensor dropout:** the code exists (`RandomRadarDropoutConfig`, `RadarVariantDropoutConfig`, `RFT/:345-401`) and is commented out in RT5 (`RT5/model.py:909-912`). The probability dict there would drop each radar with 0.2. Note the semantics: a radar stays active if its draw is above the threshold (`RFT/:368-373`).
- **Different physical radar IDs:** the set is `RADAR_ID_IN_5R` in the external `data_formats` package (`RFT/:22,89`). Changing it is outside this repository.

**Change the radar map resolution (experiment).**
Example: `--overrides task_configs.sparse_detection.radar_data_id=radar_quarter_res export_config.layer_name_mappings.radar_encoder_output=InputDataId.RADAR_QUARTER_RES`. Keep `crop_feature_map_from_level=1`: QUARTER (level 3) is not cropped either way.
- With QUARTER the aux-head factor 2 becomes an identity resize, as the `TC/:289-295` comment intends.
- For FULL, also set `radar_in_channels=32` and the radar head `in_channels=32` (`MME/:178`), and handle the crop (FULL is cropped at level 1).
- Status: inference, not executed.

**Change queries / memory (experiment).**
`--overrides task_configs.sparse_detection.head_config.fusion_head_params.memory_num_tokens=256` (and/or `num_queries`, `num_radar_queries`).
- Keep `Q + TR + R ≥ 256` (`PAR/:307-319`).
- Change `radar_head_params.num_proposals` together with `num_radar_queries` (1V-C5).
- Re-check the QNN overrides: op-counter keys may move (DC-R-08).
- The design rationale for TR = 192 vs 256 is in DC-R-04.

**Find why a box is missing outside the camera FOV.**
Check in order:
1. Loader GT masking (`RFT/:304-314`, FOV_FC1 ±60° ∪ active radar FOVs).
2. Sector assignment (±55.8°, CF-R-9).
3. Radar-query availability (top-32, threshold 0.01, `SD/head.py:280-300`).
4. The F-10 camera constant.
5. Memory eviction at TR = 192 (F-32).

The workbench capture does not support 1v5r yet (DC-R-01 "How to observe").

## Documentation index

| # | File |
|---|---|
| 00 | `00_DOCUMENTATION_PLAN.md` |
| 01 | `01_architecture_overview.md` |
| 02 | `02_configuration_reference.md` |
| 03-08, 12 | planned (see 00) |
| 09 | `09_code_navigation.md` (this file) |
| 10 | `10_glossary.md` |
| 11 | `11_findings.md` |
| GT | `../ground_truth/01`-`12`, findings `../ground_truth/11_findings.md` |
| Design | `../design_study/1v5r/README.md` (DC-R-xx, CF-R-n), `../design_study/queries_temporal/README.md` (DC-Q-xx, CF-n) |

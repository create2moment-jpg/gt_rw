# 12 Export, quantisation and evaluation (online model `sparse_detection_temporal_1v5r`)

Scope: how a trained 1v5r checkpoint becomes ONNX and QNN artifacts (export, partitioning, static shapes, quantisation overrides, calibration), what runs on the device, how the model is evaluated (torch, ONNX, QNN; torchmetrics and evil), and how the resulting numbers compare across backends and with the GT model. GT counterpart: `../ground_truth/12_evaluation_and_visualization_infra.md` (evaluation stack in depth; GT has no QNN path). Design reasoning: `../design_study/1v5r/README.md` DC-R-08, DC-R-09, DC-R-11.

Method: read-only static reading, 2026-11-29. Nothing was exported, converted, calibrated or evaluated; no artifact was inspected. Packages `conversion.*` (the `Converter`, `merge_quantization_overrides`, `rename_quantization_keys`) and `xhelpers.dicts` are imported but **not present** in the reference tree, so their internals are not verifiable. "(inference)" = derived, not observed. "(derivation)" = arithmetic on verified values.

Path aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `SDT/` = `MM/configs/model/sparse_detection_temporal/`, `V5/` = `MM/configs/model/sparse_detection_temporal_1v5r/`, `RT5/` = `MM/configs/model/release_temporal_1v5r/`, `RT/` = `MM/configs/model/release_temporal/`, `LNM/` = `MM/configs/model/layer_name_sub_mappings.py`, `QOL/` = `MM/configs/model/qnn_output_sub_lists.py`, `EVILC/` = `evil/src/evil/config/configs/prototypes/dynamic_objects/`, `RFT/` = `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py`.

---

## 1. Pipeline at a glance

```mermaid
flowchart LR
  CK["TRAIN checkpoint"] --> PS["predict stage on CALIBRATION split<br/>batch 1, torch model<br/>saves MemoryState per frame<br/>MM/common/temporal_state_tensors.py"]
  PS --> EX["EXPORT<br/>conversion sample + 1 state sample<br/>ONNX opset 18, static batch<br/>3 subgraphs + subgraph_specs.json<br/>MM/export.py"]
  EX --> CV["CONVERT<br/>666 calibration states, overrides JSON<br/>full-model QNN (HTP + CPU)<br/>then per-subgraph QNN<br/>MM/convert.py"]
  CV --> QC["QUANTIZATION_CHECK<br/>5 samples, error and weight plots"]
  CV --> EQ["EVALUATE_QNN (HTP)<br/>QNN input conversion in the loader"]
  CK --> ET["EVALUATE_TORCH / EVALUATE_ONNX"]
  CV --> PQ["PROFILE_QNN (BASIC)"]
  ET --> MET["torchmetrics + NPZ -> evil + combined metrics"]
  EQ --> MET
```

Registered builders: `sparse_detection_temporal_1v5r_loomy` (monofocal) and `..._trifocal` (`V5/model.py:244,266`); the export model enum is `SPARSE_DETECTION_TEMPORAL` (`SDT/model.py:238,298`).

---

## 2. Export to ONNX

`MM/export.py:145-309` (`run_export`):

1. Optional check that the composed config differs from the training config only by expected changes (`:165-180`); the base sets `skip_config_check=True` (`RT/model.py:832`).
2. Conversion sample from the calibration partition (`:184-186`). For temporal models the state is generated beforehand by a dedicated torch predict run with **one** calibration sample (`setup_temporal_state_tensors(config, EXPORT)`, `MM/export.py:106`; `MM/common/temporal_state_tensors.py:82-101`), taken out of the sample and passed as the second graph input (`MM/export.py:209-220`).
3. Checkpoint keys `._task_heads.sparse_detection` are renamed to `._temporal_task_heads.sparse_detection` (`:238-252`).
4. `export_to_onnx` with `opset_version = 18` (`MM/configs/convert.py:24`), `onnx_export_dynamic_batch_axis = False` (`MM/configs/convert.py:38`; `MM/configs/export.py:27`), and a `SubgraphExportSetup` with the model partition and the layer-name mappings that define the subgraph boundaries (`MM/export.py:254-276`).
5. Input names are rewritten through `layer_name_mappings` (`:275`); output names are overwritten with `QNN_OUTPUTS` (`:276`; set at `V5/model.py:236`).
6. ONNX post-processing in this order (`MM/export.py:277-301`): `strip_qnn_quant_overrides` (collects decorator-style overrides such as the 16-bit `ReduceMax`/`Sigmoid` in `SD/fusion_head.py:858-867`), `apply_name_rewriters`, `cleanup_and_optimize_onnx(qnn_optimize=True)`, `write_qnn_quant_override_metadata`.

### 2.1 Partition and boundaries

`model_partition = [SPARSE_DETECTION, RADAR, CAMERA]` (`SDT/model.py:259-263,322-326`), Bazel targets `dyo_sparse_query_camera_encoder`, `dyo_sparse_query_radar_encoder`, `dyo_sparse_query_sparse_detection` for SOC8650 (`SDT/model.py:266-270,331-335`). Boundary and input names (`V5/model.py:83-103`):

| Name | Monofocal | Trifocal | Evidence |
|---|---|---|---|
| Radar voxel inputs | `radar_voxel_feat_enc`, `radar_voxel_coords` | same | `LNM/:326-329` |
| Radar → SD boundary | `radar_encoder_output` = `InputDataId.RADAR_HALF_RES` | same | `LNM/:339-341` |
| Camera images | `input_0` (+ `input_intrinsic_params_0`, `input_extrinsics_0`) | `input_0` far, `input_1` mid, `input_2` wide; calibration of the wide view only (`input_*_2`) | `LNM/:103-107,179-183,199-202` |
| Masks | `masks_0` | `masks_0..2` | `LNM/:134-136,187-191` |
| Camera → SD boundary | `vision_image_space_feats_4` = raw node names of the stride-32 `Clip` | `vision_image_space_feats_2` = `InputDataId.CAMERA_FC1_image_features_OutputStride.STRIDE_32_0` | `LNM/:149-154,162-164` |
| Odometry | `input_relative_odometry_relative_egoposes`, `..._ego_timestamps` | same | `LNM/:430-436` |

The monofocal camera boundary is named with slot 4 and refers to explicit ONNX node paths, while every other monofocal name uses slot 0 (candidate 1V-C8).

### 2.2 Static shapes and graph constraints
Everything in the deployed SD graph has a fixed shape (derivation from the code paths): 32 radar proposals via `topk` + `where` (no boolean indexing, `SD/head.py:248-252,283-304`), 480 decoder tokens, `topk(192)` memory and `topk(256)` decode, fixed `B`, one memory frame. Radar-head training outputs and the camera focal head are excluded from the graph (`SD/head.py:403,487-490`). `_query_type_embed_radar` is initialised non-zero so the simplifier keeps the Add that carries its override (`SD/fusion_head.py:749-752`).

---

## 3. On-device inputs and outputs of the SD graph

Inputs (convert `inputs_config`, `V5/model.py:118-140,341-363`; temporal and odometry lists `RT/definitions.py:85-109`):

| Tensor | Layout / type | Notes |
|---|---|---|
| `input_0` (mono) or `input_0..2` (tri) | IMAGE | camera graph; YUV rewriter adds crops (§5) |
| `input_intrinsic_params_0` / `_2`, `input_extrinsics_0` / `_2` (mono / tri) | default | 16-bit overrides (§4) |
| `temporal_state_sparse_detection_token_embedding` | NFC | `[1, 192, 256]`, 16-bit |
| `..._reference_points`, `..._velocities` | NFC | `[1, 192, 3]`, `[1, 192, 2]`, 16-bit float |
| `..._track_indices`, `..._num_misses`, `..._max_track_id` | default | int32 |
| `input_relative_odometry_relative_ego_timestamps` | default | 16-bit float |
| `input_relative_odometry_relative_egoposes` | NFC | 16-bit float |
| `radar_voxel_feat_enc` / `radar_voxel_coords` | NHWC / NFC | radar graph |

Outputs (`QNN_OUTPUTS`, `V5/model.py:74-79`; `QOL/:50-58`): `center [1,256,3]`, `dimension [1,256,3]`, `quaternion [1,256,4]`, `objectness [1,256,1]`, `labels [1,256,1]`, `vehicle_light_probs [1,256,9]`, `velocity_xy [1,256,2]`, `acceleration_xy [1,256,2]`, `yaw_rate [1,256,1]`, `track_id [1,256,1]`, `active_learning_sparse_detection_sum_hard_entropy`, and the six state tensors under their bare names (shapes derived from `XT/nn/heads/object_detection/box3d.py:195-209,318-331`, batch 1 assumed for deployment, inference).

---

## 4. Quantisation

### 4.1 Override composition for 1v5r

`quantization_overrides = deep_merge(QUANT_OVERRIDES_BASE, QUANT_OVERRIDES_CAMERA_FC1, QUANT_OVERRIDES_RADAR, QUANT_OVERRIDES_RADAR_QUERIES)` (`V5/model.py:388-393`), replacing the TC default that used the FC1+TV camera set (`TC/:296-302`). The convert stage reads them from the task config for `SPARSE_DETECTION_TEMPORAL` (`MM/convert.py:367-378,845-850`) and passes them as the override dictionary with `quantization_override_fallback = 0` (`MM/convert.py:640-648`).

| Set | What is forced to 16 bit | Evidence |
|---|---|---|
| Base, temporal inputs | relative egoposes and timestamps (float16); state inputs `reference_points`, `velocities` (float16), `token_embedding` (16-bit fixed) | `SDT/definitions.py:46-51` |
| Base, head internals | `_temp_prediction/*` (float16), `_position_rescaler/*`, the whole `_transformer_decoder/*`, `_prediction_head/_cls_head/*`, `_reg_branch/*` and the per-attribute `_reg_*` MatMuls (float16), `_query_embedder/*` (float16), `_decoder/*` (float16) | `SDT/definitions.py:52-78` |
| Base, op-counter keys | `_prediction_head/Add`, `_cls_head.6/Add`, `_fusion_head/Concat_3`, `Slice_1`, `Slice_2`, `Concat`, `Mul_1`, `Sub`, `Concat_1`, `ReduceMax`, `Sigmoid`, `_memory_manager/TopK` | `SDT/definitions.py:65-84` |
| Base, outputs | `quaternion`, `dimension`, `center`, `objectness`, `velocity_xy` (float16); state outputs `velocities`, `reference_points` (float16), `token_embedding` (16-bit) | `SDT/definitions.py:79-91` |
| Base, params | `_det_range_min`, `_det_range_recip`, `_det_range`, `Expand`, `_temp_prediction/*` | `SDT/definitions.py:93-99` |
| Radar queries | whole `_radar_head/*` 16-bit; prediction-decoder `Sigmoid` and NMS `MaxPool` pinned to `[0, 1]` so the `inputs - max >= 0` comparison sees equal encodings; `_fusion_head/Add_1`, `Clip`, `Mul_2`, `Sub_1`; params `_query_type_embed_radar`, `_radar_query_score_threshold` | `SDT/definitions.py:106-129`; NMS `XT/nn/heads/object_detection/heatmap_nms.py:56-62` |
| Camera FC1 | `input_intrinsic_params_0`, `input_extrinsics_0`, camera-encoder `Concat`, `sparse_detection/Div`, `_cam_calib_embedder/*` | `SDT/definitions.py:162-170` |
| Radar | empty (all entries commented out) | `SDT/definitions.py:172-185` |

Not covered by an explicit override: the FC1 `_cam_embedder` inside cross-attention (present only in the FC1+TV set) and the radar post-sampling projector 64 → 256 (F-75; whether `_transformer_decoder/.*` scopes them depends on ONNX node naming, unverified).

Many keys are op counters (`Slice_1`, `Concat_3`, `Mul_2`, ...), so any code change that adds or removes an op in `FusionHead.forward` can shift them silently (`../design_study/1v5r/README.md#dc-r-08`, inference). The convert stage runs with `skip_quantization_check = False` (`SDT/model.py:257,320`).

### 4.2 Trifocal key renaming
The SDT trifocal builder renames camera keys from slot 4 to 6 on its own overrides (`SDT/model.py:328`; `RT/model.py:1306-1320`), but `V5` then **replaces** the overrides with the FC1 set (slot 0) and renames slot 0 → 2 (`fc1_idx=0`, `V5/model.py:310`), matching the trifocal wide-view calibration inputs `input_*_2` (`V5/model.py:133-136`). Correct order by reading; whether `deep_merge_dicts` copies or aliases the module-level dictionaries (so that the rename could leak into `QUANT_OVERRIDES_CAMERA_FC1` for other configs in the same process) depends on the external `xhelpers` package (not verifiable).

### 4.3 Calibration
- Number of samples: `num_calib_samples = 665` (`SDT/model.py:256,319`, overriding the base 500, `RT/model.py:828,1771`) plus `skip_n_samples = 1` (`RT/model.py:835,1776`).
- Temporal state for calibration: before conversion, a torch predict run over the CALIBRATION split with `batch_size_val = 1` saves the `MemoryState` of every frame (`MM/convert.py:427-429`; `MM/common/temporal_state_tensors.py:42-45,82-101,113-119`; `SD/memory_manager.py:197-207`); the calibrator reads them back per (sequence, frame) (`SD/memory_manager.py:209-237`).
- Calibration sequences are **5 frames long** (`is_convert = CALIBRATION_SAMPLES_PER_SEQ = 5`, `RT/model.py:236,983-988`) with subsampling 1 (`RT/model.py:1004`). One in five calibration samples therefore has the all-zero initial state, and no calibration state is older than 4 frames (derivation). The 16-bit ranges of `token_embedding`, `reference_points` and `velocities` are calibrated on young tracks only (candidate 1V-C9).
- Dataset version for calibration: `Usage.CALIBRATION: 149` (`RT/model.py:967`).
- Calibrator: `MultiModalQnnCalibrator(run_config, data_partition="calib")` for HTP only (`MM/convert.py:614,640-648`).

### 4.4 Other quantisation settings
- Per-row quantisation and per-row quantised bias enabled for `SPARSE_DETECTION_TEMPORAL` (`MM/convert.py:71-85`).
- QAT: only the radar encoder (`RadarEncoderParams.qat=True`, `RT/model.py:396,1387`); the head is post-training quantised (inference: no fake-quant in `SD/`).
- If an `.encodings` file exists next to `convert_from_onnx_path` (QAT export), its encodings are merged into the overrides without overwriting explicit entries (`MM/convert.py:541-546,784-830`).
- Quantisation check: 5 input samples, error and weight plots, no activation histograms (`RT/model.py:802-807`).

---

## 5. Conversion to QNN

`MM/convert.py:406-673`:

1. Targets: `qnn_backends = [CPU, HTP]` (`RT/model.py:827,1769`); SOC models `SOC8650_V73`, `SOC8797_V81`, `SOC8620_V75` (`RT/model.py:836-840,1777-1781`), passed as `soc_models` with `use_native_input_files=True` (`MM/convert.py:421-423`).
2. Trifocal: target shapes and crops for the trifocal FC1 views come from `get_trifocal_fc1_target_crops_and_shapes` (`V5/model.py:287-291`); during conversion they are replaced by the `EVALUATE_QNN` config's values so the YUV input rewriter adds the deployment crop (`MM/convert.py:484-494`; which registered config `load_config_with_overrides` resolves to here was not traced, inference).
3. Full-model conversion from the exported full ONNX with the input converter, default graph and node surgery rules, override update rules and the override dictionary (`MM/convert.py:572-648`). Image masks are used if the graph has `masks_*` inputs (`:574-579`).
4. Subgraph conversion: each subgraph in `subgraph_specs.json` is snipped from the HTP-surgery ONNX, validated, and converted per target; for HTP the full model's quantised artifacts are passed as `src_quantized_model`, so subgraph encodings come from the full-model calibration (`MM/convert.py:193-311`).
5. Subgraph input configs come from `inputs_config`; any subgraph input not listed there (e.g. the boundary tensors `radar_encoder_output`, `vision_image_space_feats_*` of the SD subgraph) defaults to `InputTensorType.IMAGE` (`MM/convert.py:103-131`) (candidate 1V-C10).
6. Smoke test: `infer_box3d` on the QNN artifacts unless `skip_inference` (`MM/convert.py:504-509,705-726`); the trifocal base skips it (`RT/model.py:834`), the monofocal base runs it (`RT/model.py:1775`).

---

## 6. Evaluation configuration

### 6.1 Steps and backends
- `eval_torch_model` true for `evaluate_torch` (`RT/model.py:751`); `eval_full_model` true for `evaluate_qnn` and `visualization_qnn` (full graph rather than the three subgraphs, `RT/model.py:752,1701`); QNN backend HTP for QNN steps.
- Metrics are registered for `Stage.VALIDATE` with `inference_backends = ["torch", "onnx", "qnn"]` (`SD/task.py:1250,1267,1306-1307`).
- Batch: 8 default, 6 for `evaluate_qnn` (trifocal base), 1 for `profile_qnn` (`RT/model.py:1036`); monofocal base 8 for `evaluate_qnn` (`RT/model.py:1529`). For `EVALUATE_QNN`, inputs are quantised in the loader (`SDT/model.py:272-276`).
- Sequences: whole recordings (`RT/model.py:985`); test split version 153 (`RT/model.py:966`).

### 6.2 In-process metrics (torchmetrics)

| Metric | 1v5r setting | Evidence |
|---|---|---|
| Detection (nuScenes-style, BEV centre distance 0.5/1/2/4 m) | predictions = `head.decoder` top-256, objectness ≥ 5e-5; class range 192 m; bins 5 m, working point 0.3 | `SD/task.py:1231-1268`; `TC/:77-107,282` |
| Detection FOV sectors | `fc1` = [-55.8°, 55.8°], `radar-only` = [55.8°, -55.8°] (counter-clockwise, edges inclusive; the second is the 248.4° complement) | `V5/model.py:397-403`; `SD/task.py:1380-1395`; `SD/metrics/detection_metric.py:460-464,930-967` |
| Tracking (motmetrics, 2 m) | active IDs, score ≥ 0.3, predictions in ignore regions removed | `SD/task.py:1270-1320`; `TC/:106` |
| Class confusion | subclass confusion (because `predict_subclasses`) | `SD/task.py:1341-1352` |
| BEV filtering | **off**: `bev_layout_eval = fusion_bev_layout = None` for 1v5r | `SD/task.py:1365`; `TC/:170,288` |
| Prediction FOV filtering | torch only, from `RadarDropoutInfo` (FC1 ±60° ∪ active radar FOVs) | `SD/fusion_head.py:517-521`; `SD/metrics/access_functions.py:71-77` |

### 6.3 evil

`evil_config_selection_name = "alliance_sequential"` (`TC/:162`) selects `dynamic_objects/online_multimodal.yml` (VALIDATE) and `offline_multimodal.yml` (PREDICT) plus the task combined-metric file `box3d_sequential.yml` (`MM/configs/evaluate.py:124-152`; `TC/:270-281`). Inputs are the NPZ files written by `NumpyBevBox3DSaver` (objectness ≥ 5e-5, `TC/:282`; `SD/task.py:722-740`).

| Item | `offline_multimodal.yml` | Evidence |
|---|---|---|
| Datasets in subset `alliance` | `dynamic_objects_bev_multimodal_0_25Hz:18`, `..._2Hz:5`, `ada_auto`, `release_multitask`, `release_multitask_auto` | `EVILC/offline_multimodal.yml:83-88,109-115` |
| `alliance_manual_labels` | `dynamic_objects_bev_multimodal_manual_labels:8`, `release_multitask_manual` | `:116-121` |
| Loader preprocessing | `eval_driving_corridor` | `:103-107` |
| Matching | centre `box_similarity`, `max_dist 10`, thresholds 0.95/0.9/0.8/0.6 (0.5/1/2/4 m), then IoP 0.1 to ignore regions | `:216-233` |
| Confidence threshold | maximises **precision × recall** (GT offline config: F1) | `:235-241`; `../ground_truth/12_evaluation_and_visualization_infra.md` §2.2 |
| Evaluations | PR curves over distance bins [0, 10, 30, 50, 70, 90, 110, 130, 150, 200] m, bb3d match (max depth 50), FP analysis, performance histogram, working point, torch metric | `:243-296` |
| Identities | PassengerCar, LargeVehicle, RidableVehicle, Pedestrian | `:300-307` |
| Subsets run | alliance, alliance_manual_labels, time of day, road type, countries, weather (17) | `:311-317` |

The online config runs `alliance` and `alliance_manual_labels` only (`EVILC/online_multimodal.yml:171`).

### 6.4 QNN embedded evaluation and profiling
The trifocal base defines QNN embedded evaluation jobs per task group (Occupancy, SparseDetection, GMD, SparseDetectionCameraOnly, Lane3d; at most 40,000 samples each) (`RT/model.py:762-775`; `QNN_EMBEDDED_EVAL_MAX_NUMBER_OF_SAMPLES` `RT/model.py:259`; generator `MM/configs/evaluate.py:308-366`), a BASIC profiling job (`RT/model.py:755-757,776-785`) and a sequence runner. The SDT layer removes the last group with the comment "remove last config which corresponds to the occupancy task" and clears the sequence runner (`SDT/model.py:218-219`). The last group is Lane3d, not occupancy, and the groups and their `task_configs.<task>=null` arguments were computed from the release task set, not from the SD-only 1v5r task set (candidate 1V-C11).

---

## 7. Comparability: torch vs ONNX/QNN

| Aspect | Torch evaluation | ONNX / QNN evaluation | Effect on numbers | Evidence |
|---|---|---|---|---|
| Boxes in the NPZ for evil | re-decoded top-**100** | graph output, top-**256** | evil PR tails and working points differ by construction | `SD/callbacks.py:199-211`; `TC/:285,454` (F-67) |
| Boxes in torchmetrics | top-256 | top-256 | same | `SD/metrics/access_functions.py:62-68,106,228` |
| Prediction FOV filter | applied with `RadarDropoutInfo` | not applied (`dropout_info=None`) | identical for the full-5R union that covers 360° (Gen7, derivation); differs for radar-subset variants or Gen5 coverage gaps | `SD/metrics/access_functions.py:71-77` (F-68); `RFT/:91-106` |
| Numerics | fp32 / bf16 torch | 8/16-bit HTP | quantisation error, notably in 16-bit state and scores feeding top-k and the 0.35 / 0.25 tracker thresholds | §4 |
| Temporal state ranges | unbounded | calibrated on ≤ 4-frame-old states | possible saturation on long tracks (hypothesis) | §4.3 |
| Batch | 8 | 6 (trifocal QNN), 1 (profile) | none expected (per-slot state) | `RT/model.py:1036` |
| Input path | torch voxeliser | `use_voxelizer=False` for convert/QNN, QNN input converter in the loader | input quantisation | `RT/model.py:395`; `SDT/model.py:272-276` |

GT side: the GT model has no QNN path and clears its overrides; its ONNX evaluation uses a 300-box saver and the decoded = memory invariant (`../ground_truth/07_inference_and_tracking.md` §3).

## 8. Comparability: 1v5r vs GT numbers

| Aspect | GT | 1v5r | Consequence |
|---|---|---|---|
| Test data | `dyo_ground_truth` (manual + auto) | `release_multitask` test v153 | different scenes and label sources |
| evil config | `offline_ground_truth.yml`, subset `alliance_manual_labels`, F1 threshold | `offline_multimodal.yml`, 17 subsets incl. `alliance`, precision × recall threshold | working points differ even on identical predictions |
| Distance bins | [0, 40, 80, 120, 160, 200, 300] | [0, 10, 30, ..., 150, 200] | per-range curves not aligned |
| Saver cap | 300 | 100 (torch) / 256 (QNN) | different recall ceilings |
| Classes | parent classes | 11 classes, evaluated as 4 parent identities | comparable at parent level only |
| FOV sectors | none | `fc1`, `radar-only` | 1v5r-only KPIs |
| Coverage masking | inert | GT outside FC1 ±60° ∪ radar FOVs masked in the loader | 1v5r GT is a subset of the full annotation |

A like-for-like comparison would need both models on the same split, the same evil config, the same box cap and the same coverage masking (inference, recommendation).

---

## Candidate findings

Not registered; take F-numbers from `../ground_truth/11_findings.md` when confirming. Registered findings relied on: F-67, F-68, F-73, F-75.

| ID | Category | Finding | Evidence | Status |
|---|---|---|---|---|
| F-150 (1V-C8) | QNN/CFG (to check) | Monofocal layer-name mapping names the camera → SD boundary `vision_image_space_feats_4` and binds it to explicit ONNX node paths, while all other monofocal names use slot 0 and the trifocal mapping uses a symbolic tensor name at slot 2. If the node paths drift, the monofocal partition boundary may not resolve. | `V5/model.py:83-91`; `LNM/:149-154,162-164` | Inconsistency confirmed by reading; effect needs an export |
| F-106 (1V-C9) | QNN | Calibration temporal states come from 5-frame calibration sequences (batch 1), so one fifth of the samples carry the zero initial state and none is older than 4 frames; deployment runs unbounded sequences. 16-bit encodings of `token_embedding`, `reference_points`, `velocities` may under-cover long-lived tracks. | `RT/model.py:236,983-988`; `MM/common/temporal_state_tensors.py:82-119`; `SDT/definitions.py:49-51,89-91` | Mechanism confirmed; range effect hypothesis |
| F-153 (1V-C10) | QNN (to check) | `_generate_input_conversion_config` gives every subgraph input that is not in `inputs_config` the type `InputTensorType.IMAGE`; for the SD subgraph this includes the feature boundaries `radar_encoder_output` and `vision_image_space_feats_*`. Whether `IMAGE` changes layout or encoding handling depends on the external `conversion` package. | `MM/convert.py:103-131,251-258`; `V5/model.py:341-363` | Code path confirmed; consequence unverified |
| F-146 (1V-C11) | CFG | `SDT` pops the last QNN embedded-eval group assuming it is occupancy, but the last group is Lane3d; the remaining groups (Occupancy, SD, GMD, SD camera-only) and their `task_configs.<task>=null` arguments were generated for the release task set before `SDT` replaced `TaskConfigs`, so an SD-only 1v5r run may schedule embedded QNN jobs for tasks it does not have. | `SDT/model.py:218-219`; `RT/model.py:762-775`; `MM/configs/evaluate.py:331-342` | Confirmed by reading; DT-flow behaviour not traced |
| F-154 (1V-C12) | EVAL (minor) | For 1v5r `fusion_bev_layout` is `None`, so detection and tracking metrics and the NPZ saver apply **no** BEV-range filter to predictions; GT is range-limited in the loader. Predictions from unclamped memory tokens outside the detection range count as FPs. | `SD/task.py:738,1365`; `TC/:170,288`; `SD/fusion_head.py:505-510,1322` | Confirmed by reading; frequency unmeasured |

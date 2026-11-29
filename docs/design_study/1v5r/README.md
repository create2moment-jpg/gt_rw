# Design study: the 1v5r online camera-radar model (DC-R-xx)

Part of the design study (`../README.md`). This file records the design decisions that are **specific to, or critical for, the online camera-radar consumer** of the sparse-detection head (`SD/`): the radar path, the single-camera handling, the quantisation-driven choices and the multi-task release packaging. Decisions that both consumers share are recorded elsewhere and only linked here: queries and memory in `../queries_temporal/README.md` (DC-Q-xx; radar dynamic queries are DC-Q-03, memory size is DC-Q-05, `memory_num_frames` is DC-Q-08). The GT description is in `../../ground_truth/` (01-12), and the bugs are in `../../ground_truth/11_findings.md` (F-xx).

Status: analysis only, written 2026-11-29 from read-only static reading of the reference project. Nothing was executed, trained, converted or profiled. "(inference)" marks reasoning that the code does not show directly, especially motivations. "(derivation)" marks arithmetic on verified values. Expected effects are hypotheses until measured. `project/tmp/` was not used as a source.

## Path aliases

| Alias | Path (relative to the reference root) |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `PAR/` | `SD/sparse_detection_parameters.py` |
| `S1/` | `MM/configs/model/sparse_detection_temporal_1v5r/model.py` (SD-only 1v5r builders) |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` (multi-task release 1v5r builders) |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/model.py` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `QD/` | `MM/configs/model/sparse_detection_temporal/definitions.py` (quantisation overrides) |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/model.py` |
| `CC/` | `MM/configs/config_collection.py` |
| `LNM/` | `MM/configs/model/layer_name_sub_mappings.py` |
| `GEO/` | `MM/configs/geometry.py` |
| `FPN/` | `MM/components/pointcloud/nn/encoders/lh5_fpn.py` |
| `DRE/` | `MM/components/radar/deep_radar_encoder.py` |
| `MME/` | `MM/components/multimodal_encoder.py` |
| `RFT/` | `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py` |
| `RCFG/` | `xtorch_common/src/xtorch_common/config/radar/definitions.py` |
| `INP/` | `xcontract/src/xcontract/data/definitions/inputs.py` |

---

## 1. What "1v5r" is

### 1.1 Meaning

"1v5r" = **1 vision sensor (the FC1 front camera) + 5 radars**. The builder docstring states it directly: "1 FC1 camera + 5 radars", "disables all TV cameras, keeping only the FC1 camera and all radars" (`S1/:247-250`). The code removes every TV stream, encoder and backbone (`S1/:205-206,215-219,315-325`) and restricts the head to the FC1 camera (`S1/:386`, `TC/:460-484`).

- **Camera ("1v")**: FC1, either *monofocal* (one image, `input_0` + intrinsics/extrinsics, `S1/:118-126`) or *trifocal* (three crops of the same FC1 imager, far/mid/wide, `input_0..2`; "FC1 BEV projection is computed only based on FC1 wide view parameters", `S1/:128-140`; `R1/:205-219`). Metric FOV used for evaluation: ±55.8° ("FOV boundaries of the FC1 wide angle view with cylindrical projection", `S1/:397-403`; `R1/:369-375`).
- **Radars ("5r")**: the 5-radar set `RADAR_ID_IN_5R` (imported from the external package `data_formats`, `RFT/:22,89`; contents **not verifiable** in this repository). The variant names used for sensor subsets (`RFT/:109-126`) and the radar-ID lists (`RFT/:45-89`) imply the set is **one front radar (MRR, or LRR5 on Gen5 hardware) + four corner radars (front-left/right, rear-left/right)** (inference from names: `FC1_MRR_CRF_CRR` = "No dropout in 5R", `RFT/:88-89`). Two radar generations exist with different per-sensor FOV tables (`RFT/:91-106`).
- All radar points are fused into one pillar grid by a single radar encoder (`MME/:762-775`), so the head sees **one radar BEV map**, not five.

### 1.2 Registered variants

| Registered name (`CC/`) | Builder | What differs |
|---|---|---|
| `sparse_detection_temporal_1v5r_loomy` | `S1/:244-263` `get_run_config_loomy` | SD-only, **monofocal** FC1 on top of `SDT/get_run_config_loomy`; override registry `override_registry_sparse_detection_temporal` (`CC/:301-304`) |
| `sparse_detection_temporal_1v5r_loomy_trifocal` | `S1/:266-312` `get_run_config_loomy_trifocal` | SD-only, **trifocal** FC1 on top of `SDT/get_run_config_loomy_trifocal`; trifocal crops/shapes, trifocal layer names, quantisation key rename to view index 2 (`S1/:284-310`) (`CC/:305-308`) |
| `release_temporal_1v5r_trifocal` | `R1/:717-917` `get_run_config_loomy_trifocal` | **Multi-task release** (occupancy mid-range + sparse detection), trifocal FC1, `model=RELEASE` export; default override registry (release) (`CC/:273`) |
| `release_temporal_1v5r_trifocal_latest_dataset` | `R1/:920-947` | Same, but TRAIN reads the latest Loomy index revision (`infer_latest_version_int=True`) |
| `release_temporal_loomy_trifocal_1v5r_eval_fc1_crf_crr` | `R1/:997-1002` | Evaluation-only radar subset: front radar removed |
| `..._eval_fc1_mrr_crr` | `R1/:1029-1034` | Corner-front radars removed |
| `..._eval_fc1_mrr_crf` | `R1/:1021-1026` | Corner-rear radars removed |
| `..._eval_fc1_crr` | `R1/:1005-1010` | Front and corner-front removed |
| `..._eval_fc1_mrr` | `R1/:1013-1018` | Both corner pairs removed |

The five eval variants share `get_eval_run_config_loomy_trifocal` (`R1/:964-994`): for evaluate steps they replace the loader's radar FOV transform with `FixedRadarDropoutConfig(variant)` (`R1/:981-990`); "It is decided to train with 1v5r configuration, the config is only used for evaluation" (`R1/:975`). The variant names follow `RFT/:109-126`; the comments in `RFT/:44-88` describe what each removes.

Related but out of scope: `sparse_detection_temporal_1v_loomy[_trifocal]` (camera-only FC1, a different task `sparse_detection_camera_only` with 3 decoder layers and `MemoryStateType.CAMERA_ONLY`, `MM/configs/model/sparse_detection_temporal_1v/model.py`, `.../task_config.py:90-99`; `CC/:309-315`) and `occupancy_1v5r_loomy_trifocal` (occupancy-only, built on `R1`, `CC/:400`). `MM/configs/model/release_temporal_1v3r/` contains only `__pycache__` (no source) and is not registered; treat as stale.

---

## 2. Configuration chain

Two independent chains produce a 1v5r sparse-detection head. Both end with the same set of 1v5r head edits, which are **duplicated in code** (`S1/:366-403` and `R1/:351-375`), not shared.

```mermaid
flowchart TD
  subgraph SDonly["SD-only chain (S1)"]
    A0["RT get_run_config_loomy[_trifocal]<br/>RT/:1352 / RT/:355<br/>trainer, LR, UW, radar encoder params, loader"] --> A1["SDT get_run_config_loomy[_trifocal]<br/>SDT/:232 / SDT/:284<br/>model=SPARSE_DETECTION_TEMPORAL, TaskConfigs(sparse_detection)<br/>radar_data_id=RADAR_QUARTER_RES, BEV fusion off"]
    A1 --> A2["TC get_sparse_detection_temporal_task_config<br/>TC/:160 / _get_head_config TC/:325<br/>C=256, Q=256, TR=64, radar head on, focal heads on"]
    A2 --> A3["S1 _apply_1v5r_modifications S1/:175<br/>drop TV, FC1-only, inputs/layer names,<br/>radar queries, radar_embed_dim=64, TR=192,<br/>radar-only modality dropout, FOV metrics,<br/>radar_data_id=RADAR_HALF_RES, crop level 1"]
  end
  subgraph REL["Release chain (R1)"]
    B0["R1 _build_task_configs R1/:281<br/>radar encoder (DRO_RELEASE, qat, crop level 1)<br/>occupancy (mid only) + TC task config<br/>radar_data_id=RADAR_HALF_RES, loss_weight 42"] --> B1["same 1v5r head edits inline R1/:351-375"]
    B1 --> B2["R1 data/trainer/training/eval/convert builders<br/>R1/:393-714, assembled R1/:717-917<br/>model=RELEASE, 8 epochs, batch 16, SOC list"]
  end
  A3 --> OV["override registry<br/>S1: sparse_detection_temporal (SHORT, LOCAL, DT_FLOW, KUBERNETES)<br/>R1: release_temporal default"]
  B2 --> OV
  OV --> CLI["CLI --overrides, OmegaConf.to_object, finalize()<br/>(same mechanism as GT, ../ground_truth/02 §1)"]
```

| Layer | S1 (SD-only) | R1 (release) | GT, for contrast |
|---|---|---|---|
| L0 base | `RT/get_run_config_loomy` (mono) or `RT/get_run_config_loomy_trifocal` (tri) | none; R1 builds every block itself | `RT/get_run_config_loomy` |
| L1 model family | `SDT/:232-281` / `SDT/:284-346`: task config, BEV fusion off, CAM split, `NUM_TOTAL_FRAMES=678,296`, 5 epochs, 3 partitions | n/a (`model=RELEASE`, `R1/:845`) | `SDT/:232-281` |
| L2 task config | `TC/:160-322`, `_get_head_config TC/:325-457`, `_get_loss_config TC/:491-514` (all defaults) | same functions, called at `R1/:339-350` | same functions, then overridden by `GT/:187-232` |
| L3 consumer overrides | `S1/:366-403` (+ `S1/:238-239`) | `R1/:351-375` | `_sparse_task_head_gt_overrides` |
| L4 variant | trifocal: `S1/:266-312` | eval radar subsets `R1/:964-1034` | `GT/:472-909` |
| L5-L8 | override registry `override_registry_sparse_detection_temporal` (`CC/:301-308`), CLI, finalize | release override registry (`CC/:273`, default in `_make_config`) | GT registry |

**Build-time coupling (same pattern as GT).** `S1` changes `radar_data_id` from quarter to half resolution and `memory_num_tokens` to 192 *after* `TC` has built the head (`S1/:238,387`). Nothing derived in `TC` depends on those two values (radar `in_channels=64` is the same for both maps, `TC/:331,398`; `MME/:178` uses 64 channels for all but full resolution), so this is consistent (verified by reading). The LR warmup in S1 is computed inside `RT` from the release epoch length and is not rebuilt after `SDT/:194-196` changes `train_epoch_length` (the F-04 mechanism; for S1 the two lengths differ by about 4%, derivation from 650k vs 678k frames, so the effect is small). R1 builds its schedule from its own epoch length (`R1/:502-518,780-786`), so F-04 does not apply to R1.

---

## 3. Effective parameters, side by side

Values are for the TRAIN step on H100 unless stated. "S1" = `sparse_detection_temporal_1v5r_loomy[_trifocal]`, "R1" = `release_temporal_1v5r_trifocal`. GT values are from `../ground_truth/02_configuration_reference.md` (not re-derived here).

### 3.1 Sensors, encoders, geometry

| Parameter | GT (`..._ground_truth_loomy`) | 1v5r S1 | 1v5r R1 | Evidence (1v5r) |
|---|---|---|---|---|
| Cameras in head | TV x4 (s16) + FC1 (s8) | FC1 x1 | FC1 x1 (trifocal) | `S1/:322,386,395`; `R1/:358,367,547` |
| Camera backbone | YOLOv4-tiny, 64 ch | mono: `DEFAULT_CAMERA_BACKBONE_CONFIG` (relu6) with strides {16, 32}; tri: trifocal FC1 RGB backbone {16, 32} | trifocal FC1 RGB backbone (`FC1_TRIFOCAL_BACKBONE_PARAMETERS`, relu6), {16: 64, 32: 64}, no trifocal padding | `RT/:1674-1677`; `RT/:702-712`; `R1/:573-585`; `MM/configs/camera_backbone.py:84-94` |
| Camera stride used by head | TV 16, FC1 8 | 32 (mono: rel. WIDE view; tri: rel. FAR_CROP = 16 rel. WIDE) | 32 rel. FAR_CROP | `TC/:163-164,226-237`; `SDT/:305`; `R1/:343`; `INP/:203-210` |
| Lidar | REF_LIDAR PointPillars + UNet, strides 4/32 | none | none | `SDT/:245`; `R1/:346` |
| Radar in head | none (5v5r1l only) | 5 radars, one fused BEV map | same | `S1/:238`; `R1/:345` |
| Radar encoder | (5v5r1l: DRO, layout GT x4 = 0.5 m, quarter-res map at 1 m) | `RadarEncoderParams` from RT: `DRO_RELEASE`, pillar voxel 0.5 m, LH5 ResNet + FPN, `qat=True`, crop from level 1 | same, built in `R1/:300-326` | `RT/:1383-1405`; `S1/:239`; `R1/:300-326`; `DRE/:132-161`; `FPN/:218-227` |
| Radar map consumed | (5v5r1l: `RADAR_QUARTER_RES`) | `RADAR_HALF_RES` = FPN level 2, 1.0 m, 288 x 96 x 64 (derivation) | same | `INP/:157-162`; `MME/:334-339`; `FPN/:27-38`; `GEO/:49-56` |
| Detection range | x [-96, 192], y [-48, 48], z [-5, 5] m | same extent (`FAR_RANGE_EXTENDED_BEV_LAYOUT`, 1 m cells) | same | `GEO/:49-56`; `TC/:376-383` |
| BEV layout for labels/metrics | `GROUND_TRUTH_BEV_LAYOUT` (0.125 m) | `FAR_RANGE_EXTENDED_BEV_LAYOUT` (1 m) | alliance: `FAR_RANGE_EXTENDED`; occupancy: `MID_RANGE_FRONT80` | `SDT/:233,190`; `R1/:410-413` |
| BEV fusion / camera BEV | off, CAM split | off, CAM split | on for occupancy (`CAM_AND_BEV`, BEV temporal fixed weight 0.0) | `SDT/:201-212`; `R1/:549,586-589` |

### 3.2 Head, decoder, memory

| Parameter | GT | 1v5r (S1 = R1) | Evidence (1v5r) |
|---|---|---|---|
| Embed dim `C` | 512 | **256** (default, not overridden) | `TC/:333,412,427` |
| Radar embedder width `radar_embed_dim` | None (= 512; full-map 64→512 conv) | **64** (full-map 64→64 conv, then 64→256 1x1 *after* sampling) | `S1/:379`; `R1/:354`; `SD/head.py:169-176` |
| Learned queries `Q` | 896 | 256 | `TC/:329,413` |
| Radar queries `R` | 0 (inert, no radar head) | 32, score threshold 0.01, no ROI pooling, content 0 | `S1/:378`; `PAR/:211-215` |
| Memory tokens `TR` | 256 | **192** | `S1/:387`; `R1/:359` |
| Tokens per frame (inference) | 1152 | 480 (derivation) | |
| `memory_num_frames` | 1 | 1 | `TC/:418` |
| Decoder layers / heads / FFN | 4 / 8 / 2048 | 4 / 8 (32-d per head) / 2048 | `TC/:425`; `PAR/:45-57` |
| Cross-attn points / weights | 1 / fixed sum | 1 / fixed sum over 2 maps (1 camera + 1 radar) | `TC/:338,431-432`; `S1/:395` |
| Cross-attn sensor counts | 5 cameras, 2 lidar levels, 0 radar | 1 camera, 1 camera level, 1 radar level, 0 lidar | `S1/:395`; `TC/:335-337` |
| Head `max_detections` (ONNX/decoder top-k) | 256 | 256 | `TC/:454` |
| Task `max_num_detections` (torch savers) | 300 | 100 | `TC/:285` |
| Pool check `Q+TR+R >= max_detections` | 896+256+32 ≥ 256 | 256+192+32 = 480 ≥ 256 | `PAR/:307-319` |
| Tracker high/low/miss | 0.35 / 0.25 / 4 | same | `TC/:421-423` |
| DN | 10 groups, centre noise, threshold 0.7 | same | `TC/:436-442` |
| Subclasses | `predict_subclasses=False`, K = 4 | **True**, K = `DyoLabelClasses.num_valid_classes()` = 11 (4 parents + 7 subclasses incl. 2 placeholders; inference from enum comments) | `TC/:73,372`; `MM/common/data/dyo_label_utils.py:23-57` |
| Focal (camera) heads | off | **1** (FC1), loss weights cls 2, L1 5, GIoU 2, centre 10 | `TC/:374,385-394,502-511`; `TC/:473-482` |
| Radar auxiliary BEV head | off | **on**: 64 ch, grid 2 m (`radar_head_grid_downsample_factor=2`), HeatmapNms 8 m, 32 proposals, focal loss | `TC/:179,289-295,396-405`; `SD/task.py:545-554,657-663`; `PAR/:251-269` |
| Modality dropout | p 0.1, any modality | p 0.1, **radar only** (`droppable_modality_indices=(1,)`), GT filtered to camera FOV on radar drop, steady 11 iterations | `S1/:380-384`; `TC/:443-445` |
| Radar sensor transform in loader | `FixedRadarDropoutConfig(FC1_MRR_CRF_CRR)` (inherited, inert without radar) | same (all 5 radars; GT boxes outside FC1 ∪ radar FOVs masked) | `RT/:1051`; `R1/:897-915` |
| Quantisation overrides | `{}` | `QD` base + FC1 + radar (empty) + radar queries | `S1/:388-393`; `R1/:360-365`; `QD/:28-185` |

### 3.3 Data, schedule, loss, export

| Parameter | GT | 1v5r S1 | 1v5r R1 | Evidence (1v5r) |
|---|---|---|---|---|
| Dataset | `dyo_ground_truth` (5% manual, 95% auto labels) | Loomy `ada` catalog, index revision 6, `LABEL_DYO` stream | same catalog; `_latest_dataset` uses latest revision for TRAIN | `RT/:958-960`; `TC/:117`; `R1/:920-947` |
| Legacy alliance dataset names | - | `dynamic_objects_bev_multimodal_2Hz:5` | `..._0_25Hz:18`; eval adds `..._manual_labels:8` | `SDT/:191`; `R1/:188,417-421` (likely unused by the Loomy path, as F-05 for GT; inference) |
| Frames per epoch | 600,000 | 678,296 | 610,466 | `SDT/:104,194-196`; `R1/:185,461-463` |
| Batch per GPU | 6 (H200 10) | 16 (H200 24) | 16 (H200 24) | `RT/:1035`; `R1/:434` |
| Sequence length / subsampling (train) | 10 / - | 10 / 3 | 10 / 3 | `RT/:983-1005` |
| Epochs | 8 | 5 | 8 | `SDT/:198`; `R1/:466` |
| LR / schedule | 1e-3, wd 0.01, warmup frozen from release (F-04), cosine to 0.001 | same RT schedule (F-04 pattern, small) | 1e-3, wd 0.01, warmup 15% of R1 epoch, cosine to 0.001 | `RT/:1592-1608`; `R1/:502-518` |
| Loss aggregation | UW, post-UW normalisation | same (RT) | same + task weights SD 42.0, occupancy 12.2; iterators SD 9 : occupancy 1 | `R1/:349,382,520-521,874-879` |
| Precision / clip | bf16-mixed / 1.0 | same (RT) | same | `R1/:470-482` |
| Online validation in TRAIN | off | inherited RT | off ("OOM issues") | `R1/:468-469` |
| Export model / partitions | GT, no QNN | `SPARSE_DETECTION_TEMPORAL`; partitions SPARSE_DETECTION, RADAR, CAMERA | `RELEASE`; SPARSE_DETECTION, OCCUPANCY_MID, RADAR, CAMERA | `SDT/:259-263`; `R1/:698-712` |
| QNN | skipped | calibration 665 samples, quantisation check on | HTP + CPU backends, 500 calibration samples, SOCs `SOC8650_V73`, `SOC8797_V81`, `SOC8620_V75` | `SDT/:256-257`; `R1/:677-696` |
| ONNX input names | GT mapping | mono `LAYER_NAME_MAPPINGS_MONOFOCAL`, tri `..._TRIFOCAL` (radar voxels, half-res radar output, FC1 images/masks/feats, egopose, timestamps) | release trifocal mapping incl. dual-res radar outputs, BEV and temporal BEV | `S1/:83-103,231-236`; `R1/:248-276,709` |
| Outputs | top-256 boxes | boxes, motion, AL entropy, tracking state | + occupancy mid-range and temporal BEV state | `S1/:74-79`; `R1/:238-245` |
| Evaluation | evil `alliance_manual_labels`, detection + tracking | evil `alliance_sequential`, detection + tracking + FOV sectors `fc1` / `radar-only` | + QNN embedded eval split per task, QNN profiling (BASIC), QNN sequence runner on 3 fixed DPM schemas, radar-subset eval configs | `TC/:162,270-281`; `S1/:400-403`; `R1/:595-651,964-1034` |

---

## 4. The radar path at a glance

```mermaid
flowchart LR
  PC["5 radars, points with sensor id,<br/>generation, delta_t"] --> FIX["loader FixedRadarDropout(FC1_MRR_CRF_CRR)<br/>keep 5R points; mask GT outside FC1 ∪ radar FOVs<br/>RFT/:298-314"]
  FIX --> VOX["RadarPypillarsVoxelizer<br/>0.5 m pillars, grid 576 x 192<br/>DRE/:138-161"]
  VOX --> RES["LH5 ResNet + FPN (DRO_RELEASE)<br/>out ch (32,64,64,32,64), QAT<br/>FPN/:218-227"]
  RES -->|"fpn_1 (full, cropped to occupancy layout)"| OCC["occupancy BEV fusion (R1 only)"]
  RES -->|"fpn_2 = RADAR_HALF_RES<br/>1 m, 288 x 96 x 64, full range"| DROP["modality dropout (radar only)<br/>SD/head.py:439-441"]
  DROP --> EMB["radar embedder 1x1 64→64, ReLU6<br/>SD/head.py:170,482"]
  EMB --> SAMP["bilinear sample at query xy (per layer)<br/>then 1x1 64→256 projector<br/>SD/head.py:172-176"]
  DROP --> AUX["aux BEV head: conv3x3, resize to 2 m grid 144 x 48,<br/>BevBox3dHead, HeatmapNms 8 m<br/>SD/bev_auxiliary_head.py:55-72"]
  AUX --> RQ["top-32 centres → radar queries<br/>(below 0.01 or padding → origin)<br/>SD/head.py:241-319"]
  RQ --> DEC["decoder tokens [DN | R=32 | Q=256 | TR=192]"]
  SAMP --> DEC
```

---

## Index

| ID | Decision | GT verdict | 1v5r verdict |
|---|---|---|---|
| [DC-R-01](#dc-r-01-radar-representation-and-encoder) | Radar as one fused pillar BEV map, DRO ResNet-FPN, half-res (1 m) map for the head | revisit (5v5r1l) | keep, measure 2 m and multi-level |
| [DC-R-02](#dc-r-02-narrow-radar-embedder-with-post-sampling-projection) | `radar_embed_dim=64` with 64→256 projection after sampling | change (reuse for lidar/radar) | keep |
| [DC-R-03](#dc-r-03-auxiliary-radar-bev-head-and-its-grid) | Auxiliary radar BEV head on a 2 m grid with HeatmapNms (feeds radar queries) | change (5v5r1l: enable) | keep, fix loss masking |
| [DC-R-04](#dc-r-04-decoder-capacity-embed-dim-256-256-queries-192-memory-tokens) | Capacity: C = 256, Q = 256, TR = 192 (480 tokens) | n/a (GT is 512/896/256) | revisit (resolve 256 vs 192) |
| [DC-R-05](#dc-r-05-single-fc1-camera-handling) | Single FC1 camera: restrict helper, trifocal views, one focal head, out-of-FOV queries | n/a | revisit (out-of-FOV leak matters most here) |
| [DC-R-06](#dc-r-06-radar-only-modality-dropout-with-camera-fov-gt-filtering) | Radar-only modality dropout, GT filtered to camera FOV when radar drops | change (adopt GT-filter idea) | keep, fix per-sample paths |
| [DC-R-07](#dc-r-07-radar-sensor-subsets-fov-based-gt-masking-and-eval-variants) | Radar subsets via loader transform; eval-only variants; FOV-based GT/prediction masking | revisit (sensor ablations) | revisit (train with subsets; fix lists) |
| [DC-R-08](#dc-r-08-quantisation-driven-choices) | QNN-driven choices: fixed-sum aggregation, static shapes, 16-bit overrides, `memory_num_frames=1` | change (drop constraints offline) | keep, verify per release |
| [DC-R-09](#dc-r-09-latency-budget-and-deployment-partitioning) | Latency budget and graph partitioning | n/a | not verifiable; keep partitions |
| [DC-R-10](#dc-r-10-multi-task-release-config-sharing) | Multi-task release packaging (occupancy + SD), duplicated 1v5r head edits | n/a | revisit (deduplicate) |
| [DC-R-11](#dc-r-11-evaluation-setup-and-fov-sector-metrics) | Evaluation: FOV sectors, QNN embedded eval, sequence runner | adopt sectors | keep, align FOV constants |

---

## DC-R-01: Radar representation and encoder

**Code:** `MME/:762-775` (`RadarBevEncoder`), `DRE/:108-193` (`get_deep_radar_net_encoder_config`, `DeepRadarNetEncoder`), `FPN/:202-227,326-356` (`LH5NetFPNLike`, crop), `MME/:334-339` (resolution IDs) · **Config:** `radar_encoder_params` (GT: unused by default; 5v5r1l layout GT x4 `GT/:421-430` / 1v5r: `DRO_RELEASE`, `FAR_RANGE_EXTENDED_BEV_LAYOUT`, `qat=True`, `crop_feature_map_from_level=1` `RT/:1383-1405`, `S1/:239`, `R1/:300-326`), `radar_data_id` (GT None / 1v5r `RADAR_HALF_RES` `S1/:238`, `R1/:345` / default `RADAR_QUARTER_RES` `TC/:166`)

### What is implemented
All radar returns of the 5 sensors (after the loader keeps only 5R sensor IDs and accumulates over a time window, `DRE/:87`) are voxelised into **pillars of 0.5 m** on a 576 x 192 grid (`voxel_size = bev_res x 0.5`, `grid = 2 x BEV cells`, `DRE/:138-155`; derivation with the 1 m layout of `GEO/:49-56`). An LH5 ResNet with an FPN-like neck (`DRO_RELEASE`: lateral in `(32,128,128,256,512)`, out `(32,64,64,32,64)`, `FPN/:218-227`) produces levels `fpn_X` at stride `2^(X-1)` on the pillar grid (`FPN/:27-38`). The IDs map as FULL = stride 1, HALF = 2, QUARTER = 4 (`MME/:334-339`), and with 0.5 m pillars HALF = 1.0 m, QUARTER = 2.0 m (`INP/:157-162`).

The head takes **one** map, `RADAR_HALF_RES`: 288 x 96 cells x 64 channels at 1 m (derivation). Cropping: levels `≤ crop_feature_map_from_level` are cropped to the occupancy layout (`FPN/:349-356`). The release default is level 2 (`RT/:1396`), which would crop HALF to the occupancy window; 1v5r sets level 1 (`S1/:239`, `R1/:317`) so that only FULL (used by occupancy BEV fusion, `MME/:864,880`) is cropped and HALF keeps the full 288 m x 96 m extent that the head's `detection_range` normalisation assumes (verified by reading the crop rule; the reason is inference). Sampling: one bilinear sample per query per layer, at the query xy normalised to `detection_range` (`SD/head.py:481-485`; `../ground_truth/05`).

Comparison: GT `5v5r1l` uses a radar layout 4x coarser than the 0.125 m GT layout = 0.5 m cells, so pillars of 0.25 m and a QUARTER map at 1.0 m (derivation from `GT/:421-430`). Both therefore sample radar at 1 m; GT 5v5r1l pays 4x more pillars for the same head-side resolution.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** pillar BEV encoder over fused multi-radar points, one 1 m map | PointPillars (Lang et al., CVPR 2019) style; radar pillar encoders in CRN (Kim et al., ICCV 2023) and RCBEVDet (Lin et al., CVPR 2024) | Dense map, static shapes (fixed voxel count), sensor-agnostic, reuses occupancy encoder | Radar sparsity: most cells empty; 1 m quantises lateral position; Doppler/RCS only as pillar features |
| Quarter-res 2 m map (base SDT default) | base `sparse_detection_temporal` (`SDT/:244`) | 4x fewer cells, aux head identity upsample (`TC/:289-295`) | Coarser localisation for far objects |
| Multi-level radar sampling (half + quarter) | Deformable DETR multi-scale (ICLR 2021) | Context + detail | One more map in the fixed sum; more bandwidth |
| Point-based radar queries/keys (no grid) | RaCFormer (CVPR 2025), CenterFusion (Nabati and Qi, WACV 2021) associates radar points to camera detections | Keeps exact radar positions and Doppler | Variable point counts break static shapes (needs padding); harder on HTP |
| Per-sensor maps | - | Sensor-specific calibration/failure handling | 5x maps, costly |

### Likely motivation (inference)
Reuse of the release radar encoder (same `DRO_RELEASE` model, QAT, used by occupancy) keeps one radar subgraph on target (`DeployableGraphId.RADAR`, `SDT/:259-263`). Half resolution instead of the base quarter resolution is a deliberate 1v5r change (`S1/:238`, `R1/:345`): with a single camera, radar carries most of the localisation outside ±55.8°, so finer radar sampling is worth 4x more map cells.

### Verdict
- **GT (offline):** **revisit (5v5r1l only).** GT does not use radar by default. For 5v5r1l, 0.25 m pillars buy little if the head samples a 1 m map; either sample a finer level or use 1v5r's 0.5 m pillars.
- **1v5r (online):** **keep, measure.** The choice is coherent (crop level 1 is required for HALF to stay full-range). Unmeasured: half vs quarter accuracy/latency, and whether adding a second level to the fixed sum helps.

### Improvement options
1. **A/B half vs quarter** (config: `radar_data_id`, `crop_feature_map_from_level`). Hypothesis: half helps lateral accuracy beyond the camera FOV. Cost: none to test. Experiment: "radar-only" sector mAP and position error vs latency.
2. **Two radar levels** (`cross_attn_num_radar_levels=2`). Hypothesis: better far-range recall. Cost: one more 64-ch map in memory bandwidth, one more sample per query. Risk: fixed sum (F-12) cannot weight levels.
3. **Doppler-aware query motion init.** Hypothesis: radial velocity at radar-query proposals improves first-frame velocity. Cost: decode one more channel in the aux head.

### How to observe it in the workbench
Not observable yet: the capture adapter targets the GT layout (no radar map, `adapters/capture/README.md`; `../queries_temporal/README.md#dc-q-03`). A 1v5r capture would need the `RADAR_HALF_RES` tensor (288 x 96 x 64) and the radar sampling positions, which TRACE does not emit (`../../ground_truth/12_evaluation_and_visualization_infra.md` §9).

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-01` and `MM/components/pointcloud/nn/encoders/lh5_fpn.py:326-356`, write a unit test that builds the 1v5r radar encoder config (`crop_feature_map_from_level=1`) and asserts that the `RADAR_HALF_RES` output covers the full `FAR_RANGE_EXTENDED_BEV_LAYOUT` (288 x 96) while `RADAR_FULL_RES` is cropped."

---

## DC-R-02: Narrow radar embedder with post-sampling projection

**Code:** `SD/head.py:169-176` (`_radar_embedder`, `_radar_sampled_feature_projector`), `:481-485` (`DefAttRadarInput(radar_embedder=...)`) · **Config:** `fusion_head_params.radar_embed_dim` (GT None / 1v5r 64 `S1/:379`, `R1/:354` / default None `PAR/:208`)

### What is implemented
Two-stage radar embedding:

$$ F' = \mathrm{ReLU6}(\mathrm{BN}(W_1 F)),\quad W_1\in\mathbb{R}^{64\times 64}\ \text{on the full map};\qquad f_q = W_2\,\mathrm{sample}(F', p_q),\quad W_2\in\mathbb{R}^{256\times 64}\ \text{per sampled point} $$

If `radar_embed_dim == embed_dim` the projector is `Identity` (`SD/head.py:172-176`), which is the GT case (64→512 on the full map). The code comment states the intent: "Applied after grid sampling, so the expansion to embed_dim only runs on the sampled points" (`SD/head.py:171`).

Cost (derivation): full-map conv 288·96·64·64 = 113 MMAC (1v5r) vs 288·96·64·256 = 453 MMAC if expanded on the map; the post-sample projector costs 480·64·256 = 7.9 MMAC per decoder layer. Memory traffic of the map also drops 4x (64 vs 256 channels). Because 1x1 conv and bilinear sampling are both linear, `W_2·sample(F') = sample(W_2·F')` exactly; only the BN/ReLU6 position differs from a full-width embedder.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** narrow map embed (64), project after sampling | Standard "sample then project" trick (e.g., Deformable DETR value projection is applied per level before sampling; here deliberately after) | ~4x cheaper map embed and bandwidth; mathematically equivalent to full-width linear | Non-linearity only at 64-d |
| Full-width embed on the map (GT) | GT `_loomy` / 5v5r1l | Simple | 64→512 on large maps is costly (GT lidar s4: 3.6 GMAC, `../ground_truth/02` §2.1) |
| No map embed, project raw encoder features after sampling | - | Cheapest | Loses the per-cell non-linearity |

### Likely motivation (inference)
HTP cost and bandwidth: the radar map is the largest head input in 1v5r, and quantised 16-bit transformer paths (`QD/:54`) make wide maps expensive.

### Verdict
- **GT (offline):** **change (cheap win).** Apply the same pattern to the lidar stride-4 map (64→512 on 576 x 192, F-17) and to 5v5r1l radar. Exactness of the linear part means accuracy risk is low; GT training speed improves.
- **1v5r (online):** **keep.**

### Improvement options
1. **GT: `lidar_embed_dim` analogue** (new field mirroring `radar_embed_dim`). Hypothesis: same accuracy, ~3 GMAC/sample saved at GT lidar s4 (derivation from F-17). Cost: small code change. Experiment: GT mAP and step time.
2. **1v5r: measure 32 vs 64.** Hypothesis: radar map entropy is low; 32 channels may suffice. Cost: retrain.

### How to observe it in the workbench
Not observable: sampled radar features are not captured (`12` §9.3).

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-02` and `SD/head.py:166-177,501-524`, add an optional `lidar_embed_dim` to `FusionHeadParams` that mirrors `radar_embed_dim` (narrow map embedder plus post-sampling 1x1 projector), keep the default behaviour identical, and add a test that checks output shapes for embed_dim=512."

---

## DC-R-03: Auxiliary radar BEV head and its grid

**Code:** `SD/bev_auxiliary_head.py:39-106` (`BevAuxiliaryHead`), `SD/head.py:218-239,423-499`, `SD/task.py:545-554` (grid), `:657-663` (loss), `SD/loss.py:147-152` · **Config:** `enabled_radar_head` (GT False `GT/:301` / 1v5r True via `TC/:179`), `radar_head_grid_downsample_factor` 2 (`TC/:289-295`), `radar_head_params` (64 ch, 8 m NMS, 32 proposals; `TC/:396-405`, `PAR/:251-269`), quantisation `QUANT_OVERRIDES_RADAR_QUERIES` (`QD/:106-129`)

### What is implemented
A CenterPoint-style dense BEV head on the radar map: `conv3x3 → ReLU → nn.Upsample(size = grid)` then `BevBox3dHead` and `HeatmapNms` (MaxPool peak extraction) (`SD/bev_auxiliary_head.py:57-78`). The grid is the task BEV layout scaled by the factor: 1 m x 2 = 2 m cells, 144 x 48 (`SD/task.py:545-554`; derivation). NMS kernel: `int(8 m / 2 m) = 4` cells → 9 x 9 MaxPool (`TC/:400-404`). It is trained with its own `BevBox3dLoss` (focal) against `ground_truth.bev` (`SD/task.py:657-663`; `SD/loss.py:147-152`), and its decoded top-32 centres become radar queries (DC-Q-03). At inference its outputs are suppressed so no extra ONNX outputs exist (`SD/head.py:487-490`).

**1v5r-specific:** the `TC` comment says the factor-2 grid "matches" the "native 2 m quarter-res feature map ... so the upsampler is an identity (no Resize op)" (`TC/:289-295`). 1v5r feeds the **half-res 1 m** map (288 x 96), so `nn.Upsample` becomes a 2x bilinear *downsample* to 144 x 48 (verified shapes by derivation; whether QNN maps it to a Resize op is inference). See candidate CF-R-5.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** dense radar heatmap head + MaxPool NMS, proposals only (no gradient through proposals) | CenterPoint (Yin et al., CVPR 2021) heatmap + max-pool NMS; TransFusion (Bai et al., CVPR 2022) heatmap-based query init | Static shapes; extra supervision for the radar encoder; HTP-friendly ops | Extra dense head cost; proposal quality tied to radar-only evidence |
| Head on 1 m grid (factor 1) | - | Finer peaks | 4x cells; MaxPool cost is "dominant HTP cost" per `TC/:293` |
| Head directly on quarter-res map (identity resize) | base SDT | Cheapest | Requires a second radar level in the graph |
| Camera-radar fused proposal head | CRN (ICCV 2023) BEV fusion | Better proposals in the FOV | Needs camera BEV lifting (not present in SD path) |

### Likely motivation (inference)
The single camera leaves most of the area without image evidence. A radar-only proposal head gives data-dependent queries there (DC-Q-03) and an auxiliary loss that shapes the radar encoder. The 2 m grid and the explicit HTP comment show the head was tuned for target cost.

### Verdict
- **GT (offline):** **change for 5v5r1l.** The radar head is disabled even in 5v5r1l (`GT/:529`), so its radar queries are inert (F-15 dead params). Enabling it is the cheapest way to get data-dependent queries in GT.
- **1v5r (online):** **keep, fix.** (a) The radar head loss is not masked for radar-dropped samples or invalid frames (CF-R-4, related to CF-1 in `../queries_temporal/README.md`). (b) Update the comment/cost assumption for half-res input or consume the quarter level for the head (CF-R-5).

### Improvement options
1. **Mask radar head loss on dropped samples** (pass the dropout mask and `valid_frame` to `BevBox3dLoss`). Hypothesis: removes a "predict objects from zero features" target on ~10% of samples. Cost: training only. Experiment: aux-head AP and fusion FP rate.
2. **Feed the head from the quarter level** (no resize) while the decoder samples half-res. Hypothesis: same proposals, one fewer resize. Cost: second radar output in the graph. Experiment: QNN profile (BASIC) of `_radar_head`.
3. **Proposal count/threshold sweep** together with DC-Q-03.

### How to observe it in the workbench
Not observable yet (no 1v5r capture). The radar head output is suppressed at inference (`SD/head.py:489-490`), so ONNX/QNN outputs never contain it; observing it needs a torch eval capture.

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-03`, `SD/loss.py:140-152` and `SD/head.py:557-566`, propose a change that excludes radar-dropped samples and invalid frames from the radar auxiliary head loss, with a unit test where one of two samples has radar dropped."

---

## DC-R-04: Decoder capacity (embed dim 256, 256 queries, 192 memory tokens)

**Code:** `TC/:329-333,412-419` (defaults), `S1/:387`, `R1/:359` · **Config:** `embed_dim` (GT 512 / 1v5r 256 / default 256), `num_queries` (896 / 256 / 256), `memory_num_tokens` (256 / 192 / 64), `radar_embed_dim` (None / 64)

Note on the brief: the only "64" in the 1v5r head is `radar_embed_dim` (DC-R-02). The decoder width is 256 (not overridden by S1/R1; verified at `TC/:333,412,427` and absence of an override in `S1/:366-403`, `R1/:351-367`).

### What is implemented
Tokens per frame at inference: `R + Q + TR = 32 + 256 + 192 = 480` (GT 1152). Decoder cost per frame (derivation, MAC, 4 layers): FFN `2·C·2048·N` = 1.05 M x 480 x 4 ≈ 2.0 G; self-attention projections `4·C²·N` ≈ 0.50 G; attention `2·N²·C` ≈ 0.47 G; total ≈ 3.0 GMAC vs GT ≈ 20 GMAC (derivation using the GT figures of `../ground_truth/02` §2.2 and `../queries_temporal` constants). Memory selection is top-192 of 480 by score (`SD/memory_manager.py:462-463`); decoding is top-256 of 480 (`TC/:454`), so decoded set ≠ memory set (CF-2 in `../queries_temporal/README.md`).

Learned-query density: one per 108 m² over 288 m x 96 m (~10.4 m spacing) vs GT one per 31 m² (`../queries_temporal/README.md` constants). Radar queries compensate where radar sees returns (DC-Q-03).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** C 256, Q 256, TR 192, R 32 | StreamPETR (ICCV 2023) uses 644 queries/256-d on nuScenes (to our knowledge); Far3D adds data-dependent queries for long range | Fits a target budget (inference); 16-bit transformer | Sparse learned coverage over 27,648 m²; 32-d attention heads |
| C 128-192, more queries | - | Coverage ↑ at similar cost | Per-token capacity ↓ |
| Fewer heads (4 x 64-d) | - | Better head dimension | Different HTP tiling (unknown) |
| TR 256 (= decode k) | GT | Decoded = memory invariant | +64 tokens (~+13% tokens, ~+28% attention, derivation) |

### Likely motivation (inference)
Latency and memory on SOC8650/8797/8620 (`R1/:688-692`). 192 = 0.75 x 256 suggests a compromise that keeps the token count at 480 (multiple of 32; possibly HTP-friendly, inference).

### Verdict
- **GT (offline):** **n/a** (GT runs 512/896/256; the ratio study is in DC-Q-01/05).
- **1v5r (online):** **revisit.** Resolve the 256 vs 192 mismatch (decode 192, or memory 256), measure the latency of each option with QNN profiling.

### Improvement options
1. **Decode k = 192 or TR = 256** (config). Hypothesis: consistent IDs for all decoded boxes. Cost: none / +64 tokens. Experiment: ID switches and IDF1 in dense sequences; QNN BASIC profile.
2. **Distil GT → 1v5r** (see section 6). Hypothesis: a 256-d student benefits from GT's richer targets.

### How to observe it in the workbench
Not observable for 1v5r (capture assumes N = 1152). For GT, the Learned vs Tracked tab shows slot occupancy that motivates the TR choice.

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-04` and `docs/design_study/queries_temporal/README.md#dc-q-05`, write a config-only experiment plan (two S1 variants) that removes the decode-256 vs memory-192 mismatch, listing the exact fields and the metrics to compare."

---

## DC-R-05: Single FC1 camera handling

**Code:** `TC/:460-484` (`restrict_to_single_camera`), `S1/:315-325,386,395`, `R1/:358,367`, `SD/head.py:167-168,780-792` (`CameraEmbedder`, calibration embed), `SD/deformable_cross_attention.py:268-292,687-701` (projection, invalid points) · **Config:** `num_cams={FC1: 1}` (`S1/:322`; `R1/:547`), `cross_attn_num_cameras=1`, `camera_data_ids=(FC1,)`, trifocal `camera_feature_map_strides_ref_views=(WIDE, FAR_CROP)` (`SDT/:305`; `R1/:343`)

### What is implemented
The task config is first built for two camera streams (TV + FC1) and then reduced in place: `restrict_to_single_camera` picks the FC1 index in `CameraOrder` (TV before FC1, `SD/definitions.py:584-589`) and keeps only that stride, focal head params and focal loss stride (`TC/:467-484`). The cross-attention reduction then sums **2 sampled maps** (1 camera + 1 radar). The trifocal backbone processes the far/mid/wide crops of FC1 and the head samples one stride-32 FC1 feature map (`LNM/:162-164`) using the **wide-view** intrinsics/extrinsics only (`S1/:133-136`) (how the trifocal views are combined into that map was not traced; inference). The single focal head supervises the FC1 feature map (loss stride 16 relative to the WIDE reference, derivation `TC/:226-233`, `INP/:203-210`).

Consequence for out-of-view sampling: with ±55.8° horizontal FOV, every query outside the FC1 sector projects outside the image; it then receives the constant `ReLU6(calib_embed)` vector instead of zero (F-10 mechanism, `SD/head.py:790-791`). For 1v5r this is the **majority** of the azimuth (the "radar-only" sector is 248.4° of 360°, derivation), so the fixed sum gives "radar + constant" for most queries.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** build multi-camera config, restrict to FC1 in place | - | Reuses one task-config builder | Order-dependent index logic; easy to desynchronise (two copies of the 1v5r edits, DC-R-10) |
| Dedicated single-camera task config | 1v camera-only task (`sparse_detection_camera_only`) | Explicit | Another code path |
| Explicit camera visibility mask in cross-attn | BEVFormer-style "hit views" masking (Li et al., ECCV 2022) | Removes F-10 constant bias | Needs a mask op on target (cheap: projection already computed) |

### Likely motivation (inference)
Minimal divergence from the base SDT config (which is the 5-camera release), so improvements to `TC` reach 1v5r automatically.

### Verdict
- **GT (offline):** **n/a** (multi-camera; F-10 still applies at FOV borders).
- **1v5r (online):** **revisit.** F-10 is likely more harmful here than in GT because most queries are out of the camera FOV and the fixed sum cannot down-weight the constant. A visibility-masked camera term is QNN-cheap.

### Improvement options
1. **Zero out-of-view camera samples** (multiply by a validity mask from the projection). Hypothesis: less bias in the radar-only sector; better calibrated scores. Cost: one Mul per layer. Experiment: "radar-only" FOV metric, FP rate at FOV borders.
2. **Make the 1v5r head edits one function** (DC-R-10) so the restrict step cannot drift between S1 and R1.

### How to observe it in the workbench
Not observable for 1v5r. For GT, out-of-view behaviour is in the FP/FN Investigation card (per-camera visibility, if captured; see `12` §9).

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-05`, `SD/deformable_cross_attention.py:268-292,687-701` and finding F-10, implement an optional per-camera validity mask that zeroes the embedded camera sample for points projecting outside the image, keep ONNX-static shapes, and add a test with one in-view and one out-of-view query."

---

## DC-R-06: Radar-only modality dropout with camera-FOV GT filtering

**Code:** `SD/head.py:557-566` (filter on dropout), `:795-826` (`filter_fusion_gt_to_camera_fov`), `:892-946` (`ModalityDropout` training flags), `SD/loss.py:86-94` (same filter in the loss) · **Config:** `modality_dropout_params.probability` 0.1, `droppable_modality_indices=(1,)`, `filter_gt_to_camera_fov_on_radar_dropout=True` (`S1/:380-384`; `R1/:355-357`), `steady_dropout_iterations=11` (`TC/:444`)

### What is implemented
In training, with probability 0.1 per sample (never all samples: the minimum draw is always kept, `SD/head.py:929-930`), the radar map is zeroed for 11 consecutive steps (`:927-945`). Only radar can be dropped (camera index 0 is not droppable). For dropped samples the fusion GT (including DN targets) keeps only boxes with `camera_visibility_mask` (FC1 FOV with occlusion filtering, per docstring) (`SD/head.py:795-826`); the loss applies the same filter again (`SD/loss.py:86-94`, idempotent). Not filtered: the radar auxiliary head loss (CF-R-4) and the radar queries built from the zeroed map (CF-1 in `../queries_temporal/README.md`).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** drop radar only, restrict targets to what the camera sees | Modality dropout is common in fusion robustness work (e.g., BEVFusion-style sensor-failure training; to our knowledge) | Teaches graceful degradation to camera-only without asking the impossible | Only whole-radar outages; per-sensor outages are handled elsewhere (DC-R-07) |
| Drop camera too | GT default (any modality) | Robust to camera failure | For 1v5r, camera-dropped targets would need radar-FOV filtering |
| Per-sensor random radar dropout | `RandomRadarDropoutConfig` exists, commented out (`R1/:897-915`) | Matches real partial outages | Not active in training |

### Likely motivation (inference)
Radar outages are realistic on the vehicle and the camera is the primary sensor in its FOV. Filtering GT avoids training the head to hallucinate objects it cannot sense.

### Verdict
- **GT (offline):** **change (adopt the filtering idea).** GT drops any modality with p 0.1 but keeps all GT, i.e. it asks the model to find lidar-only objects with cameras only. A "filter GT to the remaining sensors' coverage" rule (lidar-dropped → camera FOV; camera-dropped → lidar range) is the analogue.
- **1v5r (online):** **keep, fix the per-sample paths** (radar queries CF-1, radar head loss CF-R-4, steady period vs sequence CF-6).

### Improvement options
1. Per-sample masking for radar queries and the radar head loss (see DC-R-03, DC-Q-03).
2. Enable `RandomRadarDropoutConfig` in training (DC-R-07).

### How to observe it in the workbench
Not observable: dropout masks are training-time only.

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-06` and `SD/head.py:795-826,892-946`, design the GT analogue: when lidar is dropped for a sample, filter fusion GT to the camera visibility mask; list the code changes and a unit test."

---

## DC-R-07: Radar sensor subsets, FOV-based GT masking and eval variants

**Code:** `RFT/:45-131` (variant lists, per-generation FOV tables, `FOV_FC1`), `:171-194` (`is_within_range`), `:298-314` (point and GT filtering), `:404-426` (`FixedRadarDropout`), `R1/:897-915,950-994`, `RT/:1051`, `SD/fusion_head.py:495-521,606-658` (prediction filtering with `dropout_info`), `SD/metrics/access_functions.py:71-76,111` · **Config:** loader `common_transforms` `FixedRadarDropoutConfig(FC1_MRR_CRF_CRR)` (train and default eval) / `FixedRadarDropoutConfig(variant)` (eval configs); `fusion_head_params.radar_fov_transformation_parameter` (set by eval configs, `R1/:986-992`, never read)

### What is implemented
The loader transform keeps radar points only from the active sensor IDs (others become NaN, `RFT/:137-168`) and **masks GT boxes** whose centre azimuth (from the ego origin) is outside `FOV_FC1` (±60°) ∪ the FOVs of active radars (`RFT/:304-314`). It also attaches `RadarDropoutInfo` (active IDs, generation) to the model inputs (`RFT/:256-269`), which the torch metric path uses to drop **predictions** outside the same union (`SD/fusion_head.py:517-520`; `access_functions.py:111`). In training the variant is always the full 5R set (`R1/:907`); a random per-sensor dropout exists but is commented out ("to be activated in testing", `R1/:909-912`), and the `probabilities` dict is unused (`R1/:898-908`). Radar subsets are therefore **evaluated** but never trained.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** fixed subset per eval config, FOV-masked GT and predictions | - | Measures degradation per sensor configuration with consistent GT | Model never sees subsets in training; masking by centre azimuth from ego origin, not by sensor mounting position |
| Train with `RandomRadarDropout` / `RadarVariantDropout` (exist) | - | Robustness to partial outages | Needs agreed probabilities; hides FOV gaps if GT also masked |
| Ignore regions instead of removing GT | evil/metric ignore logic | Penalises neither side for unsensed areas | More bookkeeping |

### Likely motivation (inference)
Product variants with fewer radars (names like `fc1_mrr`, `fc1_crr`) may be deployed on cheaper trims; the team wanted one model and per-variant KPIs ("It is decided to train with 1v5r configuration", `R1/:975`).

### Verdict
- **GT (offline):** **revisit.** The same transform already runs in GT's loader (inherited `RT/:1051`) but is inert without radar. For GT 5v5r1l it would silently mask GT outside radar+FC1 FOVs if a subset were selected; for the full set the Gen5/Gen7 unions cover 360° (derivation from `RFT/:91-106`), so it is harmless.
- **1v5r (online):** **revisit.** (a) `RADARS_IN_FC1_MRR_CRR` lacks `MRR_FRONT` (CF-R-1). (b) The QNN path gets no `dropout_info`, so QNN predictions are not FOV-filtered while GT is (CF-R-3). (c) `radar_fov_transformation_parameter` is dead (CF-R-2). (d) Training never sees subsets.

### Improvement options
1. Fix the variant list and add a test per variant/generation (CF-R-1).
2. Pass `RadarDropoutInfo` into the QNN metric path, or filter predictions in the metric by the configured variant (CF-R-2/3).
3. Train with `RadarVariantDropoutConfig` at low probability. Hypothesis: smaller KPI drop on subset variants. Experiment: the five eval configs.

### How to observe it in the workbench
Not observable: the workbench has no radar/variant awareness. The eval configs themselves are the instrument (evil KPIs per variant).

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-07` and `xtorch_common/.../radar_fov_transformation.py:44-126`, write a parametrised unit test that, for each `ModelVariant` and both radar generations, checks that the active sensors match the variant's comment (e.g. `fc1_mrr_crr` keeps the front radar) and report any variant that fails."

---

## DC-R-08: Quantisation-driven choices

**Code:** `QD/:28-185` (override dictionaries), `SD/head.py:241-319` (static radar top-k), `SD/fusion_head.py:745-753` (radar type embedding init), `:847-875` (`_compute_max_scores` with 16-bit decorators), `SD/memory_manager.py:462-463` (TopK), `SD/deformable_cross_attention.py:603-610` (fixed sum) · **Config:** `cross_attn_compute_weights=False` (`TC/:338`), `avoid_softmax=True` (`PAR/:64`, unused without weights), `memory_num_frames=1` (`TC/:418`), `quantization_overrides` (`S1/:388-393`), `RadarEncoderParams.qat=True` (`R1/:304`), `use_voxelizer=False` for convert/QNN (`R1/:303`)

### What is implemented
- **Fixed-sum aggregation** over sampled maps (no `AttentionPredictor`), so `avoid_softmax` (ReLU6/count instead of softmax) is irrelevant in both consumers (`../ground_truth/02` §2.3; F-12). Shared with GT: this is a release-level decision inherited by both.
- **Static shapes everywhere**: radar proposals via `topk` + zero padding + `where` thresholding, "required for ONNX compatibility — boolean indexing, `.item()` ... produce data-dependent shapes" (`SD/head.py:248-252`); memory via TopK (`SD/memory_manager.py:463`); fixed `max_detections` top-k decoding; batch axis fixed at export (`../ground_truth/02` §6). `memory_num_frames=1` "breaks onnx" if higher (`SDT/:399`; DC-Q-08).
- **16-bit islands** in an otherwise 8-bit graph: odometry and memory-state inputs/outputs, the whole transformer decoder, prediction head, query embedder, decoder, top-k scores (`QD/:43-99`); radar head, its Sigmoid/MaxPool pinned to [0, 1] so HeatmapNms compares equal encodings (`QD/:106-128`); FC1 calibration inputs and calibration embedder (`QD/:162-170`). `QUANT_OVERRIDES_RADAR` is empty (all commented out, `QD/:172-185`).
- **QNN-aware parameter init**: `_query_type_embed_radar` is initialised to 1e-6·randn instead of 0 because "the onnx simplifier will optimize away the addition ... which will break quantization overrides" (`SD/fusion_head.py:749-753`).
- **QAT** in the radar encoder (`R1/:304`; `FPN/:387-388` fake-quant on residual adds). The decoder is not QAT (no evidence of fake-quant in `SD/`; inference).
- Many overrides address ONNX node names by **op counters** (e.g. `/_fusion_head/Slice_1_output_0`, `Concat_3`, `Mul_2`, `QD/:67-77,116-119`), so any code edit that inserts an op can silently shift them (inference; the convert step has `skip_quantization_check=False`, `SDT/:257`, which may catch some cases).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** post-training quantisation with hand-written 16-bit islands, QAT only for radar encoder | Integer-arithmetic-only inference (Jacob et al., CVPR 2018) | Works with QNN HTP; precision where needed | Fragile node-name keys; decoder not QAT |
| QAT for the decoder | - | Smaller PTQ gap | Training cost, BN/LayerNorm handling |
| Learned weighted aggregation with `avoid_softmax` | implemented in code (`PAR/:41-42`) | Sensor weighting (F-12) | More ops; F-16 latent bug with P > 1 |

### Likely motivation (inference)
Target is Qualcomm HTP via QNN (`R1/:679,688-692`). HTP favours static shapes, 8-bit, and avoids softmax/data-dependent indexing.

### Verdict
- **GT (offline):** **change.** None of these constraints apply offline; GT already clears the overrides (`GT/:230`) but keeps fixed-sum, single-point sampling and `memory_num_frames=1` (F-12, F-20). These are the GT-side "unlock" opportunities (DC-F, DC-Q-08).
- **1v5r (online):** **keep, verify per release.** Add a check that every override key matches a node in the exported graph, because op-counter keys drift.

### Improvement options
1. **Override key validation** (fail the convert step if a key matches no node). Cost: tooling only.
2. **Visibility-masked camera term** (DC-R-05) as the cheapest QNN-friendly sensor weighting.
3. **Weighted aggregation with `avoid_softmax`** behind a flag, after fixing F-16. Experiment: QNN latency and mAP.

### How to observe it in the workbench
Not observable: QNN artifacts are not ingested. `callbacks_comparison.py` (torch vs ONNX tensor comparison, `12`) is the nearest existing tool.

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-08` and `MM/configs/model/sparse_detection_temporal/definitions.py`, write a script (read-only on the reference) that loads an exported ONNX model and lists quantisation override keys and regexes that match no node name."

---

## DC-R-09: Latency budget and deployment partitioning

**Code:** `SDT/:259-270` (partitions, Bazel mapping), `R1/:698-712`, `R1/:609-651` (profiling, sequence runner), `TC/:289-295` (only explicit HTP-cost comment) · **Config:** `export_config.model_partition`, `publish_config.deployment_to_bazel_mapping`, `eval_config.profiling_level` (BASIC for `PROFILE_QNN`, `R1/:609-611`), `soc_models` (`R1/:688-692`)

### What is implemented
The SD-only model is exported as three deployable graphs: camera encoder, radar encoder, sparse detection head (`SDT/:259-270`); the release adds occupancy mid-range (`R1/:703-708`). Bazel targets are `dyo_sparse_query_{camera_encoder,radar_encoder,sparse_detection}` (`SDT/:266-270`). Profiling runs as a separate DT-flow job with `QnnProfilingLevel.BASIC` (detailed profiling "getting stucked", `R1/:627-637`). A QNN sequence runner replays three fixed DPM recordings (`R1/:196-200,638-645`).

**No numeric latency budget, target FPS or per-graph time limit exists in the reference code** (searched `MM/configs` and `SD/` for latency/budget/fps; only metric "fps" = false positives). The budget is therefore **not verifiable** here.

### Options
| Option | Pros | Cons |
|---|---|---|
| **Implemented:** per-sensor encoder graphs + head graph | Encoders can run on arrival; head consumes cached features and state | Inter-graph tensors (radar map 288 x 96 x 64, camera feats) cost bandwidth |
| Single graph | Fewer transfers | No pipelining |

### Verdict
- **GT:** n/a.
- **1v5r:** **keep partitions; make the budget explicit.** Without a documented budget, choices like TR = 192 or half-res radar cannot be judged. Recommend recording QNN BASIC profiles per graph alongside KPIs.

### How to observe it in the workbench
Not observable (no profiling ingestion).

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-09`, draft a table template for per-graph QNN latency (camera encoder, radar encoder, sparse detection) per SOC that the team can fill from the `PROFILE_QNN` job outputs, and list which config knobs (DC-R-01..04) each row should be re-measured for."

---

## DC-R-10: Multi-task release config sharing

**Code:** `R1/:281-390` (`_build_task_configs`), `:874-881` (iterators), `S1/:175-241,366-403` (SD-only edits) · **Config:** `TaskConfigs(occupancy, sparse_detection)`, task `loss_weight` 42.0 / 12.2, iterator weights 9 / 1, shared `radar_encoder_params`

### What is implemented
R1 trains one network with a shared trifocal FC1 backbone (strides 16 and 32; SD uses 32, occupancy uses the BEV projection, `R1/:522-530,573-585`) and a shared radar encoder (crop level 1 so occupancy gets cropped FULL and SD full-range HALF, DC-R-01), plus two heads. Losses are uncertainty-weighted (Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics", CVPR 2018) with extra task weights SD 42.0, occupancy 12.2 (`R1/:349,382`) and sampling weights SD 9 : occupancy 1 (`R1/:878-879`). S1 is an SD-only variant for faster iteration (inference). The 1v5r head edits exist **twice**, inline in `R1/:351-375` and as `_apply_1v5r_sparse_detection_config` in `S1/:366-403` (identical today, verified by reading).

### Options
| Option | Pros | Cons |
|---|---|---|
| **Implemented:** separate SD-only and release builders, duplicated head edits | Independent iteration | Drift risk between the two copies (e.g. a future change to TR or dropout in one only) |
| One shared `apply_1v5r_head(task_config)` used by both | Single source of truth | Small refactor |

### Verdict
- **GT:** n/a (GT is SD-only).
- **1v5r:** **revisit (deduplicate).** Also: S1 results do not transfer 1:1 to R1 (different epochs 5 vs 8, frames, multi-task gradients, `model` type for export).

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-10`, refactor `release_temporal_1v5r/model.py:351-375` and `sparse_detection_temporal_1v5r/model.py:366-403` into one shared function, and add a test that the composed SD head configs of both registered configs are equal on the head fields."

---

## DC-R-11: Evaluation setup and FOV-sector metrics

**Code:** `SD/task.py:241,253-258,1380-1396` (FOV metrics), `SD/metrics/detection_metric.py:460-464,930-960` (sector semantics), `TC/:77-107,270-281` (metric configs, evil), `R1/:595-651` · **Config:** `fov_metric_ranges_deg={"fc1": [-55.8, 55.8], "radar-only": [55.8, -55.8]}` (`S1/:400-403`; `R1/:372-375`)

### What is implemented
Besides the global detection and tracking metrics (same as GT, `12`), 1v5r adds one detection metric per sector. Sectors are swept counter-clockwise from start to end with inclusive edges (`detection_metric.py:460-464`), so `[55.8, -55.8]` is the 248.4° complement of the camera sector (derivation). Both predictions and GT are filtered by box-centre azimuth from the ego origin. Evil uses `alliance_sequential` (`TC/:162`). R1 additionally runs QNN embedded evaluation split per task, profiling, and a sequence runner (`R1/:612-645`).

Inconsistency: the camera FOV used for GT masking in the loader is ±60° (`RFT/:129-131`), the metric sector is ±55.8°. Boxes between 55.8° and 60° count as "radar-only" in the metric but as camera-visible for GT masking (minor; CF-R-9). The `SD/task.py:238-240` comment example (`"front": [30, -30]`) contradicts the documented CCW semantics (that range is the rear sector) (doc nit).

### Verdict
- **GT (offline):** **adopt sectors.** GT has no sector metrics. Per-sector (per camera, lidar-only range) KPIs would localise GT weaknesses cheaply.
- **1v5r (online):** **keep, align FOV constants** (one constant for loader and metric).

### How to observe it in the workbench
The workbench's per-detection TP/FP reconstruction (`12` §4, `_match_boxes`) can compute sector metrics offline for GT runs; not for 1v5r yet.

### Ask an assistant
- "Using `docs/design_study/1v5r/README.md#dc-r-11` and `SD/metrics/detection_metric.py:930-960`, propose `fov_metric_ranges_deg` for the GT config (one sector per TV camera and FC1) and explain how to set them without changing GT training."

---

## 5. Transfer opportunities

### 5.1 What GT can learn from 1v5r

| # | Opportunity | From | Expected effect (hypothesis) | Cost | Notes |
|---|---|---|---|---|---|
| G1 | **Enable radar head + radar queries in GT 5v5r1l** | DC-R-03, DC-Q-03 | Data-dependent queries beyond camera/lidar coverage; uses dead params (F-15) | Config (`enabled_radar_head=True`, `radar_head_loss_enabled=True`) + retrain | Use the 1v5r settings as a starting point (K 32, 2 m grid, 8 m NMS); GT can afford K 64-128 |
| G2 | **Lidar heatmap queries** (same mechanism, lidar BEV) | DC-R-03 pattern | Recall where learned points are sparse; fixes "fixed learned points" assumption (01 §Key assumptions 1) | Medium code (generalise `_extract_radar_queries` to any BEV head) | Highest-value GT transfer; see DC-Q-01 |
| G3 | **Narrow embedder + post-sampling projection** for lidar (and radar) | DC-R-02 | Same accuracy, several GMAC/sample saved on the stride-4 lidar map | Small code | Exact for the linear part |
| G4 | **GT filtering under modality dropout** | DC-R-06 | Cleaner targets when a modality is dropped | Small code | GT currently keeps all GT on dropout |
| G5 | **FOV-sector metrics** | DC-R-11 | Localises GT failure regions (per camera, lidar-only range) | Config only | No training impact |
| G6 | **Sensor-subset evaluation configs** (lidar off, TV off, radar off) | DC-R-07 | Quantifies dependence of GT labels on each sensor (important for auto-label trust) | Config + eval | Reuse `drop_*_in_inference` flags (`PAR/:136-140`) |
| G7 | Half-res-like radar sampling at 0.5 m pillars | DC-R-01 | Same 1 m head resolution as 5v5r1l at 1/4 the pillars | Config | Only 5v5r1l |

### 5.2 What 1v5r can learn from GT

| # | Opportunity | From | Expected effect (hypothesis) | Cost | Notes |
|---|---|---|---|---|---|
| O1 | **GT as teacher**: distil GT boxes/scores (or query features) into 1v5r | GT model | Better far-range and dense-scene performance at fixed size | Training pipeline | GT already produces 95% of its own training labels; the same auto-labels can densify 1v5r supervision (1v5r trains on 0.25 Hz-labelled data per the alliance dataset names, `R1/:188`) |
| O2 | **Decoded = memory invariant** (TR = decode k) | GT (256/256) | Consistent IDs for every output box (CF-2) | Config | Latency trade-off (DC-R-04) |
| O3 | **Larger query budget** where cheap: radar queries 32 → 64 | GT's dense query coverage | Recall in dense radar-only scenes | +32 tokens | DC-Q-03 |
| O4 | **Parent-class-only training** ablation | GT `predict_subclasses=False` | Isolates whether 11-way subclass logits cost parent-class AP | Config | Inference; unmeasured either way |
| O5 | **Not transferable**: offline refinement, future frames, bidirectional tracking, multi-pass inference, larger C | GT/offline literature (Qi et al., "Offboard 3D Object Detection from Point Cloud Sequences", CVPR 2021; DetZero, ICCV 2023) | - | - | 1v5r is causal and latency-bound; only the *training-time* use of offline outputs (O1) carries over |
| O6 | **Lidar-free GT is not a teacher for radar artefacts**: GT default has no radar, so radar clutter (guard rails, bridges) is not modelled by the teacher | - | Distillation may under-suppress radar ghosts | - | Prefer GT 5v5r1l as teacher if O1 is pursued |

### 5.3 Shared fixes that help both
F-02 (DN class factor not forwarded), F-21 (focal matching vs loss), F-30 (DN negatives), F-12/F-13 (single point, no refinement) and F-32 (eviction) all live in shared `SD/` code and therefore affect 1v5r too (verified that 1v5r uses the same `TC` loss config, `TC/:491-514`, and the same task construction).

---

## 6. Candidate code-level issues (not registered as F-numbers)

IDs `CF-R-n` avoid collision with `CF-1..6` in `../queries_temporal/README.md` (CF-1 radar-dropout guard, CF-2 decode 256 vs memory 192, CF-6 steady dropout vs sequences also concern 1v5r).

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| CF-R-1 → F-69 | BUG (eval, likely) | `RADARS_IN_FC1_MRR_CRR` ("Without both corner-front radars") contains `LRR5_FRONT`, `LRR_FRONT`, rear LRRs and rear corners but **not `MRR_FRONT`**, while `FC1_MRR_CRF` and `FC1_MRR` include it. On Gen7 data (FOV table has `MRR_FRONT`, no LRR) the `fc1_mrr_crr` eval drops the front radar points and masks GT to FC1 + rear-corner FOVs. | `RFT/:54-62,64-71,81-86,100-106` | Confirmed by reading; actual Gen7 IDs live in external `data_formats` (unverified) |
| CF-R-2 → F-70 | CFG (dead) | `fusion_head_params.radar_fov_transformation_parameter` is set by every eval variant but read nowhere in the reference. | `R1/:986-992`; only definition `PAR/:231` (repo-wide grep) | Confirmed |
| CF-R-3 → F-68 | EVAL | Prediction FOV filtering uses `RadarDropoutInfo` only for `SparseDetectionHeadOutput` (torch); the QNN/ONNX tuple path gets `dropout_info=None`, while GT is masked in the loader. Under subset variants, torch and QNN KPIs are not comparable (QNN gets extra FPs in unsensed sectors). | `SD/metrics/access_functions.py:71-76,111,232`; `RFT/:304-314`; `SD/fusion_head.py:517-520` | Mechanism confirmed; effect depends on whether coasting tracks/learned queries fire there |
| CF-R-4 → F-62 | BUG (training) | Radar auxiliary head loss ignores radar dropout and `valid_frame`: on dropped samples it is trained to predict all BEV GT from zeroed features. | `SD/loss.py:147-152` (no mask passed); `SD/head.py:439-452` | Confirmed by reading; effect unmeasured |
| CF-R-5 → F-74 | PERF/DOC | `radar_head_grid_downsample_factor=2` is justified by "native 2 m quarter-res ... upsampler is an identity (no Resize op)", but 1v5r feeds half-res (1 m), so the head bilinearly resizes 288 x 96 → 144 x 48. | `TC/:289-295`; `SD/bev_auxiliary_head.py:57-61`; `S1/:238`; `R1/:345` | Shapes by derivation; QNN op mapping unverified |
| CF-R-6 → F-71 | CFG | `use_weighted_loss=True` creates a `fence_scenes` `LossWeightGroup` with `split_hashes=[]`, so it has no effect. | `S1/:221-228` | Confirmed (unless consumers treat empty as "all"; not checked) |
| CF-R-7 → F-72 | DOC/CFG | Trifocal S1 comment "Start from monofocal 1V5R config (not the 2-camera trifocal)" contradicts the call to the trifocal SDT builder; TV filtering is done twice with duplicated tuple members `(CAMERA_TV, CAMERA_TV)`; `**kwargs` dropped for trifocal; unused `probabilities` dict in R1. | `S1/:281-282,205-219,320,406-413`; `R1/:898-908` | Confirmed; no runtime effect known |
| CF-R-8 → F-67 | CFG | Task `max_num_detections=100` (torch savers/publishers) vs head `max_detections=256` (ONNX). Same family as F-01, with a larger gap. | `TC/:285,454`; `SD/task.py:310,732,952` | Confirmed |
| CF-R-9 → F-73 | EVAL (minor) | Camera FOV constant ±60° for GT masking vs ±55.8° for sector metrics. | `RFT/:129-131`; `S1/:400-403` | Confirmed |
| CF-R-10 → F-75 | QNN (to check) | `QUANT_OVERRIDES_CAMERA_FC1` omits the 16-bit `_cross_attn/_cam_embedder` regex present in the FC1+TV set; the radar post-sampling projector (64→256) has no explicit override and sits outside the `_transformer_decoder/.*` regex (inference on ONNX scoping). | `QD/:155-158,162-170`; `SD/head.py:172-176` | Unverified (needs an exported graph) |

---

## 7. What could not be verified

- **Radar set contents and IDs.** `RadarId`, `RADAR_ID_IN_5R`, `RadarGeneration` come from the external package `data_formats` (`RFT/:22`), not present in the repository. The "front MRR/LRR + 4 corners" reading is inferred from names and FOV tables.
- **Latency budget, target FPS, per-graph timings, SOC deployment target.** Not in the code (DC-R-09). No QNN profile, converted model or checkpoint was inspected.
- **Any metric value.** No 1v5r evaluation output was read; all expected effects are hypotheses.
- **Trifocal handling inside the head** (how far/mid/wide crops map into the single stride-32 FC1 map and projection), and the construction of `camera_visibility_mask` (used for GT filtering on radar dropout).
- **QNN node-name matching** of the quantisation overrides (CF-R-10) and whether `nn.Upsample` becomes a Resize on HTP (CF-R-5).
- **Exact class count K = 11** (from enum comments; the label definition is loaded at runtime).
- **The S1 convert/SOC settings** (inherited from the RT builders; only R1's list was read).
- **Whether `alliance_dataset_names` affect Loomy runs** for 1v5r (likely dead as F-05 for GT, not traced).
- **The owner's unmerged "1V5R radar variant" GT branch** mentioned in `../../ground_truth/11_findings.md` (prior owner work); it is not in the reference tree.
- `release_temporal_1v3r/` has only `__pycache__`; its source and intent are unknown.

## 8. References (papers)

- Lang et al., "PointPillars: Fast Encoders for Object Detection from Point Clouds", CVPR 2019.
- Yin et al., "Center-based 3D Object Detection and Tracking" (CenterPoint), CVPR 2021.
- Bai et al., "TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers", CVPR 2022.
- Zhu et al., "Deformable DETR: Deformable Transformers for End-to-End Object Detection", ICLR 2021.
- Li et al., "BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers", ECCV 2022.
- Wang et al., "Exploring Object-Centric Temporal Modeling for Efficient Multi-View 3D Object Detection" (StreamPETR), ICCV 2023.
- Jiang et al., "Far3D: Expanding the Horizon for Surround-view 3D Object Detection", AAAI 2024.
- Zeng et al., "MOTR: End-to-End Multiple-Object Tracking with Transformer", ECCV 2022.
- Nabati and Qi, "CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection", WACV 2021.
- Kim et al., "CRN: Camera Radar Net for Accurate, Robust, Efficient 3D Perception", ICCV 2023.
- Lin et al., "RCBEVDet: Radar-camera Fusion in Bird's Eye View for 3D Object Detection", CVPR 2024.
- "RaCFormer: Towards High-Quality 3D Object Detection via Query-based Radar-Camera Fusion", CVPR 2025.
- Kendall, Gal and Cipolla, "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics", CVPR 2018.
- Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
- Qi et al., "Offboard 3D Object Detection from Point Cloud Sequences", CVPR 2021.
- Ma et al., "DetZero: Rethinking Offboard 3D Object Detection with Long-term Sequential Point Clouds", ICCV 2023.

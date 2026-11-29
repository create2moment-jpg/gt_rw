# DD-01 Data pipeline (GT config, Loomy)

Status: written 2026-11-29 from read-only static analysis of the reference project, plus read-only inspection of header bytes in the test dataset (Delta log JSON, label JSON, PCD/JPEG/PNG headers). Nothing in the reference was executed. Claims without a marker were read at the cited lines. **(inference)** = reasoned from code but not traced end to end or not executed. **(observed)** = seen in the test dataset bytes.

Config: `sparse_detection_temporal_ground_truth_loomy`, built by `get_run_config_loomy_temporal_gt` (`GT/model.py:235-469`). Layer chain and overrides: see `../02_configuration_reference.md` §1. Losses that consume the targets built here: `../06_training_and_losses.md`. Tensor shapes after the encoders: `../08_tensor_reference.md`.

Path aliases (relative to the reference root):

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `XC/` | `xtorch_common/src/xtorch_common/` |
| `LD/` | `XC/datasets/loomy/` |
| `AL/` | `XC/datasets/alliance/loader/` |
| `XE/` | `xtorch_extensions/src/xtorch_extensions/` |
| `XT/` | `xtorch/src/xtorch/` |
| `TD/` | `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy/` |

Concrete values: B = 6 (train, H100; 10 on H200), B = 8 for torch evaluation (`batch_size_val`, `GT/model.py:332`), B = 1 for convert/ONNX eval (`GT/model.py:329-332`). Note: the deep-dive README convention "B = 1 eval" holds only for the ONNX path; torch evaluation uses 8.

---

## 0. Key results

1. **F-58 probably does not fire on the shipped PCDs (new, DD01-C1).** The Loomy lidar branch builds `delta_t` with `np.full_like(intensity, np.nan, dtype=intensity.dtype)` (`AL/lidar.py:232-235`). In every test PCD `intensity` is `U 4`, i.e. `uint32` (observed: 30/30 lidar headers `FIELDS x y z intensity timestamp`, `TYPE F F F U U`, `SIZE 4 4 4 4 8`). A `uint32` array cannot hold NaN. NumPy casts NaN to an implementation-defined integer (typically 0 on x86-64) and emits a `RuntimeWarning` **(inference, not executed)**. Real points then carry a finite `delta_t`, and only the padding rows (`:246-250`) are NaN. The voxeliser's NaN check (`XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:131,359`) would then invalidate only padding and out-of-range points, as intended. F-58 still holds for any PCD whose intensity is stored as float. The runtime check must therefore look at the values, not only `isnan` (see §11, S-L3).
2. **The 5 % manual / 95 % auto split is active in TRAIN only.** Its docstring says it is "not used in the default configuration" (`GT/data_filters.py:162-165`), but `GT/model.py:353-360` uses it (DD01-C2, DOC).
3. **Evaluation runs on different label sources.** Validation uses manual + auto recordings (v14). Prediction, i.e. the offline evil and the torch metrics in the evaluate step, uses `Usage.TEST` = manual only (`GT/data_filters.py:26-33`; `RT/model.py:1042`; `LD/data_module.py:112-116`).
4. **The sample identifier carries the label source** (`dyo_ground_truth_manual` / `_auto`). It is taken from the **first** matching recording interval only (`LD/multimodal_dataset.py:1541-1555`). All evaluation subsets downstream depend on it (DD-07 §4).
5. **Ignore regions are added after the regular boxes and share the 250-box cap** (`XC/datasets/common/bev_box3d_loader.py:459-460,631-637`). Frames with ≥ 250 in-range boxes lose all ignore boxes from the box list (DD01-C4).
6. **No augmentation is active for GT.** The only common transform, `FixedRadarDropout(FC1_MRR_CRF_CRR)` (`RT/model.py:1051`), is a no-op without radar (`XC/datasets/common/augmenter/radar_fov_transformation.py:253-254,292-293`). In `_5v5r1l` it applies in **all** stages, eval included, and turns GT boxes outside the 5-radar FOV into ignore boxes (DD01-C6).

---

## 1. End-to-end flow

```mermaid
flowchart TD
  subgraph LOOMY["Loomy dataset (Delta Lake + data_lake blobs)"]
    REC["recording_* (AdaRecordingV3/V4)<br/>intervals[].task / task_info = manual|auto"]
    STR["stream_* (Image V5, Lidar V2, Radar V4, Odometry V1, Label V1)<br/>calibration: rectified_intrinsics, rotation/translation"]
    SMP["sample_* (Image V2, Lidar V2, Radar V1, Odometry V2, DYO V1/V2)<br/>storage_location -> data_lake/*.jpeg|pcd|json"]
  end
  REC --> FILT["iterator_configs + data_filters.py<br/>TRAIN: manual 0.05 / auto 0.95<br/>VAL: manual+auto, TEST: manual"]
  FILT --> SYNC["SynchronizationPolicy<br/>target image_fc1_l1_wide_v03_a, +-50 ms<br/>multimodal_dataset.py:1292-1407"]
  STR --> SYNC
  SMP --> SYNC
  SYNC --> F2T["frame2task: handlers per loader type<br/>multimodal_dataset.py:1003-1055"]
  F2T --> PROC["multimodal_processor (worker)<br/>loaders -> transform -> FRAME_META<br/>:158-207"]
  PROC --> L_TV["CAMERA_TV: 4x 1536x1536 RGB uint8<br/>DEFORMED_CYLINDER"]
  PROC --> L_FC1["CAMERA_FC1: 1x 1280x2304 RGB uint8<br/>CYLINDER"]
  PROC --> L_LID["REF_LIDAR: [460800,3] xyz + [460800,2] (intensity, delta_t)<br/>NaN padding"]
  PROC --> L_ODO["ODOM: EgoMotionData (pose 4x4 f64)"]
  PROC --> L_BOX["multiviewbox3d_embd: BevBox3dGTTuple<br/>250 slots, BEV 2304x768 mask"]
  PROC --> L_META["RECORDING_META, FRAME_META"]
  L_TV & L_FC1 & L_LID & L_ODO & L_BOX & L_META --> COL["default collate + data converter (worker)<br/>LD/data_module.py:45-51"]
  COL --> CONV["ada_data_to_sparse_detection_converter<br/>gt_filter (ghosts) -> GroundTruthBuilder -> DenseFusionGT<br/>SD/data_converter.py:55-208"]
  CONV --> PREF["TRAIN: GPU prefetch + image float cast<br/>multimodal_dataset.py:1509-1531"]
  PREF --> OBT["on_before_batch_transfer: RelativeOdometryProcessor -> REL_ODOM<br/>LD/data_module.py:499-507"]
  OBT --> TBD["module.transfer_batch_to_device<br/>MM/modules/training.py:569-577"]
  TBD --> MODEL["SparseDetection model: encoders (TV, FC1, REF_LIDAR), head, memory (REL_ODOM)<br/>loss on SparseDetectionGT.fusion"]
  TBD --> EVAL["eval callbacks / metrics read multiviewbox3d_embd + SparseDetectionGT (DD-07)"]
```

---

## 2. Loomy dataset structure

### 2.1 Tables and blobs (test copy, observed)

- **Layout.** `TD/train/` holds `dataset/dyo_ground_truth_<split>_v1/` (one Delta table per object type), `dataset_index/` (Parquet) and `data_lake/` (content-addressed blobs). The folders `val`, `test`, `calibration`, `quantization_check`, `tiny_test` and `visu` are symlinks to `train` (observed, `ls -la TD`). See also ADR 0001.
- **Tables** under `dyo_ground_truth_train_v1/`: `catalog_content_table`, `recording_AdaRecordingV3_*`, `recording_AdaRecordingV4_*`, `stream_Ada{Image V5, Lidar V2, Radar V4, Odometry V1, Label V1}`, and `sample_Ada{Image V2, Lidar V2, Radar V1, Odometry V2, DYO V1, DYO V2}` (observed).

| Table | Fields that matter for GT (observed in Delta `metaData.schemaString`) |
|---|---|
| Recording V4 | `name, recording_id, split_hash, usage[], tasks[], intervals[].{start_timestamp, end_timestamp, task, task_info, target_stream, target_frame_interval, weight}, target_frame_interval, syscal_name, vehicle_details.*, ego.*` |
| Image stream V5 | `sensor_name, syscal_rotation/translation, xcalib_raw_*, rectified_rotation/translation, rectified_intrinsics (string), view_id, context, color_format, view_occlusion_image_mask.storage_location` |
| Lidar stream V2 | `sensor_name, syscal_*, xcalib_raw_*, type, egomotion_compensated, undistorted` |
| Radar stream V4 | `sensor_name, syscal_*, sensor_model, source_file_hashes[]` |
| Image sample V2 | `timestamp, image.storage_location, frame_number` |
| Lidar sample V2 | `timestamp, point_cloud.storage_location, min_timestamp, max_timestamp` |
| Odometry sample V2 | `timestamp, ego_rotation.{x,y,z,w}, ego_translation.{x,y,z}, ego_velocity.*, ego_angular_rate.*, ego_acceleration.*` |
| DYO sample V2 | `timestamp, annotation.storage_location, label_sources[].{source_unique_id, label_created_at}` |

- **Label source.** `intervals[].task_info` carries `manual` / `auto`. It is the only field the recording filters read (`GT/data_filters.py:340-354`). It is also what puts `_manual` / `_auto` into the sample identifier (§4.3).
- **Blobs (observed):**
  - 260 JPEG: 120 at 1536x1536 (TV), 30 at 2304x1280 (FC1 l1 wide), plus 60 at 1152x640, 30 at 1408x512 and 20 at 2304x640 (trifocal streams GT does not load).
  - 18 PNG 1-channel view-occlusion masks: 12 at 1536x1536, 3 at 2304x1280, 3 at 1152x640.
  - 60 PCD: 30 lidar, 30 radar.
  - 51 JSON: 20 of them are DYO labels (two recordings x 10 frames).
- **Label JSON (observed).**
  - Root keys are either `common_world_annotation_object` alone (10 files) or with `format_version: "1.2.0"` and `instance_type` (10 files).
  - `common_world_annotation_object` holds `boxes3d, ignore_regions, label_set_identifier (= label_set_boxes_generic_extended_vru_veh_only_5class_1.0.2), sequence_name, sequence_frame_id, timestamp_ms, camera_parameters` (+ `blob_storage_path` in v1.2.0).
  - Per box: `dimensions [l,w,h]`, `iso_vehicle_T_iso_box.internal_matrix (3x4)`, `label`, `source_label`, `has_valid_3d_information`, `occlusion`, `truncation`, `instance_id`, `score`, `per_sequence_track_id` (int64-sized, e.g. 853194576189071516), `velocity [vx,vy]`, `acceleration [ax,ay]`, `yaw_rate`, light status fields.
  - The 1.2.0 files have `camera_parameters: []`, the older files 1 entry. Ignore regions appear only in the older recording (0-4 per frame, label `Label`, source label `Ignore…`).
  - 10-17 boxes per frame. Labels: PassengerCar 176, LargeVehicle 41, Pedestrian 20. Box centres x ∈ [-170.8, 253.0] m, so beyond the GT BEV extent.
  - The frame period is ≈ 467 ms (≈ 2.14 Hz), from consecutive `timestamp_ms` (observed).

### 2.2 Dataset versions and location

| Field | Value | Evidence |
|---|---|---|
| name | `dyo_ground_truth` | `GT/definitions.py:118` |
| versions | TRAIN 13, VALIDATION 14, TEST 14, CALIBRATION 13, QUANT_CHECK 9 | `GT/definitions.py:119-125` |
| base path | `…/loomy-catalogs-ada-migrated/ada_dyo_ground_truth/6` (blob) | `GT/definitions.py:126` |
| label stream | `label_dyo_ground_truth` | `GT/definitions.py:128`; `loomy_usecases/src/loomy_usecases/ada/definitions.py:142` |
| task owner | `BOX_3D_RELEASE_TASK_ID ("multiviewbox3d_embd") -> TaskName.DYO_GROUND_TRUTH` | `LD/definitions.py:174-176`; `XC/datasets/alliance/factory.py:65` |
| local copy | `TD` with version 1 for all usages | `GT/definitions.py:106-112,129-131` |

---

## 3. Splits, iterators and sampling

### 3.1 Recording filters per usage

| Pipeline step | Iterators | Filter per usage | Evidence |
|---|---|---|---|
| TRAIN / PRETRAIN | `sparse_detection_manual` (weight 0.05), `sparse_detection_auto` (0.95) | manual iterator: manual only for every usage; auto iterator: auto only for every usage | `GT/model.py:353-360`; `GT/data_filters.py:141-206,265-320` |
| all other steps (evaluate, convert, export, visualize) | `sparse_detection_default` (weight 1) | TRAINING/VALIDATION/CALIBRATION/VISUALIZATION/QUANT_CHECK: manual + auto; TEST: manual only | `GT/model.py:361-366`; `GT/data_filters.py:26-33,209-234` |

- **How the filter decides.** It keeps a recording if **any** interval has `task == dyo_ground_truth` and `task_info` in the accepted set (`GT/data_filters.py:340-354`). A recording with both manual and auto intervals passes both TRAIN iterators. Which label *frames* are then loaded from it is not checked per frame **(inference)**.
- **Weights.** `sanitize_iterators` normalises the weights in TRAINING, so manual = 0.05 and auto = 0.95. In VALIDATION and CALIBRATION it resets every weight to 1/N (`XE/datasets/loomy/utilities.py:110-113`). The TRAIN-step split therefore does not affect validation (which is disabled in TRAIN anyway, `GT/model.py:466-467`).
- **Usage passed to the filter.** It is `self._usage`, except for CALIBRATION and QUANT_CHECK, which use the dataset split (`LD/multimodal_dataset.py:447-451`).
- **Prediction usage.** `build_predict_dataset` always uses `Usage.TEST` with `dataset_split = predict_usage = TEST` (`LD/data_module.py:112-116`; `RT/model.py:1042`). So the evaluate step (`Stage.PREDICT`, `MM/evaluate.py:107-115`) loads **manual-only** v14 recordings.

### 3.2 Sequences, shuffling, batching

| Setting | TRAIN | Evaluate | Evidence |
|---|---|---|---|
| `TaskIteratorConfig.sequence_length` | 10 | `MAX_POSSIBLE_SEQUENCE_LENGTH` (full recording; -1) | `GT/model.py:349-351`; `XE/datasets/loomy/iterator.py:36` |
| shuffle | FRAME level over 40 recordings | NONE | `RT/model.py:1040-1041` |
| balancing iterator | chance-based (weights) | round-robin | `LD/data_module.py:302-303`; `GT/data_filters.py:152-157` |
| repeat | True | False | `LD/data_module.py:292` |
| seeding | RESET_ON_INIT | RESET_ON_ITER | `LD/data_module.py:265-268` |
| seed | random per import (`Random(None).randint`) unless overridden | same | `LD/config/data_module.py:65-66` |
| `drop_last` | True (default) | True (default) | `LD/config/data_module.py:114`; `LD/data_module.py:306` |
| batch size / workers | 6 / `min(12, CPU)` | 8 / `min(6, CPU)` | `GT/model.py:329-336`; `RT/model.py:1037-1038` |

- **`drop_last` in eval** drops up to `batch_size × num_workers − 1` frames at the end of the meta-batch iteration (`XE/datasets/loomy/iterator.py:667-671` and the `drop_last` branch around `:749-752`). That is up to 47 frames per rank at B = 8 and 6 workers **(inference: count per rank)**. If `drop_last` were False, the remaining slots would be filled with dummy frames (`FrameMetadata(..., is_dummy=True)`, `XE/datasets/loomy/generator.py:512-518`).
- **Legacy fields.** `data_config.sequence_length` and `sampling_step_size` are dead for Loomy (F-05).

### 3.3 Synchronisation

- **Target stream.** The policy uses the first stream from `[image_fc1_l2_cnn_wide_v03_a, image_fc1_l1_wide_v03_a, image_tv_front_l0_label_v01_a]` that is present in the include set (`LD/multimodal_dataset.py:1322-1331`). GT loads `image_fc1`, which maps to `image_fc1_l1_wide_v03_a` (`LD/definitions.py:100`). So the **target is FC1 l1 wide, context A**.
- **Window.** Every other stream, the **label stream included**, is matched within ±50 ms of the target (`LD/multimodal_dataset.py:289,1400-1407`; `LD/config/data_module.py:82`).
- **Frame timestamp.** `FRAME_META.timestamp_ns` is the target frame time (`LD/multimodal_dataset.py:482`). The box timestamp is the label's own `timestamp_ms × 1e6` (`XC/datasets/common/bev_box3d_loader.py:646`). The two can differ by up to 50 ms **(inference: upper bound from the window)**.

---

## 4. Frame → task → loaders (`LD/multimodal_dataset.py`)

### 4.1 Handlers used by GT

| Batch key | Loader config | Handler | Inputs passed to loader | Missing data |
|---|---|---|---|---|
| `CAMERA_TV` | `tv_loader_cfg` (`LD/config/input.py:67-89`) | `_multiview_handler` (`:618-658`) | 4 image bytes, 4 mask locations, list of `Camera` calibration (`_get_camera_calibration_data`, `:1420-1481`), sample id | any TV stream missing: frame flagged missing (`:630-632`) |
| `CAMERA_FC1` | `fc1_loader_cfg` (`input.py:102-118`) | `_multiview_handler` | 1 image, 1 mask, calibration, id | same |
| `REF_LIDAR` | `lidar_loader_cfg` (`input.py:474-484`) | `_lidar_handler` (`:690-715`) | PCD bytes of `lidar_motion_compensated_center` (→ `LIDAR_MOTION_COMPENSATED_REF_CENTER`, `LD/definitions.py:108`), id | all configured streams missing (`:705-707`) |
| `ODOM` (also serves `REL_ODOM`) | `odom_loader_cfg` (`input.py:500-507,546-547`) | `_odometry_handler` (`:733-744`) | `gt_odometry` sample object, `"recording_id:timestamp"` | missing (`:740-742`) |
| `multiviewbox3d_embd` | `AllianceBevBox3dLoaderConfig` from `TC/:113-157` | `_bevbox_handler` (`:717-731`) | label JSON bytes, sample id with task info | missing label stream (`:727-729`) |
| `RECORDING_META` | `recording_metadata_loader_cfg` (`input.py:518-521,602-603`) | `_recording_metadata_handler` (`:871`) | recording metadata | - |
| `RADAR` (`_5v5r1l` only) | `radar_loader_cfg` (`input.py:462-471`) | `_radar_handler` (`:660-688`) | Gen7 if present, else Gen5 combined PCD | missing both |

- `TEMPORAL_STATE` is skipped because the model generates it (`input.py:573-574`).
- `frame2task` ORs the per-loader "missing" flags (`:1044-1055`).

### 4.2 Processing in the worker

`multimodal_processor` (`:158-207`):
1. Runs `RECORDING_META` first.
2. Calls every loader on its inputs.
3. **Catches any exception around the whole loader loop and only logs it** (`:180-189`). A failure in one loader leaves the remaining keys of that sample unloaded. Whether the collate then fails or the sample silently lacks keys depends on the downstream code **(inference)**.
4. Applies the composed transform (`:191-193`).
5. Adds `FRAME_META = FrameMetaTuple(first_frame_in_sequence int8, timestamp_ns int64, sequence_name str, frame_idx)` with `valid = not is_dummy` (`:196-205`).

Per-loader corrupt-sample handling: each loader returns a dummy with `valid=False` for up to `ignore_loading_errors_threshold_num = 5` unique corrupt samples, then raises (e.g. `AL/lidar.py:295-300`; `AL/bev_box3d.py:381-398`).

### 4.3 Identifiers

| Sample | Identifier format | Evidence |
|---|---|---|
| sensor sample with `name` | `"{sample.name}:dyo_ground_truth"` | `:527-528` |
| label (no sample passed) | `"{split_hash}_{timestamp}:dyo_ground_truth{_task_info}"`, e.g. `…:dyo_ground_truth_manual` | `:530-536`, `:725` |
| task info | `_{task_info}` of the **first** interval whose `task == dyo_ground_truth`, or `""` | `:1541-1555` |
| sequence name (FRAME_META) | `"{split_hash}_{recording_id}"` | `:484-485` |
| sequence name (labels) | `common_world_annotation_object.sequence_name` from the JSON | `XC/datasets/common/bev_box3d_loader.py:604,656` |

The label identifier is what evil's subset selector (`dyo_ground_truth_manual`) and the torch metrics' `_identifier_to_subset_name_mapping` (`SD/task.py:1161-1179`) see. A recording whose first interval is `auto` is reported as auto even if it also holds manual intervals **(inference: consequence of `[0]` at `:1553-1555`)**.

---

## 5. Loaders

### 5.1 Cameras (TV x4, FC1)

| Item | TV | FC1 | Evidence |
|---|---|---|---|
| streams | `image_tv_{front,left,right,rear}` → `image_tv_*_l0_label_v01_a` | `image_fc1` → `image_fc1_l1_wide_v03_a` | `input.py:75-81,111`; `LD/definitions.py:100-104` |
| camera model (config) | `DEFORMED_CYLINDER` x4 | `CYLINDER` | `input.py:70,105` |
| target size | `TV_IMAGE_SIZE = HW(1536, 1536)` | `FC1_MONOFOCAL_IMAGE_SIZE = HW(1280, 2304)` | `XC/config/input_configs.py:23,34` |
| native size (observed) | 1536x1536 | 2304x1280 (WxH) | JPEG SOF headers in `TD/train/data_lake` |
| resize | scale = `min(target/orig, 1)`, so **1.0, no resize**; bilinear only for larger images | same | `XC/datasets/common/multiview_loader.py:96-108,129-144` |
| crop | offsets (0, 0), crop to target (zero-pads if smaller) | same | `input.py:73,108`; `multiview_loader.py:146-157` |
| format | RGB uint8 stored = loaded (no conversion; warning if dtype differs) | same | `input.py:47-51`; `multiview_loader.py:172-178` |
| normalisation | none in the loader. Images reach the device as uint8 and are cast to float (0..255) by `transfer_batch_to_device` (`LD/multimodal_dataset.py:1522-1529`, TRAIN prefetch) or `transfer_and_convert_images` (`MM/modules/training.py:573-574`). Any mean/std is applied inside the backbone **(not traced)** | same | |
| occlusion masks | `load_view_occlusion_masks=True`: PNG per stream, rounded to bool, `create_downsampled_bitfield_mask` | same | `input.py:82,110`; `AL/multiview.py:480-525` |
| intrinsics | `[fu, fv, u0, v0, cut_angle]` from the stream's `rectified_intrinsics`. `cut_angle = radians(cut_angle_lower)` for the deformed cylinder, else 0. Then `scale_crop_intrinsics`: `(p + 0.5)·s − 0.5 − offset` for u0, v0; `·s` for fu, fv | same | `LD/multimodal_dataset.py:1451-1476`; `AL/multiview.py:243-279`; `multiview_loader.py:201-243` |
| extrinsics | `iso_vehicle_T_iso_sensor (4x4) @ ISO_T_CV` (camera CV frame → vehicle ISO), float64 → float32, `[1,4,4]` per camera | same | `AL/multiview.py:204-220,364` |
| calibration fallback | if the camera is not in the Loomy calibration list, **static warping calibration** for the syscal name is used, without a warning | same | `AL/multiview.py:468-476` |
| missing image (context A/B off) | a dummy image + dummy calibration is inserted, and the frame stays `valid=True` | same | `AL/multiview.py:418-423` |

- **Camera type.** `camera_types` is taken from the **loader config**, not from the stream's `rectified_intrinsics.model_type` (`AL/multiview.py:367`). TV is then projected as a plain cylinder in the head (F-11).
- **Local runs.** The LOCAL override resizes FC1 to 128x256 and TV to 256x256 (`GT/overrides/environment.py:84-96`). With F-33, local runs are not representative.

### 5.2 Reference lidar (`REF_LIDAR`)

| Step | Behaviour | Evidence |
|---|---|---|
| stream | `lidar_motion_compensated_center` (stream fields `egomotion_compensated`, `undistorted`, observed) | `input.py:480`; `LD/definitions.py:108` |
| parse | `pypcd4.PointCloud.from_fileobj`; xyz via `.numpy(("x","y","z"))` (float32); `intensity` raw field (**uint32** for the test PCDs). Per-point `timestamp` (U8) is **not** loaded | `AL/lidar.py:21,229-232` |
| `delta_t` | `np.full_like(intensity, np.nan, dtype=intensity.dtype)`. For uint32 this yields an integer (not NaN) **(inference)**; for float intensity, NaN (F-58). The tfrecord path uses 0.0 (`:197`) | `AL/lidar.py:234-235` |
| depth filter | keep `|x| < 304 m` **and** `|y| < 304 m` (square, `MAX_POINT_CLOUD_DEPTH = 300` + `_depth_buffer = 4`) | `AL/lidar.py:74,237-242`; `XC/datasets/alliance/definitions.py:33` |
| cap | first `460,800` points in file order (no subsampling) | `AL/lidar.py:244-247`; `definitions.py:32` |
| padding | rows beyond `num_points`: xyz = NaN, features = NaN (float32) | `AL/lidar.py:246-250` |
| output | `LidarPointCloudData(point_cloud [460800,3] f32, point_features [460800,2] f32)`, `valid=True` | `AL/lidar.py:284-293` |
| encoder input | `cat(xyz, features)` → 5 channels (`MM/components/multimodal_encoder.py:517-522`). Points outside the voxel volume x [-96, 192], y [-48, 48], z [-5, 5] are set to NaN (`pointpillars_voxelizer.py:209-227`). NaN in any channel marks a point invalid (`:131,359`). Intensity normalisation assumes [0, 255], `delta_t` [-0.1, 0.1] s, no clamp (`:21-31,145-185`) | |

Observed: 350-380k points per frame (`../../sensors/README.md`), so the 460,800 cap does not bind on the test data. With xyz F4 and intensity U4, `features` becomes `uint32` before the float32 copy (`AL/lidar.py:235,249-250`).

### 5.3 Radar (only `_5v5r1l`; not loaded in default GT)

- **Loader.** It keeps the first 100,000 points (F-59) and the features `radial_velocity_over_ground, rcs, delta_t, device_role, device_model` (F-60). Padding is NaN (`AL/radar.py:138-170`; `XC/datasets/alliance/definitions.py:35,62-68`).
- **Stream choice.** Gen7 wins when both combined streams exist (`LD/multimodal_dataset.py:665-671`).
- **Field mismatch.** The radar PCD fields are all `F 4` (observed), so `delta_t` is a real value here, unlike lidar.

### 5.4 Odometry, REL_ODOM and time

| Item | Behaviour | Evidence |
|---|---|---|
| source | `gt_odometry` sample (`AdaOdometrySampleV2`): quaternion `(x,y,z,w)` → rotation matrix (`scalar_first=False`), translation → 4x4 `ego_pose` (float64, world/odom frame), velocity and angular rate float32, timestamp = sample timestamp | `LD/multimodal_dataset.py:733-744`; `AL/odometry.py:181-225,155-163` |
| invalid | dummy `EgoMotionData`, `valid=False` | `AL/odometry.py:110,164-178` |
| REL_ODOM | `RelativeOdometryProcessor` in `on_before_batch_transfer` (main process): `rel = solve(T_curr, T_prev) = T_curr⁻¹·T_prev` (maps points of frame t-1 into frame t), float32 `[B,4,4]`; `Δt = (ts_curr − ts_prev)/1e9` s, `[B,1]` | `LD/data_module.py:84-86,499-507`; `XC/datasets/alliance/relative_odometry_processor.py:121-148` |
| reset | for slots with a new sequence (`NewSequenceCheck` on FRAME_META), prev := curr, so rel = identity and Δt = 0 | `relative_odometry_processor.py:59-87,104-107` |
| validity | REL_ODOM `valid` is **always True**, even if ODOM was a dummy | `relative_odometry_processor.py:141-148` |
| state | one processor instance per data module. Prev poses are kept per **batch slot** across batches and re-initialised if the batch size or device changes | `relative_odometry_processor.py:41-57` |

Timestamps in a batch:

| Timestamp | Meaning | Source |
|---|---|---|
| `FRAME_META.timestamp_ns` | target image time (FC1) | `LD/multimodal_dataset.py:482` |
| `BevBox3dGTTuple.timestamp_ns` | label time (JSON `timestamp_ms`) | `bev_box3d_loader.py:646` |
| `ODOM.ego_pose_timestamps_ns` | odometry sample time (±50 ms window) | `AL/odometry.py:221` |
| `REL_ODOM.relative_ego_pose_timestamps_s` | Δ of odometry times, used for constant-velocity propagation (`SD/fusion_head.py:1558`) | `relative_odometry_processor.py:131-136` |

### 5.5 DYO labels (`AllianceBevBox3dLoader`)

Config (`TC/:134-157`):
- label set `boxes_generic_extended_vru_veh_only_5class` 1.0.2, background `"Label"` (`XC/datasets/combined/definitions.py:16,23-27`);
- `source_label_to_class_id = None`, because `predict_subclasses=False` (`TC/:132`; `GT/model.py:317`);
- `max_box_count = MAX_BOX_COUNT = 250` (`SD/definitions.py:30`);
- no camera-based masking, no size limits, no box filters, no supervision layouts (`GT/model.py:314-316` is commented out).

Processing (`AL/bev_box3d.py:286-379` → `XC/datasets/common/bev_box3d_loader.py:572-668`):

| Step | Rule | Evidence |
|---|---|---|
| parse | `orjson` → `JointBoxFormat.parse_annotation(...).common_world_annotation_object`; handles JSON with or without `format_version` | `AL/bev_box3d.py:308-316` |
| camera list | built from `camera_parameters` (empty for v1.2.0 files, observed); unused because masking is off | `AL/bev_box3d.py:318-332` |
| ignore regions → grid | every ignore region rasterised into `bev_valid_boxes_grid_mask` (2304x768 bool at 0.125 m) | `bev_box3d_loader.py:616-629` |
| regular boxes first | each `boxes3d` entry in JSON order | `:631-633` |
| ignore boxes second | each `ignore_regions` entry, class −1, track id `K_NO_PER_SEQUENCE_TRACK_ID`, `box_mask=False` | `:635-637,478-484` |
| cap | `if _box_idx >= 250: return`. Boxes and ignore regions share the cap; ignore regions come last | `:459-460` |
| BEV filter | centre (x, y) must fall in the 2304x768 grid, x ∈ [-96, 192), y ∈ [-48, 48); z is not checked; boxes outside are silently skipped | `:467-477`; `MM/configs/geometry.py:124-131` |
| dimensions | `abs(dims).clamp_min(_MINIMUM_DIMENSION)` | `:463-464` |
| pose | centre = `iso_vehicle_T_iso_box.center`, rotation 3x3; frame = vehicle ISO (x fwd, y left, z up), metres | `:465-466` |
| unknown label | label not in the label set (or `UNLABELED`): rasterised into the grid mask, **dropped** (neither box nor ignore box) | `:486-496` |
| class id | `classes_to_id[box.label]` of the 5-class set (subclass map off). Padding = 0 | `:412,538-550` |
| track ids | `per_sequence_track_id or K_NO_PER_SEQUENCE_TRACK_ID` (an id of 0 is replaced); `global_track_id = K_NO_MAPPING_AVAILABLE` (no mapping) | `:551-569` |
| motion | `box_motion_mask=True` only if velocity, acceleration and yaw rate are all present; values float32 | `:431-443` |
| lights | `{None/NotSet: 0, Unsure: 1, Off: 2, On: 3}` | `:402-408,506-515` |
| output | `BevBox3dGTTuple` (fields in §7) with `valid=True`; empty-frame dropping is off (`ignore_empty_frames=False`) | `:648-668`; `AL/bev_box3d.py:363-379` |

Class ids downstream:
- `GroundTruthBuilder` subtracts `DyoLabelClasses.label_offset()` = PassengerCar's id **in the 4-class default label set** (`MM/common/data/dyo_label_utils.py:16-32,58-73`; `SD/gt_builder.py:97-98`).
- The GT loader uses the 5-class set. The two sets must give the same ids to PassengerCar…Pedestrian. That was not checked here, because the label-set files sit in an external package (DD01-C5).

### 5.6 Recording and frame metadata

- `RECORDING_META` is loaded by default for logging (`input.py:568,602-603`).
- `FRAME_META` comes from the processor (§4.2). It feeds the sequence-reset logic in training (`MM/modules/training.py:442-453`) and in inference (`:764-776`), the REL_ODOM reset, and the introspection frame delimiter (`../12_evaluation_and_visualization_infra.md` §9).

---

## 6. Transforms and augmentations

| Transform | Stage | Effect in default GT | Effect in `_5v5r1l` | Evidence |
|---|---|---|---|---|
| `FixedRadarDropout(FC1_MRR_CRF_CRR)` (common) | all usages, eval included | none: `precompute_augmentation` returns without RADAR, and generation `Unknown` passes data through | keeps all 5 radars, but sets `box_mask=False` for GT boxes whose centre azimuth is outside the union of the 5 radar FOVs. These become **ignore boxes** (non-zero size, `MM/utils/bbox.py:362-363`), in training **and** evaluation | `RT/model.py:1051`; `radar_fov_transformation.py:89,245-268,292-314,405-426` |
| train transforms | TRAIN | none (`train_transforms` unset, default None) | none | `LD/config/data_module.py:89-90`; `RT/model.py:1034-1055` |
| modality dropout (head-level) | TRAIN | p = 0.1 per sample, camera group or lidar zeroed, held 11 frames (F-56/F-57) | | `SD/head.py:910-946`; `TC/:173,443-445` |
| ghost-box filter | all stages (in the converter) | zeroes matched boxes in place (F-25, F-26) | same | §9.1 |

There is no geometric augmentation (no flip, rotation or scaling), no photometric augmentation, and no lidar point dropout. Train and eval inputs differ only by modality dropout and DN.

---

## 7. Collation, padding and batch structure

Collation is `get_serializable_default_collate()`, followed by the data converter, both inside the worker (`LD/data_module.py:45-51,79-82`). Every value is a `BevDataDict`, `{VALID: bool[B], IDENTIFIER: list[str], DATA: NamedTuple}` (`XT/data/definitions/bev.py`).

| Key | DATA type: field → shape, dtype | Frame / units | Padding / invalid |
|---|---|---|---|
| `CAMERA_TV` | `MultiViewFrameData`: `images [B,4,3,1536,1536]` uint8 (float after transfer); `intrinsic_params [B,4,1,1,5]` f32; `extrinsics [B,4,1,4,4]` f32; `camera_types [B,4,1,1,1]` f32; `view_occlusion_masks` bitfield **(shape inference)** | img px; cam-CV → vehicle ISO, m | missing camera: dummy image, valid stays True |
| `CAMERA_FC1` | same with N = 1, `images [B,1,3,1280,2304]` | same | same |
| `REF_LIDAR` | `LidarPointCloudData`: `point_cloud [B,460800,3]` f32, `point_features [B,460800,2]` f32 (intensity raw 0..2³²−1, `delta_t`) | vehicle ISO (motion compensated), m | NaN rows beyond num_points |
| `ODOM` | `EgoMotionData`: `ego_poses [B,1,4,4]` f64, `ego_pose_timestamps_ns [B,1]` i64, `ego_velocities [B,1,3]` f32, `ego_angular_rates [B,1,3]` f32 | world/odom → vehicle, m, s | dummy if invalid |
| `REL_ODOM` (added in `on_before_batch_transfer`) | `RelativeEgoMotionData`: `relative_ego_poses [B,4,4]` f32 (t-1 → t), `relative_ego_pose_timestamps_s [B,1]` f32, `relative_ego_poses_curr_to_prev` | veh(t-1) → veh(t) | identity at sequence start; valid always True |
| `multiviewbox3d_embd` | `BevBox3dGTTuple`: `box_class_ids [B,250]` i64; `box_center [B,250,3]` f32; `box_dimension [B,250,3]` f32; `box_rotations [B,250,3,3]` f32; `box_mask [B,250]` bool; `bev_grid_mask [B,2304,768]` bool; `sequence_name list[str]`; `source_labels list[list[str]]`; `per_sequence_track_id [B,250]` i64; `global_track_id [B,250]` i64; `timestamp_ns [B]` i64; `box_motion_mask [B,250]` bool; `box_velocity_xy [B,250,2]`, `box_acceleration_xy [B,250,2]`, `box_yaw_rate [B,250,1]` f32; `vehicle_light_classes [B,250,3]` i32 | vehicle ISO, m, rad, m/s, m/s², rad/s | padding: class 0, zero dims, mask False; ignore: class −1, dims > 0, mask False |
| `RECORDING_META` | recording metadata tuple | - | - |
| `FRAME_META` | `FrameMetaTuple`: `first_frame_in_sequence [B]` i8, `timestamp_ns [B]` i64, `sequence_name list[str]`, `frame_idx [B]` | ns | `valid = not is_dummy` |
| `sparse_detection` (`SparseDetectionTask.identifier()`) | `SparseDetectionGT(fusion=DenseFusionGT, camera=tuple (built, unused), bev=None, valid_frame [B], camera_models, camera_visibility_mask=None)` | §9 | |

Sources:
- `MultiViewFrameData`: `AL/multiview.py:363-369`
- `LidarPointCloudData`: `AL/lidar.py:284-287`
- `EgoMotionData`: `AL/odometry.py:155-163`
- `RelativeEgoMotionData`: `relative_odometry_processor.py:141-148`
- `BevBox3dGTTuple`: `bev_box3d_loader.py:648-668`
- `FrameMetaTuple`: `LD/multimodal_dataset.py:196-205`
- `SparseDetectionGT`: `SD/data_converter.py:175-182`

Memory note: `bev_grid_mask` is 1.77 M bools per frame (10.6 MB per B = 6 batch). It is computed (one rasterisation per ignore region) and transferred, but no sparse-detection code reads it outside `SD/visualization/visualize_worst_case_frames.py:610` (DD01-C7, PERF).

---

## 8. Batch transfer hooks (order)

1. **Worker:** loaders → transform → collate → data converter (`LD/data_module.py:45-51`).
2. **Main process, TRAIN only (`transfer_to_gpu`):** `LoomyIterableDataset` prefetches on a CUDA stream via `LoomyMultimodalGenerator.transfer_batch_to_device`. This pins memory, moves tensors and casts `MultiViewFrameData.images` to float (`XE/datasets/loomy/dataset.py:387-394`; `LD/multimodal_dataset.py:1509-1531`; `LD/data_module.py:325-327`).
3. **Lightning `on_before_batch_transfer`:** REL_ODOM is computed here (`LD/data_module.py:499-507`). In TRAIN the tensors are already on the GPU, so `solve` runs on the GPU **(inference)**.
4. **Lightning `transfer_batch_to_device` (module):** `transfer_and_convert_images` if `do_batch_to_device_transfers`, then `inject_sample_weights` (`MM/modules/training.py:569-577`). Sample weights are None for GT (`../06_training_and_losses.md`).

---

## 9. Conversion to targets and model inputs

### 9.1 Targets (`SD/data_converter.py`)

`DATA_CONVERTER[SPARSE_DETECTION_TEMPORAL] = ada_data_to_sparse_detection_converter`, with `gt_box_filter` built from `gt_filter_path = sign_bridge_ghosts_in_training.json` (`MM/modules/data.py:46-52,76-102`; `TC/:321`). It is called without `bev_layout` and without camera-based filtering (`SD/data_converter.py:186-208`).

1. **Ghost filter** (`SD/gt_filter.py:140-250`; `SD/data_converter.py:102-104`):
   - per frame (`sequence_name` from the label JSON): zero all `[B, K]`-shaped fields for boxes whose `per_sequence_track_id` is listed (`:178-193`);
   - or, at the exact `timestamp_ns`, for boxes with `abs(sum(centre − target)) ≤ 1e-5` (`:194-221`; F-25);
   - this is **in place** on the batch tuple (`:225-250`; F-26). The tuple is the same object the NPZ saver and the metrics read later (DD-07);
   - a zeroed box has zero size, so it becomes padding, not ignore.
2. **`GroundTruthBuilder.from_bev_box3d_gt_tuple`** (`SD/gt_builder.py:80-128`): class id − offset; velocity, acceleration and yaw rate set to 0 where the motion mask is False, **in place** on the batch tensors (`:107-111`; F-26). `bev_layout=None` means no further BEV filter.
3. **Camera GT** for every camera present (`SD/data_converter.py:118-131`). Built but unused, because focal heads are off (F-17b). `camera_mask` feeds `camera_visibility_mask_for_training` (`:146`), which only matters for radar dropout.
4. **BEV GT** only if `RADAR` is in the sample (`:135-136`).
5. **`build_fusion_gt` → `build_gt_boxes_per_frame`** (`SD/gt_builder.py:130-167`; `MM/utils/bbox.py:312-398`):
   - yaw = `atan2(R[1,0], R[0,0])` (`:356`);
   - `ignore_mask = ~mask & any(dims ≠ 0)` (`:363`);
   - 15 raw attributes `(cx, cy, cz, l, w, h, yaw, light×3, vx, vy, ax, ay, yaw_rate)` encoded to **16** `(x, y, z, log l, log w, log h, sin, cos, lights×3, vx, vy, ax, ay, yaw_rate)` (`XT/nn/heads/object_detection/box3d.py:101-134`);
   - valid and ignore boxes left-packed separately (`MM/utils/bbox.py:384-388`).

`DenseFusionGT` (`SD/definitions.py:196-228`):

| Field | Shape | Meaning |
|---|---|---|
| `label_ids` | [B, K] | class − offset (PassengerCar = 0); padded 0 |
| `bboxes` | [B, K, 16] | vehicle frame, metres, log sizes |
| `motion_masks` | [B, K] bool | motion attributes valid |
| `valid_mask` | [B, K] bool | left-packed real boxes |
| `ignore_boxes` / `ignore_valid_mask` | [B, K_ig, 16] / [B, K_ig] | ignore regions (and FOV-dropped boxes in 5v5r1l) |
| `camera_visibility_mask` | [B, K] or None | radar-dropout filtering |
| `denoising` | DN GT | filled later in the head |

K = max valid boxes in the batch, at most 250 **(inference: from left-packing)**.

### 9.2 Model inputs

The head reads `CAMERA_TV`/`CAMERA_FC1` (images through the YOLOv4-tiny backbones; calibration to `CalibEmbedder`), `REF_LIDAR` (5-channel points to PointPillars), `REL_ODOM` (memory propagation), `FRAME_META` (state reset) and `sparse_detection.fusion` (loss and DN). Shapes after the encoders: `../08_tensor_reference.md` §1-§3; head wiring: `../03_module_reference.md`.

---

## 10. Frames, units and conventions (summary)

| Quantity | Frame | Units | Convention | Evidence |
|---|---|---|---|---|
| lidar xyz | vehicle ISO (motion-compensated stream) | m | NaN = invalid/padding/outside voxel volume | §5.2 |
| lidar intensity | - | raw (uint32 in PCD), normalised by /255 range | no clamp | `pointpillars_voxelizer.py:21` |
| lidar `delta_t` | - | s (intended) | Loomy: NaN-cast-to-uint32 (likely 0) or NaN | §5.2 |
| camera extrinsics | camera CV → vehicle ISO | m | 4x4, float32 | `AL/multiview.py:213-220` |
| camera intrinsics | pixels of the loaded (unscaled) image | px, rad (cut angle) | `[fu, fv, u0, v0, cut]` | `AL/multiview.py:243-256` |
| box centre / size / yaw | vehicle ISO | m, m, rad | sizes ≥ minimum, log-encoded in targets | §5.5, §9.1 |
| box velocity / accel / yaw rate | vehicle frame **(inference)** | m/s, m/s², rad/s | zeroed if motion mask False | `bev_box3d_loader.py:437-441` |
| ego pose | odom/world → vehicle | m | float64 | `AL/odometry.py:193-199` |
| relative pose | veh(t-1) → veh(t) | m | `T_curr⁻¹ T_prev` | `relative_odometry_processor.py:129` |
| timestamps | - | ns (Δ in s) | label vs frame differ ≤ 50 ms | §5.4 |

---

## 11. Sanity checks per stage (sensor-explorer requirements)

IDs are for the planned sensor explorer (`../../sensors/IDEAS.md`, `../../architecture/SENSOR_EXPLORER_DESIGN.md`). "Expect" = expected value under the static reading.

| ID | Stage | Check | Expect / red flag | Basis |
|---|---|---|---|---|
| S-D1 | dataset | recordings per iterator after filtering (manual / auto / both), per usage | TRAIN manual > 0; recordings in both iterators listed | `GT/data_filters.py:340-354` |
| S-D2 | dataset | share of training frames from manual recordings | ≈ 5 % | `GT/model.py:354` |
| S-D3 | dataset | per-sample `task_info` from the identifier vs all intervals of its recording | mismatch = mixed recording, subset may be mislabelled | `LD/multimodal_dataset.py:1541-1555` |
| S-D4 | sync | `FRAME_META.timestamp_ns − label timestamp_ns`, `− ODOM ts`, `− lidar sample ts` per frame | \|Δ\| ≤ 50 ms; histogram; outliers = desync | §3.3, §5.4 |
| S-D5 | sync | frame period from FRAME_META | ≈ 467 ms (2.14 Hz) | observed |
| S-D6 | loading | count of dropped frames (missing stream) and loader dummies (`valid=False`) per key | 0 in clean data; ≤ 5 corrupt per loader before raise | `:1044-1055`; loaders |
| S-C1 | camera | image shape and dtype per camera; scale factor = 1 | TV 1536², FC1 1280x2304, uint8 → float 0..255 | §5.1 |
| S-C2 | camera | calibration source (Loomy stream vs warping fallback) per camera | fallback count = 0 | `AL/multiview.py:468-476` |
| S-C3 | camera | `camera_types` vs stream `rectified_intrinsics.model_type`, `cut_angle` value | TV deformed cylinder with non-zero cut angle | `:1451-1476`; F-11 |
| S-C4 | camera | GT box corners projected into each image (overlay) | aligned to objects (V4) | §5.1 |
| S-C5 | camera | occlusion mask coverage per camera, mask/image count match | masks present; no silent fallback to dummy | `AL/multiview.py:500-512` |
| S-L1 | lidar | raw PCD field types (intensity U4 vs F4) | U4 on all files → C1 applies | observed |
| S-L2 | lidar | `num_points` loaded vs 460,800 cap; points removed by the 304 m square | cap not hit (350-380k) | `AL/lidar.py:237-247` |
| S-L3 | lidar | **`delta_t` values on valid rows**: `isnan` fraction, `unique()` and min/max | 0 % NaN and constant (0 or 2³²−1) → C1; 100 % NaN → F-58 | `AL/lidar.py:234-235` |
| S-L4 | lidar | valid-point fraction after the voxeliser mask; occupied pillars | > 0; compare with point count inside the volume | `pointpillars_voxelizer.py:131,209-227,359` |
| S-L5 | lidar | normalised intensity and `delta_t` feature ranges | within [-1, 1]; a value of ~4e10 (2³²−1 cast) = broken feature | `:145-185` |
| S-L6 | lidar | z histogram vs ±5 m cut; BEV density vs range | ground plane near the expected height | volume |
| S-O1 | odometry | REL_ODOM rotation orthonormality, translation per frame vs ego speed × Δt | `‖t‖ ≈ v·Δt`; identity at sequence start | §5.4 |
| S-O2 | odometry | REL_ODOM `valid` vs ODOM `valid` | ODOM dummy while REL_ODOM valid = silent identity/garbage | `relative_odometry_processor.py:141-148` |
| S-O3 | odometry | `Δt` distribution | ≈ 0.467 s; 0 at resets | |
| S-B1 | labels | boxes in JSON vs kept (BEV filter, unknown label, cap) per frame | count skipped per reason | `bev_box3d_loader.py:459-496` |
| S-B2 | labels | frames with ≥ 250 boxes; ignore regions in JSON vs ignore boxes kept | ignore loss when cap is hit | C4 |
| S-B3 | labels | class histogram after mapping and offset; ids of PassengerCar…Pedestrian in both label sets | consistent ids | C5 |
| S-B4 | labels | track ids: replaced by `K_NO_PER_SEQUENCE_TRACK_ID`, duplicates per frame, persistence across frames | stable ids per object | `:551-554` |
| S-B5 | labels | motion mask fraction; velocity for static objects | | `:431-443` |
| S-G1 | targets | boxes removed by the ghost filter (by track / by centre), per stage | non-zero only where listed; also counted at eval (F-26) | `SD/gt_filter.py` |
| S-G2 | targets | `DenseFusionGT`: num valid, num ignore, `log` sizes finite, sin²+cos² = 1 | no −inf on valid rows | §9.1 |
| S-G3 | targets | 5v5r1l: boxes turned into ignore by FixedRadarDropout | per azimuth sector | C6 |

---

## 12. Open questions

1. What does NumPy produce for `full_like(uint32, nan)` on the training machines (numpy version, CPU), and does pypcd4 return `uint32` for `U 4` there? This decides C1 against F-58 (check S-L3).
2. How are frames of a recording that holds both manual and auto intervals assigned (labels loaded per frame vs per recording)? This matters for S-D2/S-D3.
3. Do the 4-class and 5-class label sets share class ids? (C5)
4. Where, if at all, are images normalised (backbone)?

---

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-58 (DD01-C1) | BUG/DOC (corrects F-58) | Loomy lidar `delta_t` is created with `dtype=intensity.dtype`. Intensity is `uint32` in all 30 test PCDs, so NaN cannot be stored. Valid points get a finite, implementation-defined value (likely 0), and only padding rows are NaN. F-58's "every point invalid" then does not hold for these files. The intended "missing" marker is also lost, and an unexpected value (e.g. 2³²−1 → normalised ~4e10) is possible on some platforms | `AL/lidar.py:232-235,249-250`; PCD headers `TYPE F F F U U` (observed) | Mechanism confirmed statically; cast value needs runtime check (S-L3) |
| F-80 (DD01-C2) | DOC | `get_iterator_config_for_custom_split` docstring says "not used in the default configuration", but the GT TRAIN step uses it | `GT/data_filters.py:162-165` vs `GT/model.py:353-360` | Confirmed |
| F-118 (DD01-C3) | EVAL/DATA | The sample identifier's label source (`_manual`/`_auto`) comes from the first matching interval of the recording only. Mixed recordings get one label for all frames, and evaluation subsets inherit it | `LD/multimodal_dataset.py:530-536,1541-1555` | Confirmed mechanism; impact depends on mixed recordings |
| F-98 (DD01-C4) | BUG (minor) | Ignore regions are appended after all regular boxes and share `MAX_BOX_COUNT=250`; once 250 in-range boxes are reached, ignore boxes are silently dropped from the box list (only the unused BEV grid mask keeps them) | `XC/datasets/common/bev_box3d_loader.py:459-460,631-637` | Confirmed mechanism; frequency unknown |
| F-119 (DD01-C5) | CFG (check) | Label class offset is taken from the default **4-class** label set (`DyoLabelClasses`), while GT labels use the **5-class** set; correctness relies on identical ids | `MM/common/data/dyo_label_utils.py:16-32`; `SD/gt_builder.py:97-98`; `XC/datasets/combined/definitions.py:16-27` | Hypothesis (label-set files external) |
| F-120 (DD01-C6) | CFG | In `_5v5r1l`, `FixedRadarDropout` is a *common* transform (all stages incl. evaluation) and converts GT boxes outside the 5-radar FOV into ignore boxes, changing eval GT | `RT/model.py:1051`; `radar_fov_transformation.py:304-314`; `MM/utils/bbox.py:363` | Confirmed mechanism (variant only) |
| F-121 (DD01-C7) | PERF | `bev_grid_mask` [B, 2304, 768] bool is rasterised per ignore region and transferred for every frame, but unused by training/metrics | `bev_box3d_loader.py:616-629,655`; only consumer `SD/visualization/visualize_worst_case_frames.py:610` | Confirmed (grep) |
| F-104 (DD01-C8) | DATA | Labels, odometry and lidar are synchronised to the FC1 frame within ±50 ms; label `timestamp_ns` and frame `timestamp_ns` can differ, which is not compensated (≈ 1.5 m at 30 m/s relative speed) | `LD/multimodal_dataset.py:289,1400-1407`; `bev_box3d_loader.py:646` | Hypothesis (needs S-D4) |
| F-122 (DD01-C9) | ROBUSTNESS | `multimodal_processor` swallows any loader exception for the whole sample (logs only); REL_ODOM is always `valid=True` even when ODOM is a dummy; a missing camera image is replaced by a dummy with `valid=True` | `LD/multimodal_dataset.py:180-189`; `relative_odometry_processor.py:141-148`; `AL/multiview.py:418-423` | Confirmed mechanisms |
| F-121 (DD01-C10) | DATA | Labels with a class not in the label set are dropped (not ignore); predictions on them become negatives/FPs | `bev_box3d_loader.py:486-496` | Confirmed mechanism; frequency unknown |
| F-123 (DD01-C11) | CFG | Camera intrinsics fall back silently to static warping calibration when a camera is absent from the Loomy calibration list | `AL/multiview.py:468-476` | Confirmed mechanism |

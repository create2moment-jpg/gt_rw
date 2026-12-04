# Evidence schema v1 (evidence_schema 1.0.0; DuckDB + Parquet store, SQLite fallback)

Contract of the materialised evidence layer of the query-first evaluation platform (owner brief
`docs/research/briefs/sensor_state_evaluation_platform_prompt.md`, design `docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §3).
Code: `backend/gtdebug_backend/evidence/` (`schema.py` is the single source of this catalogue; regenerate the tables
section with `py -3.13 -I -B backend\gtdebug_backend\evidence\__main__.py schema --dataset-version <dv> --markdown`).
Feature page: `features/query_and_cohorts.md`.

## Layout

```
artifacts/evidence/<dataset_version>/
  parquet/               default store (W32 item 2, duckdb installed): _catalog.json + zstd Parquet per table and
                         partition, queried with DuckDB (user SQL uses DuckDB's dialect)
  evidence.sqlite        fallback store (no duckdb, or GTWB_EVIDENCE_STORE=sqlite): all tables below (SQLite 3,
                         journal mode DELETE); converted to Parquet on the next materialisation when duckdb is present
  manifest.json          dataset manifest (also in the provenance table)
  cohorts/<id>.json      saved cohorts (logical datasets)
```

`dataset_version` and cohort ids: `^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$` (cohorts without `.`).

## Conventions

- **Frames:** ego frame of the current frame (x forward, y left, z up, metres), as in `schemas/README.md`.
- **Continuous values, units in names:** `_m`, `_deg`, `_s`, `_hz`, `_m_s`, `_m_s2`, `_m_s3`, `_deg_s`, `_px`, `_dbsm`;
  `count`, `fraction` and `0/1` in the unit column. Buckets and cohorts are derived at query time, never stored.
- **NULL** means "not available" (e.g. sensor columns without schema-1.2 point tensors, ego motion without poses,
  camera columns without calibration). It never means zero.
- **Keys:** `obj_key`, `pred_key`, `eval_key` are integer surrogate keys, stable within a dataset version (not across
  versions). Natural keys are kept next to them (`seq_id, frame_index, gt_id` / `model_id, seq_id, frame_index, det_id`).
- **Camera columns** are dataset-specific: `in_<camera>_fov` per camera of the GT source bundle and `in_<group>_fov`
  for an id prefix shared by at least two cameras (`tv_front`, `tv_left`, … → `in_tv_fov`). The tables below show the
  synthetic camera set (`tv_front, tv_left, tv_rear, tv_right, fc1`).
- **Camera model:** cylindrical (`geometry.make_projector`, as the model): a camera "sees" a box when its centre projects
  validly (z > 0.5 m, inside the image).
- **Sensor evidence** (schema 1.2 tensors `s0.<sensor>.points`, sensors described in `manifest.model.sensors[]`):
  lidar counts use the 3D box, radar counts the BEV footprint (radar elevation is unreliable). Doppler residual =
  mean |v_r,over-ground − v_box·û| with û from the radar mount (`devices[].mount` by `device_role`) or the ego origin.
- **Occlusion** (`occlusion_fraction`) is a geometric BEV proxy (azimuth extent covered by closer GT boxes), not a
  label: the bundles carry no occlusion attribute yet.

## Versions and provenance

| Version | Value | Bump when |
|---|---|---|
| `evidence_schema` | 1.0.0 | a table/column changes (major: incompatible) |
| `extractor` | 1.0.0 | scene/frame/object/track/prediction values change |
| `matcher` | 1.0.0 | a match strategy changes |
| `evaluator` | 1.0.0 | evaluation_record values change |
| `enrichment` | 1.0.0 | fp_forensics values change |
| `signature_stage` | 1.0.0 | fp_signature rows change (with the explain `SIGNATURE_VERSION`, `fp-signature-1.0.0`) |

Every stage has a content/version cache key in `stage_cache` (sha256 over canonical JSON of its inputs):

| Stage | Tables | Key inputs |
|---|---|---|
| `dataset` | scene_state, frame_state, object_state, track_state | per-frame scene hashes (GT, ego pose, camera calibration, sensor tensor bytes, class list), extractor + schema versions, extraction params |
| `pred:<model>` | model, model_frame, prediction | dataset key, bundle content sha256 (manifest, frames/, tensors/), extractor version |
| `eval:<model>:<match_config_id>` | match, evaluation_record, fp_forensics | pred key, match config, matcher/evaluator/enrichment versions and params |
| `sig:<model>:<match_config_id>` (only with `--signatures`) | fp_signature | eval key, explain `SIGNATURE_VERSION`, signature stage version, cluster threshold + distance weights |

`fp_signature` is an additive table (evidence_schema stays 1.0.0, dataset fingerprints are unchanged): stores materialised
before it existed validate without it and get it (empty) on the next materialisation. Recomputing an `eval:` stage
deletes its signatures and the `sig:` cache key. With signatures the manifest also carries `signatures {signature_version,
stage_version, distance_weights, stages {stage: details}}` (absent otherwise, so older manifests stay byte-identical).

A dataset version is immutable: materialising it again with a different `dataset` key is refused (CLI exit 3, HTTP 409)
unless `--force`. Further models may be added when every frame they cover has the dataset's scene hash.

**`manifest.json`** (schema `gtdebug.evidence.manifest`): `evidence_schema_version, dataset_version, created, updated,
selection {definition, runs, sequences, num_frames}, sampling {definition, sequences[{seq_id, num_frames,
mean_sampling_frequency_hz, duration_s}]}, gt {source_model, classes, camera_ids, scene_sha256, gt_version},
versions, dataset_fingerprint, extraction_params, enrichment_params, sources[{model_id, path, manifest_run_id, config_name,
content_sha256, files, bytes, hash_mode, num_frames, prediction_version, is_gt_source}], match_configs[], stages
{stage: fingerprint}, tables {name: rows}, storage {engine, file, sqlite_version}`.

**Cohort JSON** (schema `gtdebug.evidence.cohort`): `id, dataset_version, title, description, where, fp_where, created,
population_size, population_sha256` (sha256 over the comma-joined sorted `obj_key`s), `extra`.

## Matching and metric semantics

- `greedy_center_bev` mirrors the reference `_match_boxes` via `gtdebug_backend.matching.match_frame`: per class
  (or over all classes when `class_aware = 0`), predictions with `score >= score_thr` by descending score take the
  nearest untaken GT by BEV centre distance; TP iff distance `< dist_thr_m`. Ignore boxes are never matched.
- `match` keeps every prediction (TP/FP/BELOW) and every GT box (TP via its prediction row, FN, IGNORED).
- `evaluation_record` keeps TP pairs, FP predictions and FN GT boxes; TP errors follow DD-07 §5.1 (mATE, mAVE, mAOE,
  mASE definitions); `id_switch` follows `tracks.py`.
- `fp_forensics` category precedence: `duplicate` (same-class TP within 1 m) > `ghost_track` (predicted track never TP,
  alive ≥ 3 frames) > `persistent` (≥ 3 consecutive FP frames of a track or a same-class spatial chain) >
  `instantaneous`. `hyp_*` are the eight hypothesis rules of `hypotheses.py` (suggestions, not causes).

## Views

- `pred_as_object`: predictions with the object_state names (`class`, `distance_m`, `side`, `in_*_fov`,
  `lidar_points_in_gt_box` = points in the predicted box, ego context, `ignore` = 0). Used to apply a cohort predicate
  to FPs; columns with GT-only meaning (`track_id`, `manual`, `occlusion_fraction`, `track_age_s`, …) are absent, so a
  predicate using them falls back to the `near_cohort` FP restriction.
- `gt_eval`: `evaluation_record` (TP/FN) joined with `object_state`: recall of any population with plain SQL.

## Read-only query contract

User SQL: one `SELECT`/`WITH` statement, ≤ 20 000 characters; the file is opened with `mode=ro` and `PRAGMA query_only`;
an authorizer allows only SELECT/READ/FUNCTION/RECURSIVE and read pragmas (`table_info`, `index_list`, …) and denies
writes, DDL, ATTACH/DETACH, transactions, PRAGMA writes and `load_extension`/`zeroblob`/`randomblob`; row limit
(default 1000, max 50 000 over HTTP) and timeout (default 10 s, max 60 s) via a progress handler.

## Tables

### `scene_state` (table, one row per sequence)

Scene characteristics and reusable scene attributes (brief §3, §4 Scene).

Primary key: `seq_id`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `seq_id` | TEXT |  | sequence id |
| `seq_name` | TEXT |  | sequence name from the manifest (if any) |
| `num_frames` | INTEGER | count | frames in the dataset for this sequence |
| `duration_s` | REAL | s | last minus first timestamp |
| `mean_sampling_frequency_hz` | REAL | Hz | (num_frames - 1) / duration_s |
| `min_frame_interval_s` | REAL | s | smallest delta-t between consecutive frames |
| `max_frame_interval_s` | REAL | s | largest delta-t (dropped frames show here) |
| `ego_speed_mean_m_s` | REAL | m/s | mean ego speed |
| `ego_speed_max_m_s` | REAL | m/s | max ego speed |
| `ego_abs_accel_max_m_s2` | REAL | m/s^2 | max \|ego acceleration\| |
| `ego_abs_yaw_rate_max_deg_s` | REAL | deg/s | max \|ego yaw rate\| |
| `ego_path_length_m` | REAL | m | driven distance (sum of BEV pose steps) |
| `gt_per_frame_mean` | REAL | count | mean non-ignored GT boxes per frame (object density) |
| `gt_per_frame_max` | INTEGER | count | max non-ignored GT boxes in a frame |
| `num_gt_tracks` | INTEGER | count | distinct GT track ids |
| `static_track_fraction` | REAL | fraction | GT tracks with mean speed < 0.5 m/s (parked/static proxy) |
| `ignore_boxes_per_frame_mean` | REAL | count | mean ignore boxes per frame |
| `manual_fraction` | REAL | fraction | share of GT boxes flagged manual |
| `metadata_json` | TEXT |  | extra manifest keys of the sequence (weather, lighting, location ...) as JSON |

### `frame_state` (table, one row per frame)

Timing, ego motion, counts and sensor characteristics per frame (brief §3, §4).

Primary key: `seq_id, frame_index`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `seq_id` | TEXT |  | sequence id |
| `frame_index` | INTEGER |  | frame index (bundle) |
| `frame_pos` | INTEGER |  | 0-based position within the sequence |
| `timestamp_ns` | INTEGER | ns | frame timestamp |
| `timestamp_s` | REAL | s | timestamp_ns / 1e9 |
| `frame_interval_s` | REAL | s | delta-t to the previous frame (NULL for the first) |
| `sampling_frequency_hz` | REAL | Hz | 1 / frame_interval_s |
| `temporal_window_frames` | INTEGER | count | frames of history available (frame_pos + 1) |
| `temporal_window_seconds` | REAL | s | time since the first frame of the sequence |
| `ego_x_m` | REAL | m | ego position x (world) |
| `ego_y_m` | REAL | m | ego position y (world) |
| `ego_z_m` | REAL | m | ego position z (world) |
| `ego_yaw_deg` | REAL | deg | ego heading (world) |
| `ego_speed_m_s` | REAL | m/s | ego speed, central difference of poses |
| `ego_accel_m_s2` | REAL | m/s^2 | d(speed)/dt |
| `ego_jerk_m_s3` | REAL | m/s^3 | d(accel)/dt |
| `ego_yaw_rate_deg_s` | REAL | deg/s | d(yaw)/dt, left positive |
| `ego_pitch_rate_deg_s` | REAL | deg/s | d(pitch)/dt |
| `ego_roll_rate_deg_s` | REAL | deg/s | d(roll)/dt |
| `ego_lat_accel_m_s2` | REAL | m/s^2 | speed * yaw rate (lateral acceleration) |
| `num_gt` | INTEGER | count | non-ignored GT boxes |
| `num_gt_ignored` | INTEGER | count | ignore boxes |
| `num_gt_manual` | INTEGER | count | GT boxes flagged manual |
| `num_cameras` | INTEGER | count | cameras with calibration in the frame |
| `num_camera_images` | INTEGER | count | cameras with an image file |
| `lidar_points_total` | INTEGER | count | lidar points in the frame (NULL without point tensors) |
| `radar_points_total` | INTEGER | count | radar points in the frame (NULL without point tensors) |
| `sensor_points_json` | TEXT |  | per-sensor point counts {sensor_id: count} (NULL without point tensors) |
| `scene_hash` | TEXT |  | sha256 of the frame's GT, ego pose, cameras and sensor tensors (identity check across runs) |

### `object_state` (table, one row per GT box per frame)

GT geometry, class, motion, visibility, occlusion, sensor evidence and temporal context (brief §3, §5).

Primary key: `obj_key`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `obj_key` | INTEGER |  | surrogate key (stable within a dataset version) |
| `seq_id` | TEXT |  | sequence id |
| `frame_index` | INTEGER |  | frame index |
| `timestamp_s` | REAL | s | frame timestamp |
| `gt_id` | INTEGER |  | GT box id within the frame (bundle id) |
| `track_id` | INTEGER |  | GT track id (-1 none) |
| `class` | TEXT |  | class name |
| `class_id` | INTEGER |  | class index in the dataset class list |
| `x_m` | REAL | m | box centre x (forward), ego frame |
| `y_m` | REAL | m | box centre y (left), ego frame |
| `z_m` | REAL | m | box centre z (up), ego frame |
| `length_m` | REAL | m | box length (full extent) |
| `width_m` | REAL | m | box width |
| `height_m` | REAL | m | box height |
| `yaw_deg` | REAL | deg | heading about +z from +x, (-180, 180] |
| `distance_m` | REAL | m | BEV radial distance from the ego origin, hypot(x, y) |
| `azimuth_deg` | REAL | deg | atan2(y, x); positive = left of ego |
| `side` | TEXT |  | 'left' (y >= 0) or 'right' (y < 0) |
| `lateral_m` | REAL | m | signed lateral offset (= y_m, left positive) |
| `longitudinal_m` | REAL | m | signed longitudinal offset (= x_m, forward positive) |
| `vx_m_s` | REAL | m/s | velocity x (over ground, ego axes) |
| `vy_m_s` | REAL | m/s | velocity y (over ground, ego axes) |
| `speed_m_s` | REAL | m/s | hypot(vx, vy) |
| `cams_visible` | INTEGER | count | cameras whose cylindrical projection of the box centre is valid (NULL without cameras) |
| `in_tv_front_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_front (cylindrical model) |
| `in_tv_left_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_left (cylindrical model) |
| `in_tv_rear_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_rear (cylindrical model) |
| `in_tv_right_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_right (cylindrical model) |
| `in_fc1_fov` | INTEGER | 0/1 | box centre projects validly into camera fc1 (cylindrical model) |
| `in_tv_fov` | INTEGER | 0/1 | in the FoV of any of tv_front, tv_left, tv_rear, tv_right |
| `best_cam` | TEXT |  | camera with the most box points in the image (ties: list order) |
| `best_cam_u_px` | REAL | px | centre u in best_cam |
| `best_cam_v_px` | REAL | px | centre v in best_cam |
| `truncation_fraction` | REAL | fraction | 1 - max over cameras of the share of the 9 box points (centre + corners) inside the image |
| `occlusion_fraction` | REAL | fraction | geometric BEV proxy: share of the box's azimuth extent covered by closer GT boxes |
| `lidar_points_in_gt_box` | INTEGER | count | lidar points inside the 3D box (NULL without lidar tensors) |
| `radar_points_in_gt_box` | INTEGER | count | radar points inside the BEV box footprint (NULL without radar tensors) |
| `radar_rcs_mean_dbsm` | REAL | dBsm | mean RCS of the radar points in the box (needs an 'rcs' field) |
| `radar_doppler_residual_m_s` | REAL | m/s | mean \|measured - expected radial velocity\| of the radar points in the box (needs a radial velocity field) |
| `nearby_gt_count` | INTEGER | count | other non-ignored GT boxes within the density radius (manifest extraction.density_radius_m, default 10 m) |
| `nearest_gt_dist_m` | REAL | m | BEV distance to the nearest other non-ignored GT box |
| `ego_speed_m_s` | REAL | m/s | ego speed of the frame (from ego poses) |
| `ego_accel_m_s2` | REAL | m/s^2 | ego longitudinal acceleration of the frame |
| `ego_yaw_rate_deg_s` | REAL | deg/s | ego yaw rate of the frame (signed, left positive) |
| `track_age_s` | REAL | s | time since the first observation of this GT track |
| `track_age_frames` | INTEGER | count | observations of this GT track so far (1 = first) |
| `observation_gap_s` | REAL | s | time since the previous observation of this track (NULL for the first) |
| `post_occlusion` | INTEGER | 0/1 | visible now and not visible at the previous observation (recovery frame) |
| `visible` | INTEGER | 0/1 | cams_visible > 0 or lidar points > 0 (NULL when neither is known) |
| `manual` | INTEGER | 0/1 | manual label flag |
| `ignore` | INTEGER | 0/1 | ignore region (never matched; excluded from metrics) |

### `track_state` (table, one row per GT track)

Temporal history: age, gaps, occlusion episodes, recovery, motion (brief §3, §5).

Primary key: `seq_id, track_id`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `seq_id` | TEXT |  | sequence id |
| `track_id` | INTEGER |  | GT track id |
| `class` | TEXT |  | majority class |
| `first_frame` | INTEGER |  | first frame index |
| `last_frame` | INTEGER |  | last frame index |
| `first_timestamp_s` | REAL | s |  |
| `last_timestamp_s` | REAL | s |  |
| `num_frames` | INTEGER | count | observations |
| `lifetime_frames` | INTEGER | count | sequence frames from first to last (inclusive) |
| `age_s` | REAL | s | last - first timestamp |
| `coverage_fraction` | REAL | fraction | num_frames / lifetime_frames |
| `num_gaps` | INTEGER | count | spans of missing observations inside the lifetime |
| `max_gap_frames` | INTEGER | count | longest span of missing observations |
| `observation_gap_s` | REAL | s | largest time between consecutive observations |
| `invisible_frames` | INTEGER | count | observations with visible = 0 |
| `occlusion_episodes` | INTEGER | count | maximal runs of invisible observations |
| `longest_occlusion_s` | REAL | s | duration of the longest invisible run |
| `recovered_after_occlusion` | INTEGER | 0/1 | visible again after an occlusion episode |
| `enters_late` | INTEGER | 0/1 | first frame is after the sequence start |
| `leaves_early` | INTEGER | 0/1 | last frame is before the sequence end |
| `min_distance_m` | REAL | m |  |
| `mean_distance_m` | REAL | m |  |
| `max_distance_m` | REAL | m |  |
| `mean_speed_m_s` | REAL | m/s |  |
| `max_speed_m_s` | REAL | m/s |  |
| `manual_fraction` | REAL | fraction | share of manual observations |

### `model` (table, one row per model (= bundle/run))

Registered models and their provenance (brief §12).

Primary key: `model_id`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `model_id` | TEXT |  | run key (directory name); the run id in workbench deep links |
| `manifest_run_id` | TEXT |  | run_id inside the bundle manifest |
| `source_path` | TEXT |  | bundle directory at materialisation time |
| `created` | TEXT |  | bundle creation time |
| `source_kind` | TEXT |  | capture \| synthetic |
| `capture_level` | TEXT |  |  |
| `bundle_schema_version` | TEXT |  | artifact schema version of the bundle |
| `config_name` | TEXT |  | model config (resolved profile) |
| `task_id` | TEXT |  |  |
| `head_type` | TEXT |  |  |
| `checkpoint` | TEXT |  |  |
| `checkpoint_sha256` | TEXT |  |  |
| `classes_json` | TEXT |  | model class list |
| `content_sha256` | TEXT |  | content hash of the bundle files read (prediction_version) |
| `num_frames` | INTEGER | count | frames covered |
| `num_predictions` | INTEGER | count | decoded predictions stored |
| `is_gt_source` | INTEGER | 0/1 | this bundle supplied the dataset's GT/scene state |

### `model_frame` (table, one row per model x frame)

Frame coverage of each model (populations are intersected over compared models).

Primary key: `model_id, seq_id, frame_index`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `model_id` | TEXT |  |  |
| `seq_id` | TEXT |  |  |
| `frame_index` | INTEGER |  |  |
| `num_predictions` | INTEGER | count | decoded predictions in the frame |

### `prediction` (table, one row per decoded prediction)

Structured model outputs, retained after evaluation (brief §3, §6).

Primary key: `pred_key`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `pred_key` | INTEGER |  | surrogate key |
| `model_id` | TEXT |  |  |
| `seq_id` | TEXT |  |  |
| `frame_index` | INTEGER |  |  |
| `timestamp_s` | REAL | s |  |
| `det_id` | INTEGER |  | detection id within the frame (bundle id) |
| `query_slot` | INTEGER |  | decoder query slot |
| `slot_kind` | TEXT |  | learned \| memory \| radar \| other (resolved profile) |
| `class` | TEXT |  | predicted class name |
| `class_id` | INTEGER |  | predicted class index mapped to the dataset class list (-1 unknown) |
| `score` | REAL |  | confidence |
| `x_m` | REAL | m | box centre x (forward), ego frame |
| `y_m` | REAL | m | box centre y (left), ego frame |
| `z_m` | REAL | m | box centre z (up), ego frame |
| `length_m` | REAL | m | box length (full extent) |
| `width_m` | REAL | m | box width |
| `height_m` | REAL | m | box height |
| `yaw_deg` | REAL | deg | heading about +z from +x, (-180, 180] |
| `distance_m` | REAL | m | BEV radial distance from the ego origin, hypot(x, y) |
| `azimuth_deg` | REAL | deg | atan2(y, x); positive = left of ego |
| `side` | TEXT |  | 'left' (y >= 0) or 'right' (y < 0) |
| `lateral_m` | REAL | m | signed lateral offset (= y_m, left positive) |
| `longitudinal_m` | REAL | m | signed longitudinal offset (= x_m, forward positive) |
| `vx_m_s` | REAL | m/s | velocity x (over ground, ego axes) |
| `vy_m_s` | REAL | m/s | velocity y (over ground, ego axes) |
| `speed_m_s` | REAL | m/s | hypot(vx, vy) |
| `track_id` | INTEGER |  | predicted track id (-1 none) |
| `cams_visible` | INTEGER | count | cameras where the predicted centre projects validly |
| `in_tv_front_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_front (cylindrical model) |
| `in_tv_left_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_left (cylindrical model) |
| `in_tv_rear_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_rear (cylindrical model) |
| `in_tv_right_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_right (cylindrical model) |
| `in_fc1_fov` | INTEGER | 0/1 | box centre projects validly into camera fc1 (cylindrical model) |
| `in_tv_fov` | INTEGER | 0/1 | in the FoV of any of tv_front, tv_left, tv_rear, tv_right |
| `lidar_points_in_pred_box` | INTEGER | count | lidar points in the predicted 3D box (score >= pred_evidence_min_score; else NULL) |
| `radar_points_in_pred_box` | INTEGER | count | radar points in the predicted BEV box (as above) |
| `in_ignore_region` | INTEGER | 0/1 | centre inside an ignore box |

### `match_config` (table, one row per matching configuration)

Versioned matching configurations (brief §6).

Primary key: `match_config_id`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `match_config_id` | TEXT |  | <strategy>-d<dist>-s<score>-<ca\|cag> |
| `strategy` | TEXT |  | greedy_center_bev (mirrors the reference _match_boxes) |
| `dist_thr_m` | REAL | m | TP iff BEV centre distance < this |
| `score_thr` | REAL |  | predictions below are BELOW |
| `class_aware` | INTEGER | 0/1 | same-class matching only |
| `matcher_version` | TEXT |  |  |
| `params_json` | TEXT |  | full configuration as JSON |

### `match` (table, one row per prediction and per GT box per (model, match config))

Persisted frame-level matching with status and cost, not only a boolean (brief §6).

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `match_config_id` | TEXT |  |  |
| `model_id` | TEXT |  |  |
| `seq_id` | TEXT |  |  |
| `frame_index` | INTEGER |  |  |
| `pred_key` | INTEGER |  | prediction (NULL for FN/IGNORED rows) |
| `obj_key` | INTEGER |  | matched GT (TP) or the GT of an FN/IGNORED row |
| `status` | TEXT |  | TP \| FP \| BELOW (predictions); FN \| IGNORED (GT) |
| `dist_m` | REAL | m | matching cost: BEV centre distance of the pair (TP) |
| `nearest_obj_key` | INTEGER |  | FP/BELOW: nearest non-ignored GT of any class |
| `nearest_dist_m` | REAL | m | distance to nearest_obj_key |

### `evaluation_record` (table, one row per TP pair, FP prediction and FN GT per (model, match config))

Canonical comparison records: the single source of headline metrics and diagnostics (brief §3, §15).

Primary key: `eval_key`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `eval_key` | INTEGER |  | surrogate key |
| `match_config_id` | TEXT |  |  |
| `model_id` | TEXT |  |  |
| `seq_id` | TEXT |  |  |
| `frame_index` | INTEGER |  |  |
| `timestamp_s` | REAL | s |  |
| `status` | TEXT |  | TP \| FP \| FN |
| `obj_key` | INTEGER |  | GT (TP, FN) |
| `gt_id` | INTEGER |  |  |
| `gt_track_id` | INTEGER |  |  |
| `pred_key` | INTEGER |  | prediction (TP, FP) |
| `det_id` | INTEGER |  |  |
| `pred_track_id` | INTEGER |  |  |
| `class` | TEXT |  | GT class (TP, FN) or predicted class (FP) |
| `pred_class` | TEXT |  | predicted class (TP, FP) |
| `score` | REAL |  | prediction score (TP, FP) |
| `distance_m` | REAL | m | GT distance (TP, FN) or prediction distance (FP) |
| `loc_err_m` | REAL | m | TP: BEV centre error (mATE definition, DD-07 §5.1) |
| `loc_err_3d_m` | REAL | m | TP: 3D centre error |
| `vel_err_m_s` | REAL | m/s | TP: L2 velocity error (mAVE definition) |
| `yaw_err_deg` | REAL | deg | TP: \|wrapped yaw difference\| in [0, 180] (mAOE definition) |
| `size_err` | REAL |  | TP: 1 - aligned 3D IoU of the sizes (mASE definition) |
| `iou_bev` | REAL |  | TP: rotated BEV IoU |
| `id_switch` | INTEGER | 0/1 | TP: the GT track was last matched to a different predicted track (tracks.py semantics) |
| `nearest_gt_dist_m` | REAL | m | FP: distance to the nearest non-ignored GT |
| `nearest_gt_class` | TEXT |  | FP: class of that GT |
| `in_ignore_region` | INTEGER | 0/1 | FP: centre inside an ignore box |

### `fp_forensics` (table, one row per FP evaluation record)

FP categories (instantaneous / persistent / ghost_track / duplicate), hypotheses and context (brief §7, §8).

Primary key: `eval_key`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `eval_key` | INTEGER |  | evaluation_record key |
| `match_config_id` | TEXT |  |  |
| `model_id` | TEXT |  |  |
| `seq_id` | TEXT |  |  |
| `frame_index` | INTEGER |  |  |
| `pred_key` | INTEGER |  |  |
| `det_id` | INTEGER |  |  |
| `pred_track_id` | INTEGER |  |  |
| `class` | TEXT |  | predicted class |
| `score` | REAL |  |  |
| `category` | TEXT |  | duplicate > ghost_track > persistent > instantaneous (first that applies) |
| `hypotheses` | TEXT |  | comma-separated FP hypothesis codes (hypotheses.py rules) |
| `hyp_duplicate` | INTEGER | 0/1 |  |
| `hyp_localization` | INTEGER | 0/1 |  |
| `hyp_class_confusion` | INTEGER | 0/1 |  |
| `hyp_background` | INTEGER | 0/1 |  |
| `hyp_temporal_carryover` | INTEGER | 0/1 |  |
| `hyp_fov_border` | INTEGER | 0/1 |  |
| `hyp_late_layer_rise` | INTEGER | 0/1 |  |
| `hyp_ignore_region` | INTEGER | 0/1 |  |
| `chain_kind` | TEXT |  | track (predicted track id) \| spatial (same-class FP chain without track ids) |
| `chain_id` | INTEGER |  | track id, or a spatial chain number |
| `fp_run_frames` | INTEGER | count | length of the consecutive FP run containing this FP |
| `fp_run_position` | INTEGER |  | 1-based position within that run (persistence so far) |
| `track_lifetime_frames` | INTEGER | count | frames the predicted track/chain is present (score >= score_thr) |
| `track_lifetime_s` | REAL | s |  |
| `track_tp_frames` | INTEGER | count | frames the track is TP |
| `track_fp_frames` | INTEGER | count | frames the track is FP |
| `track_max_score` | REAL |  |  |
| `track_mean_score` | REAL |  |  |
| `score_delta_prev` | REAL |  | score change since the previous frame of the chain (confidence trajectory) |
| `slot_kind` | TEXT |  |  |
| `distance_m` | REAL | m |  |
| `azimuth_deg` | REAL | deg |  |
| `side` | TEXT |  |  |
| `cams_visible` | INTEGER | count |  |
| `lidar_points_in_pred_box` | INTEGER | count |  |
| `radar_points_in_pred_box` | INTEGER | count |  |
| `sensor_disagreement` | INTEGER | 0/1 | camera-visible XOR lidar points > 0 (NULL without lidar) |
| `nearby_gt_count` | INTEGER | count | non-ignored GT within the density radius of the FP |
| `nearest_gt_dist_m` | REAL | m |  |
| `nearest_gt_class` | TEXT |  |  |
| `in_ignore_region` | INTEGER | 0/1 |  |
| `ego_speed_m_s` | REAL | m/s | ego speed of the frame (from ego poses) |
| `ego_accel_m_s2` | REAL | m/s^2 | ego longitudinal acceleration of the frame |
| `ego_yaw_rate_deg_s` | REAL | deg/s | ego yaw rate of the frame (signed, left positive) |
| `frame_interval_s` | REAL | s |  |

### `fp_signature` (table, one row per FP evaluation record per (model, match config), when materialised with --signatures)

FP trace signatures (features/fp_population.md): ranked backtrace factors and key measured values per FP, plus the FP cluster it belongs to. Computed by the FP backtrace (light traces with sensor evidence) with the match config's distance/score thresholds. Join: eval_key -> evaluation_record / fp_forensics, pred_key -> prediction, (seq_id, frame_index) -> frame_state.

Primary key: `eval_key`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `eval_key` | INTEGER |  | evaluation_record key of the FP |
| `match_config_id` | TEXT |  |  |
| `model_id` | TEXT |  |  |
| `seq_id` | TEXT |  |  |
| `frame_index` | INTEGER |  |  |
| `pred_key` | INTEGER |  |  |
| `det_id` | INTEGER |  |  |
| `query_slot` | INTEGER |  |  |
| `signature_version` | TEXT |  | trace signature version (explain/signature.py SIGNATURE_VERSION) |
| `kind` | TEXT |  | measured \| hypothesis (kind of the top factor) |
| `explain_captured` | INTEGER | 0/1 | the frame has schema-1.3 explain tensors (else hypothesis-only signature) |
| `trace_status` | TEXT |  | status the backtrace's own matching gives the detection (FP expected) |
| `top_factor` | TEXT |  | rank-1 factor code (radar_driven, duplicate, memory_carryover, ...) |
| `top_weight` | REAL |  | its weight (comparable within one trace only) |
| `top_basis` | TEXT |  | ablation \| contribution \| matching \| tensor \| rule |
| `factor_2` | TEXT |  |  |
| `factor_2_weight` | REAL |  |  |
| `factor_3` | TEXT |  |  |
| `factor_3_weight` | REAL |  |  |
| `factors_json` | TEXT |  | up to 8 ranked factors [{code, weight, weight_norm, kind, basis}] |
| `dominant_sensor` | TEXT |  | camera \| lidar \| radar with the largest share |
| `dominant_share` | REAL | fraction | its share |
| `sensor_share_source` | TEXT |  | ablation (measured) \| contribution (measured) \| norm_excess (hypothesis) |
| `camera_share` | REAL | fraction |  |
| `lidar_share` | REAL | fraction |  |
| `radar_share` | REAL | fraction |  |
| `camera_ablation_drop` | REAL |  | score drop when camera maps are removed for this slot (x.ablate_score) |
| `lidar_ablation_drop` | REAL |  |  |
| `radar_ablation_drop` | REAL |  |  |
| `match_margin` | REAL |  | Hungarian cost of this slot minus the winner's for the nearest GT (NULL beyond 8 m) |
| `match_decided_by` | TEXT |  | box \| label \| bias: the term group that decided the margin |
| `match_self_won` | INTEGER | 0/1 |  |
| `never_assigned` | INTEGER | 0/1 | never assigned a GT at any layer (trained as background) |
| `logit_margin_to_thr` | REAL | logit | final logit minus logit(score threshold) |
| `rank` | INTEGER |  | rank of the final score among all slots (0 = best) |
| `rank_margin_to_k` | INTEGER |  | places inside the top-k cut |
| `class_margin` | REAL | logit | top-2 logit difference |
| `slot_group` | TEXT |  | radar \| learned \| memory \| ... (manifest slot groups) |
| `is_memory` | INTEGER | 0/1 |  |
| `kept_by_boost` | INTEGER | 0/1 | kept in memory for the next frame only by the active-track boost |
| `ancestor_kept_by_boost` | INTEGER | 0/1 | memory slots: an ancestor in the last 3 frames was kept only by the boost |
| `lineage_gt_lost` | INTEGER | 0/1 | memory slots: the lineage matched a GT earlier and lost it |
| `cross_layer` | INTEGER |  | first layer of the final run above the score threshold |
| `sattn_share` | REAL | fraction | self-attention share of the update at the crossing layer |
| `nearest_same_gt_dist_m` | REAL | m | nearest non-ignored same-class GT |
| `lidar_points_in_box` | INTEGER | count |  |
| `radar_points_in_box` | INTEGER | count |  |
| `points_in_box_json` | TEXT |  | points per sensor in the box {sensor_id: count} |
| `track_lifetime_frames` | INTEGER | count | frames the predicted track is present (score >= threshold) |
| `cluster_id` | TEXT |  | FP cluster (explain/similarity.py; per model and match config) |
| `cluster_label` | TEXT |  |  |
| `cluster_rank` | INTEGER |  | 1 = largest cluster |
| `cluster_size` | INTEGER | count |  |
| `planted_cause` | TEXT |  | synthetic runs: planted FP cause |
| `signature_json` | TEXT |  | the full signature |

### `stage_cache` (table, one row per materialised stage)

Content/version cache keys of the materialised stages (brief §12).

Primary key: `stage`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `stage` | TEXT |  | dataset \| pred:<model> \| eval:<model>:<match_config> \| sig:<model>:<match_config> |
| `kind` | TEXT |  |  |
| `fingerprint` | TEXT |  | sha256 of the stage inputs and versions |
| `computed_at` | TEXT |  |  |
| `rows` | INTEGER | count |  |
| `details_json` | TEXT |  |  |

### `provenance` (table, key/value)

Dataset manifest fields (JSON values) for SQL access to lineage.

Primary key: `key`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `key` | TEXT |  |  |
| `value_json` | TEXT |  |  |

### `pred_as_object` (view, one row per prediction)

Predictions in the object_state vocabulary, so a cohort predicate can be applied to FPs (columns with GT-only meaning are absent).

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `pred_key` | INTEGER |  |  |
| `model_id` | TEXT |  |  |
| `det_id` | INTEGER |  |  |
| `score` | REAL |  |  |
| `pred_track_id` | INTEGER |  |  |
| `slot_kind` | TEXT |  |  |
| `seq_id` | TEXT |  | sequence id |
| `frame_index` | INTEGER |  | frame index |
| `timestamp_s` | REAL | s | frame timestamp |
| `class` | TEXT |  | class name |
| `class_id` | INTEGER |  | class index in the dataset class list |
| `x_m` | REAL | m | box centre x (forward), ego frame |
| `y_m` | REAL | m | box centre y (left), ego frame |
| `z_m` | REAL | m | box centre z (up), ego frame |
| `length_m` | REAL | m | box length (full extent) |
| `width_m` | REAL | m | box width |
| `height_m` | REAL | m | box height |
| `yaw_deg` | REAL | deg | heading about +z from +x, (-180, 180] |
| `distance_m` | REAL | m | BEV radial distance from the ego origin, hypot(x, y) |
| `azimuth_deg` | REAL | deg | atan2(y, x); positive = left of ego |
| `side` | TEXT |  | 'left' (y >= 0) or 'right' (y < 0) |
| `lateral_m` | REAL | m | signed lateral offset (= y_m, left positive) |
| `longitudinal_m` | REAL | m | signed longitudinal offset (= x_m, forward positive) |
| `vx_m_s` | REAL | m/s | velocity x (over ground, ego axes) |
| `vy_m_s` | REAL | m/s | velocity y (over ground, ego axes) |
| `speed_m_s` | REAL | m/s | hypot(vx, vy) |
| `cams_visible` | INTEGER | count | cameras whose cylindrical projection of the box centre is valid (NULL without cameras) |
| `in_tv_front_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_front (cylindrical model) |
| `in_tv_left_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_left (cylindrical model) |
| `in_tv_rear_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_rear (cylindrical model) |
| `in_tv_right_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_right (cylindrical model) |
| `in_fc1_fov` | INTEGER | 0/1 | box centre projects validly into camera fc1 (cylindrical model) |
| `in_tv_fov` | INTEGER | 0/1 | in the FoV of any of tv_front, tv_left, tv_rear, tv_right |
| `lidar_points_in_gt_box` | INTEGER | count | = prediction.lidar_points_in_pred_box |
| `radar_points_in_gt_box` | INTEGER | count | = prediction.radar_points_in_pred_box |
| `ego_speed_m_s` | REAL | m/s | ego speed of the frame (from ego poses) |
| `ego_accel_m_s2` | REAL | m/s^2 | ego longitudinal acceleration of the frame |
| `ego_yaw_rate_deg_s` | REAL | deg/s | ego yaw rate of the frame (signed, left positive) |
| `ignore` | INTEGER | 0/1 | always 0 |
| `in_ignore_region` | INTEGER | 0/1 |  |

### `gt_eval` (view, one row per GT evaluation record (TP/FN))

evaluation_record (status TP/FN) joined with object_state: recall per any object population.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `obj_key` | INTEGER |  | surrogate key (stable within a dataset version) |
| `seq_id` | TEXT |  | sequence id |
| `frame_index` | INTEGER |  | frame index |
| `timestamp_s` | REAL | s | frame timestamp |
| `gt_id` | INTEGER |  | GT box id within the frame (bundle id) |
| `track_id` | INTEGER |  | GT track id (-1 none) |
| `class` | TEXT |  | class name |
| `class_id` | INTEGER |  | class index in the dataset class list |
| `x_m` | REAL | m | box centre x (forward), ego frame |
| `y_m` | REAL | m | box centre y (left), ego frame |
| `z_m` | REAL | m | box centre z (up), ego frame |
| `length_m` | REAL | m | box length (full extent) |
| `width_m` | REAL | m | box width |
| `height_m` | REAL | m | box height |
| `yaw_deg` | REAL | deg | heading about +z from +x, (-180, 180] |
| `distance_m` | REAL | m | BEV radial distance from the ego origin, hypot(x, y) |
| `azimuth_deg` | REAL | deg | atan2(y, x); positive = left of ego |
| `side` | TEXT |  | 'left' (y >= 0) or 'right' (y < 0) |
| `lateral_m` | REAL | m | signed lateral offset (= y_m, left positive) |
| `longitudinal_m` | REAL | m | signed longitudinal offset (= x_m, forward positive) |
| `vx_m_s` | REAL | m/s | velocity x (over ground, ego axes) |
| `vy_m_s` | REAL | m/s | velocity y (over ground, ego axes) |
| `speed_m_s` | REAL | m/s | hypot(vx, vy) |
| `cams_visible` | INTEGER | count | cameras whose cylindrical projection of the box centre is valid (NULL without cameras) |
| `in_tv_front_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_front (cylindrical model) |
| `in_tv_left_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_left (cylindrical model) |
| `in_tv_rear_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_rear (cylindrical model) |
| `in_tv_right_fov` | INTEGER | 0/1 | box centre projects validly into camera tv_right (cylindrical model) |
| `in_fc1_fov` | INTEGER | 0/1 | box centre projects validly into camera fc1 (cylindrical model) |
| `in_tv_fov` | INTEGER | 0/1 | in the FoV of any of tv_front, tv_left, tv_rear, tv_right |
| `best_cam` | TEXT |  | camera with the most box points in the image (ties: list order) |
| `best_cam_u_px` | REAL | px | centre u in best_cam |
| `best_cam_v_px` | REAL | px | centre v in best_cam |
| `truncation_fraction` | REAL | fraction | 1 - max over cameras of the share of the 9 box points (centre + corners) inside the image |
| `occlusion_fraction` | REAL | fraction | geometric BEV proxy: share of the box's azimuth extent covered by closer GT boxes |
| `lidar_points_in_gt_box` | INTEGER | count | lidar points inside the 3D box (NULL without lidar tensors) |
| `radar_points_in_gt_box` | INTEGER | count | radar points inside the BEV box footprint (NULL without radar tensors) |
| `radar_rcs_mean_dbsm` | REAL | dBsm | mean RCS of the radar points in the box (needs an 'rcs' field) |
| `radar_doppler_residual_m_s` | REAL | m/s | mean \|measured - expected radial velocity\| of the radar points in the box (needs a radial velocity field) |
| `nearby_gt_count` | INTEGER | count | other non-ignored GT boxes within the density radius (manifest extraction.density_radius_m, default 10 m) |
| `nearest_gt_dist_m` | REAL | m | BEV distance to the nearest other non-ignored GT box |
| `ego_speed_m_s` | REAL | m/s | ego speed of the frame (from ego poses) |
| `ego_accel_m_s2` | REAL | m/s^2 | ego longitudinal acceleration of the frame |
| `ego_yaw_rate_deg_s` | REAL | deg/s | ego yaw rate of the frame (signed, left positive) |
| `track_age_s` | REAL | s | time since the first observation of this GT track |
| `track_age_frames` | INTEGER | count | observations of this GT track so far (1 = first) |
| `observation_gap_s` | REAL | s | time since the previous observation of this track (NULL for the first) |
| `post_occlusion` | INTEGER | 0/1 | visible now and not visible at the previous observation (recovery frame) |
| `visible` | INTEGER | 0/1 | cams_visible > 0 or lidar points > 0 (NULL when neither is known) |
| `manual` | INTEGER | 0/1 | manual label flag |
| `ignore` | INTEGER | 0/1 | ignore region (never matched; excluded from metrics) |
| `eval_key` | INTEGER |  | surrogate key |
| `match_config_id` | TEXT |  |  |
| `model_id` | TEXT |  |  |
| `status` | TEXT |  | TP \| FP \| FN |
| `gt_track_id` | INTEGER |  |  |
| `pred_key` | INTEGER |  | prediction (TP, FP) |
| `det_id` | INTEGER |  |  |
| `pred_track_id` | INTEGER |  |  |
| `pred_class` | TEXT |  | predicted class (TP, FP) |
| `score` | REAL |  | prediction score (TP, FP) |
| `loc_err_m` | REAL | m | TP: BEV centre error (mATE definition, DD-07 §5.1) |
| `loc_err_3d_m` | REAL | m | TP: 3D centre error |
| `vel_err_m_s` | REAL | m/s | TP: L2 velocity error (mAVE definition) |
| `yaw_err_deg` | REAL | deg | TP: \|wrapped yaw difference\| in [0, 180] (mAOE definition) |
| `size_err` | REAL |  | TP: 1 - aligned 3D IoU of the sizes (mASE definition) |
| `iou_bev` | REAL |  | TP: rotated BEV IoU |
| `id_switch` | INTEGER | 0/1 | TP: the GT track was last matched to a different predicted track (tracks.py semantics) |
| `nearest_gt_class` | TEXT |  | FP: class of that GT |
| `in_ignore_region` | INTEGER | 0/1 | FP: centre inside an ignore box |

# Interface of the sensor_state module, version 1 (draft)

**Status:** draft for review (2026-12-21), no code. Requirements: [MODULE_REQUIREMENTS.md](MODULE_REQUIREMENTS.md), signed off by the owner on 2026-12-21.
The tables are the main interface. Everything else (command line, Python, plugins) reads or writes them.

## 1. Conventions

| Topic | Rule |
|---|---|
| Names | small letters with underscore; unit at the end: `_m`, `_m_s`, `_deg`, `_s`, `_ms`, `_ns` |
| Position | car coordinates at the label time: rear axle on the ground, x forward, y left, z up |
| Angles | degrees, -180 to 180, left positive |
| Time | whole nanoseconds as in the dataset; no conversion between clocks |
| Unknown | empty (NULL), never 0, never "no". Yes/no columns therefore have three states |
| Does not apply | is **not** unknown: a yes/no column says "no", and the value next to it stays empty (example: `entered_ego_lane` and `entered_ego_lane_s`) |
| Reason for unknown | column `<group>_status`: `ok`, `no_sensor`, `no_track`, `out_of_path`, `not_computed`, `error` |
| Not stored | position on earth, street, city, vehicle number, recording name (**it contains the vehicle number**) |

## 2. Keys
Tested on the real sample: 248 boxes (237 objects, 11 ignore regions), **no duplicate key**.

| Key | Made from | Note |
|---|---|---|
| `recording_key` | `split_hash` | must be unique in a dataset version, otherwise the build stops |
| `frame_key` | `recording_key` + label time (camera time if the frame has no label) | |
| `track_key` | `recording_key` + `per_sequence_track_id` | |
| `object_key` | `frame_key` + kind + `per_sequence_track_id` | without track id: instance id; the way is stored in `key_source` |
| `prediction_key` | `run_id` + `frame_key` + number in the frame | numbered by falling score |

Combined keys are stored as the first 16 characters of a SHA-256 value, so they are equal on every machine. Labels in two different datasets (1v5r and GT task) can have different
ids; their objects are **not** assumed to be the same.

**Linking predictions to labels.** Predictions carry the camera time, labels their own time (12.5 and 8.2 ms apart in the two sample recordings). The nearest frame within
50 ms is taken; the difference is stored in `run_frame`. The project's sequence name is `<split_hash>_<recording_id>`; the reader takes the first part. If it is not a
64-character hash, the project fell back to the recording name: the reader refuses it and never writes it to a log.

## 3. Folder of one dataset version

```
<store>/
  manifest.json             written last; without it the store counts as unfinished
  facts/recording.parquet  frame.parquet  object.parquet  track.parquet
        object_motion.parquet  object_radar.parquet  object_lidar.parquet  object_camera.parquet  object_history.parquet
  runs/<run_id>/run.json  run_frame.parquet  prediction.parquet  match/<rule_id>.parquet
  answers/<answer_id>/answer.parquet  answer_scene.parquet  question.toml
```

A new fact group is a new file `facts/object_<group>.parquet` with `object_key`; no existing file changes. Large tables may be split by `recording_key`.

`manifest.json`: `schema_version`, `dataset_name`, `dataset_version`, `reader` + version, creation time, one entry per file (rows, SHA-256, fact group version, share of unknown
per column), problems, skipped recordings.

## 4. Fact tables

### recording
| Column | Type | Meaning |
|---|---|---|
| recording_key | text | key |
| start_ns | int | first frame |
| duration_s | real | labelled time |
| n_frames | int | labelled frames |
| label_kind | text | manual, auto |
| radar_generation | text | gen5, gen7 |
| time_of_day | text | value, or `mixed` when it changes within the recording |
| precipitation | text | same |
| sky | text | same |
| atmosphere | text | same; `NotSet` is stored as unknown |
| road_type | text | same |
| speed_limit_kmh | int | unknown when mixed |
| is_tunnel | text | yes, no, mixed |
| is_intersection | text | yes, no, mixed |
| is_roundabout | text | yes, no, mixed |
| meta_json | text | all other metadata except personal data |

### frame
| Column | Type | Meaning |
|---|---|---|
| frame_key | text | key |
| recording_key | text | |
| frame_index | int | from 0 |
| frame_time_ns | int | label time, or camera time without label |
| labelled | bool | only labelled frames count for scores |
| camera_offset_ms | real | camera time minus frame time |
| radar_offset_ms | real | same for radar |
| lidar_offset_ms | real | same for lidar |
| ego_offset_ms | real | same for ego motion |
| gap_s | real | time since the previous frame |
| ego_speed_m_s | real | |
| ego_accel_m_s2 | real | |
| ego_yaw_rate_deg_s | real | |
| ego_x_m | real | **relative to the first frame**, no position on earth |
| ego_y_m | real | same |
| ego_yaw_deg | real | same |
| radar_points_total | int | |
| lidar_points_total | int | |

### object
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| frame_key | text | |
| recording_key | text | |
| track_key | text | unknown without track id |
| key_source | text | track, instance |
| kind | text | object, ignore |
| class | text | class of the label set |
| source_class | text | original name, e.g. Van |
| x_m | real | centre |
| y_m | real | centre |
| z_m | real | centre |
| length_m | real | |
| width_m | real | |
| height_m | real | |
| yaw_deg | real | |
| distance_m | real | on the ground |
| bearing_deg | real | 0 = ahead |
| label_vx_m_s | real | only in some labels |
| label_vy_m_s | real | same |
| label_occlusion | real | 0-1. **Unknown for automatic labels** until checked: always 0 in the sample |
| label_truncation | real | 0-1 |
| brake_light | text | On, Off; `Unsure` and `NotSet` are stored as unknown |
| turn_left | text | same |
| turn_right | text | same |

### track
| Column | Type | Meaning |
|---|---|---|
| track_key | text | key |
| recording_key | text | |
| track_class | text | most frequent class |
| track_frames | int | |
| track_first_ns | int | |
| track_last_ns | int | |
| track_min_distance_m | real | |

### object_motion
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| motion_status | text | |
| vx_m_s | real | speed over ground from the track, in car directions |
| vy_m_s | real | same |
| speed_m_s | real | |
| turn_rate_deg_s | real | |
| direction | text | standing (< 0.5 m/s), same, oncoming, crossing |
| path_offset_m | real | sideways distance to the path ego really drove, left positive |
| heading_to_path_deg | real | object direction against that path |
| lane_rel | int | 0 ego lane, 1 left, -1 right, ...; from `path_offset_m` and lane width (3.5 m if unknown) |
| entered_ego_lane | bool | has moved from a next lane into the ego lane; unknown if the lane is unknown |
| entered_ego_lane_s | real | time since then; empty if it never did |

### object_radar
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| radar_status | text | |
| radar_points | int | as counted today |
| radar_points_moved | int | old points shifted with the object; same margin of 0.3 m for both counts |
| radar_scans | int | |
| radar_sensors | int | |
| radar_newest_age_ms | real | |
| radar_rcs_mean_dbsm | real | |
| radar_snr_mean | real | unit to be asked |
| radar_speed_diff_m_s | real | measured minus expected speed along the line of sight |

### object_lidar
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| lidar_status | text | |
| lidar_points | int | |
| lidar_length_cover | real | visible part of the length, 0-1 |
| lidar_blocked_share | real | **experimental**, not for release questions until checked by eye |

### object_camera
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| camera_status | text | |
| cameras_in_view | int | cameras whose image contains the centre |
| best_camera | text | |
| outside_image_share | real | 0-1 |

### object_history
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| history_status | text | |
| track_age_s | real | since the first label |
| track_gap_s | real | since the previous label |
| seen_by | text | `radar+lidar`, `radar`, `lidar`, `none`; unknown if one sensor is missing |
| seen_again | bool | evidence has returned after at least one frame without any |
| seen_again_s | real | time since then; empty if never |

## 5. Run tables

### run
| Column | Type | Meaning |
|---|---|---|
| run_id | text | key |
| run_name | text | |
| model_family | text | e.g. 1v5r, gt |
| config_name | text | |
| checkpoint_sha256 | text | |
| parent_run | text | run it was derived from |
| change_note | text | what was changed |
| score_min | real | lowest score stored |
| max_boxes | int | most boxes per frame |
| range_x_min_m | real | supported range |
| range_x_max_m | real | |
| range_y_min_m | real | |
| range_y_max_m | real | |
| source_kind | text | project_parquet, gt_rw_bundle |

Every limit that the source does not tell stays unknown, is shown in every answer and can be given with `add-run --limit`.

### run_frame
| Column | Type | Meaning |
|---|---|---|
| run_id | text | |
| frame_key | text | empty if no frame was found |
| prediction_time_ns | int | |
| link_offset_ms | real | |
| link_status | text | ok, no_frame, not_labelled |

A labelled frame without entry here was not evaluated by the model: its objects are **not** misses.

### prediction
| Column | Type | Meaning |
|---|---|---|
| prediction_key | text | key |
| run_id | text | |
| frame_key | text | |
| score | real | |
| pred_class | text | |
| pred_x_m | real | |
| pred_y_m | real | |
| pred_z_m | real | |
| pred_length_m | real | |
| pred_width_m | real | |
| pred_height_m | real | |
| pred_yaw_deg | real | |
| pred_vx_m_s | real | |
| pred_vy_m_s | real | |
| pred_track_id | int | number given by the model |
| pred_distance_m | real | |
| pred_lane_rel | int | as `lane_rel` |

### match_rule
| Column | Type | Meaning |
|---|---|---|
| rule_id | text | e.g. `strict`, `far4m`, `any_class`, `low_score`, `all_relaxed` |
| rule_distance_m | real | centre distance on the ground |
| rule_score_min | real | |
| rule_same_class | bool | |
| rule_strategy | text | version 1: highest score first, nearest free object |

### match
| Column | Type | Meaning |
|---|---|---|
| run_id | text | |
| rule_id | text | |
| frame_key | text | |
| object_key | text | empty for false objects |
| prediction_key | text | empty for misses |
| result | text | hit, miss, false, ignored, not_supported |
| match_distance_m | real | |
| x_error_m | real | prediction minus label |
| y_error_m | real | same |
| speed_error_m_s | real | difference of absolute speed |
| vy_error_m_s | real | sideways speed |
| yaw_error_deg | real | 0-180 |
| length_error_m | real | |

`not_supported` = object outside the supported range of the run. `ignored` = object or prediction in an ignore region.

## 6. Question file

| Field | Must | Meaning |
|---|---|---|
| `name`, `version`, `text` | yes | text = the question in plain words |
| `about` | yes | `objects` or `predictions` |
| `who` | yes | condition on the columns above; all object tables plus frame, recording and track are already joined |
| `rule` | yes | one or more `rule_id` |
| `measure` | yes | from the list below |
| `split` | no | columns or named groups |
| `against` | no | `run:<id>`, `rest` (all others), `similar` (same class and distance), `limit:<value>` |
| `change` | no | version 1: `score_min=...` only |
| `min_objects`, `min_recordings` | no | default 100 and 20; below that the answer says "not enough data" |

**Measures in version 1:** `count`, `recall`, `precision`, `false_per_hour`, `position_error`, `speed_error`, `vy_error`, `yaw_error`, `length_error`, `sideways_share`
(yaw error 45-135 degrees), `flipped_share` (over 135), `first_found_s`, `found_again_s`, `track_switches`, `average_precision`.
Precision also needs false objects, so its condition may only use columns that exist for predictions (class, distance, lane, frame, recording).

Ignore regions are never counted (`kind='object'` is added automatically). The text values above follow the local sample; the full list comes from the first real build.

**The 10 starter questions**

Checked on 2026-12-21: all 16 tables were created from this document and every question ran on a few made-up rows (found the fitting object, left out the others, and
reported objects with missing facts as unknown). This tests the design, not real results.

| # | about | who | measure |
|---|---|---|---|
| 1 | objects | `class='PassengerCar' AND direction='oncoming' AND abs(lane_rel)=1 AND distance_m<40` | recall, position_error, speed_error |
| 2 | objects | `class='PassengerCar' AND abs(lane_rel)=1 AND abs(heading_to_path_deg)<15 AND distance_m<40` | recall, sideways_share, flipped_share |
| 3 | objects | `class='PassengerCar' AND lane_rel=0 AND x_m BETWEEN 0 AND 80` | recall, position_error, first_found_s |
| 4 | objects | `abs(ego_yaw_rate_deg_s)>10` | recall, yaw_error, position_error |
| 5 | objects | `class IN ('Pedestrian','RidableVehicle') AND direction='crossing' AND distance_m<40` | recall, speed_error |
| 6 | objects | `entered_ego_lane AND entered_ego_lane_s<=2` | recall, vy_error |
| 7 | predictions | `pred_lane_rel=0 AND pred_x_m BETWEEN 0 AND 60` | false_per_hour |
| 8 | objects | `seen_again` | found_again_s, track_switches |
| 9 | objects | `class='LargeVehicle' AND abs(lane_rel)=1 AND x_m BETWEEN -10 AND 10` | recall, length_error |
| 10 | objects | `time_of_day='Night' OR precipitation NOT IN ('None','mixed')` | recall, position_error, speed_error |

## 7. Answer tables

### answer
| Column | Type | Meaning |
|---|---|---|
| answer_id | text | |
| question_name | text | |
| question_version | text | |
| answer_run_id | text | |
| against_name | text | |
| answer_rule_id | text | |
| split_value | text | |
| measure | text | |
| value | real | unknown if there is not enough data |
| value_low | real | 95 % range, drawn by recording |
| value_high | real | |
| against_value | real | |
| difference | real | |
| difference_low | real | |
| difference_high | real | |
| n_objects | int | |
| n_recordings | int | |
| unknown_share | real | objects for which `who` could not be decided |
| enough_data | bool | |
| objects_hash | text | proves that two runs used the same objects |

### answer_scene
| Column | Type | Meaning |
|---|---|---|
| answer_id | text | |
| scene_rank | int | worst first |
| scene_recording_key | text | |
| scene_frame_key | text | |
| scene_object_key | text | |
| scene_reason | text | e.g. "missed, 23 m" |

## 8. Reader and fact plug-ins (Python side)

| Interface | Must deliver |
|---|---|
| **Dataset reader** | `describe()` name, version, sensors · `recordings()` · `frames(recording)` with all time stamps · `labels(frame)` boxes and ignore regions, **nothing removed** · `ego(frame)` · `points(frame, sensor)` with named columns and units, or "sensor missing" · `calibration(recording)` · `metadata(recording)` without personal data |
| **Prediction reader** | `describe()` run entry with all known limits · `frames()` sequence and time of every evaluated frame, **also empty ones** · `boxes(frame)` |
| **Fact** | one Python file: description + one function (design: `modules/sensor_state/docs/DESIGN.md`, section 4): one recording in, one row per object out. A row that is missing counts as `not_computed` |

Readers in version 1: `loomy`, `synthetic`, `project_parquet`, `gt_rw_bundle`.

**Known points for `project_parquet`:** `prediction_id` is the track number, not unique; `frame_id` is the camera time; orientation is a quaternion; ignore regions are missing (they come from the
dataset instead); files `frames.parquet` lists empty frames too. The labels in these files are used only to check the link, not as facts.

**Known point for `gt_rw_bundle`:** runs made by gt_rw's direct reader store the recording name, not the `split_hash`. The reader looks the hash up in the dataset; new runs should store it.

## 9. Command line
All commands: `--json` prints exactly one JSON object to standard output; messages go to standard error.

```json
{"tool": "sensor_state", "version": "1.0.0", "schema_version": "1.0", "command": "build",
 "ok": true, "exit_code": 0, "result": {}, "problems": [{"code": "NO_RADAR", "where": "recording 3f2a...", "text": "..."}]}
```

| Exit | Meaning |
|---|---|
| 0 | done |
| 1 | done, but with problems (see list) |
| 2 | wrong use or input; nothing written |
| 3 | versions do not fit; nothing changed |
| 4 | stopped or failed; can be continued |

Progress: one JSON line per recording on standard error with `--progress`. Stopping is safe at any time.

**Python:** `build(...)`, `add_run(...)`, `ask(...)`, `open_store(path)` with the same names, inputs and results as the command line.

## 10. Hosts

| Host | Uses | Never |
|---|---|---|
| **gt_rw plugin** | `doctor`, `list`, `ask`, `add-run`, reads `answers/`; opens a scene by `recording_key` + time | no import of the module, no own calculation, no typed program path (as decided for MF) |
| **Project** | start script or one call after the evaluation, with the paths of dataset and predictions | no change in an existing file for version 1 |
| **Databricks / notebook** | reads the Parquet files | no writing into `facts/` |

## 11. Versions

| Change | Step | Reader behaviour |
|---|---|---|
| new column, table, measure, command | 1.0 -> 1.1 | older readers ignore it |
| renamed, removed, new meaning or unit | 1.x -> 2.0 | older readers stop with exit code 3 |
| new calculation of one fact | version of that fact group | only that group is computed again; answers name the version |

## 12. Open points

| # | Question | Until answered |
|---|---|---|
| I-1 | Unit of the radar signal to noise value | stored as it is, not used in questions |
| I-2 | Does the 1v5r dataset label stream have the same track ids and time offsets as the GT one? | tested on the first real 1v5r data |
| I-3 | Path ego really drove ends with the recording: far objects near the end have no lane | `out_of_path`; share is shown |
| I-4 | Definition of the official score to reproduce (M-35), and how it treats the range and ignore regions | version 1 cannot be accepted without it |
| I-5 | Is `split_hash` unique per recording in the full test set? | the build checks and stops |

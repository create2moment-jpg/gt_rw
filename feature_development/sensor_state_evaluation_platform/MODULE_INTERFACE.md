# Interface of the sensor_state module, version 1 (draft)

**Status:** draft 2 (2026-12-21), changed by the design decisions [DR-01 to DR-21](../../modules/sensor_state/docs/DECISIONS.md); where they differ, the decisions win. Requirements: [MODULE_REQUIREMENTS.md](MODULE_REQUIREMENTS.md), signed off by the owner on 2026-12-21.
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
| `recording_key` | `split_hash` | must be unique in a dataset version, otherwise the build stops. Treated as internal (O-3) |
| `label_set` | label stream + its version, given by the reader | e.g. the GT labels and the 1v5r labels of one recording are two label sets |
| `frame_key` | `recording_key` + `frame_clock` + frame time | one clock per frame table, declared by the reader (default: the label stream). Camera times without a label are **not** frames |
| `track_key` | `recording_key` + `label_set` + `per_sequence_track_id` | |
| `object_key` | `frame_key` + `label_set` + kind + `per_sequence_track_id` | without track id: instance id; the way is stored in `key_source` |
| `prediction_key` | `run_id` + `recording_key` + prediction time + number | numbered by score, then x, then y. **Independent of labels** (DR-08) |

Combined keys are the first **32** hex characters (128 bit) of a SHA-256 value, equal on every machine. The parts of each key are also stored as columns
(`frame_time_ns`, `label_set`, `track_id`, ...). Objects of two label sets are never joined by key; they can be compared by time and position only.

**Linking predictions to labels.** Predictions carry the camera time, labels their own time (12.5 and 8.2 ms apart in the two sample recordings). For each
(run, dataset version) the nearest frame within `link.max_offset_ms` (default 50 ms) is taken; the difference is stored in `run_frame`. The project's sequence name is
`<split_hash>_<recording_id>`; the reader takes the first part. If it is not a 64-character hash, the project fell back to the recording name: the reader refuses it and never
writes it to a log.

## 3. Store layout (DR-01 to DR-03)

```
<store>/
  catalog/                  one small file per finished unit, never rewritten: dataset versions, runs, match sets, answer sets
  objects/                  files written once, named by their fingerprint; shared by all versions that use them
  datasets/<dataset_version_id>/manifest.json   lists the file of every (fact group, recording); written last
  runs/<run_id>/manifest.json                   imported predictions (primary data) and run entry
  matches/<match_set_id>/manifest.json          run x rule x dataset version: run_frame and match
  answers/<answer_set_id>/manifest.json         answers, example scenes, the question file as used
```

- **Unit of work:** one fact group of one recording. A stopped build continues; recordings can be computed in parallel; a new recording costs only itself.
- **Every unit is finished by its own manifest**, written last; then a catalog entry is added. Nothing is visible before that. Builds, `add-run` and `ask` never block each other.
- **Nobody reads by path pattern.** Use the manifest, `sensor_state list`, or `sensor_state views --dialect duckdb|spark`, which writes the views for each table.
- **Manifest of a dataset version:** layout version, core table version, `dataset_name`, `label_set`, `frame_clock`, reader + version + settings, effective config + hash, per fact
  group: version, fingerprint, and per recording: file, rows, SHA-256, unknown share per column; problems and skipped recordings.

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
| frame_clock | text | stream whose times define the frames |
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
| label_set | text | label stream + version |
| track_id | text | `per_sequence_track_id` or instance id, as text |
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
| label_set | text | |
| track_id | text | |
| track_class | text | most frequent class |
| track_frames | int | |
| track_first_ns | int | |
| track_last_ns | int | |
| track_min_distance_m | real | |

### object_motion
Speed over ground from the track (v4: the path columns moved to `object_path`, so a lane rule never recomputes the radar facts that need the speed).
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| motion_status | text | reason for an empty speed |
| vx_m_s | real | speed over ground from the track, in car directions |
| vy_m_s | real | same |
| speed_m_s | real | |
| turn_rate_deg_s | real | |

### object_path
Where each object stands against the path ego drove, with a short extension of the path at both ends (DR-27). Needs `object_motion` (speed for `direction`). The joined view `objects` has the same column names as before. **Rule for questions: never use `lane_rel` without `road_place = 'lane' AND` in front.**
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| path_status | text | reason for empty path values: `ok` (also on the extension), `no_sensor` (no ego sample), `no_track` (an ignore region), `out_of_path` (the path and its extension end before the object, or ego hardly moved and the extension is off). `motion_status` is about the speed only |
| direction | text | standing, else same, oncoming, crossing: direction of travel against the path (45 / 135 degrees). `standing` needs only the speed and has a hysteresis per track (below 0.3 m/s, back to moving from 0.7 m/s; first frame of a track below 0.5 m/s); a frame without speed keeps the state and is unknown; the others need speed and path |
| path_offset_m | real | **estimate**: sideways distance of the box centre to the path ego really drove (polyline of the ego positions of the whole recording, past and future) or, beyond either end, to its extension; left positive |
| path_distance_m | real | arc length of the box along the path minus arc length of ego at this frame (rest since the last kept ego position included); negative = behind. Trust B |
| path_beyond_m | real | 0 = the foot point is on the driven path; > 0 = metres beyond its end (or before its start) on the extension. Trust C: **gates use `path_beyond_m = 0` only** until the extension is checked on 30 s recordings |
| heading_to_path_deg | real | box heading minus path direction at the nearest point, -180 to 180 |
| lane_rel | int | **estimate**, 0 ego lane, 1 left, -1 right, ...: nearest lane from `path_offset_m` and a fixed lane width (3.5 m, parameter; ego lane = offset up to 1.75 m). Only where `road_place = 'lane'`. No component delivers lane information: no map, no lane detector |
| entered_ego_lane | bool | has moved from the next lane into the ego lane (hysteresis 0.25 m). The state follows `path_offset_m` of the driven path for every heading; true is reported only while `road_place = 'lane'`; false if it never did, or the box is `across` or `beside` with a known path; unknown on the extension and where the path is unknown. Says something about the object only while ego keeps its lane |
| entered_ego_lane_s | real | time since the entry; empty (does not apply) if it never did |
| road_place | text | estimate: `lane` (along our road, at most 3 lanes to the side), `across` (turned against our road: crossing road, turning, pulling out), `beside` (farther away, or a class without a lane) |
| in_ego_path | bool | the box reaches into the strip one lane wide around the path ego drove, whatever its class or orientation |

Extension: from the last (first) kept ego pose along its yaw with constant curvature (yaw change divided by the distance to the nearest earlier pose at least 1 m away), length `max(12, min(60, 1.5 s * v, 10 deg / |curvature|))` m, `v` from the last (first) two positions; `v < 0.5 m/s` or ego never moved: straight, 12 m. Parameters `extend_time_s, extend_min_m, extend_max_m, extend_turn_deg`, all four 0 = off. The driven path is always tried first, so no value on it changes. A box belongs to the extension when its **near end** does (a truck standing in front of ego: rear at 8 m, centre at 16 m).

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
| radar_speed_diff_m_s | real | measured minus expected speed along the line of sight. Empty where the unknown radar mounting position could change the expected value by more than `max_view_error_m_s` (1.0): `\|vx*y - vy*x\| / d * radar_offset_m / d` with `radar_offset_m` 6.0 m |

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
| cameras_in_view | int | cameras whose image contains the box centre (geometry only: says nothing about occlusion) |
| best_camera | text | camera whose image holds most of the box; empty (does not apply) when no camera holds any part |
| outside_image_share | real | 0-1, share of the box volume (sampled on a grid) outside every used image or behind the cameras. Geometry only: a box inside the image can still be hidden by another object |

### object_history
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| history_status | text | |
| track_age_s | real | since the first label |
| track_gap_s | real | since the previous label of the track; empty (does not apply) for the first label |
| seen_by | text | `radar+lidar`, `radar`, `lidar`, `none` (at least 1 point in the box, from `object_radar` / `object_lidar`); unknown if one sensor is missing |
| camera_again | bool | **experimental**: the camera sees it now (`hidden_by_traffic_share` <= 0.5), after it was seen before and then hidden by traffic (>= 0.8); in between nothing changes. Frames outside the image (`outside_image_share` >= 0.9) neither start nor end a gap; false there. Unknown where the camera view is unknown. A track that starts hidden has no gap |
| camera_again_s | real | time since it became visible again; empty (does not apply) if `camera_again` is not true |
| camera_gap_s | real | from the first hidden frame to the first visible frame; empty if not again. No minimum gap in the fact: the query filters it |

### object_visibility
**Experimental** (trust C). Could the cameras see the object, and if not, why. Outside the field of view is **not** occlusion. Uses `object_camera`, `object_lidar`, `object_radar`; the labellers' value `object.label_occlusion` (unknown for automatic labels) stays separate and is meant to be compared with it. `visible` means "not hidden by a **labelled** box": a wall, vegetation or an unlabelled car can still hide the object (v2 removed the class `hidden_by_other`).
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key |
| visibility_status | text | `ok`, `no_sensor` (camera view unknown), `no_track` (ignore region) |
| hidden_by_traffic_share | real | 0-1, share of the part of the box the best camera sees (in its image) that nearer labelled boxes cover (segment camera to box sample against 3D boxes, union, height counted; own box, boxes of the same track and ignore regions never count). Empty when the box is in no image |
| hidden_by_object_key | text | the box that covers most (tie: nearer to the camera); empty if none |
| confirmed_by_points | bool | lidar points >= 5 or radar points moved with the object >= 3 (parameters). False when a sensor exists and is below its threshold (not confirmed is not "does not exist"); unknown when neither sensor is available |
| camera_visibility | text | `outside_view`, `hidden_by_traffic`, `partly_visible`, `visible`; checks in this order, thresholds are parameters; unknown if the camera view is unknown |

## 5. Run tables

### run
| Column | Type | Meaning |
|---|---|---|
| run_id | text | key: fingerprint of source files, reader, settings and limits |
| parent_run_id | text | run it was derived from (Change slot) |
| change_fp | text | fingerprint of the change |
| run_name | text | only a label, not unique |
| model_family | text | e.g. 1v5r, gt |
| config_name | text | |
| checkpoint_sha256 | text | |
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
| match_set_id | text | run x rule x dataset version |
| run_id | text | |
| recording_key | text | |
| prediction_time_ns | int | |
| frame_key | text | empty if no frame was found |
| link_offset_ms | real | |
| link_status | text | ok, no_frame, not_labelled |

A labelled frame without entry here was not evaluated by the model: its objects are **not** misses.

### prediction
| Column | Type | Meaning |
|---|---|---|
| prediction_key | text | key |
| run_id | text | |
| recording_key | text | |
| prediction_time_ns | int | as given by the model output (camera time) |
| pred_index | int | number in its frame, by score, then x, then y |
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
| match_set_id | text | |
| result | text | hit, miss, false, below_score, ignored, not_supported |
| match_distance_m | real | |
| x_error_m | real | prediction minus label |
| y_error_m | real | same |
| speed_error_m_s | real | difference of absolute speed |
| vy_error_m_s | real | sideways speed |
| yaw_error_deg | real | 0-180 |
| length_error_m | real | |

`not_supported` = object outside the supported range of the run. `ignored` = object or prediction in an ignore region. `below_score` = a box was there but its score was under the
rule's limit. Mapping from gt_rw `evidence/`: HIT -> hit, MISS -> miss, FP -> false, BELOW -> below_score; written in full when its statuses are compared (DR-21).

## 6. Question file

| Field | Must | Meaning |
|---|---|---|
| `name`, `version`, `text` | yes | text = the question in plain words |
| `about` | yes | `objects` or `predictions` |
| `who` | yes | condition on the columns above; all object tables plus frame, recording and track are already joined on all key columns they share |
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
| 1 | objects | `class='PassengerCar' AND direction='oncoming' AND road_place='lane' AND abs(lane_rel)=1 AND distance_m<40` | recall, position_error, speed_error |
| 2 | objects | `class='PassengerCar' AND road_place='lane' AND abs(lane_rel)=1 AND abs(heading_to_path_deg)<15 AND distance_m<40` | recall, sideways_share, flipped_share |
| 3 | objects | `class='PassengerCar' AND road_place='lane' AND lane_rel=0 AND path_distance_m BETWEEN 0 AND 80` | recall, position_error, first_found_s |
| 4 | objects | `abs(ego_yaw_rate_deg_s)>10` | recall, yaw_error, position_error |
| 5 | objects | `class IN ('Pedestrian','RidableVehicle') AND speed_m_s>=0.5 AND abs(vy_m_s)>abs(vx_m_s) AND distance_m<40` | recall, speed_error |
| 6 | objects | `entered_ego_lane AND entered_ego_lane_s<=2` | recall, vy_error |
| 7 | predictions | `pred_lane_rel=0 AND pred_x_m BETWEEN 0 AND 60` | false_per_hour |
| 8 | objects | `camera_again AND camera_gap_s>=0.5` | found_again_s, track_switches |
| 9 | objects | `class='LargeVehicle' AND road_place='lane' AND abs(lane_rel)=1 AND x_m BETWEEN -10 AND 10` | recall, length_error |
| 10 | objects | `time_of_day='Night' OR precipitation NOT IN ('None','mixed')` | recall, position_error, speed_error |

Rules for these questions (improvements A4): never use `lane_rel` without `road_place='lane' AND` in front (27 instead of 54 unknown on the sample, same hits). Question 5 needs no path and works while ego stands (45 / 135 degrees in car axes). Far, small objects: `height_m/distance_m*57.3` (degrees). Doubtful `label_occlusion`: README query 4.

## 7. Answer tables

### answer
| Column | Type | Meaning |
|---|---|---|
| answer_id | text | |
| answer_key | text | question + version, measure versions, object hash, rule fingerprint, run, dataset version, module version, seed (DR-12) |
| dataset_version_id | text | |
| rule_fp | text | |
| measure_version | text | |
| seed | int | of the bootstrap |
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
| **Dataset reader** | `describe()` name, version, sensors, `label_set`, `frame_clock` · `fingerprint(recording)` content fingerprint · `recordings()` · `frames(recording)` with all time stamps · `labels(frame)` boxes and ignore regions, **nothing removed** · `ego(frame)` · `points(frame, sensor)` with named columns and units, or "sensor missing" · `calibration(recording)` · `metadata(recording)` without personal data |
| **Prediction reader** | `describe()` run entry with all known limits · `frames()` sequence and time of every evaluated frame, **also empty ones** · `boxes(frame)` |
| **Fact** | one Python file: spec with `key`, `level`, `scope` and `needs`, plus `compute(ctx)` (DR-05; design section 4). One recording in, one row per key out; inputs are lined up by key by the engine. A row that is missing counts as `not_computed` |
| **Level** | registry entry: name, key columns, parent level (DR-07) |
| **Measure** | statistics per recording + `combine` (DR-12) |
| **Matching strategy** | code with a version; the rule is TOML values (DR-10) |

Readers in version 1: `loomy` (own plug-in package; label stream, task and dataset name are settings), `synthetic`, `project_parquet`, `gt_rw_bundle`. Every plug-in declares the plug-in API range it supports (DR-16).

**Known points for `project_parquet`:** `prediction_id` is the track number, not unique; `frame_id` is the camera time; orientation is a quaternion; ignore regions are missing (they come from the
dataset instead); files `frames.parquet` lists empty frames too. The labels in these files are used only to check the link, not as facts.

**Known point for `gt_rw_bundle`:** runs made by gt_rw's direct reader store the recording name, not the `split_hash`. The reader looks the hash up in the dataset; new runs should store it.

## 9. Command line
All commands: `--json` prints exactly one JSON object to standard output; messages go to standard error.

```json
{"tool": "sensor_state", "version": "1.0.0", "contract_version": "1.1", "command": "build",
 "ok": true, "exit_code": 0, "result": {}, "problems": [{"code": "NO_RADAR", "where": "recording 3f2a...", "text": "..."}]}
```

| Exit | Meaning |
|---|---|
| 0 | done |
| 1 | done, but with problems (see list) |
| 2 | wrong use or input; nothing written |
| 3 | versions do not fit; nothing changed |
| 4 | stopped or failed; run the same command again to continue |

- `capabilities` lists commands, contract version, plug-in API version, installed plug-ins and table versions. Hosts call it first.
- `--result-file PATH` writes the same JSON object to a file (the gt_rw runner merges error output into standard output).
- Each command's `result` has a JSON Schema file in the package; contract tests run in this module and in each host (DR-17).
- `views --dialect duckdb|spark` writes view definitions for all tables of a dataset version or match set.
- `combine --store S --versions A B [--from-store OTHER] [--prefer V]` writes one new dataset version that is the union of the recordings of A and B (only a manifest; fact files are shared, missing ones are copied in from the other store with a hash check). Refused with the difference named unless the versions are alike (layout, label set, clock, reader and settings, fact group versions and parameters); a recording with different content needs `--prefer`. `build --append [VERSION]` builds and combines with the latest version of the same dataset name and label set. Contract 1.1 (DR-25). `list` shows `recordings` and `combined_from` per version.

Progress: one JSON line per recording on standard error with `--progress`. Stopping is safe at any time.

**Python:** `build(...)`, `add_run(...)`, `ask(...)`, `open_store(path)` with the same names, inputs and results as the command line.

## 10. Hosts

| Host | Uses | Never |
|---|---|---|
| **gt_rw plugin** | `doctor`, `list`, `ask`, `add-run`, reads `answers/`; opens a scene by `recording_key` + time | no import of the module, no own calculation, no typed program path (as decided for MF) |
| **Project** | start script or one call after the evaluation, with the paths of dataset and predictions | no change in an existing file for version 1 |
| **Databricks / notebook** | reads through the manifests or `views` | no writing into the store |

## 11. Versions (DR-14, DR-15)

| Version of | Changes when | Who checks |
|---|---|---|
| store layout | folders, manifests, catalog | every command; unknown major: exit code 3 |
| core tables | spine, run, match, answer columns | readers and hosts |
| each fact group | its calculation or columns | planner: only that group is computed again |
| CLI contract | envelope, commands, result schemas | hosts (`capabilities`) |
| plug-in API | what plug-ins see (ports, spec, ctx) | plug-in loading |
| package | any release | for information |

Minor step = something added, older readers ignore it. Major step = renamed, removed, new meaning or unit. Only imported predictions and question, rule and annotation files are
primary data; everything else is rebuilt after a major step, never migrated.

## 12. Open points

| # | Question | Until answered |
|---|---|---|
| I-1 | Unit of the radar signal to noise value | stored as it is, not used in questions |
| I-2 | Does the 1v5r dataset label stream have the same track ids and time offsets as the GT one? | tested on the first real 1v5r data |
| I-3 | Path ego really drove ends with the recording: far objects near the end have no lane | `out_of_path`; share is shown |
| I-4 | Definition of the official score to reproduce (M-35), and how it treats the range and ignore regions | version 1 cannot be accepted without it |
| I-5 | Is `split_hash` unique per recording in the full test set? | the build checks and stops |

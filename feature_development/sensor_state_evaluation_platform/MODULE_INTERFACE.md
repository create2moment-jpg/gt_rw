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

### frame_scene
Facts of the scene per frame (DR-33). Source: the scene stream when the reader has one, else the recording; the group exists in both cases. `X_in_s` = seconds to the next second where X is true (0 = now); `X_ago_s` = since the last one; both at most 60: "60 s or more, or none inside this recording".
| Column | Type | Meaning |
|---|---|---|
| frame_key | text | key |
| on_highway | bool | per second; without the stream: only yes / only no in the recording, else unknown |
| on_ramp | bool | same |
| in_tunnel | bool | same |
| at_intersection | bool | same |
| on_roundabout | bool | same |
| road_type | text | road type of the second; without the stream: the one value of the recording, else unknown |
| roundabout_in_s | real | seconds until the next roundabout second; unknown: no stream, clock undecided, a second on the way without value, or a gap above 1.5 s |
| roundabout_ago_s | real | seconds since the last one |
| intersection_in_s | real | same function for intersections |
| intersection_ago_s | real | |
| ramp_in_s | real | same for ramps |
| ramp_ago_s | real | |
| tunnel_in_s | real | same for tunnels |
| tunnel_ago_s | real | |
| recording_left_s | real | seconds from the frame to the last frame of the recording |
| scene_source | text | `second` (values from the stream) or `recording` (from the recording as a whole) |
| scene_reason | text | `ok`, `no_stream`, `unreadable`, `clock_undecided`, `no_second` (no second within 0.6 s of this frame) |
| clock_shift_s | real | shift added to the stream's times (clock check); unknown if no check was needed or it had no result |
| clock_corr | real | correlation of the ego speeds at that shift |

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

### object_camera_part
Level `camera_part`: 0 to many rows per object (DR-34). One row per object and camera whose image holds the centre or at least one of the 125 box samples; every camera with calibration, whatever `object_camera.cameras` says. No row = this camera has nothing of the object, if `recording_sensors` lists the camera. Sample i = (a * 5 + b) * 5 + c: a along the length from the rear, b across from the right, c from the bottom. Not in the view `objects`.
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key, together with `camera` |
| camera | text | name of the camera |
| centre_in_image | bool | the box centre is in the image |
| in_lo | int | bit set: samples 0 to 62 that are in the image |
| in_hi | int | bit set: samples 63 to 124 |
| hid_lo | int | bit set: those of `in_lo` hidden by another labelled box; empty for ignore regions |
| hid_hi | int | same for `in_hi` |
| hidden_by_object_key | text | the box that hides most from this camera; empty if none |

### object_radar_point
Level `radar_point`: 0 to many rows per object (DR-34). One row per object and radar point inside the box enlarged by 0.3 m, as measured or moved with the object; all radars. No row = no such point, if `frame_radar` has the radar. Not in the view `objects`.
| Column | Type | Meaning |
|---|---|---|
| object_key | text | key, together with `point` |
| point | int | number of the point in the radar sample of the frame, from 0 |
| radar_id | int | radar unit (number of the dataset) |
| dt_s | real | time of the point relative to the radar sample; same `radar_id` and `dt_s` = one scan |
| age_ms | real | age before the label time |
| rcs_dbsm | real | |
| snr | real | unit to be asked |
| radial_speed_m_s | real | measured speed along the line of sight, over ground |
| in_box | bool | counts for `radar_points` |
| in_box_moved | bool | counts for `radar_points_moved`; unknown without a speed from the track |

### recording_sensors
| Column | Type | Meaning |
|---|---|---|
| recording_key | text | key |
| cameras | text | cameras with calibration, separated by commas; unknown: no calibration |
| radar_ids | text | radars that gave a point in the recording, ascending, separated by commas; empty text: samples without points; unknown: no radar sample |
| has_lidar | bool | at least one frame has a lidar sample |

### frame_radar
Level `radar_frame` (DR-34). One row per frame and radar with at least one point anywhere in the frame's radar sample. No row = silent: unknown, not 0.
| Column | Type | Meaning |
|---|---|---|
| frame_key | text | key, together with `radar_id` |
| radar_id | int | radar unit |
| n_points | int | points in the whole scene |
| n_scans | int | different times among them |
| newest_dt_s | real | newest point relative to the radar sample |
| oldest_dt_s | real | oldest point |

### frame_camera
Level `camera_frame` (DR-34). One row per frame and camera whose image times the dataset gives. No row for a camera = not told.
| Column | Type | Meaning |
|---|---|---|
| frame_key | text | key, together with `camera` |
| camera | text | name of the camera |
| offset_ms | real | image time minus frame time; empty: no image within the window |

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

**Built (cards S2.1 to S2.4, S3.4; page: [design/RUNS_AND_MATCH.md](design/RUNS_AND_MATCH.md)).** A run is a unit like a dataset version: a manifest `runs/<run_id>/manifest.json` that lists, per recording, objects named by fingerprint
(`objects/<fp>.parquet`, written once, small file last). A match set is the same for `matches/<match_set_id>/`. The files do **not** contain `run_id` or `match_set_id`: the DuckDB views add them as constant columns, so files stay valid when a run grows.

### run (manifest)
| Field | Meaning |
|---|---|
| run_id | fingerprint of the run family and the content of every recording (changes when a recording is added) |
| run_family_id | fingerprint of reader, its settings, limits and model facts, **not** the recordings: the same model, so recordings can be added later (`add-run --append`) |
| run_name, change_note, model_family, config_name, checkpoint_sha256 | labels given with `add-run`; unknown stays null |
| parent_run_id, change_fp | reserved for the Change slot (DR-11), null today |
| source_kind | `project_parquet`, `synthetic` (never mixed with a real run) |
| limits, limits_source, unknown_limits | `score_min`, `max_boxes`, `range_x_min_m`, `range_x_max_m`, `range_y_min_m`, `range_y_max_m`, `classes`; `limits_source` says per limit `source`, `given` (`add-run --limit NAME=VALUE`) or `unknown`. A given value that contradicts the source is refused. Unknown limits are shown in `add-run`, `match` and every answer |

### prediction (primary data of the run)
| Column | Type | Meaning |
|---|---|---|
| prediction_key | text | key: run family, recording, prediction time, number in the frame |
| recording_key | text | `split_hash` (recording names are refused) |
| prediction_time_ns | int | time of the model output (camera time) |
| pred_index | int | number in its frame: score (highest first), then x, then y |
| score | real | |
| pred_class, pred_source_class | text | module class (class map of the reader), class as the source named it |
| pred_x_m, pred_y_m, pred_z_m, pred_length_m, pred_width_m, pred_height_m | real | car coordinates at the prediction time |
| pred_yaw_deg | real | -180 to 180, left positive |
| pred_vx_m_s, pred_vy_m_s | real | as the model gives it; unknown if the source has none |
| pred_track_id | int | number given by the model (not unique); unknown if none |
| pred_distance_m | real | |

### prediction_frame (primary data of the run)
`recording_key`, `prediction_time_ns`, `frame_number`, `n_predictions`: one row per frame the model **evaluated**, empty ones included. A labelled frame without a row was not evaluated: its objects are **not** misses.

### run_frame (match set)
| Column | Type | Meaning |
|---|---|---|
| recording_key, prediction_time_ns | | |
| frame_key | text | the dataset frame it was linked to; empty if none |
| link_offset_ms | real | frame time minus prediction time |
| link_status | text | `ok`, `no_frame` (none within `--link-max-offset-ms`, default 50, or a nearer evaluated frame took it), `not_labelled` |
| n_predictions | int | |

### match (match set)
| Column | Type | Meaning |
|---|---|---|
| rule_id | text | |
| recording_key, frame_key | text | |
| object_key | text | empty for boxes without a label |
| prediction_key | text | empty for misses |
| result | text | `hit`, `miss`, `false`, `below_score`, `ignored`, `not_supported`, `outside_range` (contract 1.9) |
| score | real | score of the paired or unpaired box |
| match_distance_m | real | |
| x_error_m, y_error_m, length_error_m | real | prediction minus label |
| speed_error_m_s | real | difference of the absolute speeds |
| vx_error_m_s, vy_error_m_s | real | prediction minus label, signed; unknown if the label has no speed |
| yaw_error_deg | real | **signed**, -180 to 180, prediction minus label (`abs` gives the 0 to 180 value) |

Results: a label with a pair at or above the rule's limit is a `hit`; a label whose pair is under the limit is `below_score`; a label without a pair is a `miss`; a box without a label at or above the limit is `false`; a box without a label under the limit is `below_score` with an empty `object_key` (kept so that a lower operating point can count it); a box taken by an ignore region is `ignored`; a label or box outside the run's known range, or a label of a class the run cannot predict, is `not_supported`; a label or box outside the evaluation range (1.9) is `outside_range`: it is counted and shown, and is in no number. Matching is done **once** per (matcher, distance, same class) at the run's `score_min`; the rule's score limit only sets the result (IMPROVEMENTS B).

### prediction_path (match set, DR-29)
`prediction_key`, `pred_path_status` (`ok`, `out_of_path`, `no_sensor`, `not_computed` = no linked frame or score under `--path-score-min`), `pred_path_offset_m`, `pred_path_distance_m`, `pred_path_beyond_m`, `pred_road_place`, `pred_lane_rel`, `pred_in_ego_path`: the same numbers as the labels, made by the same function (`facts._path.path_facts`) from the stored `frame` poses and the dataset version's `object_path` parameters.

### Rules
`match --rules FILE` takes TOML (`[rule.NAME]`: `distance_m`, `same_class`, `score_min` or `"run"`, `score_min_by_class`, `strategy`, `description`); the packaged default rules are `strict`, `low_score`, `far4m`, `any_class`. The strict score 0.3 is a placeholder until the owner gives the release thresholds. A rule that asks for scores below the run's `score_min` is refused.

## 6. Question file

**Built so far:** the starter questions 1, 2, 3 and 7 ship as reviewed SQL files in the module (`questions/sql/`, parameter `$rule` bound, nothing formatted into the text) and run with `ask --question q1|q2|q3|q7`; the generic question-file runner with its guard (DR-13) and the other measures below come later.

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

**Built so far:** `ask` returns one JSON object (schema `contract/schemas/ask.schema.json`) and, with `--save`, writes it as an answer unit (`answers/<answer_id>/manifest.json`, rows inline). Per answer: `value`, `low`, `high` (bounds from the objects whose membership is unknown: low adds only the unknown misses to the denominator, high only the unknown hits; an error measure has no bounds), `n_objects`, `n_tracks`, `n_recordings`, `unknown_share`, `extended_share` (cohort objects on the path extension, `path_beyond_m > 0`), `by_distance_band` (default edges 0, 20, 40, 60, 80, inf; `--bands`), and `bootstrap` (95 % interval over recordings, seed and draws stored, `enough_data` false below 20 recordings with matching objects). Two match sets give a paired `comparison` (same draws for both) over the recordings and labels both runs were evaluated on (`n_recordings_only_a/b`, `n_objects_not_in_both` say what was left out; `p_a_better` counts a tie half and, for q7, fewer episodes as better): at the release thresholds, or at `--operating-point equal_false_alarms` (recall questions only: the second run's threshold is searched per draw so that its false-episode rate over all recordings equals the first run's; each answer states its `threshold`). Further answer fields: `n_recordings_failed`, `n_outside_bands`, `n_recordings_unknown_hours` (q7). DR-31. The table below is the target for the full answer store.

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
| **Dataset reader** | `describe()` name, version, sensors, `label_set`, `frame_clock` · `fingerprint(recording)` content fingerprint · `recordings()` · `frames(recording)` with all time stamps · `labels(frame)` boxes and ignore regions, **nothing removed** · `ego(frame)` · `points(frame, sensor)` with named columns and units, or "sensor missing" · `calibration(recording)` · `metadata(recording)` without personal data · optional `scene_seconds(recording) -> SceneSeconds | None` (allowed fields only: flags, road type, ego speed for the clock check; never position, street or city; `same_clock` False when the stream has another clock than the frames) |
| **Prediction reader** | `describe()` run entry with all known limits · `recordings()` · `fingerprint(recording)` · `frames(recording)` time of every evaluated frame, **also empty ones** · `boxes(recording)` all boxes of the recording as columns (one call per recording, not per frame); optional `issues()` |
| **Fact** | one Python file: spec with `key`, `level`, `scope` and `needs`, plus `compute(ctx)` (DR-05; design section 4). One recording in, one row per key out; inputs are lined up by key by the engine. A row that is missing counts as `not_computed` |
| **Level** | registry entry: name, key columns, parent level (DR-07) |
| **Measure** | statistics per recording + `combine` (DR-12) |
| **Matching strategy** | `match(labels, predictions, rule) -> pairs` of ONE frame, name and version; the rule is TOML values (DR-10); shared contract tests `sensor_state.matching.contract.check_matcher` |

Readers in version 1: `loomy` (own plug-in package; label stream, task and dataset name are settings), `synthetic`, `project_parquet`, `gt_rw_bundle`. Every plug-in declares the plug-in API range it supports (DR-16).

**Known points for `project_parquet`:** `prediction_id` is the track number, not unique; `frame_id` is the camera time; orientation is a quaternion; ignore regions are missing (they come from the
dataset instead); files `frames.parquet` lists empty frames too. The labels in these files are used only to check the link, not as facts.

**Known point for `gt_rw_bundle`:** runs made by gt_rw's direct reader store the recording name, not the `split_hash`. The reader looks the hash up in the dataset; new runs should store it.

## 9. Command line
All commands: `--json` prints exactly one JSON object to standard output; messages go to standard error.

```json
{"tool": "sensor_state", "version": "1.0.0", "contract_version": "1.4", "command": "build",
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
- Contract 1.7, results folders (DR-41 to DR-43): `link --store R --base B [--dataset-version ID|latest]` makes R a results folder of one model whose scene facts are only read from B; `take-run --from S --run R --store DEST [--base B]` copies a finished run with its matches (exit 1 with `MATCH_NOT_TAKEN` when no match set fits: match again on the CPU). `--base` on every command overrides the path in `link.json`. `build`, `combine` and `compact` refuse a results folder; nothing is written below the base. In Python: `read_table(store, group, version=None, *, base=None)`, `base` as `--base`.
- Contract 1.8, `label --store S --run RUN [--training-run ID --checkpoint-name FILE] [--tag TEXT]... [--remark TEXT] [--base B]` (DR-44) notes which training made the checkpoint of a run, the name of the checkpoint file, tags and one remark. It is one small catalog entry (kind `label`), never rewritten: the latest one counts and holds everything. A given value replaces the earlier one; the others stay; the same again answers `nothing_to_do`. The run, its id and its manifest do not change, and the checkpoint is still recognised by its sha256. The id and the file name belong together. Result: `status`, `run_id`, `label` {`training_run`, `checkpoint_name`, `tags`, `remark`}. `list` (per import, `label`), `report` and `export` (`README.txt`) show it; `take-run` copies it.
- Contract 1.9, evaluation range (DR-45): `add-run` and `match` take `--evaluation-range METRES`, repeated as `--evaluation-range CLASS=METRES` for each class that differs. A label or box counts only when `sqrt(x^2 + y^2) < range of its own class` (frame of the car, the range itself is outside), decided **before** matching. `add-run` stores it as `evaluation_range` {`all_m`, `by_class`} beside `limits` in the manifest of a new run (not part of the run id); for a run that exists, and with `match`, it is one append-only catalog entry of kind `evalrange`. The entry, also one of a run it was appended from, wins over every manifest, and `add-run` never replaces it (a note says so). Manifests of one lineage with different ranges and no entry: not known, a warning names the values. It is part of the match set's id only when known, so ids from before stay. `match`: result `evaluation_range` (or null) and `notes`. `metrics`, `why`, `weakspots`: per run `evaluation_range` {`state`: `known`, `unknown`, `match_again`; `match_set` (what the numbers follow); `noted`; `text`; `source`: `set`, `import` or null; `to_compare`; `labels_outside`; `boxes_outside`}. Unknown gives a warning and never a guess. Two runs whose match sets have different ranges (`metrics`, `why`, `weakspots`, `ask`): exit 2, problem `RANGES_DIFFER`, `result` {`range`, `range_text`, `ranges`, `match`: [{`index`, `match_set_id`, `command`}]} and no numbers, until `match --to-compare MATCH_SET --evaluation-range ...` made the missing match sets; `report` then leaves out only its comparison. Such a match set has `to_compare: true` in its catalog entry; readers of the catalog must not take it as the newest of its run. A failed command can have a `result` since then. **Grid:** `add-run` and `match` also take `--evaluation-grid X_MIN X_MAX Y_MIN Y_MAX` (m, x forward, y left): a LABEL outside `min <= centre < max` is `outside_range`; boxes are not cut by it. It needs an evaluation range (given or known); one of the two options alone leaves the other as it is known. Stored inside the same value: `evaluation_range` {`all_m`, `by_class`, `grid`: {`x_min`, `x_max`, `y_min`, `y_max`}}; no `grid` = not known, which the answers say in a note. Runs with different grids: `RANGES_DIFFER` as above, `range.grid.boxes: true` and `--grid-cuts-boxes` in the command, because in the common part boxes are cut too. **Known gap:** ignore regions are not used by the matcher (`filter_predictions_in_ignore_regions: true` in a release config of the project), so false boxes and AP can differ from the project's.
- Contract 1.9, `export --any-class`: as in `metrics`, a box of any class counts as found. The `match_*` columns and metrics.csv follow the any-class rule at `--distance`; no rows by class and no AP, and a query on `class` is one row with the reason. Result field `any_class`. Exit 2 when the match set has no such rule.
- `combine --store S --versions A B [--from-store OTHER] [--prefer V]` writes one new dataset version that is the union of the recordings of A and B (only a manifest; fact files are shared, missing ones are copied in from the other store with a hash check). Refused with the difference named unless the versions are alike (layout, label set, clock, reader and settings, fact group versions and parameters); a recording with different content needs `--prefer`. `build --append [VERSION]` builds and combines with the latest version of the same dataset name and label set. Contract 1.1 (DR-25). `list` shows `recordings` and `combined_from` per version.
- `add-run --store S --data D [--reader project_parquet] [--option KEY=VALUE]... [--limit NAME=VALUE]... [--run-name N] [--model-family F] [--config-name C] [--checkpoint-sha256 H] [--change-note T] [--append [RUN]]` imports saved predictions as a run (primary data). `--append` lists the recordings of an earlier run of the same model (same reader, settings, limits, model facts) too and writes a new run; the old one stays. Contract 1.2.
- `match --store S [--run ID] [--dataset-version ID] [--rules FILE] [--rule ID]... [--matcher NAME] [--link-max-offset-ms X] [--path-score-min X] [--workers N]` writes a match set: one object per recording and table, parallel by recording, the manifest last; a stopped match continues, a second call does nothing. Matchers of plug-ins need `--plugin`. Contract 1.2.
- `ask --store S --question q1|q2|q3|q7 [--match-set ID [--match-set ID]] [--rule ID] [--operating-point release|equal_false_alarms] [--bands 0,20,40,60,80,inf] [--draws N] [--seed N] [--save]` answers from a match set (two = paired comparison). Contract 1.2.

- Contract 1.10, `budget --store S [--base B] [--run R] [NAME ...] [--where TEXT] [--file F] [--filters DIR] [--distance M] [--score S] [--any-class] [--label-kind K] [--sensor-set X]` (DR-46): what one perfect repair of one run would gain; read only. Result: 9a.7. Exit 2: two runs, a score below the stored ones, no rule with this distance, a selection on facts only labels have. Exit 1 `BUDGET_MISMATCH`: its counts are not those of `metrics`; `result.differs` names the places, there is no table.
- Contract 1.19, `scenarios --store S [--base B] [--run R]... (up to 4) [--where TEXT]... [--split NAME] [--edges LIST] [--label-kind K] [--at own|equal] [--case-run N [--case-band N]]` (DR-54): how well each run follows the objects of one situation; read only. Result: 9a.8. Exit 2: a run without the rules for 2 m, 4 m and any class (the text has the `match` command), different dataset versions, a condition that is not one.
- `metrics`, `trial`: see 9a.
- `--sensor-set NAME|own|as-built` on `metrics`, `ask`, `why`, `budget` (1.10), `weakspots`, `export`, `views` (with `--run`, `--recording`): which cameras, radars and lidar count; every answer has the result field `sensor_set`. Fields, errors and the statements for the facts card: `docs/architecture/SENSOR_SETS.md`, "Contract of the mask" (DR-36). Contract 1.4.

Progress: one JSON line per recording on standard error with `--progress`. Stopping is safe at any time.

**Python:** `build(...)`, `add_run(...)`, `match(...)`, `ask(...)` (module `sensor_state.app`),, `open_store(path)` with the same names, inputs and results as the command line.

## 9a. Metrics: scores for a selection

Binding design: `design/METRICS.md` (section 0 wins). Code: `modules/sensor_state/src/sensor_state/metrics/`. Schema: `contract/schemas/metrics.schema.json`; `sensor_state.metrics.engine.compute(...)` returns the dictionary of the command (`app.metrics(...)`). Examples of selection files: `commands/queries/`, run with `commands/62_metrics.sh` or the Run Control entry `metrics`.

### 9a.1 Command `metrics`

```
sensor-state metrics --store STORE [NAME ...] [--where TEXT]... [--file FILE.sql]... [--filters DIR]...
                     [--run NAME_OR_ID [--run NAME_OR_ID]] [--score S] [--distance M] [--any-class]
                     [--by FACT] [--relax] [--list misses|false|hits|edge] [--json] [--filters-list]
```

- `NAME`: a shipped filter (`highway`, `in_our_way`, `my_lane`, `near`, `next_lane`, `night`, `oncoming`, `rain`) or a `NAME.sql` in a `--filters` folder (the folder wins).
- `--where TEXT`, `--file`: more parts. All parts are joined with AND. A file with a complete SELECT stands alone (no other part).
- `--run`: one run gives one answer, two runs give the comparison (difference is B minus A). Default: the newest match set.
- `--score`: score limit; default the release rule `strict` (per class from `by_class`); a limit below the lowest stored score of the run is refused. The path facts of a match set are made down to `path_score_min`, which defaults to the lowest stored score of the run (DR-32).
- `--distance`: match distance (0.5, 1, 2, 4 m): the rule with that distance. `--any-class` uses the rule `any_class`; refused with `class` in a part or in `--by`.
- `--relax`: the table over all distances of the match set, one table per label kind; missing distances come with the `match` command that makes them.
- `--timeout S` (default 300, 0 = none) interrupts the database queries and stops with exit 2.
- `--filters-list` prints the filters as text (`name`, kind, title); it refuses `--json`.
- Exit codes: as in section 9 (2 for a bad selection, an unknown column with the closest names, a score below the lowest stored).

### 9a.2 Selection file

A selection file is plain SQL with a comment header. Keys: `-- title:`, `-- purpose:`, `-- by:` (default `--by`), `-- needs:` (what must exist, e.g. facts per second), `-- read:` (how to read the answer). Further lines of a value start with `--` and two spaces.
The rest of the file is either one condition (the text after WHERE) or one complete SELECT (starts with SELECT, WITH, FROM or VALUES).

Safety (checked by the database, not by text matching):

1. The connection is locked: `allowed_directories = [store folder]`, `enable_external_access = false`, `lock_configuration = true`. The views of the store still read; reading or writing elsewhere, `ATTACH`, `COPY`, `SET` are refused.
2. A condition is put into `SELECT 1 FROM v WHERE (TEXT\n)` and parsed with `json_serialize_sql`: exactly one SELECT statement, no set operation, GROUP BY, ORDER BY, LIMIT, CTE, HAVING, QUALIFY, no sub-query; aggregates and window functions are refused by the WHERE clause itself.
3. A condition is bound to three views, `label_v`, `box_v`, `frame_v`. Its kind follows from where it binds: scene (all three), object (labels and boxes), label only (`lidar_points`, `camera_visibility`, `direction`, `track_key`): recall only, with the message `precision not defined: a false box has no lidar_points`. `score` alone is refused ("use --score"). A non-yes/no result is refused.
4. A complete SELECT reads `match_v` (the pairs of one rule with `class`, `distance_m`, `track_key`, `frame_time_ns`, `hit` at the score limit) and the views; at most 1000 rows are returned (`truncated`).

Unknown is never outside: `NOT (x)` on an unknown fact stays unknown; unknown membership gives the range "if unknown counted".

### 9a.3 Views (read only, created per run in memory)

`label_v` (objects, kind `object`), `box_v` (predictions of the run with the facts of `prediction_path` and the frame), `frame_v`. Same column names for the same fact.
Shared: `class`, `x_m`, `y_m`, `distance_m`, `bearing_deg`, `speed_m_s`, `length_m`, `road_place`, `lane_rel`, `in_ego_path`, `path_distance_m`, `path_beyond_m`, `path_status`, `heading_to_path_deg`,
`frame_index`, `frame_time_ns`, `ego_speed_m_s`, `label_kind`, `time_of_day`, `precipitation`, `is_tunnel`, `is_intersection`, `is_roundabout`, and the scene facts.
Labels only: `track_key`, `kind`, `lidar_points`, `camera_visibility`, `direction`. Boxes only: `score`, `source_class`, `pred_track_id`, `width_m`, `height_m`, `yaw_deg`, `vx_m_s`, `vy_m_s`.
Scene facts per recording (from `meta_json` and the yes/no texts): `on_highway`, `on_ramp`, `in_tunnel`, `at_intersection`, `on_roundabout` (true only if all samples say yes, false only if all say no, otherwise unknown), plus plain `lane_count`, `traffic_light`.
When the table `frame_scene` exists (facts per second, DR-33; built by default) its values win per frame (`road_type` too) and `roundabout_in_s`, `roundabout_ago_s`, the same for `intersection`, `ramp`, `tunnel`, `recording_left_s`, `scene_source`, `scene_reason`, `clock_shift_s`, `clock_corr` appear. A frame without a row is unknown. Without the scene stream the values are those of the recording and the `*_in_s` columns are unknown; `metrics` says so in words, and counts the frames that are less than 10 s before the recording ends (`*_in_s`) or after its start (`*_ago_s`).
A box without path facts stays in `box_v` with unknown values (it is never dropped). `heading_to_path_deg` of boxes comes from `pred_heading_to_path_deg` of the match set (stored since match tables version 2; older match sets: unknown, a note says so).

### 9a.4 Result of `metrics` (schema `metrics.schema.json`, `schema_version` "1")

| Key | Content |
|---|---|
| `kind` | `metrics`, or `table` for a complete SELECT |
| `store`, `runs[]` | store, per run: `index`, `run_name`, `run_id`, `match_set_id`, `dataset_version`, `lowest_stored_score`, `recordings`, `distances`, `rules`, `problems` |
| `selection` | `kind`, `parts[]` (`name`, `title`, `purpose`, `by`, `kind`, `needs`, `read`, `source`, `text`) |
| `operating_point` | `score_limit`, `score_given`, `score_by_class`, `distance_m`, `any_class`, `rule`, `lowest_stored_score`, `cut_score` |
| `answers[]` | one per run and label kind (manual and auto labels are never mixed): `run`, `label_kind`, `rule`, `counts`, `recall`, `precision`, `f1`, `false_boxes`, `edge`, `unknown`, `interval`, `errors`, `why_missed`, `ap`, `by[]`, `empty_reason` |
| `comparison` | with two runs: `difference_is` = "B minus A", `common` (frames, labels, recordings), `cut_score`, `rows[]` ("same score limit", "equal false boxes"; each with `a`, `b`, `difference` per measure with `better` and `higher_is_better`, `interval`, `a_limit`, `b_limit`, `note`) |
| `comparisons[]` | with two runs: one comparison per label kind (each as `comparison`, plus `label_kind`); `comparison` is also given, the same object, only when there is one kind. AP of a comparison only when both runs give AP for that kind, else `ap.reason` and `ap.hint` |
| `relax` | `tables[]` (per label kind: rows per distance: `tp`, `fn`, `fp`, precision, recall, F1, `new_hits`, `new_hits_other_lane`, `new_hits_lane_unknown`, `label_changed_box`, `position_error_m`, `available`), `missing_distances`, `hint` |
| `list` | `kind`, `total`, `truncated`, `rows[]` (keys of recording, frame, object or box, class, distance, score, why) |
| `table` | complete SELECT: `title`, `read`, `columns`, `rows`, `n_rows`, `truncated` |
| `messages[]` | `level` (note, warning, error) and `text`, for people: failed recordings, recordings not in the run, empty reasons, hints |

`recall`, `precision`, `f1`: `value`, `low`, `high` (range if unknown counted; `null` when not defined, never 0). `counts`: `labels`, `tp`, `fn`, `fp` (`null` for a label-only selection), `unknown_hits`, `unknown_misses`, `unknown_false`, `recordings`.
`interval`: 95 % paired bootstrap over recordings at the same score limit as the value, `null` below 20 recordings (`recordings`, `needed` are given).
`ap`: `available`, `reason`, `hint`, `scores_from`, per class and distance (shown only for classes with 20 or more labels), `map_by_distance`, `map`, `distances`, `missing_distances`. AP is refused with `--any-class`, with a label-only part and when a part needs path facts of boxes the match set does not hold (the hint names `--path-score-min`).

### 9a.5 What the metrics mean (short)

- Match first, select afterwards. A pair is a hit when its score is at least the limit (the column `result` is used only to drop `not_supported` and `ignored`). The label decides TP and FN, the box decides FP. Pairs across the edge of a selection are counted apart in `edge`.
- AP is exactly the project accumulation (sorted by score, equal scores by `prediction_key`; precision at 101 recall points, 0 beyond the reached recall; `(mean(max(p - 0.1, 0)) over recall > 0.1) / 0.9`).
- Compared runs use the same dataset version and the frames and labels both evaluated; both are cut at the higher of the two lowest stored scores.

### 9a.6 Command `trial`

`sensor-state trial --reader R --data D --work W [-n N] [--predictions P [--prediction-reader R2]] [--limit NAME=VALUE]... [--filter NAME]... [--workers N|auto] [--only STEP]` runs doctor, build (N recordings, stable choice mixed over road type and time of day), validate, add-run and match (only with predictions), metrics, and writes `W/report.txt` and `W/report.json` (schema `trial.schema.json`). Every step is repeatable and continues where it stopped. The report holds no recording names, keys or paths, and names the version it ran with (package version and a content hash of each `sensor_state*` folder). Kit: `modules/sensor_state/trial/` (README, `run_trial.sh`). `build` also takes `--limit-recordings N` and `--recordings FILE` (one split hash per line).

### 9a.7 Result of `budget` (schema `budget.schema.json`, `schema_version` "1")

| Key | Content |
|---|---|
| `today`, `cells[]` | the counts and rates of `metrics`, with the interval; the counts per class and distance band |
| `rows[]` | one repair in one place (`class`, `band`: `all` or one): `kind` (`model`, or `ruler` = changes the measurement), `hits_added`, `false_removed`, `labels_left`, `shared` (labels and boxes another repair takes too), `sequences`; `tp`, `fn`, `fp`, `recall`, `precision`, `f1` after the repair and the change `d_...`; `d_f1_low`, `d_f1_high` (95 % over sequences); `top2_share` (whole run, `model` only); `over_second_share` (whole run, `ruler` only: share of the draws in which it gains more than the second `model` repair); `untouched_false` (`rest` and `rest_...` only); `under_half`, `limit_best`, `limit_f1` (`score` only: its boxes under half the score limit; the best lower limit for all boxes in steps of 0.01 and F1 there, whole run); `reason` why a value is empty |
| `verdict` | `state` (`clear`, `one_clear`, `not_separated`, `nothing`, `no_labels`, `few_sequences`), `largest` (the repairs that are clearly in the top two, not their order), `overlap` (what the two have in common: `labels` of `of_labels`, `boxes` of `of_boxes`, `same` = more than half), `rest_large` (more false boxes are in no repair than the second one removes) |
| `ruler_first` | corrections of the measurement that are larger than the second repair of the model, in 95 % of the draws too: do them first |
| `repairs` | the words for every repair: `title`, `today` |
| `settings`, `selection`, `runs`, `sensor_set`, `messages` | as in `metrics` (`settings` = `operating_point`, `label_kind` and the fixed limits) |

Repairs: `place`, `class` (not with `--any-class`), `score`, `duplicate`, `nothing_near`, `never_found`, `no_support`, `ignore`, `all` (together), `rest`, and `rest` split into `rest_other_class`, `rest_outside`, `rest_beside_found`, `rest_beside_missed`, `rest_no_place` (counts only). `place` needs a match distance below 4 m. Never add gains up.

### 9a.8 Result of `scenarios` (schema `scenarios.schema.json`, `schema_version` "1")

| Key | Content |
|---|---|
| `ground`, `scenario` | what counts for every run whatever the condition; what of it fulfils the condition. `episodes` holds the `short_episodes` (fewer than 3 judged frames) too |
| `false_boxes[]` | per run, per 100 frames of the ground: all, and those that stay (`staying_per_100_frames`, chains over 3 or more labelled frames), their median length, the share another run has too, and all in the frames of a condition on our car or the scene alone |
| `whole`, `bands[]` | `from`, `to` (null: open), `labels`, `recordings`, `episodes`, `few`, and per run `measures`. Labels go by their own value, episodes by their median value |
| a measure | `value`, `n` (what it is a share or a median of), `interval` (95 %), `over` (the median is beyond 4 m, `value` is null), and from the second run on `diff` and `diff_interval` against the first |
| `late[]` | per run `turn` and `motion`: `ms` (positive: late), `interval`, `recordings`, `turning_recordings` (those that can show it; 20 are needed) |
| `cases` | with `--case-run`: up to 20 episodes, two per recording, worst first. `path`: s, m, m, deg from the first label, whose heading is 90 deg (up); no real place. Point n is the same frame in the label and in every model (frames without our own place are left out of all); null: not seen; the heading alone may be null |

Shares are 0 to 1, `misses_after_first` is per 100 frames. What every measure means stands in the schema. Code: `metrics/trajectory.py` (arithmetic), `metrics/scenarios.py`.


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

# Sensor sets: compute once, mask when asking

Status: adopted 2026-12-22 with the defaults (fc1 counts as one camera; radar rows per point). Steps 1 and 2 are on main (stored format frozen); steps 3 to 6 are being built. Sizes and times are estimates.
Paths are relative to `modules/sensor_state/src/sensor_state/` unless they start with `tools/`, `backend/` or `sensor_state_loomy/`.

**Answer to the owner:** yes. Store what each camera and each radar point contributes, once. A sensor set is a small file applied when asking. All existing column names keep working and mean "with the chosen set".

## What today's code forces

| Fact today | Where | Consequence |
|---|---|---|
| The camera set is a build parameter; only the union over cameras is stored | `facts/object_camera.py:33,57-64` | another set means a rebuild |
| Occlusion is computed for the best camera only | `facts/object_visibility.py:89-92,105-113` | a different best camera has no hidden share |
| Radar sums over all radars, but each point carries a radar id and scan time | `facts/object_radar.py:86-95`, `core/model.py:17`, `sensor_state_loomy/reader.py:57-58` | per radar and per age is possible |
| Lidar is one stream with x, y, z only | `sensor_state_loomy/reader.py:46,56` | lidar can only be yes or no |
| Build parameters are part of the file fingerprint | `core/planner.py:82-90` | changing `cameras` recomputes camera, visibility and history |
| Column types are text, int, real, bool | `core/spec.py:12` | no list or struct columns |
| `objects` joins every object-level group 1:1 | `store/views.py:76-80` | per-sensor rows need their own level |
| `why` compares the model's cameras with the build parameter | `metrics/why_causes.py:350-371`, `metrics/why.py:166` | replaced by the set |
| The night and the new build form pass `cameras` | `tools/sensor_state/overnight.py:71,125,611-612`; colleague's `tools/sensor_state/scene_facts.py:89,243` | moves from build to asking |
| The player's facts card reads Parquet files directly, not the module's views | `backend/gtdebug_backend/sensor_state_view/state.py:77-96` | the mask SQL must come from one place |

## 1. Storage (frozen in step 1)

Use new tables on new levels; do not use list columns. The level registry exists for this (`core/levels.py:20`, DR-07). The existing groups stay untouched, so their files and fingerprints remain valid.

| New group (level, key) | One row per | Columns | Makes exact |
|---|---|---|---|
| `object_camera_part` (`camera_part`: object_key + camera) | object and camera that holds the centre or at least one sample | `camera`, `centre_in_image`, `in_lo`, `in_hi` (bit set of the 125 samples, 63 bits per int), `hid_lo`, `hid_hi` (samples hidden by a labelled box), `hidden_by_object_key` | `cameras_in_view`, `best_camera`, `outside_image_share`, `hidden_by_traffic_share`, `camera_visibility` for any camera subset |
| `object_radar_point` (`radar_point`: object_key + point number) | radar point inside the box, as counted or moved | `radar_id`, `dt_s`, `age_ms`, `rcs_dbsm`, `snr`, `radial_speed_m_s`, `in_box`, `in_box_moved` | counts, moved counts, scans, sensors, newest age, means, speed difference for any radar subset, any history length, later any point filter |
| `recording_sensors` (recording) | recording | `cameras`, `radar_ids` (text lists), `has_lidar` | "sensor not there" stays unknown, never 0 |
| `frame_radar` (`radar_frame`: frame_key + radar_id) | frame and radar with at least one point anywhere in the frame's radar sample | `frame_key` text, `radar_id` int, `n_points` int, `n_scans` int, `newest_dt_s` real, `oldest_dt_s` real (whole cloud; `dt_s` as in `object_radar_point`) | a radar that is silent in one frame is unknown, not 0; the same for an age limit |
| `frame_camera` (`camera_frame`: frame_key + camera) | frame and camera whose image times the dataset gives | `frame_key` text, `camera` text, `offset_ms` real (image time minus frame time; empty = no image within the window) | a camera without an image in one frame sees nothing we can judge |

**How a mask reads the two tables per frame**
- **Radar, a list of ids:** radar values are known in a frame when `frame_radar` has a row for at least one listed radar; else unknown (`no_sensor`). With an age limit A, only rows with `-(frame.radar_offset_ms + newest_dt_s * 1000) <= A` count. With `"all"` and no age limit, `frame.radar_offset_ms` not empty is enough, as in the totals.
- **Camera:** a camera with a row and an empty `offset_ms` does not count in that frame; if none of the set is left, the camera values are unknown. No row at all = the dataset gives no image times: the camera counts, as in the totals. Where an image is missing, a mask therefore differs from the totals on purpose.
- **A listed sensor that a whole recording lacks** changes no value (the values equal a build with the same names). The answer names it and the number of recordings.

- **Unions in DuckDB:** `bit_or` over the set's cameras, then `bit_count`. The best camera is the highest count, ties broken by first name, as in `object_camera.py:59`.
- **Occlusion** is computed for every camera with samples. Visibility is under 1 % of a build (DR-24), so the cost is small.
- **Size (measured on 2 short recordings with 248 labels, so only a rough figure):** camera parts about 3 rows and 60 bytes per object; radar points about 100 rows and 1,300 bytes per object (13 bytes per row; the key costs almost nothing). Scaled to 2 million objects: about 6 million rows and 0.12 GB, and about 200 million rows and 2.6 GB. The tables per frame are small: a few rows per frame.
- **Append and combine:** unchanged. One file per group and recording (DR-01); combine compares group versions (DR-25).
- **Versioning:** each group starts at version 1. `samples_per_axis` above 5 is refused, because the bit set holds 126 bits.
- **Rounding:** counts, classes and bit sets are identical. Means and the median can differ in the last digit (numpy against DuckDB), so tests allow 1e-9.

| Not changed by a mask | How it is said |
|---|---|
| Lidar per unit, `lidar_blocked_share`, `lidar_length_cover` | lidar is on or off; off gives unknown with `no_sensor` |
| Lane, path, direction | computed from labels and the ego path (DR-23); the column doc says "independent of sensors" |
| Speed difference | follows the chosen points, but the line of sight is still taken from the car's origin (`object_radar.py:38-39,107-112`); stays trust B |
| Box margins, `near_m`, link window | geometry stays a build parameter |
| `camera_again*` | a state over frames; unknown under a set until step 5, with a note |

## 2. Sensor set

A set is a TOML file, treated like a rule file (values plus a fingerprint, as in DR-10).

| Field | Example for `1v5r` |
|---|---|
| `cameras` | `["fc1"]` |
| `radars` | `"all"` or a list of ids |
| `lidar` | `false` |
| `camera_range_m` | empty; uses `distance_m` |
| `radar_max_age_ms` | empty; this is the history length |
| thresholds | those of `object_visibility.py:48-50,46-47` |

- **Packaged sets:** `all`, `1v5r`, `gt_offline`. Own sets are files in the store's `sets/` folder.
- **How a run gets its set:** at import, a map from the model's config name (`runs/model.py:67`) to a set name. It is stored as a small append-only catalog entry, latest wins (DR-02).
- **Changing it later:** the run and its `run_id` do not change, because the set is not part of the run fingerprint (DR-08).
- **Default:** an unknown model gets `all` and a visible note.

## 3. Asking

```mermaid
flowchart LR
    B["build once: all cameras, all radar points"] --> P["camera parts, radar points, lidar, recording_sensors"]
    S["sensor set file"] --> M["mask SQL (one generator)"]
    P --> M
    M --> V["sensor_view: one row per object, today's column names"]
    V --> O["objects / label_v"]
    O --> Q["metrics, ask, why, weak spots, export, facts card"]
```

- **Where:** `store/views.py:48` joins `sensor_view` in place of the four total groups, with the same column names. `label_v` (`metrics/views.py:112`) and every SQL file stay as they are.
- **Mechanism:** a TEMP table per connection, so answering never has to write (DECISIONS, "shared read-only service"). An optional cached copy per dataset version and set fingerprint can be prepared by the night.
- **Cost (estimate):** one aggregation over about 6 million plus 200 million rows (scaled from the sample) for 2 million objects. Step 3 measures the time.
- **One source of the SQL:** `views --sensor-set NAME` (`app.py:719`) prints it; the facts card runs that SQL.
- **Named in every answer:** an envelope field `sensor_set` (name, fingerprint, cameras, radars, lidar, where it came from), one text line, and an export column.
- **Comparing two models:** objects are selected by one stated set, default the first run's. The answer notes when the second run's set differs. This extends DR-31.
- **`why`:** each run is explained with its own set; `model_cameras` in the limits file goes away.
- **Weak spots:** one run uses its own set; a comparison uses the selection set.

## 4. GUI

| Place | What the owner sees and does |
|---|---|
| Storage, card "Results store" | sets of the store; per run a dropdown for its set; a "Prepare" button for the cache |
| Query & Cohorts | dropdown "Sensor set" (default "the run's own"); a chip in every result; in a comparison "Objects chosen with: ..." |
| Player facts card | chip "seen with: 1v5r" with a switch; below it one line per camera and per radar |
| Build scene facts | the field "cameras that count" is removed; the build always takes all sensors |

## 5. The border

> A sensor set says what the sensors **could** see of an object. It never changes what the model computed: boxes, scores and matches stay the same. "What would the model do without radar X?" needs a new model run; that is the What-if / evaluation task (DR-11).

This text goes into the dropdown's help and every `why` answer.

## 6. Migration

- **Old stores keep working.** Without part tables the totals are used as built, under the pseudo-set `as built`.
- **Asking an old store for another set is refused** with: "this store holds totals for cameras X only; run Build scene facts again (it adds the missing tables), or ask with 'as built'".
- **The night:** drop `NIGHT_CAMERAS`; a set per run replaces it.
- **Coordinate with the colleague before the form ships**, so "cameras that count" never reaches users.
- **If he builds before step 1:** build as the night does today. Lidar, path, scene, motion and radar totals stay valid. A later build on the same store computes only the missing groups (`core/engine.py:165-167`): camera parts need no point data, radar points need one more radar pass and no lidar.
- **Waiting one day for step 1 avoids that pass.**

## 7. Build plan

| # | Step (at most a day) | Files | Who | Test |
|---|---|---|---|---|
| 1 | Freeze the format: two levels, three groups, DR-34 | `core/levels.py`, `facts/object_camera_part.py`, `facts/object_radar_point.py`, `facts/recording_sensors.py`, `facts/_camera.py`, `docs/DECISIONS.md` | Opus, alone | a Python reference mask: parts with all cameras equal today's totals; `{fc1}` equals a build with `cameras=["fc1"]` |
| 2 | Set files, loader, fingerprint, run-to-set catalog entry, `sets list/show/assign` | new package `sets/`, `config/sensor_sets/` | Sonnet, after 1, parallel to 3 | assign twice: latest wins, run manifest bytes unchanged |
| 3 | Mask SQL and `sensor_view` in `objects` | `sets/mask_sql.py`, `store/views.py` | Sonnet, Opus review | **proof:** mask `{fc1}` equals the build with `cameras=["fc1"]` in every column (ints, text, bool identical; reals 1e-9); timing in `tests/scale.py` |
| 4 | `--sensor-set` on metrics, ask, why, weak spots, export; the envelope field; the comparison rule | `metrics/*.py`, `questions/ask.py`, `export_tables.py`, `contract/` | Sonnet, after 2 and 3 | two runs with different sets: same object count; `why` per own set |
| 5 | `camera_again` under a set, sharing one function with the fact | `facts/object_history.py`, `sets/` | Sonnet, parallel to 4 | equals the build with `cameras=["fc1"]` |
| 6 | GUI and night | backend `sensor_state_view/`, frontend, `tools/sensor_state/` | Sonnet, parallel to 4 and 5, with the colleague | old store shows "as built"; new store switches set |

Steps 1, 3 and 4 touch danger zones named in the module's `AGENTS.md` (levels, store views, CLI contract), so each needs a decision record.

**Do not build:**
- list or struct column types
- per-set copies of facts at build time
- a split per lidar unit
- a set editor (a file and a dropdown are enough)
- a Spark mask
- a mask for margins
- anything that removes sensors from a model's input

## Open questions

1. **Do the three fc1 crops together cover the whole fc1 image?** Default: yes, fc1 counts as one camera. If not, the crops become named regions in `object_camera_part`, a camera-only recompute with no point data.
2. **Radar rows per point (estimated then as 0.3 to 1.2 GB; measured since: see section 1; exact for any later point filter and for the median) or per scan (smaller, no point filter)?** Default: per point. This must be settled before step 1 freezes the format.

Not verified: what the radar id numbers mean (mounting positions are unknown), and all size and time figures.

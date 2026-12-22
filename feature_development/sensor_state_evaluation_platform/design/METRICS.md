# Metrics by situation: precision, recall, F1, FP and AP for any selection

Status: adopted with the defaults of section 10 and the owner wishes of section 0; being built. **[V]** = checked in code, or run on a copy of the demo store. **[S]** = supposed.
The demo store has 2 recordings, 20 frames, 237 labels and SYNTHETIC predictions. Its numbers show behaviour, never model quality.
Short paths: `SS` = `modules/sensor_state/src/sensor_state`, `MM` = `project/xtorch_usecases/src/xtorch_usecases/multimodal`, `DM` = `MM/tasks/sparse_detection/metrics`.

## 0. Owner wishes (2026-12-22), they win over the text below

1. **Purpose:** precision, recall, FP and the other usual metrics for any selected objects; control over how strictly labels and
   boxes are matched; statistics that show what changes when the matching limit changes (`--relax`, "why missed").
2. **Queries are plain SQL files**, no AI and no own language. The folder is `commands/queries/`, one `.sql` file per purpose, with
   comment lines `-- title:`, `-- purpose:`, optional `-- by:`. It holds the shipped examples and the owner's own files; the shell
   script and the GUI read the same folder. Two kinds: a **condition** (metrics are computed) or a **complete SELECT** (its table
   is shown; read-only, locked to the store as in section 2). The module ships its few named filters itself, so that it stays
   self-contained; `commands/62_metrics.sh` passes `--filters commands/queries`.
3. **Interactive use is the GUI.** The existing tab "Query & Cohorts" gets the sensor state store as a data source: pick an example, edit
   the SQL, run, see the metrics or the table, move the distance and score limits, click a miss or a false box to open it in the
   player, save the query back to the folder. This replaces "a second tab next to the object table" in section 6; the player keeps
   a link "metrics for this selection". No new page. So "an SQL console" is not left out: the one of that tab is reused.
4. **Why missed** beside every recall: position (a box of the class within 4 m), class (a box of another class within 2 m), score
   (a pair below the limit), nothing near. Each miss counts once, in this order: score, class, position, nothing.
5. The distances 0.5, 1, 2 and 4 m are matched in advance, so that the control in the GUI answers at once; other values on request.

## 1. Goal and decisions

One command, or a few clicks, gives the usual metrics for a chosen situation:

```
sh commands/62_metrics.sh highway my_lane                 # objects in my lane in highway scenes
sh commands/62_metrics.sh approaching_roundabout          # my predictions before a roundabout (needs slice 3)
```

1. **Match first, select afterwards.** Pairs are made on the whole frame, as today. The selection only decides what is counted.
2. **The label decides for TP and FN. The box decides for FP.** Pairs that cross the edge of the selection are always shown beside the result.
3. **One selection text** runs on labels and on boxes. If it uses a fact that only labels have, only recall and errors are shown.
4. **Unknown is never dropped silently.** Every P, R and F1 has a range "if unknown counted".
5. **Two runs are compared fairly:** same frames, same lowest score, and also at the same number of false boxes.
6. **Small first version:** new command `metrics`; `ask` stays as it is. Highway works in the first slice.

## 2. The selection

### Named filters and own text
- A named filter is a small `.sql` file with one condition. Its first comment line is the description. `--filters DIR` adds your own.
- Names and `--where "text"` parts can be repeated. All parts are joined with AND.
- Shipped in slice 1: `highway`, `my_lane`, `next_lane`, `oncoming`, `in_our_way`, `near` (40 m), `rain`, `night`. In slice 3: `approaching_roundabout`.

| Name | Condition |
|---|---|
| `highway` | `on_highway` |
| `my_lane` | `road_place = 'lane' AND lane_rel = 0` (always with the first part, IMPROVEMENTS.md A4) |
| `next_lane` | `road_place = 'lane' AND abs(lane_rel) = 1` |
| `oncoming` | `abs(heading_to_path_deg) > 135` |
| `in_our_way` | `in_ego_path AND path_distance_m BETWEEN 0 AND 60` |
| `approaching_roundabout` | `roundabout_in_s > 0 AND roundabout_in_s <= 10` |

### Three kinds of facts

| Kind | Examples | P, F1, FP, AP |
|---|---|---|
| Scene | `on_highway`, `precipitation`, `ego_speed_m_s`, `roundabout_in_s` | yes |
| Object, known for labels and boxes | `class`, `distance_m`, `x_m`, `y_m`, `bearing_deg`, `road_place`, `lane_rel`, `in_ego_path`, `path_distance_m`, `heading_to_path_deg`, `speed_m_s`, `length_m` | yes |
| Label only | `lidar_points`, `radar_points`, `camera_visibility`, `label_occlusion`, `direction`, `track_key` | **no** |

- The kind is found by the database, not by a list: each part is bound to the label view, the box view and the frame view [V].
- The box view shows every fact it can **under the label's name**. Otherwise precision disappears without need: today `bearing_deg` is missing there [V].
- `heading_to_path_deg` for boxes is already computed (`SS/facts/_path.py`, `heading_deg`) but not stored (`SS/runs/path_facts.py`) [V]. Store it as `pred_heading_to_path_deg`.
- Label only: `precision not defined: a false box has no lidar_points`. Box only (`score`): refused, "use --score".
- `direction` stays label only, because it uses the track over time. `oncoming` uses the heading instead.

### What is counted

| Label | Box | Counted as |
|---|---|---|
| inside | inside | TP |
| inside | outside | **TP**, and in the edge line |
| outside | inside | **nothing**, and in the edge line |
| inside | no box, or score below the limit | FN |
| none | inside, score at or above the limit | FP |
| unknown (or box unknown, without label) | | only in the range |

Each pair counts once, so TP, FN and FP of "near" and "far" add up to the total. Demo, split at 40 m: TP 74 + 110 = 184, FN 9 + 44 = 53, FP 3 + 26 = 29 [V].

**The edge line is mandatory.** The match distance is 2 m, but half a lane is about 1.75 m. A model can therefore put cars in the wrong lane and still get P = R = 1.0 (toy example [V]). So these counts stand directly under P and R and can be listed:

```
found, but box outside the selection: 2     box inside, but object outside: 3     (object unknown: 1)
```

The third number is separate on purpose. The single demo pair "box in my lane, label not" has an **unknown** label lane [V]; it is no proven lane mistake.

### Worked example (first unit test)
Selection `my_lane` and `distance_m < 40`, score limit 0.3:

| # | Label | Box | Counts as |
|---|---|---|---|
| 1 | own lane, 38 m | 41 m, 0.8 | TP, box outside |
| 2 | own lane, 42 m | own lane, 39 m, 0.7 | nothing, box inside |
| 3 | own lane, 20 m | none | FN |
| 4 | none | own lane, 15 m, 0.6 | FP |
| 5 | none | own lane, 15 m, 0.2 | nothing at 0.3; a false box in AP |
| 6 | lane unknown, 30 m | own lane, 30 m, 0.9 | unknown hit |

TP 1, FN 1, FP 1: P = R = F1 = 0.50. If unknown counted: recall and precision 0.50 to 0.67, F1 0.50 to 0.67. Edge line: 1, 1, 1.

### Safety of the text (about 60 lines)
1. Open the views, then lock the DuckDB connection to the store folder: `allowed_directories`, `enable_external_access = false`, `lock_configuration = true`. Tested on 2.0.1: the views still read; reading or writing outside and unlocking are blocked [V]. The workbench already does most of this (`backend/gtdebug_backend/sensor_state_view/state.py`).
2. `json_serialize_sql` of `SELECT 1 FROM v WHERE (<text>)` must be one plain SELECT on `v` without a sub-query, grouping, order or limit. A sub-query could read a label-only fact and still bind on boxes, so the label-only rule would fail.
3. Bind to the three views. The type must be yes/no. Aggregates and window functions are refused by the WHERE clause itself [V].
4. Put a line break before the closing bracket, so that a comment in the text cannot remove it. An unknown column gives the closest names.

No walk through the whole syntax tree and no list of allowed functions. Version 1 reads stores in a local folder only. Raise `duckdb>=1.0` in `pyproject.toml` to the first version with these settings [S: check which one].

## 3. The numbers

### Formulas
`not_supported` and `ignored` rows count nowhere. A label with a pair below the score limit is an FN.
hu, mu, fu = hits, misses and false boxes whose membership is unknown.

| Metric | Formula | Lowest, if unknown counted | Highest, if unknown counted | No data |
|---|---|---|---|---|
| Recall | TP / (TP+FN) | TP / (TP+FN+mu) | (TP+hu) / (TP+hu+FN) | n/a without labels |
| Precision | TP / (TP+FP) | TP / (TP+FP+fu) | (TP+hu) / (TP+hu+FP) | n/a if TP+FP = 0 |
| F1 | 2TP / (2TP+FP+FN) | 2TP / (2TP+FP+FN+fu+mu) | 2(TP+hu) / (2(TP+hu)+FP+FN) | n/a without labels |
| FP | count, and per 100 frames | FP | FP + fu | |

- **Frames for "per 100 frames":** evaluated frames where every scene part is true. A part is a scene part if it binds to the frame view. Give scene conditions as their own part; a mixed text such as `on_highway AND lane_rel = 0` does not reduce the frames, and the output says so.
- **Errors of hits:** median and 90 % value of position (m), absolute heading (deg) and velocity vector (m/s). In addition the shares **sideways (45 to 135 deg)** and **flipped (above 135 deg)**. The median hides flips: demo trucks have median 2.1 deg and 90 % value 4.6 deg, but 2 of 29 are flipped [V].

### AP
Project formula (`DM/detection_matcher.py`, accumulation; `DM/detection_metric.py:311`), per class:
1. Take the pairs with the label inside, and the boxes without label inside, with **all stored** scores.
2. Sort by score, highest first; equal scores by `prediction_key`, so the answer is always the same.
3. precision = cumTP / (cumTP + cumFP), recall = cumTP / N, interpolated at 0.00 to 1.00 in steps of 0.01, precision 0 beyond the reached recall.
4. AP = mean over recall 0.11 to 1.00 of max(precision - 0.1, 0) / 0.9. The two 0.1 values are the nuScenes defaults [S: devkit not installed here].

Hand test: 4 labels, 2 hits, no false box: AP = 40 / 90 = 0.444.

**When AP is shown**
- Only for a class with at least **20 labels** in the selection. Below that AP is mostly arithmetic: one label, hit after one false box, gives 0.20 [V]. The counts are always shown.
- mAP = mean over the shown classes. Their names are printed, and also the FP of classes that have no labels.
- With `--by`: "AP parts do not add up". Counts do.
- For a selection with lane or path facts, only if all stored boxes have these facts (`path_score_min` of the match set is not above the lowest stored score). Otherwise false boxes with a low score are missing and AP is too high; it shows n/a with the `match` command that repairs it.
- The lowest stored score is always printed: `AP (scores >= 0.05)`. Never "official AP".

### Operating point

| | Default | Change |
|---|---|---|
| Score limit for P, R, F1, FP | rule `strict` (0.3, a placeholder; per class if the rule file has it) | `--score 0.5`, no new matching |
| Match distance | 2 m, same class | `--distance 0.5 / 1 / 2 / 4`, or `--any-class` |
| Distances for AP | 0.5, 1, 2, 4 m and their mean | fixed |

- `--score` below the lowest stored score is refused, as `match` already does for rules (`SS/runs/match_run.py`, `run_match`) [V].
- `--any-class` together with a selection on `class`, `--by class` or AP is refused. Otherwise "trucks" gets precision 1.0 where only 1 of 4 is a truck [V].
- The packaged rules have only 2 m and 4 m. Add `near05m` and `near1m`. On an old match set the command shows the 2 m result, AP for the distances it has, and the exact `match` command for the rest. It does not fail.

### `--relax`: what changes with a looser match
Demo, everything selected, score 0.3 [V]:

| Distance | TP | FN | FP | Precision | Recall | F1 | Position error | New hits | of these: other lane / lane unknown | Label changed its box |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 m | 68 | 169 | 145 | 0.319 | 0.287 | 0.302 | 0.33 m | | | |
| 1 m | 128 | 109 | 85 | 0.601 | 0.540 | 0.569 | 0.48 m | +60 | 0 / 23 | 0 |
| **2 m** | 184 | 53 | 29 | 0.864 | 0.776 | 0.818 | 0.66 m | +56 | 0 / 48 | 0 |
| 4 m | 207 | 30 | 6 | 0.972 | 0.873 | 0.920 | 0.78 m | +23 | 0 / 23 | 0 |

How to read it: for 23 of the 53 misses a box exists within 4 m. This is a **possible** placement error, not a proven one: 4 m is wider than a lane, so the box may belong to the neighbour. The last two columns show how often that can be. Inside a selection, precision can also fall when the match is looser.

## 4. Scene facts

**Slice 1, from data that is already stored.** `on_highway`, `on_ramp`, `in_tunnel`, `at_intersection`, `on_roundabout`: true if the recording says only yes, false if only no, otherwise unknown. Highway and ramp come from `meta_json` (`sensor_state_loomy/reader.py`, `_MAP_KEYS`), the others from the recording table [V]. New names, because `is_roundabout` and others already exist as text yes / no / mixed.

| Question | Slice 1 | With facts per second |
|---|---|---|
| Highway | recordings that are fully highway; mixed ones are unknown | every frame |
| Approaching a roundabout | **not possible**; the command says why | yes |

**Slice 3, facts per second.** Table `frame_scene`, one row per frame: the five columns above, `roundabout_in_s`, `roundabout_ago_s`, `recording_left_s`, `scene_source`.
- Source: the stream `scene_metadata` has these fields (`project/loomy_usecases/src/loomy_usecases/ada/schema/streams/scene_metadata.py`) [V]. An optional reader method `scene_seconds(recording_key)` returns allowed fields only, never position, street or city.
- A frame takes the nearest second, at most 0.6 s away. No value, or two rows that disagree: unknown, never false.
- `roundabout_in_s`: walk forward from the frame. A true second gives the time; an unknown second or a gap above 1.5 s gives unknown; the end of the recording gives 60. So 60 means "60 s or more, or none inside this recording".
- Because of the 60, a real approach that is cut off by the end counts as "not approaching". Whenever such a column is used, the output says: `N frames are less than 10 s before the recording ends`.
- Hand test, seconds 0 to 7, roundabout at 3 and 4: `roundabout_in_s` at 0 / 1 / 2.4 / 2.6 / 5 is 3 / 2 / 0.6 / 0 / 60. If second 1 is unknown, the value at 0 is unknown.
- **Clock check first.** Recording times are documented as TAI, the stream as Unix; they may be 37 s apart [S]. Compare the ego speed of both at shifts from -40 to +40 s. If the best shift is not within 1 s, all values per second stay unknown.
- Other "in / ago" columns (ramp, tunnel, intersection) use the same function and wait until somebody asks.

## 5. The command

```
sensor_state metrics --store S [NAME ...] [--where TEXT ...] [--run NAME_OR_ID [--run NAME_OR_ID]]
    [--score X] [--distance 0.5|1|2|4] [--any-class] [--by COLUMN] [--relax]
    [--list misses|false|hits|edge] [--filters DIR] [--json]
```

- `--run` accepts the run name, the id, or the start of the id. Default: the newest match set. If one name fits several runs, the command lists them. Today only full ids work (`SS/store/manifest.py`, `read_unit`) [V].
- `--by`: `class`, `distance` (the bands of `ask`), `recording`, or any yes/no or text column of the scene.
- Automatic and manual labels (`label_kind`) are never mixed in one number: two lines if both are present.

Output for `my_lane --where "class = 'PassengerCar'"`, real demo numbers [V]:

```
31 labels in 2 recordings: found 25, missed 6, false boxes 0         2 m, score >= 0.3
recall     0.806    if unknown counted: 0.424 to 0.941    unknown lane: 99 labels, 15 false boxes
precision  1.000    if unknown counted: 0.625 to 1.000    TRY: near (fewer unknown lanes)
F1         0.893    if unknown counted: 0.505 to 0.970
found, but box outside the selection: 0   box inside, but object outside: 0   (object unknown: 1)
AP 0.5/1/2/4 m: 0.099 0.721 0.778 0.778, mean 0.594 (scores >= 0.05)
no 95 % interval: 2 recordings, 20 needed
```

- The two kinds of range are always written in words, in text, JSON and tab: `if unknown counted` and `95 % interval`. Never only a bracket.
- An empty answer says why: `0 labels: 0 of 2 recordings are highway, 0 unknown`.
- 95 % interval: bootstrap over recordings as in `SS/questions/stats.py`, from 20 recordings with a selected label or box. None for AP in version 1.

**Comparing two runs**
- Same dataset version, only frames both runs evaluated, only labels both support. Different known range limits: stop and say so.
- **Both runs are cut at the higher of the two lowest stored scores**, and the value is printed. The same model saved from 0.05 and from 0.30 otherwise gives AP 0.811 and 0.444 (toy [V]).
- Two rows for B: at the same score limit, and **at the limit where B has no more false boxes than A on all common frames, without selection**. New training often shifts the scores; at one fixed limit a better model can get a worse F1 (toy [V]). If B's stored scores do not reach that limit, the row uses the lowest one and says so.
- Error differences only on labels that both runs hit.
- Per metric: A, B, difference, and the paired interval from 20 recordings.

**Speed.** Earlier prototype: 711,000 labels, 666,000 boxes, 4 threads: 4 s for counts, 16 s with everything in Python [V]. Rules: join only the needed tables, count in SQL, fetch only score and hit flag for AP. Target 10 s at 1000 recordings [S]. If a real store is slower because of many small files, extend `compact` to runs and match sets then, not now.

## 6. In the workbench (slice 2)

A second tab "Metrics" next to the object table of the Sensor Player, no new page:
- Chips for the named filters, one text field, run A and B, distance, score, **Calculate**. Table A / B / difference, the edge line, `by`, and links "misses", "false boxes", "edge".
- A click opens the list; a row jumps to recording and frame. This exists for objects (`sensor_state_layer.js`, `seekStored`, `openElsewhere`) [V]. A false box has no `object_key`, so its row carries the box and the player draws it dashed.
- The workbench does not import the module (`modules/README.md`, rule 1). It starts `sensor_state metrics --json` through `procrun.run` (argument list, time limit), one at a time, and keeps the last 50 answers.
- Every message has a button: no match set or old rules (match), label-only part (remove it).

## 7. Agreement with the project

The project publishes AP, not P / R / F1 / FP. evil uses a 3D distance and other limits, so its numbers will not be equal.

| Test | Expected |
|---|---|
| P1 existing `tests/test_matching_parity.py` | identical |
| P2 same made-up boxes through the project's accumulation and ours, **no equal scores** | difference below 1e-9 |
| P2b equal scores, with the project's order given to our function | difference below 1e-9 |
| P3 one real run, AP per class and distance, ignore filter off, label kinds apart | difference below 0.001; state the share of equal scores |
| P4 same run, FP and FN at score > 0.3 against `bin_stats.parquet` | equal, if no box is outside the grid |

- **Equal scores:** the project puts the last one first (`DM/detection_matcher.py:530`) [V]. With scores rounded to 2 decimals this alone changes AP by up to 0.003 [V].
- **Range:** the project uses `x_max` of the configured layout (`MM/configs/model/sparse_detection_temporal/task_config.py`, `max_range`) [V], not a fixed value. Add the run limit `range_radius_m`; keep only centres with a distance below it, before matching.
- **Ignore regions:** off by default, but **on** for the lidar-only model (`MM/configs/model/sparse_detection_temporal/model.py`, `lidar_metric_configs`) [V]. The project drops those boxes; we count them as FP. Store `ignore_regions` (`off`, `drop_predictions`, unknown) with the run. If it is not `off`, the output says "not comparable with the project's AP".
- P3 needs one run with all scores saved, and no lost frames. A class without a hit gets AP 0 in both; without labels we show n/a.

## 8. Build plan

| Slice | # | Part | Files | Lines [S] |
|---|---|---|---|---|
| 1 | 1 | Contract: MODULE_INTERFACE.md, JSON schema; correct MATCHING.md on ignore regions | docs, `contract/schemas/metrics.schema.json` | 100 |
| 1 | 2 | Numbers: counts, ranges, AP, errors, equal-FP limit. Arrays only, no SQL | `SS/metrics/numbers.py` | 180 |
| 1 | 3 | Selection: lock, checks, three binds, named filters | `SS/metrics/selection.py`, `SS/metrics/filters/*.sql` | 90 |
| 1 | 4 | Views `label_v`, `box_v`, `frame_v` with the same names; scene facts per recording | `SS/metrics/views.py` | 100 |
| 1 | 5 | Rules `near05m`, `near1m`; `pred_heading_to_path_deg` (raise `MATCH_TABLES_VERSION`); default `path_score_min` = lowest stored score | `matching/rules.py`, `runs/path_facts.py`, `runs/tables.py`, `runs/match_run.py` | 40 |
| 1 | 6 | Command, run names, compare, relax, list; script | `SS/metrics/command.py`, `cli.py`, `app.py`, `commands/62_metrics.sh` | 280 |
| 2 | 7 | Workbench tab | `sensor_state_view/metrics.py`, `ext/sensor_state.py`, `sensor_state_metrics.js`, `sensor_state_metrics_logic.js` | 450 |
| 3 | 8 | Facts per second, after the clock check | `SS/facts/frame_scene.py`, `ports.py`, Loomy reader, `metrics/views.py` | 250 |
| target | 9 | `range_radius_m`, `ignore_regions`, P3 and P4 | `runs/model.py`, `runs/match_run.py`, reader | 60 |

**Order:** 1 first; then 2, 3, 4, 5 in parallel; then 6. Slice 2 can start after 1 with a stored JSON answer. 8 needs the stream; 9 needs a real run.

**For the developer**
- Reuse `ask.connect`, `stats.bounds_ratio`, `stats.draw_matrix`, `stats.interval`. For two runs open two connections and join by `frame_key` and `object_key`.
- The view `objects` joins only the main table of the frame level (`SS/store/views.py`), so `metrics/views.py` joins `frame_scene` itself. Where a value per second exists it replaces the value of the recording.
- Read the numbers from the `match` table and compute hit = pair with score >= limit. Do not use `result`, except to remove `not_supported` and `ignored`.
- The script reads the store folder from `SENSOR_STATE_STORE` in `env.local.sh` (new, documented in `env.example.sh`), and passes everything else on.
- New rules and the new column give new match set ids; old match sets stay readable.

**Tests (hand values)**
- Table of section 2 with ranges and edge line; AP 0.444; AP hidden below 20 labels; roundabout table (slice 3).
- Demo: everything 184 / 53 / 29; my-lane cars as in section 5; near 74 / 9 / 3; `--relax` table; question 3 as `ask`: 14 of 17.
- Near + far = total, also with pairs across the edge.
- Traps: `below_score` rows without label are not misses; frames never evaluated are not misses; `NOT` on unknown stays unknown; flipped trucks 2 of 29.
- Selection: `UNION`, `;`, sub-query, `count(*)`, `row_number()`, `GROUP BY`, `read_text`, wrong column and a number instead of yes/no are refused; a trailing comment is harmless; `lidar_points` hides P, F1, FP, AP; `heading_to_path_deg` and `bearing_deg` do not.
- Two runs: 14 common frames give 124 and 59 of 160; different lowest scores are cut to the higher one; shifted scores give the same F1 at equal false boxes.

**Done for slice 1:** both demo questions run with one line; "highway" on the demo answers `0 of 2 recordings are highway`.

## 9. Criticism not taken over

| Point | Reason |
|---|---|
| Remove the syntax check completely | about 10 lines stay: a sub-query would defeat the label-only rule |
| "The demo has a proven wrong-lane pair" | the label's lane is unknown there [V]; shown as its own number |
| Count edge pairs as FN + FP instead | was not asked for, and sums would no longer add up; the edge line shows them |

**Left out on purpose:** the score table of `--relax` (use `--score`), a filter from a file path (named filters do it), compact copies of runs, the combined official score, tracking metrics, an AP interval, an SQL console, a server process.

## 10. Open for the owner

| # | Question | Default |
|---|---|---|
| 1 | Can the 1v5r dataset get the `scene_metadata` stream? Without it there is no "approaching a roundabout". | ask the data team now; build slices 1 and 2 meanwhile |
| 2 | Which release score per class? | 0.3 for all until given |
| 3 | From which score should predictions be saved? The saver's default 0.3 makes AP too low. | 0.05 daily; everything for one parity run |
| 4 | Is AP hidden below 20 labels per class acceptable? | yes; one constant |

"Approaching" means 10 s; it is one number in `approaching_roundabout.sql`.

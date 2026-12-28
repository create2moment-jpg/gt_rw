# SS-3 Sensor points inside predicted boxes

Status: design, not built. Base: `GT_range_wt` (contract 1.9). `SS/` = `modules/sensor_state/src/sensor_state/`.
**Verdict: not needed to read the first result. Build it next if `nothing_near` is among the top rows of SS-4;** otherwise it changes no decision.

## Question and answer
"This box has no label. Is something there, is it in the wrong place, or is it invented?" Example (invented numbers):
```
6,900 false boxes with no label within 4 m
  something is there, no label      3,100   45 %   look at ten of them: missing labels, or poles and bushes?
  nothing there                     2,200   32 %   0-40 m: strong. Beyond 60 m: weak, only 58 % of found objects have 3 points
  cannot be said                    1,600   23 %   a sensor has no sample for this frame
```

## What is missing, and what is not
| Wanted | State |
|---|---|
| wrong place, duplicate, other class | **exists**: `why` compares with the labels when asked. No new fact |
| nearest label | not stored; two columns in `why --list` (distance, class), computed when asked |
| points inside the box | **missing**: the only real gap. `why_causes.box_points` waits for the columns `lidar_points` and `radar_points` in `box_v` |
| camera visibility of the box | **do not build.** None of the three answers needs it; `bearing_deg` gives the camera sector |

**Points mean "something solid is here", not "a car is here".** A bush or guard rail has points too. So the title "on something real without a label" becomes "something is there, no label". Only looking at examples shows a missing label.

## Where to compute it
A separate CPU command after `add-run`, on a machine that has the raw data. The night runs it as its last step.
- **Not in the build of the scene facts:** no boxes exist then, and the base is shared and read-only.
- **Not in `match`:** `match` must work without raw data and is repeated for each new range or rule. Points depend on neither.
- **Rejected:** give the boxes to the fact `object_lidar` as if they were labels. It scans all points once per box: 1.3 s per frame (220 boxes, 300,000 random points, measured), against 0.08 s with points sorted by x.

## Interface (contract + 1 minor)
```
sensor-state box-points --store S [--base B] [--run R] --data DIR --reader loomy --plugin sensor_state_loomy
                        [--workers N|auto]
```
New unit `box_facts` (folder `box_facts/<id>/manifest.json`, written last; DR-02). Id = run, dataset version, link window, margins, code version. One object per sequence: a stopped job continues. The command returns `status`, `box_facts_id` and counts.

Table `prediction_points`, one row per stored box:

| Column | Type | Unit | Meaning | Empty when |
|---|---|---|---|---|
| `prediction_key` | text | | box | never |
| `lidar_points` | int | count | points in the box + 0.1 m, without the lowest 0.15 m (ground) | no lidar sample, or frame not linked |
| `radar_points` | int | count | points in the box + 0.3 m, height not used | no radar sample, or frame not linked |
| `points_status` | text | | `ok`, `no_frame`, `no_sensor` (at least one sensor missing) | never |

Same margins as for labels (`object_lidar`, `object_radar`), read from the dataset version's manifest. A box equal to a label must get the label's number (test). 0 is a count, empty is unknown.

Errors: `RAW_DATA_MISSING` (exit 2, "run it where the data are, or take the run from there"); `DATA_DIFFERS` per sequence (content is not the one of the dataset version: left out, exit 1); a failed sequence is a problem, the others go on.

`box_v` joins the newest `box_facts` of its run and dataset version. `why` then fills three causes by itself: 3 or more points of one sensor = `real_unlabelled`; both known and both below 3 = `nothing_there`; else `unexplained`. Two texts must change: `nothing_there` says "no point inside" but means "fewer than 3".

**How strong is "nothing there"?** `why` adds per band: of the boxes that **found** an object, the share with 3 or more points. Low share = weak statement. Same table, no extra cost.

**Fits with**
- *Range, any class, rules, score:* no influence; a new match reuses the points.
- *Sensor sets:* points are evidence about the world, so all sensors as built, as for "label doubtful".
- *Results folder:* written there; the base is only read. `take-run` copies the unit, `gc` and `validate` know it.
- *SS-4:* row `nothing_near` gets three sub-rows. They are part of it and do not add a repair.

**Machine with the results folder only**
- Points were computed on the night machine: everything works.
- Not computed: "cannot be said" as today, plus a note with the command. Never "nothing there".

## Cost
Per frame about 0.25 s: reading 0.13 s (31 ms per 108,000 points, measured on sample files), counting 0.12 s for 220 boxes (measured on random points). With 56 frames per sequence (assumed): 340 sequences about 1.3 core hours, 10 to 15 min with 8 workers; 1000 sequences about 4 core hours, 30 to 45 min. A slow disk can double it. No GPU. Disk: 4 M and 12 M small rows.

## Hand-calculated tests
Box centre (20, 0, 0.8), size 4 x 2 x 1.6 m, yaw 0. Lidar limits: 2.1 m along, 1.1 m across, height 0.15 to 1.7 m.

- Lidar inside: (20,0,1), (22.05,0,1), (20,1.05,1), (20,0,1.65). Outside: (22.15,0,1), and (20,0,0.10) as ground.
- Radar inside: (22.25,0), (20,1.25). Outside: (22.35,0).

Expected: `lidar_points` 4, `radar_points` 2. Yaw 90: (20, 1.9, 1) inside, (21.9, 0, 1) outside.

| lidar, radar (no other cause fits, track of 5 frames) | Cause |
|---|---|
| 4, 0 | `real_unlabelled` |
| 0, 0 and 2, 2 | `nothing_there` |
| empty, 1 | `unexplained` |
| empty, 5 | `real_unlabelled` |

Also: a frame with an empty point cloud gives 0; a frame without a sample gives empty. Second call: `nothing_to_do`. New range, new match: the points are still joined.

## Steps
| # | Step | Files | Accept | Who |
|---|---|---|---|---|
| 1 | Counting on arrays, sorted by x | new `SS/runs/box_points.py` | table above; equals `object_lidar` / `object_radar` for boxes = labels, 200 random scenes | Copilot |
| 2 | New unit: write, continue, link by time (`runs/link.py`), `take-run`, `gc`, `validate` | `store/manifest.py`, `runs/`, new decision record | stopped job continues; base folder byte-identical; `gc` keeps it | **Claude** |
| 3 | Command, schemas, errors | `app.py`, `cli.py`, `contract/` | each error above | Copilot |
| 4 | Join into `box_v`, texts, share per band | `questions/ask.py`, `metrics/views.py`, `why*.py` | cause table; store without the unit answers as before | Copilot, review |
| 5 | Nearest label in `why --list` | `why.py` | label 3.0 m away: 3.0 and its class | Copilot |
| 6 | Night: last step, never stops the night | `overnight.py` | missing data = warning | Copilot |
| 7 | Look at ten boxes per answer and band | none | written down before any label work | Owner |

## Do not build
Camera visibility of boxes, points moved with the predicted speed, point features (signal strength, spread), an automatic "missing label" list for training. The 340 TEST sequences are never mined.

## Not verified
- Boxes are at camera time, points at lidar time: 8 to 12 ms apart in the sample (0.3 m at 30 m/s), up to the link window of 50 ms. Labels have the same shift when matched. Not corrected.
- Old radar points of a fast object lie behind it: `radar_points` alone is weak for moving traffic. Lidar decides most cases.
- Whether every TEST sequence has reference lidar. Without it "nothing there" can never be said.
- The limit 3 is a domain value of `why_config`, not measured.
- Whether the stored fingerprint of a sequence is enough for `DATA_DIFFERS` (step 2).

## Prompt for Copilot (Terra)
**Build it only if `nothing_near` is among the top rows of the error budget (SS-4).** Order: P1 (step 1), then **step 2 by Claude, no prompt**, then P3 (step 3), P4 (step 4), P5 (step 6). P2 (step 5) depends on nothing. Step 7 is the owner's. Review by Claude before merging: P1 and P4 yes, P2, P3, P5 no.

### P1: count sensor points in boxes (step 1)
```text
ROLE AND GOAL
A pure array function that counts, for all predicted boxes of one frame, the lidar and radar points inside, fast enough for 1000 sequences. It must give exactly the numbers
the scene facts give for labels. No command, no file, no store.

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.

READ FIRST (SS = modules/sensor_state/src/sensor_state/)
- docs/improvement_plans/topics/designs/SS-3_facts_for_predicted_boxes.md, SS/facts/object_lidar.py (Params, the block that counts the points of one box),
  SS/facts/object_radar.py (Params, _inside), SS/facts/_geometry.py (box_coordinates), tests/test_architecture.py (RULES: runs may import facts).

FACTS (verify)
- Lidar: a point counts when |u| <= length/2 + 0.1, |v| <= width/2 + 0.1, |z - cz| <= height/2 + 0.1 and z > cz - height/2 + 0.15 (Params.margin_m, ground_clearance_m).
- Radar: |u| <= length/2 + 0.3 and |v| <= width/2 + 0.3; no height (Params.margin_m). u, v = box_coordinates(x, y, cx, cy, yaw in radians).
- Axes: x forward, y left, z up, metres. Predicted boxes: pred_x_m, pred_y_m, pred_z_m (centre), pred_length_m, pred_width_m, pred_height_m, pred_yaw_deg (degrees).

TASK
1. New file SS/runs/box_points.py, numpy only:
       @dataclass(frozen=True) class BoxArrays: x_m, y_m, z_m, length_m, width_m, height_m, yaw_deg      # float64 (M,)
       class SortedPoints: built once per frame from x, y, z (or z None): drops points that are not finite, sorts by x
       def count_lidar(points: SortedPoints, boxes: BoxArrays, params: object_lidar.Params) -> np.ndarray      # int64 (M,)
       def count_radar(points: SortedPoints, boxes: BoxArrays, params: object_radar.Params) -> np.ndarray      # int64 (M,)
   Per box: reach = hypot(length, width)/2 + 2*margin; np.searchsorted finds the slice cx - reach <= x <= cx + reach; test |y - cy| <= reach, then the exact
   test above. A box with a value that is not finite: count 0 is wrong; raise ValueError (the caller decides).
   The margins come only from the two Params classes, no number is repeated.
2. The file knows nothing of time, frames or "no sample": empty points give 0. "Unknown" is the caller's job (step 2).

TESTS TO WRITE FIRST (tests/test_box_points.py). Box centre (20, 0, 0.8), size 4 x 2 x 1.6, yaw 0.
T1 lidar inside: (20,0,1), (22.05,0,1), (20,1.05,1), (20,0,1.65); outside: (22.15,0,1), (20,0,0.10) -> 4.
T2 radar inside: (22.25,0), (20,1.25); outside: (22.35,0) -> 2.
T3 yaw 90: lidar (20, 1.9, 1) inside, (21.9, 0, 1) outside -> 1. Yaw -90 and 270 give the same.
T4 no points -> 0 per box; no boxes -> empty int64 array; a NaN point is ignored; a NaN box raises ValueError.
T5 the same numbers as the facts: 200 random scenes (fixed seed, 30 boxes, 3000 lidar and 300 radar points): count_radar == len(object_radar._inside(...)) and count_lidar == a plain loop
   that uses the expression of object_lidar.py. Better, if it is easy: run the two facts themselves on a scene of SS/readers/synthetic.py (lidar_points, radar_points) and compare with
   lidar_points and radar_points of the labels. CHECK FIRST that the label facts use the points at the sample time without moving them; name any difference in the report.
T6 speed, as a printed number and not as an assertion: 220 boxes, 300,000 points (design: about 0.1 s).

ACCEPTANCE: pytest tests/test_box_points.py tests/test_architecture.py tests/test_facts.py pass; report T6 and the answer to CHECK FIRST.
DO NOT: no change of the fact files, no new dependency, no GPU, no parallel code, no other margins.
STOP AND ASK WHEN: a count differs from the facts; the block in object_lidar.py has a condition not listed above; a test fails twice.
```

### P2: nearest label in the list of false boxes (step 5)
```text
ROLE AND GOAL
`why --list` shows false boxes one by one. You add how far away the nearest label of any class is, and its class, so a reader sees at once "0.8 m from a truck" or "nothing within 40 m".

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.

READ FIRST (SS = modules/sensor_state/src/sensor_state/)
- docs/improvement_plans/topics/designs/SS-3_facts_for_predicted_boxes.md, SS/metrics/why.py (_row, _list, compute), SS/metrics/why_causes.py (Classified, classify_false),
  SS/metrics/views.py (label_v, box_v), SS/metrics/why_text.py, SS/contract/schemas/why.schema.json, SS/core/versions.py, docs/WHY.md of the module, tests/why_fixtures.py (label, fbox, why_run).

FACTS (verify)
- _list(c, list_id, limit) returns {"id", "kind", "total", "truncated", "rows"}; a row of a false box has prediction_key, frame_key, class, distance_m (from the car), score, why, detail.
- The connection is run.con. box_v: prediction_key, frame_key, x_m, y_m. label_v: frame_key, kind ('object' or 'ignore'), class, object_key, x_m, y_m.
- c.kind is "misses" or "false". The examples in the causes also use _row; they stay as they are.

TASK
1. SS/metrics/why.py:  def _nearest_labels(run: Run, prediction_keys: Sequence[str]) -> dict[str, tuple[float, str]]
   One statement for all keys (pass them as a VARCHAR[] parameter with unnest, as rows.py does):
       SELECT b.prediction_key, l.class, sqrt((l.x_m-b.x_m)*(l.x_m-b.x_m) + (l.y_m-b.y_m)*(l.y_m-b.y_m)) AS d
       FROM box_v b JOIN label_v l ON l.frame_key = b.frame_key AND l.kind = 'object'
       WHERE b.prediction_key IN (...) QUALIFY row_number() OVER (PARTITION BY b.prediction_key ORDER BY d, l.object_key) = 1
2. _list gets the run. For kind "false" each row gets nearest_label_m (rounded to 0.1) and nearest_label_class; both None when the frame has no label. Rows of misses do not get them.
   All labels of the frame count, any class, any distance, also labels outside the evaluation range (that is information, not a judgement).
3. Schema: both fields optional. Contract: additive, minor + 1 in SS/core/versions.py with a half sentence in the comment, and wherever the contract version is repeated
   (CHECK FIRST: grep the current number in modules/, backend/, frontend/, feature_development/). If another branch in work also raises it: STOP and ask for the number.
4. Text output and docs/WHY.md: "nearest label 0.8 m, Truck" / "no label in this frame".

TESTS TO WRITE FIRST (tests/test_why_nearest.py, built with why_fixtures)
T1 box car (30, 0), label pedestrian (33, 0) in the same frame, nothing else: nearest_label_m 3.0, class Pedestrian.
T2 labels at (33, 0) and (30, -4): 3.0. Labels at equal distance (33, 0) and (27, 0): the smaller object_key, twice the same answer.
T3 only an ignore region at (30, 1), no label: both None. A label at (30, 1) in ANOTHER frame: both None.
T4 `why --list misses`: rows without the two fields. All other parts of the answer are equal to before the change.

ACCEPTANCE: pytest tests/test_why*.py tests/test_cli.py tests/test_core_contracts.py tests/test_architecture.py pass, none edited except a place that repeats the contract version; the JSON validates.
DO NOT: no new cause, no change of a cause or limit, no stored column, no camera visibility.
STOP AND ASK WHEN: the list has more than 200 rows by default; an answer other than the new fields changes; a test fails twice.
```

### P3: the command `box-points` (step 3)
```text
ROLE AND GOAL
Put a command around the finished library step that writes the points per predicted box (unit box_facts): sensor-state box-points.

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.
- CHECK FIRST: step 2 of the design is merged: a function in SS/runs/ that computes and writes the unit, and `box_facts` in SS/store/manifest.py. Missing: STOP.
  Use ITS names and types; the ones below are the design's.

READ FIRST (SS = modules/sensor_state/src/sensor_state/)
- docs/improvement_plans/topics/designs/SS-3_facts_for_predicted_boxes.md (Interface), SS/cli.py (parser and call of `build` and `add-run`), SS/app.py (functions with @_guard, build, add_run),
  SS/core/errors.py, SS/contract/schemas/add-run.schema.json as the pattern, the decision record of step 2, tests/test_cli.py.

TASK
1. SS/cli.py: box-points --store S [--base B] [--run R] --data DIR --reader NAME [--plugin P] [--option K=V] [--workers N|auto] [--json] [--result-file F]. Reuse the helpers of `build` for
   reader, plug-ins, options and workers. Without --run: the newest run.
2. SS/app.py: @_guard("box-points") def box_points(...) -> Result with {"status": "created" | "nothing_to_do", "box_facts_id", "run_id", "dataset_version", "boxes", "with_points",
   "no_frame", "no_sensor", "recordings", "recordings_failed"}.
3. Errors: RAW_DATA_MISSING (exit 2; text: "run it where the raw data are, or take the run from there with take-run"); DATA_DIFFERS per sequence (left out, exit 1); a failed sequence is
   a problem in the result, the others go on (exit 1).
4. Schema SS/contract/schemas/box-points.schema.json; command in the capabilities; contract minor + 1 (ask for the number if another branch raises it); README of the module: one paragraph
   with one example.

TESTS TO WRITE FIRST (tests/test_box_points_command.py, synthetic reader, one frame with the box of the design)
T1 the hand example: lidar_points 4, radar_points 2, points_status ok, exit 0, the JSON validates against the schema.
T2 second call: nothing_to_do, no file changed. T3 folder does not exist: exit 2, RAW_DATA_MISSING, nothing written.
T4 one of two sequences has other content: exit 1, DATA_DIFFERS names the recording key only, the other one is stored.
T5 results folder with --base: every file of the base is byte-identical afterwards.
T6 a frame with an empty point cloud: 0; a frame without a radar sample: radar_points empty, points_status no_sensor.

ACCEPTANCE: pytest on the new file, tests/test_cli.py, tests/test_core_contracts.py, tests/test_architecture.py pass.
DO NOT: no calculation in cli.py or app.py, no change of the unit, no write into the base, no paths in the result.
STOP AND ASK WHEN: step 2 offers no way to see one of these cases; a test fails twice.
```

### P4: the causes use the points (step 4)
```text
ROLE AND GOAL
Join the stored points to the predicted boxes, so that `why` can tell "something is there, no label" from "nothing there", and say how strong that statement is per range band.

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.
- CHECK FIRST: a store with box_facts can be made here (P3 merged). Missing: STOP.

READ FIRST (SS = modules/sensor_state/src/sensor_state/)
- docs/improvement_plans/topics/designs/SS-3_facts_for_predicted_boxes.md, SS/metrics/views.py (create_views: how prediction_path is joined when present, with a note when not),
  SS/questions/ask.py (how the tables of a match set are opened), SS/metrics/why_causes.py (box_points, have_box_points, _decide_false and its texts), SS/metrics/why_config.py (Causes
  real_unlabelled, nothing_there, unexplained; box_points_min = 3), SS/metrics/why.py (the note about missing points), docs/WHY.md, tests/why_fixtures.py.

FACTS (verify)
- why_causes.box_points uses box_v.lidar_points and box_v.radar_points as soon as they exist. The decision is there already: a sensor with 3 or more points -> real_unlabelled; both known and
  both below 3 -> nothing_there; else unexplained. Do not change it.
- prediction_points: prediction_key, lidar_points, radar_points, points_status (ok, no_frame, no_sensor). It belongs to one run AND one dataset version.

TASK
1. SS/questions/ask.py: open prediction_points of the newest complete box_facts unit of the run and dataset version of the match set, else not at all. Never one of another version.
2. SS/metrics/views.py, create_views: LEFT JOIN prediction_points on prediction_key; columns lidar_points, radar_points, points_status in box_v ONLY when the table is there, so that a
   store without it answers exactly as before.
3. Texts: real_unlabelled: title "something is there, no label", explanation "points say that something solid is here, not what it is: a bush or a guard rail has points too";
   nothing_there: "fewer than 3 lidar and fewer than 3 radar points inside", not "no point inside". The number comes from the limit box_points_min. Same in docs/WHY.md. unexplained: name the
   command box-points as the way out. CHECK FIRST which frontend or backend file repeats the old titles (grep) and report it; change it only if a test there compares the texts.
4. SS/metrics/why.py: result field points_strength, a list per range band 0-20, 20-40, 40-60, 60-80, 80+ m: {band, found_boxes, with_points, share}. found_boxes = boxes that are hits at the
   score limit with known points; with_points = those with lidar or radar >= box_points_min. share None when found_boxes is 0. Absent when the store has no points. Schema: optional field;
   contract minor + 1.

TESTS TO WRITE FIRST (tests/test_why_points.py)
T1 a false box where no other cause fits, track of 5 frames: (lidar, radar) = (4, 0) real_unlabelled; (0, 0) nothing_there; (2, 2) nothing_there; (empty, 1) unexplained; (empty, 5) real_unlabelled.
T2 a duplicate with 10 points stays duplicate: the order of the causes is unchanged.
T3 store without the unit: the whole answer is equal to before the change, with the note as today apart from the new command name.
T4 strength: band 0-20: four found boxes with (5,0), (0,3), (2,2), (empty, 1): the last one is unknown and left out -> found_boxes 3, with_points 2, share 0.667.
T5 a new match set with another range: the points are still there. A unit of another dataset version is not used.

ACCEPTANCE: pytest tests/test_why*.py tests/test_metrics_views.py tests/test_architecture.py and the backend tests that read `why` pass; no expected value of an old test changed except a title.
DO NOT: no other limit, no new cause, no "missing label" list. Never "nothing there" when a sensor is unknown and the other has fewer than 3 points.
STOP AND ASK WHEN: T3 fails; points of two units would fit; a test fails twice.
```

### P5: the night counts the points last (step 6)
```text
ROLE AND GOAL
The night run calls `box-points` for each model when everything else is written. It can fail without changing how the night ended.

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.
- CHECK FIRST: `python -m sensor_state box-points --help` works. Missing: STOP.

READ FIRST
- docs/improvement_plans/topics/designs/SS-3_facts_for_predicted_boxes.md, tools/sensor_state/overnight.py (n.ss, why_step, report_step and where they are called; how the scene facts are built: reader,
  data folder, plug-in, workers), tests/night/test_overnight_why.py, tests/night/test_overnight_report.py.

TASK
1. overnight.py: BOX_POINTS_BUDGET_S = 3600 and  def box_points_step(n: Night, models) -> None . For each model with a run_id: n.status("box points"), n.ss(f"box_points_{name}", ["box-points", "--store", ...,
   "--run", run_id, reader, data and plug-in as for the scene facts, "--workers", as there], timeout_s=BOX_POINTS_BUDGET_S). The whole model in try / except Exception, as in report_step.
2. Order: the points must exist BEFORE why_step and report_step, so that both use them, and AFTER the summary is written. CHECK FIRST the order of the last steps and say in the report what you chose.
3. Log: "N boxes, M with 3 or more points" is not known here: log only the counts of the result. No raw data: a warning with the command to run later. Time out: a warning; the next start continues.
4. Off when the store of the night has no raw data configured. docs/runbooks/OVERNIGHT_A6000.md: three lines (what, how long: 10 to 15 min for 340 sequences with 8 workers, estimate; how to repeat).

TESTS TO WRITE FIRST (tests/night/test_overnight_box_points.py, with a fake n.ss as in the why and report tests)
T1 one call per model with a run_id, none for a model without. T2 n.ss raises, or returns exit 2: the night's result and exit code are unchanged, one warning.
T3 the step is called before why_step. T4 no raw data folder: no call, one line in the log.

ACCEPTANCE: pytest tests/night/test_overnight_box_points.py test_overnight_why.py test_overnight_report.py pass, the old ones unchanged.
DO NOT: no GPU, no change of other steps or of their time limits, no retry loop.
STOP AND ASK WHEN: the night does not know the raw data folder; a night test fails twice.
```

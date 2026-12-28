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

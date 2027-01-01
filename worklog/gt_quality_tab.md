# GT quality tab (W65)

Owner, 2027-01-01: "having the GT quality tab (where we do quality of ground truth data, checking the lidar timing consistency and track consistency and other issues that you reported earlier). Add it to the backlog and implement as next feature."

**Step that gets better:** today a doubt about a label (a parked car beside its box in a turn, a track that jumps) is a photo and a guess. With the tab the owner sees how often it happens, in which sequences, opens the worst one with a click, and decides: label team, filter for the training, or not a problem.

## What exists, and is reused
| Piece | Use here |
|---|---|
| Scene facts in the results store: every label with track, class, size, heading, world position, speed, lidar points, lidar time offset per frame | all label checks run on them in seconds, without the sensor data and without a model |
| `metrics/turning.py` (`fit`, `by_recording`) | the time of labels against our own position, and of lidar points against labels |
| `tools/dataset_checks` (DC-1 lidar point time, DC-5 counts), runner with try / run / continue / report.json, form in Run Control | the checks over the training data; the tab starts them and shows the report |
| Scorecard card "Error while we turn" | linked; it needs models |
| Insights > Label review | works on captures of a few sequences only; stays, not extended |

## Design
**Two blocks, because they are two data sets with two costs.**

1. **Sequences with scene facts** (the test data of the nights): one button *Check*, seconds, CPU only, nothing written. New module command `sensor_state gt-quality --store ... [--label-kind]`, contract `gt_quality.schema.json`.
2. **Training data** (TRAIN / VAL, original files, hours): one row per dataset check with state, verdict, date, *Try* / *Run* (opens the filled form), and the lines of the report.

Below: **Doubts without a check**, from CONCERNS.md, one line each with a link. Nothing is ever shown as "fine" that was not measured.

### Checks on the scene facts
A rule that fires is a **suspicion**. Limits come from physics and are those of DC-4; they are never tuned on the data. Manual and automatic labels apart.

| Group | Rule | Fires when | Concern |
|---|---|---|---|
| Time | `lidar_offset` | lidar sample more than 30 ms from the frame time (per frame) | D19 |
| | `frame_gap` | step between labelled frames more than 1.5 times the median of the recording (per step) | D12 |
| | `label_time` | labels of parked vehicles turn against our own position with the turn rate: `turning.fit` of (direction of the label minus direction of the usual place of the track, both in the car frame) | D15, D19 |
| Track | `jump` | place differs from the line between the neighbour frames by more than 0.5 x 10 m/s2 x dt2 | D5 |
| | `turn_around` | heading changes by more than 120 degrees between neighbour frames | D5 |
| | `class_change` | class differs from the class most frames of the track have | D5 |
| | `size_change` | length differs from the median of the track by more than 0.5 m and 10 % | D5 |
| | `broken` | a track ends and another of the same class starts in the next 1 or 2 frames within 2 m of where the first would be (constant speed), away from the edge of the labelled area | D5 |
| | `hole` | a track is missing in frames between its first and last | D5 |
| Box | `double` | two boxes of a frame, centres closer than 0.5 m (pair once) | D5 |
| | `empty` | within 50 m, no lidar point inside, in a frame that has lidar | D6 |
| | `drift` | a parked object (all of its track stands) lies more than 1 m from its usual place | D15 |

**Frame fault:** when `jump` fires for at least half of the tracks of a frame (and at least 3), it counts as one frame fault and not as single ones: then pose or time is wrong, not the labels.

Answer per rule: checked, fired, share, by distance band, recordings with at least one, and the worst 20 cases `{recording, frame index, track, what: number with unit}` spread over recordings (at most 2 per recording). Every case opens the player at that frame.

### New dataset checks (original files, TRAIN)
- **DC-4 label quality** (`label_quality.py`): the same rules on the training labels. One core `sensor_state/metrics/label_rules.py` on plain arrays; two thin sources (store, reader). So both blocks can never disagree about a rule.
- **DC-6 lidar against parked labels in turns** (`lidar_turn.py`): for parked vehicles within 5 to 50 m: by which angle around our car must the points turn so that most of them lie in the box? That angle against the turn rate, `turning.fit`, gives the time of the lidar against the labels in ms. This is the owner's observation (points inside the box of the model, beside the label, only in turns) as a number, without a model. Parked vehicles only, so DC-1 (moving objects) is a second, independent measurement.

### The page
Header line in words ("3 findings, 2 checks open"). A table per group: rule in plain words, share, by distance, sequences, *Show cases*. A click on a rule opens its cases under it; a case opens the player at its frame. Empty, running, refused and partial states say what to do. Calm look: no colour for pass / fail, because the owner has set no limit; only `label_time` and the dataset checks have a verdict of their own.

## Steps
1. Core `label_rules.py` + tests on made-up tracks (those listed in DC-4).
2. Command `gt-quality`, schema, backend route `POST metrics/gt_quality` (same runner and cache as the other answers).
3. Tab `gt_quality` (section Data), block 1, player links.
4. DC-4 and DC-6 in `tools/dataset_checks`, in the form of Run Control; block 2 reads the reports of started runs.
5. Docs (`features/gt_quality.md`, DC pages, CONCERNS), review, push.

Not in this version: filters for training lists (FP-23), correcting labels, checks that need training job logs (D10, D11, D14), test against training (D2).

## Review of the plan (accepted: "build with changes")
- Cut: rule `drift` (says the same as `label_time`), the fixed 30 ms limit of the lidar (now metres at 25 m: turn rate x offset).
- Added: who is late (table on the page), labels "fixed" in the world cannot be measured, cars beside each other, the state "too few" with the count that is needed.
- The page calculates when it opens; no button *Check*.
- DC-6 on real points: the first filters kept 1 of 33 vehicles (search range too short, neighbour test refused cars parked in a row). Changed to the real sweep of the box: 28 of 55 kept; the others leave too much play in the box (0.7 m and more) or show too little of it.
- Open doubt, no check: labels calculated between two hand-made frames.

## State
| Step | State | Evidence |
|---|---|---|
| Rules, label time, command | done | module tests passed; +50 and -30 ms found within 3 ms; 340 made-up recordings in 3.5 s |
| DC-4, DC-6 | done | tests passed; +-50 ms found within 6 ms; both ran on the 2 local recordings (no turns there) |
| Tab, backend | done | 63 browser tests, page looked at with the local sample |
| The 340 sequences, the training data, real turns | **open** | only on the A6000 |

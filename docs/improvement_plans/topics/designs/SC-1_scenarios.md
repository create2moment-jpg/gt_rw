# SC-1: Scenarios, how well does a model follow an object?

Status: **built 2027-01-02, reviewed (8 findings, all repaired), checked on made-up data only; real data open.** Module contract 1.19 (DQ-4 moves to 1.20).

**Measured on the development PC, made-up data:** 1 million labels, 500 recordings, 4 models, 6 bands, with cases: 102 s and 1.6 GB (target under 120 s and 2 GB). One model without bands: 24 s, 1.3 GB. The page waits five times the time limit of the metrics, 10 minutes by default.
**Checked against known faults** (60 made-up drives with turns and oncoming cars): a heading 500 ms late was measured as 481 ms, slow objects that one model never finds as 0.0 % found, its oncoming cars beyond 50 m as lost.
**Different from the plan:** nothing is calculated before *Show* is pressed; *Never seen* stands beside *Lost for 2 frames or more*, *Found after* is under *Details*; a value from under 20 recordings is grey with "few boxes".

## Why
Owner, 2027-01-02: "evaluate the performance of the model in certain scenarios: is it tracking the trajectory of the oncoming vehicle properly, how do different models perform when ego rotates at a speed or b speed,
how does it work when target is going between 5-10 speed. Our sensor state should be capable of it, but are there any missing links?"

**Step it makes better:** choosing a model for a driving situation, and seeing *how* it fails there, without writing SQL.

## A tracker runs after the model
Owner, 2027-01-02: "there is always a tracker on top of our outputs, so detection quality is the most critical part." So the first question is **what the tracker gets in every frame**, not whether the
model keeps its own numbers.

| The tracker can repair | The tracker cannot repair |
|---|---|
| one missed frame | several misses in a row, an object found late |
| a false box in one frame | a false box that stays at its place: it becomes a track |
| noise around the right place | a box that is always off to one side or late |
| a changed number of the model | a wrong speed that moves the track away; two boxes on one object |

**Offline the tracker takes no dynamic attributes of the model** (owner, 2027-01-02): it makes the speed from the places. So noise of the place becomes noise of the speed: 0.3 m per box is about
0.9 m/s between two frames 0.47 s apart (calculated). The speed of the model is shown last and closed; whether the tracker in the car uses it is open.

Order of the groups: **Found, Steady, Place, Heading**, then *Speed of the model* (group Motion), closed. The model's own track number is one line in the details.

## What the sensor state can do and where the links are missing
| Needed | State |
|---|---|
| our speed, turn rate and acceleration; target speed, turn rate, direction, lane estimate, distance, road type | there, `label_v` |
| found, precision, position / speed / heading error for a condition, up to four models | there, as SQL in *Weak spots & queries* |
| **G1** one object over time: holes, found late, never found | **missing** for evaluated runs (the capture pages have it for captures) |
| **G2** error along and across the way the object drives | **missing**: only car axes x, y |
| **G3** heading and position that lag while the target or our car turns | **missing** (the Scorecard has it for parked vehicles and our turning) |
| **G4** how fast the target comes closer | **missing**, follows from speed and place |
| **G5** bands of turn rate or speed side by side for up to four models | **missing**: the weak spot finder has bands for two |
| **G6** false boxes that stay at their place | **missing** |
| **G7** the path of label and models in one picture | the label path exists (`label_path_view.js`), the models are **missing** |

All of them follow from what is stored. **Nothing is added to the stored facts: no new build, no new night.**

## Definitions
- **Ground:** frames all models evaluated, labels all support (`find_ground`). Labels in ignore areas or outside the range are *not judged*, never missed.
- **Scenario:** a judged label in a frame that fulfils the condition (`--where`, the safety rules of `selection.py`). **Band:** the split value of that label; unknown values are counted apart.
- **Found:** hit of the main rule (right class, 2 m), as in the Scorecard. **Seen:** hit in `far4m` (right class, 4 m) **or** in `any_class` (2 m). Everything about place, heading and time uses *seen*.
  A run without these rules is refused with the command that matches it again.
- **Episode:** part of one track (`track_key`) that fulfils the condition, holes of the condition up to 1.5 s bridged; its band is that of its median split value. Fewer than 3 judged frames: too short, counted and said.
- **Score limit:** each model its own (`limit_spec`), or `--at equal`: the limit at which it has as many false boxes as the first model on the whole ground (`equal_false_boxes_limit`).
- **Direction of travel:** label `vx_m_s, vy_m_s` (over ground, car axes), from 1 m/s. *Along* positive: the box is ahead. *Across* positive: left of the travel.
- **Side of the turn:** target turn rate minus our turn rate, as the heading error is in car axes; only from 3 deg/s.

## Measures, per band and model
| Group | Key | Definition |
|---|---|---|
| Found | `found` | share of labels found |
| | `wrong_class` | share seen within 2 m, but only with another class |
| | `not_seen` | share not seen at all |
| Steady | `every_frame`, `with_holes`, `never` | episodes, three outcomes that exclude each other and sum to 1: seen in every judged frame, seen with misses (also before the first find), never seen |
| | `long_hole` | episodes with 2 or more misses in a row after the first find, holes up to the end included; a frame that is not judged neither extends nor ends a hole |
| | `misses_after_first` | misses per 100 judged frames after the first find |
| | `not_again` | episodes that are lost after a find and not seen again, 2 or more judged frames up to the end |
| | `box_below_limit` | of the missed frames after the first find: share with a box under the score limit. That part is repaired by the limit, not by training |
| | `delay_s` | median time from the first judged label of the episode to the first find, of the episodes that were found |
| Place | `position_m` | median distance box to label over **all** labels; not seen counts as "over 4 m", so a model cannot win by losing the hard ones. More than half not seen: the value is "over 4" |
| | `along_m`, `across_m` | signed medians of the seen ones: the offset, which a tracker cannot repair |
| | `spread_m` | median distance from that offset: the noise, which it can |
| Motion | `speed_m_s` | median absolute difference of the speed vector; `speed_bias_m_s`: signed median along the travel, `speed_across_m_s`: across it (right speed, wrong direction) |
| Heading | `heading_deg` | median absolute error modulo half a turn; `turned_around`: share over 90 deg |
| | `behind_turn_deg` | median of error x side of the turn. Negative: the box is behind the turn |

**For the whole scenario only**, as they need the spread of a whole range: `late_turn_ms` (slope of the heading error over the relative turn rate) and `late_motion_ms` (slope of *along* over target speed beside an offset and our speed),
both through `turning.fit`, positive = late, with its rule of 20 recordings. The link offset of a frame is taken off the place first.

**False boxes, always shown, whatever the condition** (otherwise the model with more boxes wins every row): per 100 frames of the ground, and how many **stay**: chains of false boxes over at least 3 labelled frames, per
100 frames, counted as chains and not as boxes, because the tracker opens one track either way (reuse `missing_labels.chains`; a box without speed counts as standing). `staying_length_s`: their median length.
`staying_shared`: the share another chosen model has too. Those are suspicious labels rather than model faults: an object without a label looks exactly like this. A condition on our car or the scene alone gives the same for its frames.

**Intervals:** 95 %, 2000 draws of recordings, the same draws for every model, so the difference to the first has one. Medians from histograms per recording (1 cm, 0.1 deg, 0.05 m/s; clipped, test against the exact median).
Below 20 recordings or 50 labels: value with `few`, no interval. "95 %, not corrected for the number of models or cells." No winner, no traffic light.

## Command and answer (contract 1.19)
`scenarios --run A [--run ...up to 4] [--where SQL ...] --split NAME [--edges 0,5,10] [--label-kind K] [--at own|equal] [--case-run N [--case-band N]] --json`. Units of `--edges`: those of the split (m, m/s, deg/s).

Splits: `none`, `distance`, `target_speed`, `closing_speed` (`-((vx - our speed) x + vy y) / distance`; positive = comes closer), `target_turn` and `our_turn` (absolute), `our_speed`. Without `--edges`: edges of `weakspots_config.BANDS` where there are some.

```json
{"schema_version": "1", "kind": "scenarios",
 "runs": [{"index": 0, "run_name": "a", "run_id": "..", "match_set_id": "..", "dataset_version": "..", "score_limit": {"default": 0.3, "by_class": {}}, "link_offset_ms": 0.0}],
 "label_kind": "manual", "label_kinds": ["manual", "auto"], "where": ["direction = 'oncoming'"], "split": {"name": "distance", "unit": "m", "edges": [0, 20, 40, null]}, "at": "own",
 "ground": {"recordings": 84, "frames": 5000, "labels": 90000},
 "scenario": {"recordings": 60, "labels": 3120, "tracks": 410, "episodes": 395, "short_episodes": 30, "split_unknown": 0},
 "false_boxes": [{"run": 0, "per_100_frames": M, "staying_per_100_frames": M, "staying_length_s": 1.9, "staying_shared": 0.4, "scenario_per_100_frames": null}],
 "whole": {"from": null, "to": null, "labels": 3120, "recordings": 60, "episodes": 365, "few": false, "models": [{"run": 0, "measures": {"found": M}}]},
 "bands": [{"from": 0, "to": 20, "labels": 900, "recordings": 55, "episodes": 120, "few": false, "models": [{"run": 0, "measures": {"found": M}}]}],
 "late": [{"run": 0, "turn": {"ms": 80.0, "interval": [60, 100], "recordings": 40, "turning_recordings": 25}, "motion": {"ms": null, "interval": null, "recordings": 9, "turning_recordings": 0}}],
 "messages": [{"level": "note", "text": ".."}],
 "cases": null}
```
`M` = `{"value": 0.91, "n": 900, "interval": [0.88, 0.94], "diff": -0.02, "diff_interval": [-0.04, 0.0], "over": false}`; `value`, intervals and differences may be null; `over` true: the median lies beyond 4 m. The first model has no `diff`.

`cases` (with `--case-run`): up to 20 episodes, at most two per recording, worst first (longest hole, then the largest median distance):
`{"run": 0, "band": 1, "episodes": [{"recording_key": "..", "track_key": "..", "object_key": "..", "class": "..", "frame_index": 12, "missed": 3, "judged": 8, "longest_hole": 3, "position_m": 1.2,
"path": {"label": [[t, x, y, yaw]], "models": [{"run": 0, "points": [[t, x, y, yaw] or null]}]}}]}`. Metres from the first label of the episode, its first heading points up (+y); `t` in s. So no real position leaves the command.
`frame_index`, `object_key`: where the longest hole starts, else the largest error.

## Page "Scenarios" (Results, daily)
1. **Situation:** *Oncoming* (`direction = 'oncoming'`: moving, not parked cars that face us), *We turn*, *Slow target* (5 to 10 km/h), *Own*. A situation fills the fields below; changing a field makes it *Own*.
2. **Fields:** who (four classes), direction, target speed, distance, our turn rate, our speed, target turn rate (each from-to), split by. Speeds in km/h. One closed line *More*: a condition in SQL.
3. **Models:** one to four, the colours of the player.
4. **Answer:** how much was counted; false boxes per model; the groups Found / Steady / Place / Heading, and *Speed of the model* last and quiet, with "Not used by the offline tracker"; one line chart over the bands; the table (rows bands, columns models, difference to the first below the value).
5. **Click a value:** its cases, with the path from above (extends `label_path_view.js`), and *Open in the player*.

## Limits that the page says
- **Compare models within a band, not bands with each other:** much turning also means junctions, low speed and crossing traffic.
- Labels are about 0.5 s apart and their speed covers about 1 s: a sudden turn or stop is smoothed. The tracker in the car sees more frames; a hole of two frames here is about one second.
- Our turn rate is that of the frame, not that of the seconds the model remembers.
- Everything is measured against the label. When all models share a lag, look at the labels first. Lane and direction are estimates from the path we drove. Bending vehicles: the heading says little.

## Checks
- Hand-made tracks with known answers: a box 1 m behind; a box late by 0.2 s on the object's motion; a turn followed 0.3 s late, left and right, by the target and by our car; a hole; found late; never found; a speed 20 % too low; a staying
  and a jumping false box; a bridged hole; a link offset.
- Order of the models changes no value. `found` equals `metrics` for the same condition and ground. Two equal models: differences 0. Mirrored world: along same, across mirrored, late same.
- **1M labels, four models:** time and memory measured. Joined in the database on a dense number, no key text in Python; one model at a time; 
  target under 120 s and 2 GB. Page at 1280 px and narrow, light and dark, keyboard.

## Later
Target brakes or speeds up; position in one second; moves into our lane; long vehicles; two boxes on one object (today: *Why* in Weak spots); number of the model changed; "turned X deg in the last 2 s";
a **fixed list of scenarios as a check before a model is taken over** (after real results show sensible limits).

## Open questions to the owner
Which score limit feeds the tracker? Does the tracker in the car use the speed of the model (offline: no)?

## Rejected
New stored facts (every store would have to be built again); HOTA / MOTA (one number hides the fault); labels smoothed over the track as truth; lag as a median of `along / speed` (wrong as soon as our own car moves, and a fixed offset reads as time);
"first found at X m" (depends on where the track starts).

## Steps
Module: `metrics/trajectory.py` (pure numpy), `metrics/scenarios.py`, command, schema, text. Workbench: route `metrics/scenarios`, cache, page, guide. Then together: real server, size, review, push.

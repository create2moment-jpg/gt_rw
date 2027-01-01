# Ignore regions in the matching

Status: **built differently on 2027-01-01** (DR-48 in `modules/sensor_state/docs/DECISIONS.md`): the owner decided that ignore areas count nowhere, in every number. We use the rule this design rejected (pair first, then leave out), because our numbers need not copy the project's. The project's own rule is used only by `commands/67_compare_ap.sh`. The text below is the older design, kept for its facts.

Old status: design, not built. Base: `GT_range_wt` (contract 1.9). `SS/` = `modules/sensor_state/src/sensor_state/`.
**Verdict: do not build before the first real result, unless the night's own config says `true`** (check below). The row `ignore` of SS-4 shows the size of the effect without it.

## Question and answer
"Are our false boxes the same as the project's?" Example (invented numbers):
```
night: judged like its config: boxes in ignore regions left out. 812 boxes in 1,940 regions count nowhere.
Precision 0.584 (0.571 when they count as false).
```

## Facts found
| Question | Answer |
|---|---|
| Are ignore regions in the store? | **Yes, already.** The Loomy reader returns them (`reader.py:375`), table `object` keeps them as `kind = 'ignore'`. Local sample: 11 of 248 boxes, mostly the size of one car |
| Rebuild, append, GPU? | **None.** No new reader fact. Only a new `match` on the CPU |
| Do they reach the matcher? | Yes (`match_run.py:322-327`). `greedy_center_bev` skips them |
| The project's rule | `detection_metric.py:505-525, 603`: a box whose **centre** lies strictly inside the rotated region (ground plane, no height, no margin) is removed, whatever its class or score, **before** the matching. Labels stay (`filter_ground_truth_in_ignore_regions` is false in every config I saw) |
| Which config? | Default: detection `false`, tracking `true`. Lidar-only config (`sparse_detection_temporal/model.py:422`) and one saved long-range release config: detection `true` |

**Check first:** in the rehearsal's `composed_config.yaml`, the value under `detection_kpis`. The value under `tracking` is another one; do not mix them up.

A side effect belongs to the rule: a good box on a real label inside a region is removed too, so that label becomes a miss. The project's code says itself that this is not ideal. To reproduce its number we copy it.

## Design
A second matcher, `greedy_center_bev_drop_ignore`, version 1:
1. `absorbed` = boxes with the centre strictly inside any region.
2. The other boxes go to `greedy_center_bev`, unchanged.

The old matcher keeps its name, version and match set ids. The new name is part of the match set id, so both results lie side by side.

**Rejected:** match first, then forgive only free boxes in regions. This is the better rule (COCO style), but it is not the project's number. The row `ignore` of SS-4 shows exactly this.

### Two faults to fix in the same change (invisible today, because nothing is ever absorbed)
- `classify.classify_predictions` gives an absorbed box **under** the score limit the result `below_score`. AP and a lower `--score` would count it as false again. It must be `ignored` at every score.
- `BOXES_OUTSIDE` (`questions/eval_range.py:19`) holds only `outside_range`. "Why missed" and weak spots would still explain a miss with an ignored box. Add `ignored`.

### Who chooses the rule
The run, in the same way as its range (DR-45). One new option, not avoidable: "Match again" must not fall back to the old rule silently.
```
sensor-state add-run ... --ignore-regions off|drop_predictions
sensor-state match --run R [--ignore-regions off|drop_predictions]      (sets it for the run, then matches)
```
- New run: field `ignore_regions` in the manifest, beside `evaluation_range`, not part of the run id (`metrics/engine.py:163` reads this name already). Existing run: one catalog entry of kind `ignorerule`; it wins. `take-run` copies it.
- The night reads `detection_kpis.filter_predictions_in_ignore_regions` from `composed_config.yaml`, beside the range.
- Not known: old rule, and a note says "not known". Never a guess.
- `--matcher` given by hand together with this option: exit 2.

### Interface (contract + 1 minor)
| Where | Field | Content |
|---|---|---|
| match set manifest | `matcher` | name and version (exists) |
| table `match` | `result = 'ignored'` | exists; now used. No new column, table version stays 2 |
| `metrics`, `why`, `weakspots`, per run | `ignore_regions` | {`state`: known, unknown, match_again; `rule`; `source`; `boxes_ignored`; `regions`} (counts) |

Errors: `UNKNOWN_IGNORE_RULE` (exit 2). Two runs with different matchers: exit 2, `RULES_DIFFER`, no numbers, and the command that helps: `match --to-compare ID --ignore-regions off`. Today `store.eval_range.comparable` does not look at the matcher when the ranges are equal.

**Fits with**
- *Range:* a box outside the range stays `outside_range`, also in a region. Regions have no range of their own.
- *Any class:* same boxes leave; regions have no class.
- *Sensor sets:* no influence. *SS-4:* with the new matcher the row `ignore` is 0 by construction; show "already in the rule".
- *Results folder:* the new match set and entry go there; the base is only read. *Results only, no raw data:* works.

## Cost
Boxes per region test: a few comparisons per frame. Matching as today: 100 synthetic sequences with 896,000 boxes took 56 s with 2 workers (README). Scaled: about 5 min for 340, 15 min for 1000 sequences (estimate). Disk: one more match set.

## Hand-calculated tests
Region centre (30,0), 4 x 2 m, yaw 0. Rule 2 m, same class, limit 0.30.

| Box | Score | Result |
|---|---|---|
| (31.9, 0) | 0.8 | `ignored` |
| (32.0, 0), on the edge, **class truck** | 0.7 | `false` (strict) |
| (30, 0.99) | 0.2 | `ignored`, not `below_score` |
| (31, 0.4), on a car label at (31, 0.5) | 0.9 | `ignored`; the label is a `miss` |

All boxes are cars except the one on the edge.

- Old matcher: hit 1, miss 0, false 2; the 0.2 box is `below_score`. New: hit 0, miss 1, false 1.
- *Corrected 2026-12-28:* with a **car** on the edge the new result is hit 1, miss 0, false 0. That box is 1.12 m from the label, and once the better box is taken out it gets the label. This is right and is its own test.
- Same region with yaw 90: (30, 1.9) inside, (31.5, 0) outside.
- No region in the frame: identical pairs to the old matcher (5000 random frames).
- Two regions over one box: counted once. Box (99, 0) in a region, range 90 m: `outside_range`.
- Old matcher on an old store: same match set id as before the change.

## Steps
| # | Step | Files | Accept | Who |
|---|---|---|---|---|
| 1 | Matcher | new `SS/matching/greedy_center_bev_drop_ignore.py`, `registry.py` | `check_matcher` passes; table above | Copilot, review |
| 2 | The two faults | `classify.py`, `questions/eval_range.py` | `ignored` at every score; all old tests unchanged | **Claude** |
| 3 | Parity with the project's own functions, read from the reference like `test_matching_parity.py` | tests only | same boxes on 5000 random frames | Copilot |
| 4 | Choice by run, entry, comparison refused | `runs/`, `store/`, `app.py`, `cli.py`, schemas, new decision record | old ids stay; `RULES_DIFFER` | **Claude** |
| 5 | Night reads the setting | `tools/sensor_state/eval_range.py`, `overnight.py` | detection `false` + tracking `true` gives `off` | Copilot |

Steps 1 to 3 alone are already usable by hand: `match --matcher greedy_center_bev_drop_ignore`.

## Do not build
A margin around regions, the wider training rule, dropping labels in regions, a switch per class, changing the default.

## Not verified
- The project's regions can be more than the stored ones. It also treats as ignore: labels outside `fusion_bev_layout`, labels no filter camera sees, areas from `supervision_bev_layouts`. In the configs I saw these are off (null or empty). The night must say "not the same" when one is set.
- The loader skips regions whose centre is outside its grid; we keep them. Only boxes at the grid edge can differ.
- How many regions the 340 sequences have.

## Prompt for Copilot (Terra)
**Do not build before the first real result, unless the night's own config says `true`** for `detection_kpis.filter_predictions_in_ignore_regions` (check: card C6, or `composed_config.yaml` of the rehearsal). P1 = steps 1 and 3 (one change), P2 = step 5. **Steps 2 and 4 are done by Claude, no prompt.** P2 can start only when step 4 is merged. Review by Claude before merging: P1 yes, P2 no.

### P1: the matcher and its parity test (steps 1 and 3)
```text
ROLE AND GOAL
You add a second matcher to the module sensor_state that first takes out predicted boxes whose centre lies in an ignore region, then matches the rest as today.
It reproduces the project's evaluation when its filter is on. The old matcher stays the default and unchanged.

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.

READ FIRST (SS = modules/sensor_state/src/sensor_state/)
- docs/improvement_plans/topics/designs/SS-10_ignore_aware_matching.md, SS/matching/port.py (Boxes, MatchRule, Pairs), SS/matching/greedy_center_bev.py,
  SS/matching/registry.py, SS/matching/contract.py, modules/sensor_state/tests/matcher_contract.py, test_matching.py, test_matching_parity.py, test_architecture.py.
- Reference: .../sparse_detection/metrics/detection_metric.py (DetectionMetric._centers_in_ignore_regions, _filter_prediction_in_ignore_regions; _match_boxes is
  already used by the parity test), xtorch/src/xtorch/nn/heads/object_detection/box3d.py (positions_in_rotated_boxes_xy, class GtNormSlices).

FACTS (verify)
- A matcher has name, version and match(labels: Boxes, predictions: Boxes, rule: MatchRule) -> Pairs(label_row, prediction_row, distance_m, absorbed). Boxes are numpy
  columns of ONE frame: x_m, y_m, length_m, width_m, yaw_deg, class_id, score, ignore (bool), row. labels.ignore marks the ignore regions. Answers are `row`
  values, never positions. absorbed = rows of predictions taken out (int64).
- greedy_center_bev skips the regions and leaves absorbed empty. registry.available() returns {_GREEDY.name: _GREEDY, **_EXTRA}.
- The layer "matching" may import only core and matching, and no file access (test_architecture.py).
- The project's rule: centre strictly inside the rotated rectangle on the ground, no height, no margin, for every class and score.

TASK
1. New file SS/matching/greedy_center_bev_drop_ignore.py: NAME = "greedy_center_bev_drop_ignore", VERSION = "1", docstring with rule and origin.
       def in_regions(x_m, y_m, regions: Boxes) -> np.ndarray      # (M,) bool
           yaw = radians(regions.yaw_deg); dx = x_m[:, None] - regions.x_m[None]; dy likewise                       # (M, R)
           u = cos(yaw)*dx + sin(yaw)*dy;  v = -sin(yaw)*dx + cos(yaw)*dy
           return ((abs(u) < regions.length_m / 2) & (abs(v) < regions.width_m / 2)).any(axis=1)                     # strict; NaN is outside
       class GreedyCenterBevDropIgnore: match(...):
           regions = labels.take(np.flatnonzero(labels.ignore)); if there is none or no prediction: return the old matcher's answer
           gone = in_regions(...);  pairs = GREEDY.match(labels, predictions.take(np.flatnonzero(~gone)), rule)
           return Pairs(pairs.label_row, pairs.prediction_row, pairs.distance_m, predictions.row[gone] as int64)
   MATCHER = GreedyCenterBevDropIgnore(). Do not copy the matching loop.
2. SS/matching/registry.py: available() also returns the new matcher. The default (SS/runs/commands.py, DEFAULT_MATCHER) stays.
3. modules/sensor_state/tests/test_matching_drop_ignore.py: tests below. matcher_contract.py: run every contract case for the new matcher too.
4. modules/sensor_state/tests/test_matching_parity_ignore.py: like test_matching_parity.py. It reads the SOURCE of positions_in_rotated_boxes_xy and class GtNormSlices from the
   file named in the variable SENSOR_STATE_PROJECT_BOX_SOURCE with ast; nothing of the project is copied. It needs torch: pytest.importorskip("torch").
   Region in the project's format, 16 values: x, y, z, log length, log width, log height, sin yaw, cos yaw, then zeros; dtype float64.
   5000 random frames (fixed seed): 0 to 4 regions of 1 to 12 m, any yaw, 0 to 40 predictions in 40 x 12 m. in_regions == the project's mask (any over the regions)
   in every frame; at least 500 frames have a box inside. With the file of _match_boxes also given: the project's filter, then its matching, gives the same pairs.
5. README of the module: one line, `match --matcher greedy_center_bev_drop_ignore`, with "boxes in ignore regions leave before the matching; labels stay".

TESTS TO WRITE FIRST. Class 0 = car, 1 = truck. Region (30, 0), 4 x 2 m, yaw 0. Label car (31, 0.5). Rule 2 m, same class. Rows as listed.
  row 0 car (31.9, 0) 0.8 | row 1 truck (32.0, 0) 0.7 | row 2 car (30, 0.99) 0.2 | row 3 car (31, 0.4) 0.9
T1 new matcher: absorbed {0, 2, 3}, no pair. Old matcher: pair (label, row 3), absorbed empty.
T2 row 1 is a car: new matcher: absorbed {0, 2, 3}, pair (label, row 1), distance 1.1180.
T3 the region turned by 90 degrees: (30, 1.9) inside, (31.5, 0) outside.
T4 no region: 5000 random frames: pairs, distances and absorbed equal the old matcher.
T5 two regions over one box: it is in absorbed once. A region never becomes the label of a pair. row values that are not 0..n-1 (for example 7, 3, 11): the answer has these values.
T6 a box with x = NaN is not absorbed and raises nothing.
T7 the match set id of the old matcher on a small store is the same before and after the change (find how test_matching.py or test_runs.py builds one).

ACCEPTANCE
- pytest modules/sensor_state/tests/test_matching*.py matcher_contract.py test_architecture.py: all pass, none edited except the added line in matcher_contract.py.
- The parity test ran, not skipped, on this machine with both variables set: paste the summary line without paths.
- Say in the report: until step 2 (Claude) is merged, an absorbed box UNDER the score limit is stored as below_score; do not quote AP with this matcher before.

DO NOT
- No edit of greedy_center_bev.py, classify.py or questions/eval_range.py. No margin, no class rule, no removal of labels, no new default.

STOP AND ASK WHEN
- a contract case fails for the new matcher; the parity test finds one different box; T7 fails; a test fails twice.
```

### P2: the night reads the setting (step 5)
```text
ROLE AND GOAL
The night run reads from the evaluator's own resolved settings whether the project leaves boxes in ignore regions out, and hands this to the module. Unknown stays unknown.

COMMON RULES
- Work on a feature branch of GT_Research_Workspace. The reference project is read-only. Follow AGENTS.md: tests first, no existing test, limit or time-out changed.
- The base must hold contract 1.9 or later (evaluation range): `grep CONTRACT_VERSION modules/sensor_state/src/sensor_state/core/versions.py`. Older: STOP.
- Data in tests is made up. No recording names or places. The 340 TEST sequences are only measured, never used for training or mining.
- CHECK FIRST: `python -m sensor_state match --help | grep ignore-regions` and the same for add-run. Missing = step 4 of the design is not merged: STOP.

READ FIRST
- docs/improvement_plans/topics/designs/SS-10_ignore_aware_matching.md, tools/sensor_state/eval_range.py (_entries, grid_from_config, TASK), tools/sensor_state/overnight.py
  (evaluator_grid, grid_of_model, range_args, say_range, ingest_chunk, finish_model), tests/night/test_overnight_range.py, tests/night/fake_evaluator.py.

FACTS (verify)
- composed_config.yaml (block YAML, standard library only, no yaml package) has under task_configs / sparse_detection / metric_configs two blocks: detection_kpis and tracking.
  BOTH hold a key filter_predictions_in_ignore_regions. Default: detection_kpis false, tracking true. Only detection_kpis counts here.
- _entries(text) returns (path, value) for every key; a step of the path is (line number, name).

TASK
1. tools/sensor_state/eval_range.py:
       IGNORE_KEY, KPIS = "filter_predictions_in_ignore_regions", "detection_kpis"
       def ignore_rule_from_config(composed: Path) -> tuple[str, str]      # ("drop_predictions" | "off", "") or ("", why it is not known)
   Take entries whose last name is IGNORE_KEY and whose path has KPIS as the step before it and TASK somewhere. "true" -> drop_predictions, "false" -> off (any case).
   File unreadable, no entry, another value, or two entries that differ: ("", reason in one plain sentence).
2. tools/sensor_state/overnight.py: def evaluator_ignore(n, cids) -> tuple[str, str]: like evaluator_grid: all chunks agree -> the rule; they differ -> ("", reason).
   def ignore_args(rule: str) -> list[str]: ["--ignore-regions", rule] if rule else [].
   Add it to the add-run call in ingest_chunk (this chunk) and to the match call in finish_model (all chunks of the model), there only when the store does not know a rule for
   the run yet. CHECK FIRST how step 4 tells this (for the range it is eval_range.in_store); a rule that a person set is never replaced.
3. The log line after the matching, one of: "judged like its config: N boxes in M ignore regions count nowhere" / "ignore regions are not used, like in its config" /
   "ignore regions: not known (<reason>): false boxes can be higher than in the project". The last one is a warning. Counts from the match result.
4. docs/runbooks/OVERNIGHT_A6000.md: two sentences beside the evaluation range.

TESTS TO WRITE FIRST (tests/night/test_overnight_ignore.py)
T1 detection_kpis false and tracking true -> ("off", ""). detection true and tracking false -> ("drop_predictions", "").
T2 only tracking has the key; the value is null or ${x}; the file is missing; two loaders of the task with true and false -> ("", reason).
T3 the key under detection_kpis of another task (lane_task) is not used.
T4 ignore_args("") == [], ignore_args("off") == ["--ignore-regions", "off"].
T5 the fake night (see how test_overnight_range.py drives it) with detection true: add-run and match got the option; the log has the first sentence of step 3. A second start of
   the same night changes nothing.

ACCEPTANCE
- pytest tests/night/test_overnight_ignore.py tests/night/test_overnight_range.py: all pass, the second unchanged.

DO NOT
- No default when it is not known. No reading of the tracking block. No new form field. No change in the module.

STOP AND ASK WHEN
- the option is missing; a night test fails twice; the store gives no way to see whether a rule is known.
```

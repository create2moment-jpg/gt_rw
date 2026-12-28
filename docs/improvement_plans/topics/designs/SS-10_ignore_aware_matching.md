# Ignore regions in the matching

Status: design, not built. Base: `GT_range_wt` (contract 1.9). `SS/` = `modules/sensor_state/src/sensor_state/`.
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
| (32.0, 0), on the edge | 0.7 | `false` (strict) |
| (30, 0.99) | 0.2 | `ignored`, not `below_score` |
| (31, 0.4), on a car label at (31, 0.5) | 0.9 | `ignored`; the label is a `miss` |

- Old matcher: hit 1, miss 0, false 2; the 0.2 box is `below_score`. New: hit 0, miss 1, false 1.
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

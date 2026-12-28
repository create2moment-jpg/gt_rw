# SS-4 Error budget: what would one perfect repair gain?

Design, not built. Base: `GT_range_wt` (contract 1.9). `SS/` = `modules/sensor_state/src/sensor_state/`.
**Verdict: build slice 1 before the first night.** It needs only what the night writes anyway.

## Question and answer
"Which one or two errors cost the most, and where?" Example (invented numbers):
```
night, manual labels, 340 sequences, within 100 m, match 1 m, score 0.30.  Today: F1 0.612 [0.596, 0.628]
if this were perfect            hits   false boxes   F1 gain   interval         in the top two
right place                    +5210      -5210      +0.071    [0.064, 0.078]   100 %
no false box, nothing near         0      -6900      +0.043    [0.035, 0.052]    83 %
found at all                   +2900          0      +0.036    [0.031, 0.041]    17 %
Gains are ceilings and do not add up. A training reaches only a part of one.
```
Then the same rows per class, per band (0-20-40-60-80-inf m) and class x band.

## Decision: do not match again
A repair pairs labels and boxes that the matching left **free** and moves the counts. Existing pairs stay. Checked against real re-matching (2 m, 20,000 made-up frames): `place` gave the same hits in all 12,650 frames with a repair; `class` differed in 16 of 7,750, because a renamed box can take a neighbour's label. There the table means "this object counts as found". Deleting a free box never changes a pair.
**Rejected:** edit boxes and match again: one more pass per repair for the same numbers. It stays as a test.

## The repairs (fixed list)
Free = no hit at the score limit. Limits from `why_config.py`: 4 m (`place_m`), 1.5 m (`duplicate_m`). d = match distance. Highest score first, nearest free label; one box repairs one label.

| id | Who | Effect |
|---|---|---|
| `place` | free label + free box, same class, d to 4 m | hit +1, miss -1, false -1 |
| `class` | free label + free box, other class, below d | same; false -1 in the class of the box |
| `score` | label whose own box is under the limit | hit +1, miss -1 |
| `duplicate` | free box within 1.5 m of a hit box of its class | false -1 |
| `nothing_near` | free box, no label of any class within 4 m (labels outside the range count too), no duplicate, not in an ignore region | false -1 |
| `never_found` | miss without place, class, score or `no_support` | hit +1, miss -1 |
| `no_support` | label with camera "not seen" **and** radar below the minimum, both known; found ones too | label and its box leave |
| `ignore` | free box, centre in a stored ignore region | false -1 |
| `all`, `rest` | all together; false boxes no row touches | `rest`: counts only |

**Overlap:** each row starts from today's state. `shared` = its labels and boxes that another row repairs too. Never print a sum, print `all`. `ignore` and `no_support` are marked `ruler`: they change the measurement, not the model.

## What is honest at which size
- **"The interval excludes zero" is no test:** a repair can almost only help. Replace this rule in `error_budget.md`.
- Use `top2_share`: share of 2000 draws of sequences (same draws for all rows) in which the row is among the two largest. 95 % or more = "clear", else "not separated".
- Only `model` rows are ranked: the table chooses a training. A `ruler` row has a gain but no share; if it is larger than the second model row, the text says "correct the measurement first".
- Below 20 sequences: counts only, already in the core (no rate leaves it). So the local sample shows counts only.
- Choose from whole-run rows. Class x band (about 100 cells) shows **where**, never the winner.
- The interval covers other sequences, not another training seed.

## Interface (next minor contract version)
```
sensor-state budget --store S [--base B] [--run R] [NAME ...] [--where TEXT] [--distance M] [--score S]
                    [--any-class] [--label-kind K] [--sensor-set X] [--json] [--result-file P]
```
Options as in `why`; one run; writes nothing into a store. Rows of the result (`budget.schema.json`):

| Column | Unit | Meaning |
|---|---|---|
| `repair`, `kind`, `class`, `band` | text | kind: `model` or `ruler`; class, band: `all` or one |
| `hits_added`, `false_removed`, `labels_left`, `shared`, `sequences` | count | |
| `recall`, `precision`, `f1` and `d_...` of each | 0-1 | after the repair, and the change |
| `d_f1_low`, `d_f1_high`, `top2_share` | 0-1 | empty below 20 sequences; share only for the whole run |
| `untouched_false` | count | row `rest` only: false boxes that no repair touches |
| `d_ap`, `reason` | 0-1, text | slice 2; why a value is empty |

Exit 2: two runs, score below the stored one, no rule with this distance, selection on facts only labels have. Self-check: `today` must equal `metrics`, else exit 1 `BUDGET_MISMATCH` and no table.

- *Range:* `outside_range`, `not_supported`, `ignored` take no part; warnings as in `metrics`.
- *Any class:* no row `class`, no AP. *Distance 4 m:* no row `place`. *Sensor set:* used by `no_support` only; empty for runs with lidar until SS-2.
- *Results folder:* the base is only read; no raw data. *Band:* the label places a hit, the box a false box.

## Cost (CPU, estimates)
56 frames per sequence assumed. Slice 1 reads only boxes at the limit or above: about 1 min for 340, 3 min for 1000 sequences. AP needs all stored boxes (up to 4 M and 12 M): minutes and several GB, so slice 2.

## Hand-calculated tests (2 m, limit 0.30)
Car labels L1-L9 at (10,0), (20,0) ... (90,0); L10 (10,30) hidden, radar 0; L11 (20,30) visible, radar 8. Boxes: L1-L6 exact 0.9; car (73,0) 0.8; pedestrian (80.5,0) 0.7; car (91,0) 0.2; car (11,0) 0.6; cars (30,-20), (40,-20) 0.5; car (50,-20) 0.5 in an ignore region 4 x 2 m centred there.

| | hit / miss / false | F1 | gain |
|---|---|---|---|
| today | 6 / 5 / 6 | 0.5217 | |
| place; class | 7 / 4 / 5 | 0.6087 | +0.0870 |
| score; never_found | 7 / 4 / 6 | 0.5833 | +0.0616 |
| nothing_near | 6 / 5 / 4 | 0.5714 | +0.0497 |
| duplicate; ignore | 6 / 5 / 5 | 0.5455 | +0.0237 |
| no_support | 6 / 4 / 6 | 0.5455 | +0.0237 |
| all | 10 / 0 / 0 | 1.0000 | +0.4783 (single gains sum to 0.4180) |

- Scene in 20 sequences: interval of `place` [0.0870, 0.0870]; in 19: empty.
- Labels at x = 0 and 6, one free box at 3.5: one repair, the label at 6. Label at 38 m, box at 41 m: hit in 20-40, false box leaves 40-60.
- AP, one label, false box 0.9, hit 0.8: 0.2000; without the false box 1.0000.

## Steps
| # | Step | Accept | Who |
|---|---|---|---|
| 1 | Repairs on arrays, F1, interval, `top2_share`: new `SS/metrics/budget.py` (reuse `numbers.per_recording`, `stats`) | table above; re-match test for `place` | **Claude** |
| 2 | Read a run, self-check, class and band (`metrics` may import `matching`: one line in `test_architecture.py`) | equals `metrics` with and without range | **Claude** |
| 3 | Command, schema, text, docs | contract tests; each error | Copilot |
| 4 | Night writes `export/budget.csv` at 1 m and 2 m | a failure never stops the night | Copilot |
| 5 | Slice 2: AP | AP cases; equals `average_precision` | **Claude** |
| 6 | Table in the Metrics view, after the first real table | same numbers as the command | Copilot |

**Do not build:** combinations, limits per repair, two-run comparison, AP for `score`, a stored table, automatic advice.

## Not verified
- **Labels beside the model's grid (fix before the night).** The project's loader drops labels outside its grid, +-48 m sideways in the far-range layouts (`configs/geometry.py:40-56`). The night passes only `max_boxes`, so we count them as missed: 13 of 165 labels within 100 m in the local sample. This inflates `never_found`. Fix: pass the grid of the run's `composed_config.yaml` with the existing `--limit range_y_min_m=...` (part of the run id). Afterwards, roughly: `--where "abs(y_m) < 48"`.
- Frames per sequence, unknown camera views, run time on a real store.

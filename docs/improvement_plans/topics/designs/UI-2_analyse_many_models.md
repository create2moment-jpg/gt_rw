# UI-2: analyse three or more models at once

Status: **built 2027-01-02** (plan reviewed first: 9 findings, all accepted). Measured at 300k labels: 3 models 30 s and 1.0 GB, 4 models 40 s and 1.1 GB; 1M labels not measured. **Where the last section differs from the text before it, the last section wins.** Belongs to [UI-1](UI-1_compare_many_models.md) (the player); this one is for *Weak spots & queries*.

## Why
The owner will have three models on the same sequences (camera, camera + lidar, one with yaw) and asked: "do we get the query study for all models simultaneously?"
Today the analysis takes one or two. Three pairs by hand give three tables on three different common grounds, so their numbers cannot be put side by side.

**Step it makes better:** choosing which model is better for a situation (a query such as night, turning, far cars), and which pair to look into.

## What the user sees
1. In the bar of *Query*: Run A, *compare with* B as today. New: **+ Model** beside it once B is chosen, up to 8 in total.
2. With three or more the result is **one table, one row per model** (rows, because eight columns of numbers do not fit): found (recall), correct (precision), F1,
   false boxes per 100 frames, mAP, position error. Under each value the difference to the first model with its interval where the module gives one.
   The best value of a column is marked only when its difference to the second best is not within chance; otherwise nothing is marked.
3. A row opens the pair *first model against this one* in the view of today (causes, lists, groups). Causes, lists, charts and weak spots stay with one or two.
4. Above the table: what all of them share (frames, labels, recordings) and how much was left out because one model did not cover it.

## Numbers
- **One common ground for all N:** frames all evaluated, labels all support, boxes inside the range and class list all share, and one score cut (the highest of the
  lowest stored scores). The same rules as for two (`metrics/engine.py`, `rows.outside_shared`), taken over N.
- Differences are always *model minus the first model*, paired per recording as today (`_compare` for the pair (first, i) on the rows cut to the ground of all N).
- The values of two models change when a third one with a smaller range is added. The page says so: "Counted on what all 3 models cover".
- No ranking number, no "winner".

## Interface (additive, contract 1.18)
- CLI: `metrics --run A --run B --run C ...` (at most 8). `answers`: one per run and label kind, as today. `comparisons`: one per (run i > 0, label kind), with the
  fields `a` = 0 and `b` = i that exist already. `comparison` (singular) only for two runs and one label kind, as today. New field `common` at the top for N > 2.
- One and two runs: byte-identical answers.
- With N > 2 `--list`, `--relax`, and a complete SELECT are refused with a sentence. `weakspots`, `why`, `report`: unchanged, at most two.
- Workbench: `POST metrics/run` takes 1 to 8 `runs`.

## Refusals that exist for two and must hold for N
Other dataset version; matched within other ranges (`ranges_differ`, with its repair "match for comparison"); matched before ignore areas were left out; missing match distance;
score below the lowest stored one of any model. Texts name runs as A, B, C ... (today `'AB'[i]` breaks at the third).

## Cost
Rows of the main distance are kept for every run. Measured before for two runs on 1M labels; for N the peak is to be measured at N = 3 and 8 on made-up data
before it ships, and the limit of 8 lowered if it does not fit the 16 GB machine.

## Checks
- N = 2 gives exactly the old answer. N = 3 with the third equal to the first: differences 0.
- Hand-made scene: a label only two of three support is left out for all; a false box outside the range of one is left out for all.
- Order of the models changes no value of a model, only the differences.

## Rejected
Running every pair on its own (three grounds, not comparable); a chart per metric first (the table answers the question); N in causes and lists (the click on a row leads there).

## Changes after the review (these win)
1. **At most 4 models** in version 1. Raised only after measuring.
2. **Memory stays near two runs for any N:** find the labels all N support first, then loop over (A, i) holding only the rows of A and of i. Reuse `_compare_kind`.
3. **No mark for the best value.** Intervals exist only against the first model. Instead a row has *Make first*.
4. **What model A decides is said above the table:** its score limits and its sensor set hold for all. So the values may change with the first model; the test on order
   uses equal limits and a named sensor set.
5. **New column "found at A's number of false boxes"** (`equal_false_boxes`, with interval and the note "limit not reached"): models score differently, so one limit for
   all partly compares calibration.
6. **Position error** on the labels hit by all N; **mAP** over the match distances all N have, shown as values without differences.
7. **`common` says per model what was lost because of it** (frames, labels, boxes). No common frame or label: refused with a sentence.
8. Said under the table: "Each interval is 95 %, not corrected for the number of models or queries."
9. An opened pair says "Counted on what these two cover; the table used all N", and its own refusals (other range) work from there.
10. The workbench sends `--relax` only for one or two models.
11. `comparable` and `open_runs` check ranges and ignore areas for every N (today silently skipped for N other than 2): one refusal that lists every run to match.

**Two-run assumptions to change:** `metrics/engine.py` 345, 453, 488, 505, 514, 552, 557-570, 590-602, 644-651; `metrics/rows.py` 375, 403; `store/eval_range.py` 132-138,
155-157; `questions/eval_range.py` 81; `sets/apply.py` 285, 291; `render.py` 186; help in `cli.py` 176, 184 and `metrics/__main__.py` 23; workbench `metrics.py` 101, 158;
`metrics_logic.js` 77, 220, 229-234; `metrics_range.js` 33, 41-46; `metrics_view.js` 100, 188, 191, 325, 420-427, 520, 524; `metrics_result.js` 233-243.
`weakspots`, `why`, `ask` stay at two and share `comparable`.

**Steps:** (1) ranges and names for N, (2) common ground, (3) loop over pairs, common hits, shared distances, (4) command, schema, text, (5) measure at 3 and 4 models on
1M labels, (6) workbench request, (7) page.

## The answer for three or more runs (fixed between module and page)
As for two runs, without `comparison`, plus `comparisons` (one per run i > 0 and label kind: `a` 0, `b` i, `label_kind`, `rows` with `same_limit` and `equal_false_boxes`) and:

```
"many": [                                  # one per label kind, like `comparisons`
  {"label_kind": null | text,
   "ground": {"recordings": n, "frames": n, "labels": n, "hit_by_all": n},
   "map_distances": [0.5, 1, 2, 4],        # the distances all runs have; [] = no mAP
   "models": [{"run": i, "recall": x|null, "precision": x|null, "f1": x|null, "fp": n|null, "fp_per_100_frames": x|null,
               "map": x|null, "position_error_m": x|null,      # position error: on the labels hit by all
               "left_out": {"frames": n, "labels": n, "boxes": n}}]}],   # what this run has alone or not for all: of ITS rows, how many do not count here
"first_decides": {"run": 0, "sensor_set": text | null}
```
Ratios are 0 to 1. Run i is called A, B, C, D in texts. The differences and intervals of the columns come from `comparisons` of the same `b` and `label_kind`.
Refusals keep their codes; `ranges_differ` lists every run to match in `match` with its `index`.

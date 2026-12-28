# R-6 Duplicates and class confusion, inference-only

Status and result: [README.md](README.md) of this folder. Class: S to measure, S to try; certainty low until measured.

## Plan
- **Mechanism:** one box per query, no suppression at decode (`SD/fusion_head.py:126-180`). A memory query and a fresh query (or radar query) on the
  same object are separated only by training (memory bias -1.25, `TC/:500`). Class-aware AP punishes a right box with a wrong class twice.
- **Kill experiment (S):** shares of `duplicate` and `wrong class` causes in `why`. Small: stop.
- **If large:** class-agnostic distance suppression in post-processing (outside the QNN graph, no export risk) as a what-if on stored predictions
  first. Then the training-side fix (contrastive DN, OPP-16).
- **Not worth it for F1:** per-class score thresholds. evil picks the working point itself. They matter for track birth (0.35 for every class), which
  is a tracking-metric question; replay it offline before touching the model.
- **GT model:** same measurement; for GT the offline tracker (G-3) removes duplicates anyway.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **The study calls this plan "partly contradicted". It is not:** the plan measures first and names the training fix as the second step. The training fixes now have their own plans: R-8 (quality in the score) and R-11 (ring denoising). R-6 stays the measurement and the inference-only what-if.
- **One more count for the same table:** false boxes by distance to the nearest label (0-1, 1-2, 2-5, over 5 m). It is the kill test of R-11.

## Prompt for Copilot (Terra)
**Use only when the error table (C4) selects R-6** (large shares of `duplicate`, `neighbour_other_class` or `wrong_class`). Measurement: card C4. Below: the what-if on stored predictions; no training, no change in the reference or in the module. Review by Claude before merging: no; before a conclusion: yes.

```text
ROLE AND GOAL
The model has no duplicate suppression: two queries on one object give two boxes. You measure what a simple rule after the model would change: in each
frame, remove a box that has a better scored box within a small distance. You do it on COPIES of the stored predictions and judge them with the
existing commands. Result: one table. CPU only, about half a day, needs a full night (T2) and card C3.

COMMON RULES (they win over everything below)
- Reference project, data sets and scene facts store are read-only. The 340 TEST sequences are only measured: all variants below are reported, none is chosen
  as "best" on them. All output goes to $OUT, outside every repo. No recording name, place or machine path in anything you paste.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/improvement_plans/configs/1v5r_release/R-6_duplicates_wrong_class.md,
  docs/improvement_plans/cards/C3_*.md (shell set-up, evaluation range, script c3_table.py) and C10_*.md (same way of working: copy, add-run, match),
  modules/sensor_state/src/sensor_state/runs/readers/project_parquet.py (docstring = the file format), modules/sensor_state/README.md (link, add-run, match).

FACTS (verify)
- One prediction folder per chunk of the night: <work folder of the night>/chunks/<id>/dump with predictions.parquet, frames.parquet, sequences.parquet,
  ground_truth.parquet, dataset_manifest.json. predictions.parquet has one row per box: sequence_id, frame_number, class_name, x, y (metres), confidence, ...;
  it is sorted by sequence and frame, and the reader needs this order. frames.parquet lists every evaluated frame, also empty ones: never change it.
- The night imports with: add-run --reader project_parquet --data <dump> --run-name N --limit max_boxes=.. --config-name .. --checkpoint-sha256 .. --append latest
  [--evaluation-range ..] [--evaluation-grid ..]. CHECK FIRST the exact values in the night's log and use the same ones.
- metrics takes two runs and gives the difference B minus A. The causes "duplicate" and "neighbour_other_class" of the command why are the two groups
  this rule can remove; "wrong_class" is a missed label.
- This is a what-if on the output. In the vehicle, a removed box would also disappear from tracking and memory. That effect is NOT measured here.

TASK (folder experiments/r6_suppression/ in GT_Research_Workspace; script, test and README only, no data)
1. suppress.py, numpy + pyarrow:
       def keep_mask(x, y, score, class_id, distance_m: float, same_class: bool) -> np.ndarray      # one frame, all (M,), returns bool (M,)
           order = highest score first, equal scores: the earlier row first
           go through order: keep the box if no box ALREADY KEPT has centre distance < distance_m (strict) and, with same_class, the same class
           a removed box removes nobody
       def suppress_folder(src: Path, dst: Path, distance_m, same_class) -> dict      # counts: boxes before, after, removed per class
           copies every other file unchanged, writes predictions.parquet with the kept rows in the ORIGINAL order, same schema, all columns
           (group by sequence_id and frame_number). dst must not exist: else an error. distance_m 0 keeps all rows.
2. Seven variants, fixed in advance: control (0 m), and distance 0.5, 1.0 and 2.0 m, each with "same class" and "any class".
3. For each variant: a new results folder (`link --store NEW --base <scene facts store>`), add-run of all chunks as one run r6_<variant>, match with the rules file
   of card C3 and the same evaluation range as the baseline.
4. Table per variant and label kind: at 1 m and 2 m same class, and 2 m any class: precision, recall, F1 at score 0.3, false boxes per 100 frames, and AP where the
   command gives it; difference to control with the interval by sequence where the command gives one (CHECK FIRST; else say "no interval").
   Second table: the same for Pedestrian and two-wheelers alone (--by class): people in a group stand closer than 1 m.
   Third table: from `why` per variant: number of duplicate, neighbour_other_class, wrong_class, and the misses that are new against control.

TESTS TO WRITE FIRST (test_suppress.py). One frame:
  A car (10.0, 0) 0.9 | B car (10.6, 0) 0.8 | C truck (10.3, 0) 0.7 | D car (11.2, 0) 0.6 | E pedestrian (30.0, 0) 0.5 | F pedestrian (30.4, 0) 0.4
T1 kept:   same class  0.5 m: A B C D E    1.0 m: A C D E    2.0 m: A C E
           any class   0.5 m: A B D E      1.0 m: A D E      2.0 m: A E
   (1.0 m, same class: D is 0.6 m from B, but B is already removed, and 1.2 m from A: D stays.)
T2 distance exactly equal to the limit: boxes at 0.0 and 2.0 m, limit 2.0: both stay.
T3 equal scores, 0.1 m apart: the earlier row stays. Input order reversed: the other row stays, the result order is still the input order.
T4 two frames with the same positions do not influence each other. A frame without boxes stays in frames.parquet.
T5 0 m: predictions.parquet has the same rows, order, columns and types as the source.

ACCEPTANCE
- pytest passes. "control" equals the baseline of the night in every number (tp, fn, fp, AP). Recall is never higher than control
  (removing a box can only keep or lose a pair): a case where it is higher is an error.
- The three tables, title line with run, config, checkpoint file name, number of sequences, score limit, evaluation range, date. Below: "what-if on stored
  boxes; tracking and memory not changed; boxes under the saver's score floor are not in the data". No conclusion.

DO NOT
- No own matching or metric code. No other distances, no distance per class, no score change, no merging or averaging of boxes. Do not write into the night's results
  folder or the scene facts store. No commit of data.

STOP AND ASK WHEN
- control differs from the baseline; add-run refuses a copy; the prediction folders of the night are gone; a test fails twice.
```

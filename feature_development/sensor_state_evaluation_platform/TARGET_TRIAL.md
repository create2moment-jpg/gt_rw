# Trial on the target: sensor state on a subset (A6000)

**Goal:** prove the idea end to end on real data, find the gaps of the product, and measure what the full test set will cost. Not yet: release numbers.

## Which approach (DR-22)

| Option | What it means | Verdict |
|---|---|---|
| a) New test dataset with metadata | a Loomy dataset that carries the extra facts | **later, as the end state** (IF-19). Needs the Loomy team; every new fact means a new dataset version for all users. First prove which facts are worth it |
| b) Enrich during evaluation (callbacks) | the evaluation computes facts while the model runs | **no for facts:** facts would be recomputed for every model on the GPU, mixed with model output (M-28), and need changes in the reference project. **Yes for predictions:** the project's prediction saver is such a callback and already exists |
| **c) Side-car fact store + saved predictions (chosen)** | facts computed **once per test set** on CPU from the existing Loomy data, stored next to it; every evaluation only saves its predictions (existing saver); both joined by keys (`split_hash`, time, track) | **now.** No change in the reference project, no new dataset, a new model costs only its predictions, a new fact costs only itself |

c is a light version of a: the same tables can later become a Loomy processor (IF-19) once the trial shows which facts matter.

```mermaid
flowchart LR
    T["Loomy test set<br/>(subset, local mirror)"] -->|"CPU, once"| F["sensor_state facts"]
    T -->|"A6000, per model"| E["evaluation +<br/>prediction saver"]
    E --> P["predictions.parquet"]
    P -->|"add-run, match"| R["runs and matches"]
    F --> Q["questions, answers"]
    R --> Q
    Q --> G["gaps of the product<br/>and of the model"]
```

## Steps on the target

| # | Step | Command (outline) | Needs |
|---|---|---|---|
| 1 | Subset of the test set, local | `python -B -m gtdebug_capture.mirror --config_name <cfg> --split TEST --split_sha <sha> ... --run` (gt_rw; 10-20 recordings, mixed day/night, city/highway) | Azure access, as for capture |
| 2 | Facts | `python -m sensor_state build --plugin sensor_state_loomy --reader loomy --data <mirror> --out <store> --workers 8` plus the reader settings for usage `test`, dataset name and version (`python -m sensor_state config --plugin sensor_state_loomy --json` lists them; module README) | CPU only |
| 3 | Check facts | `python -m sensor_state validate`, `list`; look at unknown shares and 20 objects by eye in the gt_rw Player | |
| 4 | Predictions | the usual evaluation of the 1v5r config on **2 sequences first** (the ones already in the mirror), with the saver overrides below; then the whole subset | A6000, checkpoints |
| 5 | Run, match, ask | `python -m sensor_state add-run --store <store> --data <dump_dir> --reader project_parquet --limit max_boxes=224 --run-name <name> --json` (the saver does not store the head limit or the range: give them or leave them unknown), `python -m sensor_state match --store <store> --workers 8 --json`, `python -m sensor_state ask --store <store> --question q3 --json` (also q1, q2, q7); two models: `--match-set A --match-set B`, optionally `--operating-point equal_false_alarms`. Check on the 2 sequences: `evaluated_frames` equals the frames of the evaluation, `frames_not_linked` is 0, `labelled_frames_not_evaluated` is what you expect | `class_map` if the saver's class names differ from the module's: `--option class_map=SaverName=ModuleName` |
| 6 | Write down | gaps, numbers, timings: `status/<date>_target_trial.md` | |

## Saver overrides (names verified in the project's configuration code)

```
task_configs.sparse_detection.prediction_saver_callback_config.enabled=true
task_configs.sparse_detection.prediction_saver_callback_config.confidence_threshold=0.05
task_configs.sparse_detection.prediction_saver_callback_config.dump_dir=<dir>
task_configs.sparse_detection.prediction_saver_callback_config.dump_ground_truth=true
```

Source: the parameter class `BBox3DPredictionAndGroundtruthSaverParams` (`enabled`, `confidence_threshold` default 0.3, `dump_dir`, `dump_ground_truth`) in `tasks/sparse_detection/definitions.py`, its field `prediction_saver_callback_config` in the task config (`tasks/sparse_detection/task.py`) and `TaskConfigs.sparse_detection` in `configs/run.py`. The saver keeps boxes with a score strictly above the threshold; the value becomes the run's `score_min`, so no rule can ask for less. The strict rule's 0.3 is a placeholder until the release thresholds are given.

## What to measure and bring back (no data, no personal values)

| Question | Number |
|---|---|
| Does every recording build? | recordings ok / with problems (problem codes) |
| How expensive is the full set? | seconds per frame with 1 and 8 workers -> hours for 350 recordings |
| Are the facts plausible? | unknown share per column; 20 objects checked by eye |
| Do predictions link? | share of predictions linked to a frame; link offsets |
| Do we reproduce the score? | recall / precision from the saved predictions against the evaluation's own numbers (gap for I-4) |
| What does the error budget say? | misses: almost found (relaxed rule) vs never seen; with/without sensor evidence |
| Gaps of the product | every question that could not be asked, every fact that was missing or wrong |

## How to run it now
The trial is one script with a one-page README: `modules/sensor_state/trial/README.md` (copy `sensor_state` and `sensor_state_loomy`, run `run_trial.sh`, send back `report.txt`). The concept is in `modules/sensor_state/docs/CONCEPT.md`. The steps table above is the manual form of what the script does.

## Known limits of the trial
- The saver keeps at most 224 boxes per frame, needs one GPU and writes no ignore regions (they come from the facts).
- Lane, direction, camera view and history facts exist now (cards S1.1-S1.3 done); they stay unknown where a recording lacks the input, and the report shows the unknown share per column.
- The 1v5r test set is streamed from the remote catalog and is not mounted: it must be converted for offline use (or mounted from a datastore) before the trial can read it; the reader's `lake_dir` and `path_map` settings handle a moved data lake.
- Objects outside the model range count as `not_supported`, not as misses, once the run's range is known (from the saver's manifest or `--limit`).
- Not verified: Python 3.12 and duckdb 1.2.x (tested with 3.13 and duckdb 2.0); the saver override names were read from code, not run.

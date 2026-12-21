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
| 4 | Predictions | the usual evaluation of the 1v5r config (and the GT config) on the same subset, with `task_configs.sparse_detection.prediction_saver_callback_config.enabled=true`, `.confidence_threshold=0.05` (low, so relaxed rules can see boxes below the release limit), `.dump_dir=<dir>`, `.dump_ground_truth=true` (to check the link) | A6000, checkpoints |
| 5 | Run, match, ask | `add-run --reader project_parquet`, `match` with the strict and relaxed rules, `ask` the starter questions and the error budget | **not built yet** (cards S2, S3). Until then: `views --dialect duckdb` and plain SQL on the facts, the predictions Parquet and its ground truth |
| 6 | Write down | gaps, numbers, timings: `status/<date>_target_trial.md` | |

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

## Known limits of the trial
- The saver keeps at most 224 boxes per frame, needs one GPU and writes no ignore regions (they come from the facts).
- Facts that are not built yet stay empty (`not_computed`): camera view, history, lane and direction (cards S1.1-S1.3). Questions that need them say "unknown".
- Objects outside the model range count as `not_supported`, not as misses, once the run's range is known (from the saver's manifest or `--limit`).

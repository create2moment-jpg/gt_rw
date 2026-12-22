# Runs, matching and the first questions (cards S2.1 to S2.4, S3.4; DR-29, DR-30)

What is built in `modules/sensor_state`: import saved predictions, match them to labels, answer the first questions. Binding sources: [MATCHING.md](MATCHING.md), [IMPROVEMENTS.md](IMPROVEMENTS.md) B, C, F, [MODULE_INTERFACE.md](../MODULE_INTERFACE.md) section 5.

```mermaid
flowchart LR
    S["saved predictions<br/>(project saver folder)"] -->|"add-run<br/>prediction reader"| R["run<br/>prediction + prediction_frame"]
    D["dataset version<br/>object, frame, object_path"] --> M
    R -->|"match<br/>matcher + rules, per recording"| M["match set<br/>run_frame, match, prediction_path"]
    M -->|"ask<br/>reviewed SQL + bootstrap"| A["answer JSON<br/>(+ unit with --save)"]
```

## Parts

| Part | Where | Notes |
|---|---|---|
| Prediction reader port | `runs/port.py` | `describe`, `recordings`, `fingerprint`, `frames`, `boxes` per recording (columns, not per frame) |
| `project_parquet` | `runs/readers/project_parquet.py` | the saver's folder; format and file:line of the saver in its docstring |
| `synthetic` | `runs/readers/synthetic.py` | labels plus known noise, misses, false boxes, yaw flips, score shift; marked synthetic everywhere |
| Matcher port | `matching/port.py` | ONE frame: `match(labels, predictions, rule) -> pairs`; shared tests `matching/contract.py` |
| `greedy_center_bev` | `matching/greedy_center_bev.py` | numpy only; the project's rule (highest score first, nearest free label, strict `<`, per class) |
| `project_detection_metric` | `modules/sensor_state_project_match` | separate package, calls the project's own function lazily, off by default |
| Core | `runs/match_run.py`, `matching/classify.py` | results, signed errors, link by time, units written last |
| Path facts of boxes | `runs/path_facts.py` | one call of `facts._path.path_facts` (DR-29) |
| Questions | `questions/` | SQL files `questions/sql/*.sql`, `ask.py`, `stats.py` |

## Format of the saver (established from its code, never guessed)

Cited in the docstring of `project_parquet`: files `predictions`, `frames`, `sequences`, `ground_truth` (Parquet) and `dataset_manifest.json`; columns, types and ordering of one box row; the frame is recorded before the score test, so `frames.parquet` lists empty frames (required by the reader, otherwise an evaluated empty frame cannot be told from a frame never evaluated); only boxes with `objectness > confidence_threshold` are stored (that threshold becomes the run's `score_min`); class ids are 1-based; the quaternion carries yaw only (`[0, 0, z, w]`). **Not in the files:** the most boxes per frame (the project's head default is 224), the supported range, checkpoint and config name. They stay unknown and are shown, or are given with `add-run --limit NAME=VALUE`. **Not verified in the project's code:** that a sequence name is `<split_hash>_<recording_id>` (taken from MODULE_INTERFACE section 2); a name that does not start with 64 hex characters is refused and never printed.

## Choices

- **Keys survive appends.** `prediction_key` uses the run *family* id (reader, settings, limits, model facts, no recordings). `run_id` = family + the content of every recording; `add-run --append` writes a NEW run with the union; old runs stay. Files do not hold `run_id` or `match_set_id`; the views add them.
- **Match once per (matcher, distance, same class) at the run's `score_min`**; the rule's score limit only sets the result. So `strict` and `low_score` cost one pass. A box under the limit without a label is `below_score` with an empty `object_key` (needed for the "equal false alarms" point).
- **A labelled frame the model did not evaluate is not a miss.** Frames are linked by time (nearest dataset frame within `--link-max-offset-ms`, default 50; a nearer evaluated frame keeps it, the other is `no_frame`). Only linked, labelled frames produce `match` rows.
- **Signed errors:** prediction minus label; `yaw_error_deg` -180 to 180; label speed from `object_motion`, unknown stays null.
- **Units are objects named by fingerprint, one per recording and table**, written before the manifest; parallel by recording (`--workers`, each worker reopens the store); a stopped match continues; the same call twice does nothing.
- **Questions:** Q3 lead cars in our lane (`road_place = 'lane' AND lane_rel = 0 AND path_distance_m BETWEEN 0 AND 80`), Q2 cars in the next lane with sideways/flipped heading share, Q7 false boxes in our way as episodes per hour, Q1 oncoming in the next lane. `who` has three values (true, false, unknown = SQL NULL). Statistics: DR-30.
- **Operating points** for two runs: `release` and `equal_false_alarms` (a recall question and two match sets only; the false-alarm rate is over every recording both runs evaluated; refused when the path facts of a match set start above the score it needs). A comparison uses only the recordings and labels both runs were evaluated on and says how many were left out; `p_a_better` counts a tie half and "fewer false episodes" as better (DR-31).
- The questions read the joined view `objects`. For a store whose dataset version has no `path_distance_m`, `x_m` is used with a note and `extended_share` is unknown.

## Matching parity with the project

`tests/test_matching_parity.py` loads the source of `_match_boxes` from the read-only reference (`SENSOR_STATE_PROJECT_MATCHER_SOURCE`), removes the jit decorator, runs it as plain Python and compares pairs on 5000 random frames without ties and 5000 with ties (empty frames included). Equal scores make the project's own `np.argsort(...)[::-1]` order undefined, so the adapter hands the function OUR order; then the pairs are identical. Skipped when the variable is not set.

## Not done here

The `views` command does not yet write views of runs and match sets (`ask` builds its own DuckDB views, adding `run_id` and `match_set_id`; no Spark text for them); the generic question-file runner and guard (DR-13), `ask` for all ten starter questions, `gt_rw_bundle` reader, Hungarian/overlap matchers; the real model run (TARGET_TRIAL.md).

# W47. Performance diagnosis: find where the model loses quality, then decide what to fix ⬜ (owner request 2026-12-21)

**Concept:** [CONCEPT.md](archive/CONCEPT.md) · **One page for other teams:** [VISION.md](archive/VISION.md)

**Status:** planning only. No code until the restructuring (decision 0013) is finished (owner 2026-12-21).

**Problem.** Today an evaluation gives a score. It does not say which objects, scenes or sensor conditions cost the most, or
why. Improvement ideas (multi-sweep lidar, future frames, longer training, ...) are therefore chosen by judgement.

**Goal.** For any checkpoint, answer four questions with evidence, in this order:
1. **Where** do we lose quality? ("Recall drops for crossing vehicles beyond 60 m while ego turns.")
2. **How much** does each weak spot cost overall, so that we fix the expensive one first?
3. **Why?** Label, sensor, model or tracking, shown by a test and not by a guess.
4. **Did the fix work**, and what did it break?

**End goal (owner 2026-12-21): a release questionnaire.** A fixed list of questions ("How good are oncoming cars in the next lane within 40 m?") is
answered for every release candidate. Some answers are gates (pass / fail), the others show how the model behaves in that situation.

**Rule:** no model change starts without a pain-point card (D3) that names the weak spot, its cost and the tested cause.

**Owner answers (2026-12-21).** Pilot model: 1v5r trifocal. The checkpoint exists only on the target. Develop against the local manual labels,
run the real study on the target or Azure with 350 sequences or more. Misses, false positives and box quality all matter: the goal is to find
patterns, and to learn **which change to the predictions would raise the score**.

**Pilot on 1v5r trifocal, then move to the GT model.** 1v5r is the best-studied setup and the default here (decision 0006).
- Carries over to GT: the tooling, the method, and findings about the shared head (queries, memory, scores).
- Does not carry over: anything about sensors. The lidar GT config needs its own diagnosis run (D6).

## One home: Model Forensic + gt_rw
| Tool | Owns |
|---|---|
| **Model Forensic** | Which run? Azure ML runs, metrics over training, configs, download of checkpoints and evaluation files |
| **gt_rw** | Why does it behave like this? Recompute, sensor state, matching, slices, pain points, cause tests, regression check |

The link is the existing Model Forensic bridge (W43). No third tool and no new repository.

## Compared with the sensor state plan W36 (SSP-0..5)
W47 is the improved version of W36: every W36 item is kept, item by item in [../W36_TO_W47.md](../W36_TO_W47.md). The order of the W36 steps is unchanged; W47 adds the diagnosis steps. Source: [../ROADMAP.md](../ROADMAP.md),
[../GAP_ANALYSIS.md](../GAP_ANALYSIS.md) (its G-xx and U-xx lists stay valid).

| Old plan | In W47 |
|---|---|
| SSP-0 baseline | done |
| SSP-1 sensor state on the real test set | D2, plus lane and direction columns |
| SSP-2 keep predictions + GT of an evaluation | D1 |
| SSP-3 metric registry, compare two runs | **D3a question catalogue** (a question = a saved metric) |
| SSP-4 Databricks, shared hosting | D8 steps 3 and 4 (M-60, M-61); after the metrics, as in W36 |
| SSP-5 promotion into the standard evaluation | D7 release gates + M-62 |
| not in the old plan | cost ranking (D3), what-if on predictions (D3b), cause test (D4) |

## Three layers: facts once, evaluation light, questions free (owner idea 2026-12-21)
| Layer | Content | Computed | Changes when |
|---|---|---|---|
| **1 Facts** | Recording, frame, object and track facts from GT and sensors. No model involved | Once per dataset version | Labels or dataset change |
| **2 Run** | Predictions, matches and errors of one model | Once per evaluation | New model or matching rule |
| **3 Questions** | Any filter + metric on layers 1 and 2, live | On demand | Any time, no recompute |

- **No new test set is needed.** Layer 1 is a separate table next to the existing Loomy dataset, joined by recording (`split_hash`), timestamp and
  `per_sequence_track_id`. (`obj_key` in `evidence/` is a running number today; the join needs this stable key.)
- **Missing a feature later?** Add a small extra table with the same key and its own version. Never rebuild the rest.
- **Life of a question:** idea -> live query -> saved question (D3a) -> always computed (D7). A feature moves the same way: extra table -> layer 1 ->
  Loomy dataset creation.
- **Later, into Loomy creation:** a new processor and stream type (Loomy turns a stream schema into Delta tables by itself). First prove the columns as a
  separate table, because a change there affects all users of the dataset and needs the Loomy team.

**Generic by design (owner goal: a framework like Databricks).** The core knows only tables, keys and versions, never "1v5r", "car" or "lane". Four things plug
in without touching it:

| Plug-in | Example | Written as |
|---|---|---|
| Dataset | another Loomy set, other labels | adapter that fills layer 1 |
| Feature | distance from the ego path, camera blur | function: facts in, extra columns out, with a version |
| Run | 1v5r, GT model, release model, an Azure dump | importer that fills layer 2 |
| Metric / question | recall, speed error, "oncoming, next lane, 40 m" | SQL, or a reviewed Python function |

We build the driving-specific part and reuse the engine: DuckDB locally, Databricks for the team, same tables. We do not rebuild a query engine, notebooks or
dashboards. Start with 3D object detection; other tasks (lanes, occupancy) can add their own tables later.
*Test of "generic":* a second model with a longer range and one new feature can be added without changing core code.

What Loomy already has (code, and the 2 real recordings shipped with the project, checked 2026-12-21):
- **Recording facts:** 148 and 150 of 152 fields filled: weather, time of day, road type, lane count, lane widths, speed limit, junction, highway, tunnel,
  ego speed / acceleration / yaw rate. gt_rw does not import them yet. Values are lists per recording, so "at a junction" is not tied to a frame.
- **Per-second facts:** a `scene_metadata` stream type exists (weather, sun position, road, curvature). It is not in this sample.
- **Object facts:** inside JSON files, so SQL cannot reach them. Layer 1 must unpack them; they also carry occlusion, brake light and turn signals.
- **Databricks:** the Loomy README says a data product with all dataset metadata is being built. Ask the Loomy team for its state before building D8 step 3.
- Location (GPS, street) is personal data: leave it out of layer 1.

**Never cut the facts to today's model.** 52 of the 237 labelled boxes in the sample lie outside the current model range, up to 253 m ahead, and our reader drops
them (`parse_label(bev_filter=True)`, max. 250 boxes). Layer 1 keeps every labelled box; the range is a filter in the question. Each run records its own
range, so an object beyond it counts as "not supported", not as a miss.

## Hypothesis check (what this makes possible)
A hypothesis is a question with an expected result: claim, objects, metric, expected direction, and a **control group that should not change**.

| Change to the model | Look at | Control |
|---|---|---|
| Longer range | recall and position error per 20 m, up to the label limit; old and new model on their common range | near range must not get worse |
| More radar features | speed error, split into along / across the line of sight, by radar points on the object | objects without radar points: little change expected |
| Lidar sweeps, future frames | recall by lidar points, occlusion, ego yaw rate | well visible, near objects |

Compare the same objects in both runs. Explore on one half of the sequences and confirm on the other: with many live queries, some differences appear by chance.
Metrics cannot show what was never saved: predictions must be kept for the full model range and at a low score threshold.

## What exists already (reuse, do not rebuild)
| Need | Have | State |
|---|---|---|
| Sensor state: scene / frame / object / track tables, queryable with SQL | `evidence/`, Query & Cohorts tab (W13) | synthetic data only |
| Slice metrics with intervals, FP categories, two-run comparison | `cohort-eval`, `forensics` (W13) | synthetic only |
| Metric definitions, matcher and statistics | `docs/research/evaluation_study.md` §6 (W16), written for GT | design; matcher M1 not built |
| Cause analysis of one detection | FP backtrace, Sparse internals, What-if (W18-W21) | synthetic; GPU checks open |
| Before / after check | Regression check tab (MI-T-06, W37) | synthetic only |

So the gap is **real data, a ranked summary and tested causes**, not another metrics engine.

## Work items
- **D0. Fix the ruler** ⬜ Freeze the test set (sequence list + hash, 350 or more, manual labels), range, matcher, score threshold per class and the
  baseline checkpoint, in a decision record.
  - *Done when* two evaluations of the same checkpoint give identical numbers.
- **D1. Get predictions and GT for the whole test set** ⬜ 🎯 Evaluation and dumping already exist (owner); what is left is
  one check on real data. Two routes, same analysis afterwards:

  | | A. gt_rw recompute (exists) | B. Azure evaluation with saved predictions (new) |
  |---|---|---|
  | Use for | Depth: internals, sensor points, What-if on selected sequences (D4) | Breadth: all 350+ sequences (D3) |
  | Runs on | Target | Azure, the normal evaluate job |
  | Gives | Full bundle | Predictions with track ids, GT, frame and sequence lists (parquet), plus the official scores of the same run |
  | Work left | Real-data check | One test run, then an importer into `evidence/` |

  **Route B needs no code in the project.** The 1v5r config already contains a parquet saver that is switched off
  (`TC/:304-309`, `SD/task.py:778-803`, `XE/callbacks/savers/bbox3d_prediction_saver.py`). Overrides for the evaluate job:

  ```text
  --config_name sparse_detection_temporal_1v5r_loomy_trifocal --overrides
    task_configs.sparse_detection.prediction_saver_callback_config.enabled=true
    task_configs.sparse_detection.prediction_saver_callback_config.dump_ground_truth=true
    task_configs.sparse_detection.prediction_saver_callback_config.confidence_threshold=0.05
    trainer.devices=1
  ```
  Output: `predictions.parquet`, `ground_truth.parquet`, `frames.parquet`, `sequences.parquet`, `dataset_manifest.json`, in the Azure ML outputs folder
  under `predictions/` (else `./outputs/predictions`; `dump_dir` overrides it). If the submit pipeline cannot pass overrides, the fallback is a
  small evaluation config as a change set.

  Known limits of route B (read in the code, not run yet):
  - **One GPU only.** Every process writes the same file names, so with several GPUs they overwrite each other.
  - **Threshold.** The default 0.3 would hide the "found but low score" cases, hence 0.05. All boxes stay in memory until the end: at 350 sequences
    of ~60 frames (~21k frames, at most 224 boxes each) that can reach several GB (estimate).
  - **Ignore boxes are not saved**, so predictions on ignored objects would look like false positives. Take the ignore boxes from the D2 state.
  - **No sensor data, ego motion or query type.** These also come from D2 (joined by sequence and timestamp) or from route A.
  - It keeps up to 224 boxes per frame while the official evaluation files keep 100 (F-67), so compare scores with the same cap.
  - Errors inside the saver are only logged: check the frame count in the manifest against the expected number.

  - *Done when* a 2-sequence Azure run was downloaded and read locally, then the full run is complete, and our score computed from the files matches the
    official score of the same run within the D0 tolerance. Route A and B agree on the 2 sequences.
- **D2. Sensor state on real data** ⬜ 🎯 The "test dataset with metadata". Built **once per test set**, independent of the
  model, then joined to every run from route A or B. Report how often each column is filled, then add only what D3 needs.
  - Already computed: range, class, speed, ego speed / yaw rate, occlusion (geometric estimate), truncation, radar and lidar points in the box,
    track age, object density.
  - To add, recording: weather, time of day, road type, country, parking area. Filled in Loomy, but `scene_state.metadata_json` is empty
    in both local stores checked: import them (F-162: also check the values).
  - To add, relation to ego (needed for most release questions):

    | Column | Definition (proposal) |
    |---|---|
    | `path_offset_m` | Sideways distance from the path ego **really drove** (the test set is recorded, so the future path is known) |
    | `heading_to_path_deg` | Object heading minus the path direction at that point |
    | `lane_rel` | From the offset with the recorded lane width, else 3.5 m: ego (up to 1.75 m), next left / right (1.75-5.25 m), farther |
    | `direction_rel` | same (< 20 deg), oncoming (> 160 deg), else crossing; stationary objects flagged separately |

    This is an approximation: wrong when ego changes lane, at junctions and with unusual lane widths. Exclude ego lane changes at first. Use real lane
    labels later if the test set has them (unknown).
  - To add, sensors: time offset between sensors; camera blur / exposure only if a question needs it.
  - **Principle:** store raw facts (metres, degrees, counts), never buckets. A new question is then a new query, not a new run.
  - For 1v5r, load the reference lidar for **evidence only** (`--with-lidar`, never a model input): it tells "nothing to see" from
    "visible but missed".
  - *Done when* every column has a fill rate and 20 randomly picked objects were checked by eye in the Player.
- **D3a. Question catalogue** ⬜ One reviewed file per question, in git: id, version, the question in words, which objects (SQL), metric, minimum number
  of objects and sequences, optional limit, and whether it is a gate or information only. One command answers all questions for one or two runs.
  - Every answer shows the value, 95 % interval (bootstrap by sequence), number of objects and sequences, the change to the last release, and the
    **worst sequences** with links into the Player.
  - The two owner questions already work as plain SQL on `synthetic_v1` (2026-12-21, simple arc instead of the driven path). No real-data result
    yet: `real_dyo_tiny_v1` holds only misses and no matching objects.
  - Starter list:

    | # | Question | Metric |
    |---|---|---|
    | 1 | Oncoming cars, next lane, within 40 m | recall, position and speed error |
    | 2 | Cars parallel to ego in the neighbour lanes: predicted sideways? | share with yaw error 45-135 deg; share flipped (> 135 deg) |
    | 3 | Cars in the ego lane, within 80 m, also stopped ones | recall, distance error, frames until first detection |
    | 4 | Objects while ego turns sharply | recall, yaw and position error against straight driving |
    | 5 | Crossing pedestrians and cyclists within 40 m | recall, speed error |
    | 6 | Cut-in: object moves from the next lane into the ego lane | recall, sideways speed error |
    | 7 | False positives in the ego lane within 60 m | number per hour, longest duration |
    | 8 | Objects after an occlusion | frames until found again, id switches |
    | 9 | Trucks and buses beside ego | recall, length error |
    | 10 | Night, rain, each against day / dry | same metrics, difference |

  - **Level 2+ groups** (order = proposal; limits from `scenario_study/01_levels_and_capabilities.md` are starting values, not requirements):

    | Function | What perception must get right |
    |---|---|
    | Follow and brake (ACC / AEB) | lead vehicle incl. stopped, distance and speed error, pedestrians and cyclists in the path, false objects in the ego lane per hour |
    | Lane change | next lanes beside and behind (rear ~100 m), speed of fast approaching cars, neighbour yaw |
    | Lane keeping in traffic | side position and yaw of neighbours, trucks beside ego, cut-in and cut-out |
    | Highway range | vehicles to ~200 m ahead. The current range ends at 192 m ahead, 96 m behind (F-172) |
    | All functions | stable ids, time until first detection, same quality at night and in rain |

  - Traps: question 2 looks only at matched boxes, so always show the misses next to it; a sideways box still counts as "found" today, because matching
    uses the centre distance.
  - *Done when* the starter list runs from one command and a hand count on 2 sequences gives the same numbers.
- **D3. Pain-point report** ⬜ One command, one page: the top weak spots, ranked by cost, in three lists: **misses, false positives, box quality**
  (position, size, yaw, speed, class).
  - Fixed one- and two-factor slices first (class x range, class x ego yaw rate, ...), no automatic slice search in v1.
  - Each slice shows: metric, difference to the rest, number of objects **and sequences**, 95 % interval (bootstrap by sequence), and **cost** =
    the overall gain if this slice performed like comparable objects outside it.
  - Slices overlap, so costs do not add up; the report says so. Slices with < 30 objects or < 5 sequences are marked "not enough data".
  - Find weak spots on one half of the sequences and confirm them on the other half.
  - *Done when* a planted weakness in a synthetic run comes out first, and the owner agrees that the real top 3 are worth investigating.
- **D3b. "What if the predictions were different?"** ⬜ Change the saved predictions, recompute the score, no retraining and no GPU. Two kinds, never mixed:

  | Kind | Examples | Tells us |
  |---|---|---|
  | **Upper bound** (uses GT) | correct all yaw / size / position / speed / class errors; remove duplicates; remove all false positives; add the missed objects | Which error type is worth the most points |
  | **Realistic** (no GT) | threshold per class or range, score calibration, duplicate removal, minimum track length, filling 1-2 frame gaps, smoothing size and yaw | What post-processing could gain without retraining |

  - Report every change overall and per slice, with the misses or false positives it adds. Tune on one half of the sequences, report on the other.
  - Gap filling and smoothing that look ahead are for offline GT only; for 1v5r use past frames only.
  - *Done when* one table ranks the changes by score gain, and an unchanged copy of the predictions gives exactly the original score.
- **D3c. Improvement finder** ⬜ (after D3a and D3b) User sets a target and limits; search, confirm on other recordings, check if fixable. Design and stop rules:
  [OPTIMIZER.md](archive/OPTIMIZER.md).
  - *Done when* it finds a planted weakness, reports none on shuffled results, and names one real weak spot that experts had not named.
- **D4. Cause test for the top 3** ⬜ Sort every miss of a weak spot into the first step where it was lost:

  | Step | Question | Points to |
  |---|---|---|
  | 1 Label | Is the ground truth right? (sample by eye, W8 label review) | label clean-up |
  | 2 Sensor | Did any model input see the object? | sensor setup, accumulation, future frames |
  | 3 Proposal | Was any query near it? | query placement, number of queries |
  | 4 Score | Was there a box, but below the threshold or suppressed? | loss balance, training data, calibration |
  | 5 Box | Was it found with a wrong position, size, yaw, speed or class? | decoder refinement, ego motion |
  | 6 Time | Was it found before and then lost? | memory, ego motion in memory |

  False positives use the existing FP categories. Then confirm the suspected cause with one intervention (What-if, sensor drop, memory off).
  - *Done when* each of the top 3 has a card: weak spot, cost, step split, tested cause, 5 example links, proposed fix, expected gain.
- **D5. Fix one and prove it** ⬜ Change one thing, retrain, run the same report and the Regression check on the same objects.
  - *Done when* the target slice improves beyond its interval and no other slice gets worse beyond the limits of the Regression check.
- **D6. Repeat on the GT model** ⬜ Same steps with the lidar GT config and manual labels only.
  - First run the F-58 check (`gtdebug_capture.check_lidar_nan`).
  - *Done when* the open GT ideas (multi-sweep lidar, future frames, ego motion in memory) are ordered by measured cost.

- **D7. Release gates** ⬜ The scorecard of D3a for a release candidate, one page.
  - Results: **pass**, **fail** or **not enough data** (never a silent pass). A gate has an absolute limit, or "not worse than the last release".
  - Pass only if the whole 95 % interval is on the good side of the limit; if the interval crosses the limit, the result is "unclear" and needs more data
    or a decision.
  - Start with about 10 gates and keep the rest as information: with many gates, some fail by chance.
  - Set limits from 2-3 earlier releases, not from wishes. Freeze questions and limits before a candidate is evaluated.
  - Later: put stable gates into the standard evaluation. Its combined-metric files already have a `required_performance` field.
  - *Done when* two past releases get a scorecard and the owner agrees with the verdicts.
- **D9. Same facts for the training data** ⬜ (after D7) Run layer 1 on training data, so that a weak spot leads to "how many examples do we have, and where are
  more?". Start with label facts only (no sensor points), on a sample.
  - *Done when* one weak spot from D3 is explained, or ruled out, by its share in the training data.
- **D8. Databricks-style access** ⬜ In three steps; each step uses the same tables and the same questions:

  | Step | Access | State |
  |---|---|---|
  | 1 Local | SQL tab and CLI (DuckDB on Parquet), saved cohorts, links into the Player | exists |
  | 2 Notebook | A small read-only Python helper: SQL in, table out, for free analysis and plots | to build |
  | 3 Team | Publish the tables to Databricks (Delta) for shared SQL and dashboards. The project already has Databricks publishers to learn from | needs workspace, catalog and data approval (U-02, U-05) |
  | 4 Service | Shared read-only service for everyone, as W36 R-07 (M-61): login, limits, no write route | needs hosting place and data approval (U-05) |

  - Keep to SQL that both DuckDB and Databricks understand, and test the question catalogue on both.

**Requirements before code (owner 2026-12-21):** [../MODULE_REQUIREMENTS.md](../MODULE_REQUIREMENTS.md) (agreed), [../MODULE_INTERFACE.md](../MODULE_INTERFACE.md) (in review).
**Framework first (owner 2026-12-21):** [FRAMEWORK.md](archive/FRAMEWORK.md) sets the design and the order of its parts; fixing single model issues comes later.
**Foundation (D2):** [STATE_METADATA.md](archive/STATE_METADATA.md), steps M0-M5; properties in [SENSOR_STATE_CATALOGUE.md](archive/SENSOR_STATE_CATALOGUE.md).
**First real question:** [ERROR_BUDGET.md](ERROR_BUDGET.md) on one saved 1v5r run, with the code that exists today. The GT model can follow in parallel with the same steps.

**Order.** Start with the dumps from the existing recompute; Azure (D1 route B) is an option for the full set. No code during the restructuring. After the restructuring: D2 relation-to-ego columns -> D3a with 5 questions -> D3 / D3b -> remaining D2 columns -> D4. D7 follows once
two releases have been answered; D8 step 3 comes last. New code goes into the module `modules/sensor_state/` (owner 2026-12-21), which takes over `evidence/` without loss (M-63).

## Risks
| Risk | Handling |
|---|---|
| Recompute may be slow for 350 sequences: 0.38 frames/s reading and ~11 s per captured frame were measured on remote data (W33, before the later speed-ups) | Route B for the full set; route A only for selected sequences |
| Auto labels can carry the errors of the GT model that made them | Manual labels for all conclusions; auto labels only for hints |
| A slice shows correlation, not cause | D4 is mandatory before a fix |
| Test frames are ~2 Hz, the car runs at ~15 Hz (F-101) | Do not draw conclusions about 15 Hz behaviour from this test set |
| Endless slicing on the same test set | Fixed slice list, find / confirm split |

## Still open for the owner
1. Only if route B is wanted: can the Azure evaluate job take `--overrides` and run on one GPU?
2. Which score should D3b try to raise: the official combined score, or recall and precision at a fixed threshold?
3. Which 5 questions come first, and which are gates? (starter list in D3a)
4. Which Level 2+ functions are planned (highway only or also city, hands-off, automatic lane change)?
5. The exact list of the 350+ manually labelled sequences (D0 freezes it).

## When this branch goes to main
The branch carries more than W47: the `sensor_state` module and the agents and skills for all of gt_rw. It merges when **all** of these hold (owner, 2026-12-21:
"merge once we reach good quality"):

| # | Gate | Check |
|---|---|---|
| 1 | Rebased on the latest main, no conflict left | `git rebase main` clean; roadmap rows W36, W38, W47 each once |
| 2 | gt_rw fully green | `uv run python tools/dev/check.py` (incl. frontend, layers, supplier names) on the branch, on Linux |
| 3 | Module green | both `sensor_state` packages: tests, ruff, architecture, copy, scanner, privacy; real-sample tests with the local split |
| 4 | Part 1b reviewed | independent review of the decisions DR-01 to DR-21 in code; findings fixed or recorded as cards |
| 5 | Agents and skills current | names and commands in the skills match the code (card S0.4); every path they cite exists |
| 6 | No gt_rw behaviour change | `modules/` imports nothing from gt_rw and gt_rw nothing from `modules/` (until the plug-in card S4.1) |
| 7 | Main's duplicate W47 notes cleaned | the uncommitted W47 edits in the main checkout's `roadmap/` are dropped or replaced by this branch's version (with the owner) |
| 8 | Owner accepts | the owner reads BIG_PICTURE.md, DECISIONS.md and the cards and agrees |

After the merge: replace the first W47 entry in `roadmap/BACKLOG.md` with a short summary that links here, update the W47 rows in `roadmap/README.md` and
`roadmap/REQUESTS.md`, and check every path named in this plan.

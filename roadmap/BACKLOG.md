# Backlog: what is still to be implemented

> **What is happening now and next: [docs/OVERVIEW.md](../docs/OVERVIEW.md).** This page is the archive of work items with their acceptance criteria. New topics get a line in the overview and a plan page.

Ordered by priority. Each item has acceptance criteria so "done" is unambiguous. Status marks match [README.md](README.md).

## Guiding philosophy: build it like an independent vendor, integrate it as a patch

This applies to every item below.

We build the workbench (backend, frontend, capture adapter, tools) as if a third-party company had been
given the job. It is a separate product with its own repository, environment, tests and docs. It does
not depend on being inside the GT project. Because we know the full reference code, we can still design
the delivery so that the owner can integrate it with little effort.

What this means in practice:

1. **Standalone first.** Each feature runs and is tested in the workspace alone, on synthetic data or on
   schema-v1 bundles. A feature is not done if it only works when copied into the reference.
2. **One narrow integration surface.** The tool reaches the GT code only through `adapters/`. Those adapters
   use public entry points, forward hooks and config, not edits. Everything else talks to the
   versioned data schema in `schemas/`. When a new touch point is needed, it is written down in the change set.
3. **Delivery as a patch.** Anything that belongs in the reference ships as a change set in
   `integration_package/changesets/`. The workspace turns that change set into a reviewable
   `integration_package/patches/<name>.patch` plus a manifest. The owner applies it; nothing is applied
   automatically (PROJECT_RULES §4).
4. **Reversible and verifiable.** Every patch has a pre-apply check, a validation procedure and a rollback
   (`git apply -R`). The manifest records hashes so the owner can confirm what was applied.
5. **Prefer additive changes.** New files in a separate folder are better than edits to existing files.
   An edit to an existing reference file needs a decision record in `docs/decisions/`.
6. **Use what we know of the code.** We have read the reference, so each change set names the exact
   target paths, the config entry points and the expected behaviour. The integration guide is specific
   to this codebase, not generic.
7. **Best-in-class tools, chosen on the record.** Like a strong vendor, we use the leading, stable, actively
   maintained tool in each area: no hand-written replacement for a mature library. Each choice and the
   alternatives considered are recorded in
   [../docs/decisions/0003-technology-stack.md](../docs/decisions/0003-technology-stack.md). Any "why not X?"
   goes into its register and gets a written answer. The stack is re-checked every quarter (next: 2027-02-28).
   Stdlib-only code is kept only where it is the better engineering choice: the integrity and patch tools, and the
   capture adapter that ships into the GT project.

How to integrate: [../integration_package/README.md](../integration_package/README.md).

## Handover: move to the target and continue with Copilot? (assessment 2026-12-20)

**Short answer:** yes, it can move now. The code is on `main`, the tests pass and nothing is half-built. Almost everything that remains open
is real-data checking, and that can only happen on the target. Before the move, a short hardening pass (H1-H5, about one session)
would make Copilot-driven work safer. After the move, a few areas should still go to a stronger model or a careful human review (list
below).

**State at handover**
- Every owner request of this period is built. Each is marked ✅, or 🟡 "built, fake-tested", in REQUESTS.md. 15 items wait for the A6000 (🎯).
- **Tests:** the backend suites pass and the frontend runner passes 846/846. The pre-commit hook runs integrity, ruff (ratchet at 508) and pyrefly (0).
- **Still missing:**
  - no CI;
  - a few flaky tests (see H2);
  - some files are large: `run_capture.py` 2.4k lines, `launcher.py` 1.9k, `player.js` / `launcher.js` 1.3k.
- **Built but never run on the real model / data:**
  - 1v5r passes 1-2 (W38);
  - surround (W45);
  - AEB report / overnight (W39);
  - profiling and the bench (W42);
  - radar scans (W41);
  - storage on real runs (W44);
  - Model Forensic on real Azure (W43);
  - `-1` frames and shuffle;
  - layouts / gadgets with real images.
- **Agent instructions:** `AGENTS.md` and `.github/copilot-instructions.md` exist (last updated 2026-12-18). They don't yet name the feature packages added after that date, and they don't list the danger zones below.

**Hardening pass before the move (best done with Opus; step-by-step plan: [HANDOVER_PLAN.md](HANDOVER_PLAN.md))**

**H1. Overview ResizeObserver leak (Now #4) ✅ (2026-12-21; other tabs: PLUGIN_MIGRATION_PLAN P1.6)**
- A real leak in a tab used every day.
- It is small, but a subtle lifecycle fix.

**H2. Flaky tests ✅ (2026-12-21: hang watchdog reproduced and fixed in the test (CPython 3.13 async-exception window at a `with` body's back-jump; product code that spins in a bare loop inside a deadline scope could in theory hit it too); AEB argv race pinned (run id / seed from `date`); mf_bridge not reproduced, env handling hardened; update_ext background fetch thread joined between tests)**
- The three tests:
  - `test_hardware_guard` (hang watchdog under load);
  - `test_aeb_isolation` (a one-second argv race);
  - `test_mf_bridge_setup::test_setup_posts_are_gated` (failed once in the full run on 2026-12-20, then passed alone).
- **Why it matters for Copilot:** a weaker agent "fixes" flaky tests by loosening them.

**H3. Agent instructions for the target ✅ (2026-12-21: module map, product rules, danger zones in AGENTS.md §5)**
- Bring `AGENTS.md` / `copilot-instructions.md` up to date with:
  - a module map, one line per feature package with its `features/*.md` page;
  - the Linux commands: run the backend, the test suites, and the frontend runner URL;
  - the danger-zone list below, with "ask before changing" rules;
  - the rule that a feature is a switchable package, off by default (`keep-workbench-modular`).

**H4. One local quality gate ✅ (2026-12-21: `check.py` runs the frontend suite in headless Chrome / Edge)**
- `tools/dev/check.py` (or a `make check`) runs ruff, pyrefly, all pytest suites one by one, and the frontend runner in headless Chrome.
- One command that Copilot must run green before a commit: this stands in for the missing CI (PR5).

**H5. Optional: split the two largest files ➡ replaced by the plugin migration (decision 0013; PLUGIN_MIGRATION_PLAN phases 5-6)**
- `run_capture.py` and `launcher.py`, so that Copilot edits touch smaller units.
- Only with the existing tests as the safety net; skip if time is short.

**After the move: what Copilot can own, and what needs a stronger review**
- **Copilot is fine for:**
  - fixing what the A6000 checks find in the UI, docs and settings;
  - new plots and panels inside an existing tab;
  - layouts and gadgets presets;
  - the commands scripts' defaults;
  - adding studies to the registry;
  - small backend routes that follow an existing extension.
- **Stronger model or careful review for (the danger zones):**
  1. **Capture adapter and model hooks** (`adapters/capture`, `adapters/live`, head replay, surround, radar scans). A wrong hook silently changes the model's input or output. Every change needs the bit-identity check: run with and without it, and compare `kept` and the detections.
  2. **Security-gated bridges:** `launcher.py`, the `mf_bridge` package, the storage trash / slim / empty, and the AEB jobs. Path containment, the `is_special` screen, confirmation of the program identity, and same-origin checks. A "simplification" here opens a hole.
  3. **Jobs, caches and concurrency:** `jobs/`, `resources/`, `parallel.py`, the guard. Deadlocks and leaks only show under load.
  4. **Schema and evidence store:** `schemas/` and the evidence materialisation. A schema bump breaks old bundles.
  5. **Integration change sets** for the reference (PROJECT_RULES §4).
- **Decision rule:** if a target check fails in zone 1 or 2, or a fix needs more than about 50 lines across several packages, bring in Opus (or review the diff line by line yourself) before merging.

## Now (next work items)

### W63. The overnight run is easy to follow, repeat and stop ✅ (to be seen on the A6000) (owner request 2026-12-29, from the first run of 340 recordings on the A6000)
- ✅ **Follow:** progress while the scene facts are built (v5.361, v5.363; to be seen on the A6000).
- ✅ **Long paths readable** (2026-12-30: `components/fullText.js`, hover and keyboard focus, fields and closed lines). The Checkpoint field cuts a long path. Hover (and keyboard focus) shows the full path, and the box uses the free width.
  The same for every path field of Run Control. *Done when:* a path of 200 characters can be read completely without copying it, also in the summary line.
- ✅ **Every start has its own results folder** (2026-12-30: `tools/sensor_state/run_folder.py`, plan and review in `worklog/run_folders.md`; tested with a stand-in evaluator, to be seen on the A6000). Below the chosen results folder: one folder per run with date and time (`20261229_213204`). A start
  goes on with the newest unfinished one **if model, data and options are the same**; the form has "Start from the beginning" for a new one.
  The scene facts are **not** in it: they do not depend on the checkpoint, take over an hour and are shared.
  *Done when:* stop and start goes on in the same folder; "from the beginning" evaluates everything again in a new one; another checkpoint never goes on in
  an old folder; the form says before the start which folder it will use; folders of today can still be opened. Builds on `worklog/results_folders.md`.
- ✅ **Stop in one click where the run is seen** (2026-12-30: beside the log and above Start; a child that does not listen is ended after 8 s, leftovers outside the group too; to be seen on the A6000). Today it is a small square in the list of runs. A visible *Stop* belongs beside the log of the
  running job and beside "GPU busy". It says that finished parts are kept, and shows "stopping" until all processes are gone.
  *Done when:* two clicks at most from any Run Control view, also after a reload, and no process of the job is left.

### W64. The overnight run says why the evaluator failed ✅ (to be seen on the A6000) (owner request 2026-12-30: "I won't have to read the code to know what is exit 2")
- Reason in words with the exit code and the last lines of the log; the evaluator's options are tried before the hour of scene facts; three parts that fail the same way
  end the evaluation; a progress line inside a part; failures red and first in Run Control; no estimate from a rehearsal that evaluated nothing.
  Plan, review and what was left out: `worklog/evaluator_failures.md`. *Done when:* the next failure on the A6000 is understood from one photo of the log.

### W65. GT quality tab: is the ground truth itself right? 🟡 (owner request 2027-01-01; built, real data pending on the A6000)
Plan and state: [worklog/gt_quality_tab.md](../worklog/gt_quality_tab.md). The doubts behind it: [CONCERNS.md](../docs/improvement_plans/CONCERNS.md).

**Accept when:** the tab answers on the 340 evaluated sequences without a new night; every finding opens the player at its frame; the checks over the training data start from the tab and show their result there; a doubt without a check is listed as open, never as fine.

### W47. Performance diagnosis: find where the model loses quality, then decide what to fix ⬜ (owner request 2026-12-21)

**Vision (one page, for other teams):** [W47_VISION.md](W47_VISION.md)

**Status (2026-12-21, owner: "proceed with code generation, then merge"):** design done, first code merged.
* **Built:** module `modules/sensor_state` (facts per labelled object: spine, motion, radar, lidar; store with manifests, workers, CLI contract,
  plug-ins) and plug-in `modules/sensor_state_loomy` (reads the project's Loomy test data and gt_rw mirrors). 152 + 24 module tests, real-sample
  numbers checked. Agents and skills for all of gt_rw ([docs/runbooks/AGENTS_AND_SKILLS.md](../docs/runbooks/AGENTS_AND_SKILLS.md)).
* **Approach (DR-22):** facts computed once per test set on CPU next to the data; evaluations only save predictions with the project's existing
  saver; both joined by keys. A Loomy dataset with these facts is the end state once the facts are proven.
* **Documents:** [feature_development/sensor_state_evaluation_platform/](../feature_development/sensor_state_evaluation_platform/README.md):
  BIG_PICTURE, MODULE_INTERFACE, IMPLEMENTATION_CARDS, TARGET_TRIAL, W36_TO_W47; module `docs/DESIGN.md`, `docs/DECISIONS.md` (DR-01..DR-22).

**Next (cards in IMPLEMENTATION_CARDS.md, in this order):**
| Card | What | Who |
|---|---|---|
| S1.7 | **Target trial** on an A6000 subset (TARGET_TRIAL.md): mirror, build facts, check, save predictions, timing for the full set | owner + Copilot |
| S1.6 | Data check on 1v5r data (label set, track ids, clock); fill profile `1v5r` | Copilot |
| S1.1-S1.5 | Facts: camera view, history, lane and direction, scene (time of day, weather), ego motion | Copilot |
| S2.1-S2.5 | Runs (import saved predictions), matching strict and relaxed, match sets; S2.5 waits for I-4 (which score judges a release) | Opus + Copilot |
| S3.1-S3.5 | Questions and answers: question files, SQL subset, measures with bootstrap, the 10 starter questions, error budget | Opus + Copilot |
| S4.1-S4.3 | Hosts: gt_rw plug-in tab (separate process), Model Forensic, Databricks views | Copilot + review |
| S5 | Take over gt_rw `evidence/` with a parity test | Copilot + review |
| R0-R9 | Radar quality features: see **W47-R** at the end of this item | owner, Opus, Copilot |

**Open points left by part 1b:** mirror reading tested only on a synthetic layout; `--workers` not tested through the CLI; fact-source hash covers
only the fact module and two helpers; Spark views use `UNION ALL BY NAME` (DECISIONS.md note). gt_rw's full `tools/dev/check.py` not yet run on
the merged code (the module is outside the product folders).

**Owner questions:** which score judges a 1v5r release (I-4); which reserved interface to detail first (IF-02 suggested); which Copilot variant on
the target; who may see `split_hash` in shared tools (before IF-16/IF-17).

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

#### One home: Model Forensic + gt_rw
| Tool | Owns |
|---|---|
| **Model Forensic** | Which run? Azure ML runs, metrics over training, configs, download of checkpoints and evaluation files |
| **gt_rw** | Why does it behave like this? Recompute, sensor state, matching, slices, pain points, cause tests, regression check |

The link is the existing Model Forensic bridge (W43). No third tool and no new repository.

#### Compared with the old sensor state plan (W36, SSP-0..5)
Same foundation, different order. The old plan built a platform; W47 starts from the questions and builds what they need. Source: branch
`feature/sensor-state-platform`, `feature_development/sensor_state_evaluation_platform/`. Take over its G-xx / U-xx lists before retiring it.

| Old plan | In W47 |
|---|---|
| SSP-0 baseline | done |
| SSP-1 sensor state on the real test set | D2, plus lane and direction columns |
| SSP-2 keep predictions + GT of an evaluation | D1 |
| SSP-3 metric registry, compare two runs | **D3a question catalogue** (a question = a saved metric) |
| SSP-4 Databricks, shared hosting | D8, after the questions have proved useful locally |
| SSP-5 promotion into the standard evaluation | D7 release gates |
| not in the old plan | cost ranking (D3), what-if on predictions (D3b), cause test (D4) |

#### Three layers: facts once, evaluation light, questions free (owner idea 2026-12-21)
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

#### Hypothesis check (what this makes possible)
A hypothesis is a question with an expected result: claim, objects, metric, expected direction, and a **control group that should not change**.

| Change to the model | Look at | Control |
|---|---|---|
| Longer range | recall and position error per 20 m, up to the label limit; old and new model on their common range | near range must not get worse |
| More radar features | speed error, split into along / across the line of sight, by radar points on the object | objects without radar points: little change expected |
| Lidar sweeps, future frames | recall by lidar points, occlusion, ego yaw rate | well visible, near objects |

Compare the same objects in both runs. Explore on one half of the sequences and confirm on the other: with many live queries, some differences appear by chance.
Metrics cannot show what was never saved: predictions must be kept for the full model range and at a low score threshold.

#### What exists already (reuse, do not rebuild)
| Need | Have | State |
|---|---|---|
| Sensor state: scene / frame / object / track tables, queryable with SQL | `evidence/`, Query & Cohorts tab (W13) | synthetic data only |
| Slice metrics with intervals, FP categories, two-run comparison | `cohort-eval`, `forensics` (W13) | synthetic only |
| Metric definitions, matcher and statistics | `docs/research/evaluation_study.md` §6 (W16), written for GT | design; matcher M1 not built |
| Cause analysis of one detection | FP backtrace, Sparse internals, What-if (W18-W21) | synthetic; GPU checks open |
| Before / after check | Regression check tab (MI-T-06, W37) | synthetic only |

So the gap is **real data, a ranked summary and tested causes**, not another metrics engine.

#### Work items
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

  - Keep to SQL that both DuckDB and Databricks understand, and test the question catalogue on both.

**Order.** Start with the dumps from the existing recompute; Azure (D1 route B) is an option for the full set. No code during the restructuring. After the restructuring: D2 relation-to-ego columns -> D3a with 5 questions -> D3 / D3b -> remaining D2 columns -> D4. D7 follows once
two releases have been answered; D8 step 3 comes last. New code goes in as plug-ins on `evidence/`.

#### Risks
| Risk | Handling |
|---|---|
| Recompute may be slow for 350 sequences: 0.38 frames/s reading and ~11 s per captured frame were measured on remote data (W33, before the later speed-ups) | Route B for the full set; route A only for selected sequences |
| Auto labels can carry the errors of the GT model that made them | Manual labels for all conclusions; auto labels only for hints |
| A slice shows correlation, not cause | D4 is mandatory before a fix |
| Test frames are ~2 Hz, the car runs at ~15 Hz (F-101) | Do not draw conclusions about 15 Hz behaviour from this test set |
| Endless slicing on the same test set | Fixed slice list, find / confirm split |

#### Still open for the owner
1. Only if route B is wanted: can the Azure evaluate job take `--overrides` and run on one GPU?
2. Which score should D3b try to raise: the official combined score, or recall and precision at a fixed threshold?
3. Which 5 questions come first, and which are gates? (starter list in D3a)
4. Which Level 2+ functions are planned (highway only or also city, hands-off, automatic lane change)?
5. The exact list of the 350+ manually labelled sequences (D0 freezes it).

### W47-R. Radar quality features for 1v5r: check, load, integrate, verify ⬜ (owner request 2026-12-22)
Part of W47, not a separate track. Joins W37 items 2, 5 and 8, W40 P5, W41, OPP-31 and I-07..I-09.
Evidence so far: [07_radar_field_check.md](../docs/model_improvement/07_radar_field_check.md) (2 recordings, points only, no model run).

**Idea in one line:** the radar tells us how sure it is about each point's direction, and we throw that away. A wrong direction gives
standing things a false speed.

**Goal.** Know whether radar quality fields make 1v5r better, by one prediction written down before each step.

| Card | What | Who | Done when |
|---|---|---|---|
| R0 | Confirm with the radar team: quality = trust in the angle model, as in public radar interfaces? Is there also an angle variance? **Does the vehicle interface provide them?** | owner | Answer noted here. "Not on the vehicle" stops R6-R8 for that field |
| R1 | Repeat the field check, value ranges included, on 50+ sequences of the 1v5r data (both generations, day / night / rain, turns), interval by sequence | Copilot | Azimuth quality still separates low and high angle error in both generations, or the idea is dropped |
| R2 | `sensor_state`: add azimuth quality per object to `object_radar`; take the expected speed along the line from the **radar**, not from the vehicle origin (version 3). Needs the radar positions from the reader | Copilot + review | Hand-calculated corner-radar test; speed difference on the sample not worse than 0.11 m/s |
| R3 | **Link to the model's errors** (H-VEG-3): azimuth quality in false-positive, missed and correct boxes, same range. Tab "Radar attributes" (W40); Loomy captures first need W37 item 2 | owner + Copilot | AUROC with interval by sequence. No difference: no training for MI-03 |
| R4 | **Does the model use radar at all?** Evaluate with radar off, and with one radar feature shuffled among the points at a time | Copilot | Loss per feature, by range and inside / outside the camera view |
| R5 | Fix first what is known to be broken: dropout path (F-56, F-62, F-63, F-64), height scaling (F-97) | Opus + review | One change set each; measured against 3 baseline seeds |
| R6 | Change set: optional extra radar fields in the **loader** (no new dataset needed where the PCD has them). Append at the end, off by default, neutral value when missing, 5R filter before the cap | Opus designs, Copilot | Off: model input bit-identical. On: old datasets keep every point |
| R7 | Voxelizer takes the new features, scaled per generation; new weights start at zero | Opus designs, Copilot | Start of finetuning gives the same output as the baseline |
| R8 | Train: baseline, + direction from the radar (speed split into x and y; +3.8 mAP published on another dataset), + azimuth quality, + SNR. One at a time, 3 seeds each | owner | Decision per feature by the rule below |
| R9 | New Loomy dataset with the fields and radar positions (W37 item 8, W40 P5) | owner + Loomy team | Only if R8 passes, or R1 finds datasets without the fields |

**Order.** R0, R1, R2 and R4 now, in parallel. R3 after captures exist. R5 before R8, else a new feature is measured on a broken path.
R6-R8 only with a pain-point card (W47 rule).

**Prediction for azimuth quality (written 2026-12-22, before any run).**
| | Expect |
|---|---|
| Better | side-position error and speed error of objects seen mainly by radar; fewer false slow movers beside the road |
| Unchanged (control) | objects without radar points; objects straight ahead in the camera view |
| Must not get worse | recall of pedestrians and bicycles: weak echoes also have low quality |
| Proof of cause | shuffling azimuth quality in the trained model removes the gain |

**Decision.** Keep a feature if the gain exceeds the spread of the 3 baseline seeds, the control group is flat, no class loses recall beyond that
spread, and the shuffle removes the gain. Explore on one half of the sequences, confirm on the other.

**Not planned:** hard filters on quality or SNR; feeding raw radial velocity; all fields at once.

### 1. Finish and verify the frontend MVP ✅ (done 2026-11-29 on synthetic runs; save/export to be exercised once in the browser)
- **Scope:** shell, Overview, Detections, FP/FN Investigation, Queries, Tracking, Compare, Sessions.
- **Acceptance:**
  - The workbench opens at `http://127.0.0.1:8765/` with `synthetic_baseline` and has no console errors.
  - Every tab renders, linked selection works (selecting an FP updates the inspector, query, microscope and track views), frame navigation and keyboard shortcuts work, and dark and light themes are both readable.
  - The FP investigation shows the evidence cards and hypothesis badges labelled "hypothesis".
  - Compare shows improved/regressed detections between `synthetic_baseline` and `synthetic_improved`.
  - `tests/frontend/` passes in the browser.
  - `frontend/README.md` is written.

### 2. Workbench user guide ⬜
- **Acceptance:** `docs/workbench/USER_GUIDE.md` covers setup, starting the backend, generating synthetic data, and a walkthrough of an FP investigation with screenshots.

### 3. Large-sequence performance check (V7) 🟡 measured on synthetic scale runs (docs/research/scale_benchmark.md, W32); the A6000 numbers are open
- **Acceptance:**
  - A synthetic run of 1000 frames loads.
  - The summary completes in under 10 s.
  - Frame switching takes under 100 ms warm.
  - Backend memory stays bounded (LRU caches capped).

### 4. Overview leaks ResizeObservers ✅ (2026-12-21, H1) (found 2026-12-20 in the Gadgets review)
- **Where:** `components/charts.js:423` via `tabs/overview.js:192/229/245`: 3 observers per visit are never disconnected (live 5 → 29 → 41 after ~40 tab switches).
- **Acceptance:** observer count stays flat over 50 Overview visits; chart `destroy` disconnects; a frontend test pins it.

## Next (needs the model machine: blocker B1)

### 4. First real capture ⛔
- **Acceptance:**
  - `adapters/capture/.../run_capture.py` produces a schema-v1 bundle from the local `dyo_ground_truth_loomy` tiny_test split with a real checkpoint (B2).
  - The bundle opens in the workbench.

### 5. Validation V1, V2, V3, V5 ⛔
- **Acceptance:**
  - Equivalence (capture on/off) is bit-identical or within 1e-6.
  - Shapes match `08_tensor_reference.md`, which is updated where inferences were wrong.
  - Recomputed projections equal the captured sampling grid.
  - Workbench TP/FP equals the reference `_match_boxes` on the same frames.

### 6. Confirm the remaining findings ⬜
- **Acceptance:** each reported finding in `11_findings.md` is either hand-verified (status "Confirmed") or rejected with a reason. Measurable ones (F-01 saturation, F-10 leak magnitude, F-32 eviction rate) get numbers from real captures.

## Later

### 7. Feature-map explorer tab ✅ synthetic (2026-12-06, `6828604`, features/feature_maps.md); real capture ⛔ B1
- **Scope:** the `fm.*` norm maps per sensor with image and BEV overlays, channel selection (needs full-level capture with channel subsets), and a multiscale comparison.
- **Done:** Feature maps tab (overlay, map only, Δ previous frame, multiscale, stats, BEV contrast in GT vs background, sequence chart) and `/api/x/featuremaps/`.
- **Open:** channel selection needs a capture change (channel subsets); not built.

### 8. Denoising explorer ⬜
- **Scope:** training-mode capture (DN groups, noisy boxes, DN predictions, matching), plus a tab comparing noisy input with predictions.
- **Note:** this needs the capture adapter extended to training-mode forward passes without optimizer steps.

### 9. Training diagnostics ✅ (through W15 loss balancing and W27 training probe; features/training_and_loss.md, features/training_timeline.md)
- **Scope:** parse Lightning CSV logs / captured training steps for loss components, UW sigmas, gradient norms and LR schedule. It also visualises F-04 (warmup).

### 10. Dataset-level error discovery ⬜
- **Scope:** FP clustering by class, distance, hypothesis and location; calibration per class; error heatmaps in BEV; ranked "worst sequences".

### 11. Advanced Research Challenge pass ⬜
- **Scope:** the independent ideation exercise from the owner's second prompt: what is unobservable today, at least 15 new debugging techniques, the ultimate FP workflow, automation ideas, and a ranked top 20.
- **Output:** `docs/research/ADVANCED_RESEARCH.md`.

### 12. Offline track refinement prototype (ROADMAP P1-4A) ⬜
- **Scope:** post-process captured detections per track (size consistency, yaw smoothing, gap filling), entirely in `experiments/`, with no model change. Measure against manual labels.

### 13. Model-change proposals (ROADMAP P0) ⬜
- **Scope:** one decision record per fix in `docs/decisions/` with the diff in `integration_package/patches/`. Each awaits approval (PROJECT_RULES §4).

### 14a. First integration change set: capture adapter 🟡 (built 2026-11-29; owner review and GPU validation remain)
- **Scope:** package `adapters/capture/gtdebug_capture` as a change set, following the guiding philosophy
  above. It adds files only and touches no existing reference file.
- **Target folder:** `gt_workbench/` (owner decision, 2026-11-29).
- **Acceptance:**
  - ✅ `make_patch.py build capture_adapter` produces a patch and a manifest (10 added, 0 modified).
  - ✅ `make_patch.py check capture_adapter` passes against the current reference.
  - ✅ The patch applies cleanly to a scratch copy and reverses to zero files.
  - ✅ The validation steps are written (`changesets/capture_adapter/INTEGRATION.md`).
  - ✅ Integrated mode: inside the project, the adapter reads `gt_workbench/gtdebug.toml`, protects the project
    and writes only below an output root outside it (4 new tests).
  - ⬜ The owner reviews and applies it. ⛔ Validation steps 2-3 on the GPU machine (B1).

### 14. Move to the best-in-class stack (T0-T4, decision 0003) 🔵 T0 ✅ done (uv, ruff, Pyrefly, pytest, hypothesis); T1-T4 ⛔ (B3)
- **Scope:** the migration plan in `docs/decisions/0003-technology-stack.md` §5:
  - T0: tooling (uv, ruff, pyright, pytest + hypothesis);
  - T1: FastAPI + Pydantic + numpy backend;
  - T2: Parquet + safetensors + DuckDB + Polars data;
  - T3: Vite + React 19 + TypeScript frontend with three.js, deck.gl, ECharts and TanStack;
  - T4: Rerun, FiftyOne and MLflow integrations (optional).
- **Acceptance:**
  - Each step passes the same API contract and schema round-trip tests as the stdlib v1. v1 keeps running until then.
  - Lock files pin exact versions.
  - Lint and type checks run in the pre-commit hook.
- **Blocked on:** B3, the owner's approval of the package list in §5. T0 is the cheapest and safest first step.
- **Quarterly:** re-check the landscape and the "why not X?" register (next 2027-02-28).
- **Re-validated 2026-11-30** (decision 0003 §7). All verdicts still hold, and two gaps are new:
  - `loomy_direct` decodes Parquet and Delta by hand, while Loomy itself uses pyarrow/deltalake/DuckDB. The hand
    decoder rejects ZSTD, LZ4 and deletion vectors.
  - The W24 remote sources and memory probing should use fsspec/adlfs (or the DuckDB azure/delta extensions) and
    psutil.
- **Order:** U1-U6, with no edits to files that have another session's uncommitted work.
  - **U1 ✅ (2026-11-30):** pyarrow 26.0.1 and deltalake 1.7.0 now sit behind `loomy_direct` (`arrow_engine.py`), with
    the stdlib fallback kept. They read ZSTD/LZ4/BROTLI and all encodings; deletion vectors, newer protocols and
    checkpoint-only logs go through deltalake. The equivalence tests pass, including all 13 real Loomy tables row for
    row.
  - **Next:** U3 (DuckDB for the evidence platform, no collision). U2 and U4 wait for the W24 work to be committed.

### W12. Sensor player (owner request 2026-11-29) ✅ (synthetic, `bb4c73f`)
- **Scope:** a player for Loomy data: radar/lidar points with every property, 3D labels, point and box inspection, colour/filter by any field, field statistics, and interpretation hints (radar RCS / Doppler / velocity, lidar intensity / reflectivity). Data enters via `run_capture --no-model` sensor export (schema 1.2). Design: `docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §1.
- **Acceptance:**
  - Synthetic sensor bundle in the player: BEV + 3D view and camera overlay.
  - Clicking a point shows raw and derived fields plus hints; clicking a box shows its point statistics.
  - Tests pass.
  - The export path is written (validated on the model machine later).

### W13. Evidence platform: query-first evaluation (owner brief) ✅ (synthetic, `50d15ba`)
- **Scope:** materialise scene/frame/object/track state, predictions, versioned matches and evaluation records into SQLite. Read-only SQL queries, cohort metrics, model comparison on identical populations, FP forensics. Brief: `docs/research/briefs/sensor_state_evaluation_platform_prompt.md`. Design §3.
- **Acceptance:**
  - Materialise synthetic runs.
  - Query `object_state` by side, distance and FoV; cohort recall and precision with confidence intervals for two models.
  - FP categories and representative cases with deep links.
  - Read-only enforcement tested.

### W14. Studies (no AI) and local AI assistant ✅ (synthetic; 670 studies, 371 prompts)
- **Scope:** a registry of deterministic studies (target: hundreds, many parametrised) with findings and "how to read / what to do" hints; works without GT where possible. A local OpenAI-compatible assistant (`127.0.0.1:8081/v1`) with a prompt library of hundreds of templates. Design §4.
- **Acceptance:**
  - Run all studies on a synthetic run.
  - Findings ranked, with drill-down links.
  - Prompt library browsable.
  - Chat works against a mock local endpoint in tests.
  - No non-localhost endpoint without an explicit config change.

### W15. Loss-balancing study and tool ✅ (`949cffa`)
- **Scope:** a code-grounded study of UW and loss balancing, plus a Training & Loss tab analysing training logs (effective weights, equilibrium, shares, schedule, clipping). Design §5.
- **Acceptance:**
  - Study doc written.
  - Tab works on a synthetic training log.
  - Parser for Lightning CSV logs tested.

### W16. Evaluation and metrics study ✅ (`eac6712`)
- **Scope:** all evaluations and metrics used for GT (evil, torch metrics, tracking), their definitions, pitfalls and inconsistencies, and recommendations for a GT-quality evaluation. Builds on DD-07.
- **Acceptance:** `docs/research/evaluation_study.md` with ranked recommendations.

### W17. Rerun export (optional) ⬜
- **Scope:** export a frame range of a bundle to Rerun (.rrd) for raw 3D viewing; the own GUI stays primary (design §6).

### W8. Data clean-up (backlog, owner request 2026-11-29) 🟡 label-quality tooling done on synthetic 2026-12-06 (features/label_quality.md: Insights → Label review, 5 new studies, `--label-defects`); open: ranking on a real dataset version, the decision record, manual-vs-auto noise, sensor-data defects
- **Scope:**
  - **Label quality:** duplicate or ghost boxes (extend the existing `sign_bridge_ghosts` filter idea), inconsistent class or size along tracks, track-ID breaks.
  - **Manual vs auto label noise:** 5% manual / 95% auto in training; find auto-label errors by disagreement with manual labels and the model.
  - **Sensor-data defects:** missing sweeps, calibration drift, timestamp skew, blooming, radar ghosts (see `docs/sensors/`).
  - **Label/observability mismatch:** boxes with zero sensor evidence.
- **Tools:** the sensor data explorer (per-object evidence, W5) and the GT-only capture mode; dataset-level statistics.
- **Acceptance:**
  - A ranked list of suspicious labels and frames for one dataset version, with evidence per item and an estimated share of affected samples.
  - A proposal (decision record) for automatic filters or relabelling.

### W34. Run Control and owner requests of 2026-12-01..04 ✅
- ✅ **Search inside the log** (owner request 2026-12-23): a search box in Run Control's Log card (find, next / previous match, only matching lines); built 2026-12-23 (`log_search.js`).
- **Standing rule** (owner request 2026-12-23): every new long-running command or server survives a dropped SSH connection and can be listed, followed and stopped cleanly (`GTWB_DETACH`, `commands/70_session.sh`, Run Control).
- Run Control tab: start / stop / re-run / delete commands, run manager table with fold-out details, live jobs as
  rows (features/run_control.md); commands 26_live_server.sh (What-if model server), 56_bundle_check.sh.
- Queries tab: filter by slot group(s) and state (decoded / TP / FP / kept in memory / tracked), more columns
  (features/query_explorer.md).
- Sensor Player: queries on the sensor data (BEV, 3D, cameras); model captures keep point clouds on request
  (features/sensor_player.md).
- What-if: fewer queries (`disable_slots`), real-model run pending on the A6000 (features/what_if_replay.md).
- What-if: the session (and an open still computing) survives leaving the tab and a page reload (2026-12-04).
- Head-only re-run of a whole run (W28): `EVAL_HEAD_INPUTS=1` saves the fusion-head inputs; `27_head_replay.sh` /
  Run Control "Head-only re-run" re-runs only the head with presets or What-if interventions (features/head_only_rerun.md).
- Settings redesigned like System Settings (sidebar, categories, everyday vs Advanced, inline controls); My configs
  (`configs.favorites`, star in every Config picker) (2026-12-05).
- Software Update in the GUI (2026-12-05): top-bar badge, Settings > Software Update (new commits, local changes,
  Update now = 05_update.sh as a job, Restart = server re-exec), stale-code banner. Verified end to end on Linux in
  throwaway clones (fetch, update job, stale, restart, new commit running).
- Run Control "Recent setups" (2026-12-06, owner request "store recent config / checkpoints / database path (local /
  azure) .. to load the last one"): every Start records its config + checkpoint + source + local data root (+ split,
  SHAs) in `form_memory.json` on the workbench machine; list above the form with Load / pin / forget, missing files
  marked, the untouched form opens with the last setup (Undo); Source per config moved from localStorage to the
  server (features/run_control.md). Verified on the Windows dev box through the memory methods and the browser; the
  real Start path (Linux) is pending on the A6000.
- Compute defaults (Settings > Compute: batch size, data workers, memory per capture) fill every Run Control form;
  "Save as my default" next to the fields (2026-12-05). Validation still runs one capture at a time (no batch).
- Validate a checkpoint (`24_validate.sh`): a config OR a preset (trifocal / GT, remote / local), never both; the
  six fixed validation entries became presets (2026-12-05).
- GPU use: `EVAL_PARALLEL=auto` (default) runs the config's eval batch_size_val captures side by side within free VRAM
  / RAM and merges the parts into one run (W33 step 3 completed; owner report: 5 % of 48 GB used).
- Config pickers: every config of the reference's `config_collection.py` (AST read, `configs.py`; file chosen in
  Settings > Model configs), grouped with a filter and builder / override info (features/run_control.md).
  Open: unregistered builder functions (e.g. the 1v5r GT configs on a feature branch) as `module:function` choices.
- File browser for checkpoint / folder fields (2026-12-06): Browse... opens an explorer of the model machine's allowed
  folders with the newest checkpoints first and keyboard navigation (features/run_control.md). Open: check on the
  A6000 box which folders the search should cover (add the experiments folder under Settings > Model configs >
  Checkpoint folders).

### W38. 1v5r as the default setup, done right 🟡 passes 1 and 2 built (2026-12-18); the A6000 verification is pending (decision 0006)
Owner request: keep 1v5r trifocal as the default, keep the lidar GT config supported, make sure the workbench treats 1v5r
correctly (plan: audit of 23 findings against the reference).
Pass 1 (built, tested off-hardware with `tiny_1v5r_gt` and stdlib fakes):
- defaults: `run_capture`, `tools/validate` (`--config-gt` / `--checkpoint-gt` for the lidar parts), `config/validation.toml`, Run Control (mono 1v5r added); docs lead with 1v5r, GT is the explicit lidar smoke test.
- `tiny_1v5r_gt` synthetic fixture (`profile online_1v5r_gt`: GT boxes, 32|256|192 slots, FOV sectors, F-61-style memory selection) next to the lidar `explain` fixture.
- FOV: camera-count aware `fov_border` / `out_of_view` (one camera no longer flags every detection), schema 1.5 `fov_metric_ranges_deg` / `label_stream` / `radar_detection_range`, breakdown dimension `fov_sector`, per-sector P/R in the run summary, Overview and `rc.per_sector_delta`.
- studies / evidence: `qs.emitted_once` (F-61), `sm.lidar_share` split from `sm.radar_share`, radar fallback for `high_sensor_evidence` / `sensor_disagreement`, `radar_only` renamed `radar_no_lidar` (alias kept).
- capture: profile `online_1v5r` notes, per-profile recorder defaults (`unsupported_birth` on radar points, provisional), `loomy_direct` refuses non-GT configs.
Pass 2 (built, tested off-hardware with fakes and `tiny_1v5r_gt`):
- B4: head-only re-run preset `radar_off` (= `drop_input` radar + `disable_slots` group radar keep 0: the sampled radar features AND the 32 radar queries); `drop_radar` is relabelled "radar features only, radar queries kept"; presets are filtered by the run's sensor groups (`GET /api/x/launcher/replay_presets`, `backend/gtdebug_backend/replay_presets.py`): Run Control greys out `drop_lidar` on a run without lidar, Start refuses it, `head_replay` refuses it before the model is built. W37 attribution reports `drop_radar` and `radar_off` side by side (`docs/model_improvement/05_study_protocol.md`, `06_ideas_register.md`).
- B6: gpuval live check L2.2 takes its no-op `scale_input` target (and the default sweep groups) from the feature maps of the run (first camera map), so on 1v5r it reports PASS / FAIL, not "not run".
- B7: radar heatmap proposals: a read-only hook on the head's radar head records per radar slot `r.prop.score` / `r.prop.center` (before parking) / `r.prop.parked` / `r.prop.ref_err` (+ `r.prop.heatmap` at level full, evaluation mode only), manifest `model.radar_proposals`; study `qs.radar_proposals` (parked share, parked slots that still detect, proposal score of TP vs FP radar detections, the capture check); Queries tab "Radar proposal" card; `tiny_1v5r_gt` carries synthetic proposals.
- Phase C: `run_capture --reference-metrics` (`EVAL_REFERENCE_METRICS=1`, Run Control advanced toggle; off by default) feeds the task's own `DetectionMetric` registries (full circle + one per FOV sector) and writes `manifest.reference_metrics`; the Overview shows "Reference evaluator" next to the workbench's own numbers. Skipped for `--source scene` (no labels); one capture at a time.
Not run on any real model: the frontend suites of pass 2 (`tests/frontend`: `test_launcher.js`, `test_queries.js`, `test_profile.js`, `test_reference_metrics.js`) were written but not run (no browser here).
A6000 verification (the checks written from reading the reference have never run): integrity verify before and after;
1) `VAL_PRESET=trifocal_remote VAL_CHECK=quick sh commands/24_validate.sh`; 2) `tools/validate/run_validation.sh` on the trifocal main config (S1, S3-S6; the tool path now runs E4 / R3 on it);
3) `EVAL_LEVEL=explain EVAL_POINTS=1 EVAL_PATCHES=1 EVAL_HEAD_INPUTS=1 EVAL_SEQUENCES=2 EVAL_FRAMES=40 EVAL_RUN_ID=v1v5r sh commands/25_eval_capture.sh`, then the explain report: slot groups radar 32 | learned 256 | memory 192, contributions over FC1 + radar, manifest `fov_metric_ranges_deg` / `label_stream` / `radar_detection_range` present, `qs.emitted_once` > 0 in dense scenes;
4) `27_head_replay` none-parity, `drop_radar` and `radar_off` (radar_off must switch off 32 radar slots; compare both on the same sequences); 5) `52_sensors_remote_config` and the sensor checks C0-C5 by eye; 6) `18_scene_probe`, a scene run and the Compare against the Loomy run; 7) `26_live_server` and `adapters/live/VALIDATION.md` L1-L3; 8) lidar regression `VAL_PRESET=gt_local_testdata`; 9) `EVAL_LEVEL=standard EVAL_SEQUENCES=2 EVAL_FRAMES=40` on a 1v5r config, then in the bundle `r.prop.ref_err` must be 0 (the hook repeats the model's selection; a non-zero value means torch.topk ties or another mode of `_radar_head`), `r.prop.parked` share plausible (1V-C1), and `qs.radar_proposals` runs; at `EVAL_LEVEL=full` check whether `r.prop.heatmap` appears (evaluation mode only); 10) `EVAL_REFERENCE_METRICS=1 EVAL_SEQUENCES=2` with a GT config: `manifest.reference_metrics` has `all` and one entry per FOV sector, no files written outside the bundle, and the numbers stay in the same range as the Loomy evaluation of the checkpoint (the real `DetectionMetric` and its inference-mode tensors have never run in the capture); 11) L2.2 of the live validation on a 1v5r run must report PASS.
Calibrate on those runs: `unsupported_birth` min_points for radar (provisional 3), the single-camera FOV edge margin (5 deg).

### W39. AEB simulator: screen the model's predictions without GT 🟡 passes A, B and C built (2026-12-19; decision 0007, features/aeb_simulator.md)
Owner request: run the model without GT (raw recordings or Loomy runs without labels), simulate an AEB on the predictions and report
whether it activates; a normal labelling drive is a known negative, so every activation points to a wrong prediction.
The simulator is a **surrogate** (labelled in every output). 1v5r stays the default setup; the lidar GT config is supported.
- P0 docs, P1 core (`backend/gtdebug_backend/aeb/`, `config/aeb/*.toml`), P2 run input / expectations / triage / report / CLI
  (`tools/aeb/aeb_report.py`, `commands/57_aeb_report.sh`, Run Control "AEB simulation report"), synthetic scenarios
  (`tools/synth/aeb_scenarios.py`), P3 stream listing (`18_scene_probe.sh --streams [--around t]`): built, tested with synthetic data only.
- ✅ P4 screening (pass B): `jobs.aeb` / `jobs.aeb_screen`, extension `/api/x/aeb`, `tools/aeb/aeb_screen.py`, `57_aeb_report.sh` screening
  mode (several runs / `AEB_FOLDER`), aggregate with per-hour / per-km rates and Poisson intervals, review queue as CSV and session;
  ✅ P5 frontend tab "AEB simulator" (screening, run, event / frame views, BEV overlay with corridor and predicted paths, tag / note per
  review item as session bookmarks), browser tests `tests/frontend/test_aeb.js` (passed in a browser, 513/513 of the suite);
  fixed a time-base bug of the synthetic 1v5r generator that looked like a motion-gate convention mismatch. ⬜ Links from the Detections /
  Queries / Player tabs into the AEB tab; ⬜ A6000 / real-data checks: ego frame, object velocity convention, thresholds, ego deceleration proxy,
  which CAN / FlexRay id is the AEB or brake signal (then decode it: `vehicle_signals`); ⬜ camera-vs-radar attribution per event.
  Done when a real known-negative campaign is screened and every activation is triaged by the owner.
- ✅ P6 overnight recompute and review (pass C, 2026-12-19): recorder trigger `aeb_activation` (opt-in, path-loaded core), clips post-processed from the bundle
  (`artifacts/aeb/clips`), `commands/58_aeb_overnight.sh` (+ launcher command; resumable, failure isolated, estimate, batch report), SQLite review store
  `artifacts/aeb/review.sqlite`, extension `aeb_review` and the "Review" view of the AEB tab (facets, clip player, verdict / note, CSV, charts).
  Tested with synthetic data and a fake capture command only; the A6000 run (real `.scene`, real images, run time per recording) is pending.


### W45. Surround view of a 1v5r capture (360 degrees from the 4 TV cameras) 🟡 built, fake-tested only (2026-12-20; features/model_capture.md "Surround cameras")
Owner request 2026-12-20: "visualise all cameras (TV x4) for the 1v5r config, a 360 degree view". `--surround-cameras` / `EVAL_SURROUND=1` / `SENSOR_SURROUND=1` (Run Control: "Surround cameras (360)") re-adds the reference's own TV loader (private batch key `gtdebug_surround_tv`, so the data converter and the model never see it; tolerant of corrupt samples) after the config is built, makes the TV streams optional (`required_input_data_ids` of the task fixed to the loaders it had), takes the TV entries out of the batch before the transfer and the forward, and saves them as the views `tv_front|tv_left|tv_right|tv_rear`. Detections tab: camera layout normal | surround (ring) | 360 strip, only when `tv_*` cameras exist. Display only; off by default, bytes unchanged when off.
- ⛔ Target follow-up (A6000, B1): (1) confirm that `release_multitask_v4` TEST (and the owner's local copy) holds the TV streams `image_tv_front|left|right|rear`; if not, the run warns after 5 frames and writes no `tv_*` views; (2) run the same sequences with and without `EVAL_SURROUND=1` and compare `kept` in `[summary]` and the detections (they must be identical: the model input is the same batch, the TV streams optional); (3) look at the Detections surround layout with GT and detections projected into the four TV images (deformed-cylinder model, `cut_angle`); (4) measure the cost per frame (4 x 1536 px, 1152 px trifocal; host RAM, time per frame in the profile) and decide the default `--image-max-px` for surround runs.
- 🟡 Reference lidar opt-in (owner 2026-12-20, features/model_capture.md "Reference lidar is opt-in"): sensor exports (`--no-model`, 51 / 52) drop the lidar loaders unless `--with-lidar` / `SENSOR_LIDAR=1`; stdlib reader `STDLIB_LIDAR=1`; model captures untouched. **Existing sensor exports of `*ground_truth*` configs change: they now skip the lidar by default (no lidar sensor, the frame set may differ); a task that requires it or a config without camera / radar loaders keeps it (note).** `CAPTURE_CODE_VERSION` 0.7.0. Target check: one GT-config export with and without `SENSOR_LIDAR=1`, compare frame counts; confirm the removal does not trip the generator when the task lists no required ids. Also compare `stream_dt_ms` (and box timing) of the two runs: without the lidar the sync target of a GT config moves from the lidar to the radar (timing at radar timestamps).
- 🟡 Owner 2026-12-20 (features/model_capture.md): `EVAL_FRAMES=-1` (all frames, stop rule "all frames of the selected sequences"); AEB surrogate report after every eval (`EVAL_AEB_REPORT`, default on, `tools/aeb/aeb_after_capture.py`); Loomy shuffle / seed (`EVAL_SHUFFLE`, `SENSOR_SHUFFLE`, `--loomy-seed`; frame refused for model captures). Fake-tested. Target: `EVAL_SEQUENCES=2 EVAL_FRAMES=-1` stops after the 2nd recording; the AEB tab opens the run; `SENSOR_SHUFFLE=recording SENSOR_SEQUENCES=5` gives 5 other recordings per seed and the same 5 for the same seed.
- ⬜ Later: an up-front check of the dataset index (`streams_info` of the recordings) instead of the 5-frame warning; the Sensor Player ring layout (it already lists `tv_*` cameras one by one); a setting that remembers the layout.

### W46. Layouts: focused and full views, saved sizes 🟡 built, browser-checked (2026-12-20; features/layouts.md)
Owner request 2026-12-20: change the layout of tabs, save it locally so a pull does not reset it, load other configs (also from the repo), and a minimal config (Run Control, recompute with a checkpoint, some plots) to test or share. Built: setting `layouts.enabled` (off), extension `layouts` + package `backend/gtdebug_backend/layouts/`, repo layouts `config/layouts/full.toml` / `focused.toml`, local layouts next to the settings file, tab hiding / order / start tab, settings overlay (appearance / camera / plot), copy-on-write with re-base / keep mine, `ctx.layout(tabId)`, `SplitPane` in Sensor Player, Detections, Insights, Query & Cohorts, panel toggles in Overview, Settings > Layouts, top-bar switcher.
- ⬜ **P6 (owner: not now):** drag-to-rearrange panels inside a tab (a free grid of panels, not only dividers), and a "publish to the repo" button (today: Export, then commit the file to `config/layouts/` by hand).
- ⬜ Later: a split in Investigation, Queries, Tracking and Compare (grids sized by content or virtualised tables need their sizing rewritten); panel toggles in more tabs; edit a layout's `[values]` in the Layouts section (today: by file).
- ⬜ Later: a value edited in Settings while a layout overlay covers the same key shows the overlay value; mark such rows "set by layout X".
- ⛔ Target follow-up: try `focused` on the model machine (Run Control and Model Forensic with a real checkpoint).


### W44. Storage: what uses space, trash-first cleanup, slim 🟡 built, tested on temp folders only (2026-12-20; decision 0011, features/storage.md)
Owner request 2026-12-20: evaluations can get big and checkpoints live in several places; show what uses space and let old evals go later. Built: tab "Storage" (Workbench), extension `storage`, package `backend/gtdebug_backend/storage/`: background size scan (time-bounded, cached) with the size of every run by part, per-checkpoint totals, read-only caches / checkpoint folders / Model Forensic folder, free space with a warning threshold; pins (a JSON in `artifacts/storage/`, never in a bundle); auto-protection of runs named in a session or being written; remove = atomic move to `<runs>/_trash/` with restore; "Empty trash" is the only permanent delete and needs the exact `<count>:<bytes>` echo; slim removes `tensors/` + `images/` and notes `manifest.source.slimmed`.
- ⛔ Target follow-up: a scan of the real runs folder (many GB, network share?) and one trash / restore / slim of a real captured run; check the time limit `storage.scan_timeout_s` is enough.
- ⬜ Later: a `.writing` pid file written by `BundleWriter` (capture), so Storage can tell a live capture exactly instead of by recent changes.
- ⬜ Later (review 2026-12-20): the root check compares path text; an aliased root such as `\\localhost\C$\...` into the reference project is not caught. Compare file identity (`st_dev`, `st_ino`) of the root and its parents instead.
- ⬜ Later: show "free: N GB" in Run Control's disk estimate (`launcher.py`, `commands/25_eval_capture.sh`; left alone while the capture fix is in flight).
- ⬜ Later: runs of the data cache's bundle folder (attached read-only runs) and the launcher's `COMMAND_RUNS_ROOT` logs are listed only as sizes, not managed; "last opened" is "seen loaded at a scan" (the Store does not track opens).

### W43. Model Forensic bridge: checkpoint + config download for a recompute 🟡 built, fake-tested only (2026-12-20; decision 0010, features/mf_bridge.md)
Owner request 2026-12-20: reuse the Model Forensic (MF) tool kept next to this checkout, as a plug-in with no hard dependency. Built: tab "Model Forensic" (hidden without MF), `mf download` as a separate process (mode 2, this plugin only), downloaded-runs list from MF's manifests, "Use for recompute" fills Run Control's checkpoint.
- ⛔ Target follow-up: one real Azure download (a composed config, then a checkpoint) on the Linux machine; confirm `mf.command` auto-detection (`.venv/bin/mf`) and the download folder (`mf.cache_dir`) there.
- ⬜ Later: Run Control takes a composed config file (today its Config is a name from `config_collection.py`), so "Use for recompute" can hand over both; needs a change to Run Control and the reference's config loading, separately approved.
- ⬜ Later (not designed): the **batched normal recompute with evaluation presets**. A preset names a checkpoint, a config and a sequence / split selection; the bridge downloads the runs of a list, then Run Control starts the evaluations one after the other (the repository has no written eval-preset design yet: the nearest records are W37-0 "recompute without Loomy" and MI-T-04 "radar filter knobs for a full recompute"; this item is the place to attach it).

### W42. Profiling the capture (`perf`) 🟡 P0 / P1a built, fake-tested only (2026-12-20; decision 0009 proposed, features/profiling.md, docs/architecture/PROFILING_DESIGN.md)
80/20 scope: `--profile` / `GTDEBUG_PROFILE` / `perf.mode` (off by default), L0 host-side spans, an automatic report per run, parallel merge. P1b+ (CUDA events, hooks, samplers, CUPTI) wait for the approval of decision 0009.
- ⛔ A6000 follow-up: (1) closure of a real run (the report's closure % >= 95 %); (2) L0 overhead inside the noise band of off-vs-off runs on local data (>= 5 repeats; the report's own overhead estimate as a cross-check); (3) off-mode byte identity on the real model (`timing.json` and `manifest.json` of an off run equal those of a build without the feature); (4) an injected `GTDEBUG_PERF_INJECT=write=50` and `data=200` run names the class on real data; (5) a first real report: which of data / write / cpu_postproc / forward dominates the 11 s per frame.
- 🟡 Batch-size bench built, fake-tested only (2026-12-20; `commands/28_capture_bench.sh`, `tools/bench/capture_bench.py`, features/profiling.md "Batch-size bench"). ⛔ A6000: run it on 1v5r local data, batch 1/2/4/8 x workers 0/6 (`BENCH_BATCH=1,2,4,8 BENCH_WORKERS=0,6 BENCH_FRAMES=40 BENCH_REPEATS=5 sh commands/28_capture_bench.sh`, then once with `BENCH_PROFILE=off,L0` for the profiling cost; sequences default to the largest batch, i.e. 8 x 40 frames per run); read `artifacts/bench/<tag>/bench.md`: best fps, best latency, the data / forward / sink split per batch, closure >= 95 %; put the table into the doc.
- ⬜ Follow-up (2026-12-20, capture diagnostics): a watchdog for a loader that never returns. The `[status]` / `WARNING [stall]` lines are printed from the batch loop, so a loader that blocks forever still prints nothing; a daemon thread that prints the status line and a `loader produced no batch for N s` warning (without touching the loader) would close this. Related: W38 (1v5r default setup).
- Note: when a parallel part fails, merged runs now name parts by shard number (`_env/p<shard>`, `[p<shard>]` notes, `_p<shard>` sequence suffixes, `source.parallel.parts[].part`), matching the `[parallel] pN` log lines. Before, they used the position among the parts that succeeded. Runs where all parts succeed are unchanged.

### W41. Radar scans per sensor knob 🟡 built, fake-tested only (2026-12-19; decision 0008, features/model_capture.md)
Owner approval 2026-12-19 ("add the scans-per-radar setting too"). `--radar-frames-per-sensor K` / `EVAL_RADAR_FRAMES` sets the voxelizer's newest-k scans per sensor in process (mode 3), records `manifest.source.radar_accumulation`, and the Sensor Player analysis reads it.
- ⛔ A6000 follow-up (B1): GPU parity (k=6 with the flag == run without it, bit-identical detections; the `radar_scans` replica at k=3 and 8 against the real voxelizer) and an A/B of k=6 / 3 / 8 on the same sequences in the Compare tab (what the model gains or loses from the older scans).

### W40. Radar attributes: spray and vegetation false positives 🟡 built on synthetic data (2026-12-19; features/radar_attributes.md)
Owner request: in raw-recording (sequence runner) runs use all radar attributes for visualisation and debugging, and find which
attributes separate water spray and vegetation (mostly a false pedestrian) from real objects (which fields to add to a new Loomy dataset).
- ✅ P1 seam: capture-only `s0.<sid>.debug` columns join the radar point columns (`sensors/points.py`), Player colour / filter / inspector / box card.
- ✅ P2 capture: `EVAL_RADAR_DEBUG=auto` is the default for scene runs with a disk estimate; debug fields only inside recorder windows on the AEB path; `common_transforms` note in the manifest.
- ✅ P3 analysis: `radar_attrs/` package + `ext/radar_attrs.py` (job, groups TP/FP/FN/background, AUROC / KS / sequence bootstrap, presets as hypotheses).
- ✅ P4 tab "Radar attributes" (ranking, distributions, scatter, hypotheses, track).
- ✅ P6 docs and tests (`tests/backend/test_radar_attrs*.py`, `tests/frontend/test_radar_attrs.js`).
- ⬜ Follow-up (not built): packed arrays (numpy / bytes) for point clouds in the flight-recorder ring, so radar debug fields can be on in the AEB overnight run; until then they are off there (`EVAL_RADAR_DEBUG` opt-in warns).
- ⬜ P5 Loomy dataset enrichment (outside this repo's tooling; now cards R6 and R9 of W47-R); ⬜ A6000 / real-data verification (raw field names, quality semantics, real thresholds).

### W37. Model improvement: false AEB activations of the 1v5r model ⬜ (owner thread 2026-12-18)
Field issues: MI-01 unstable yaw of large vehicles in the neighbouring lane; MI-02 water spray false positives;
MI-03 vegetation false positives, mostly classified as Pedestrian; MI-04 pedestrians near the road with velocity
towards ego and orientation jumps. Analysis, ideas register and protocol:
[../docs/model_improvement/README.md](../docs/model_improvement/README.md). Every expected effect is a hypothesis.

Work items, in order (IDs from `docs/model_improvement/06_ideas_register.md`):
0. 🟡 **W37-0 recompute without Loomy** (owner 2026-12-18): `--source scene` / `EVAL_DATA=scene` runs the model on raw
   `.scene` recordings through the reference's sequence-runner reader, no Loomy dataset, no ground truth (decision
   0005, `features/model_capture.md`); Run Control has Source = Recording (.scene) and a probe command
   (`commands/18_scene_probe.sh`). Built and tested with fakes only. A6000 pending: the probe on a real recording,
   one recording run, and the Loomy-vs-scene parity check in the Compare tab.
1. ⬜ **Owner check H-VEG-1**: are the MI-04 boxes matched to GT pedestrians? Done when the match share is recorded
   for the owner's clips. If most are unmatched, MI-03 and MI-04 are treated as one issue.
2. 🟡 **MI-T-01 debug radar fields in model captures**: scene path built (`--radar-debug-fields`, tensor
   `s0.radar.debug`, test proving bit-identical model inputs with and without the sidecar). Still to do: the same
   for Loomy datasets (a PCD sidecar read), the Sensor Player colouring by these fields and `box_stats` per box, and
   a check on a real recording. Done when the fields show in the Sensor Player on a synthetic run.
3. ⬜ **MI-T-02 false-positive miner**: unmatched predictions by class with score, persistence, query origin
   (`slot_type`), radar point count and a tag field (bush / post / spray / unlabelled object ...). Done when about
   50 owner cases are tagged and attributed (camera vs radar via `drop_radar` and `radar_off` side by side: radar features only vs radar features plus the 32 radar queries); results in H-VEG-2 and H-SPRAY-1.
4. ⬜ **MI-T-05 AEB-side gate prototype** (the surrogate AEB simulator of W39 / MI-T-07 hosts the gates: profile `gated`) (MI-I-01..05: motion plausibility, Doppler consistency, radar-support veto,
   yaw smoothing, persistence), run offline on captured tracks. Done when false AEB-relevant events and the
   acceptance delay for real crossing pedestrians are reported on the owner's clips.
5. ⬜ **MI-T-03 100-sequence radar statistics**: stratified selection, 60 / 40 split by sequence, per-cluster
   features (SNR, quality, Doppler spread, persistence, z spread, radars seeing it, distance to road edge, motion
   over time) for vegetation false positives vs standing / walking pedestrians, cyclists and stationary vehicles;
   ROC AUC per feature by range bin, bootstrap intervals by sequence. Done when the expectation table of
   `05_study_protocol.md` Phase C is filled and each feature marked useful / not useful.
6. 🟡 **MI-T-06 negative-effect report** (built 2026-12-20, synthetic only): recall per class × range × static / moving × FOV sector with intervals,
   first-detection delay for the control set, other false-positive types. Done when it runs on any two runs
   (baseline vs variant) of the same sequences. Built as the Regression check tab (`features/negative_effects.md`,
   `backend/gtdebug_backend/negative_effects/`, setting `negative_effects.enabled`): recall table with paired sequence bootstrap,
   new misses with the control-set rule, first detection per GT track, FP per class, verdict. Still to do: a run on two real
   runs of the owner's sequences; mATE / mAVE, ID switches, the L-POST gates' acceptance delay and point-level filter statistics.
7. ⬜ **MI-T-04 radar filter knobs for a full recompute** (query placement, voxelizer mask; off by default; shipped as
   an integration change set, not an edit of the reference). Hook designed (not built): a `RadarInputFilter` applied
   in the scene dataset subclass before the model's own point processing, off by default, the chosen variant recorded
   in `source.data.variant`; it needs the Loomy-vs-scene parity check and MI-T-06 first. Done when a directional
   result for MI-I-06 / 07 is recorded with the negative-effect report.
8. ⬜ **New loomy dataset with radar enrichment** (MI-I-09..13) plus hard negatives (MI-I-14), then retrain and
   compare one feature group at a time. Needs the model machine and owner approval; decided after item 5.
9. ⬜ Model changes (MI-I-15..17) only if items 4-8 leave a gap.

Acceptance for any fix: the issue KPI meets its target on the held-out sequences, no recall cell drops beyond its
interval, and zero new misses in the AEB-critical control set (stopped vehicles in lane, crossing pedestrians,
pedestrians in front of hedges, children, cyclists).

## Product readiness: what is missing to sell the workbench (owner request 2026-12-20)

State on 2026-12-20: about 140k lines of Python, 48k lines of JavaScript and 51k lines of tests; 52 feature pages, 11 decision records.
Built and tested on synthetic and fake data; most real-data checks on the A6000 are still open (marked 🎯 in REQUESTS.md).
There is no licence file, no CI pipeline, no installer and no user guide.
The workbench is loopback-only, single-user, and reaches the model only through adapters written for one internal reference codebase.
Ordered by priority: an item lower down is not worth much until the ones above it are done.

### PR1. Ownership and licence ⬜ (blocks everything below)
- **Why:** the workbench was built against an internal reference codebase, on internal data and internal hardware. Who owns it, and whether it may be sold, depends on the owner's employment contract and the company's rules, not on the code.
- **Acceptance:**
  - A written answer from the employer (legal or IP office) on ownership and on permission to sell or spin off.
  - A chosen licence model (commercial, open core, or internal-only), with a `LICENSE` file.
  - A dependency licence audit: every runtime dependency's licence listed, and an SBOM.
- **Not legal advice:** get the employer's answer before anything is shown to an outside party.

### PR2. Free of internal names and code ⬜ (design: decision 0013, docs/architecture/PRODUCT_ARCHITECTURE.md; plan: PLUGIN_MIGRATION_PLAN.md)
- **Acceptance:**
  - No internal product, project or company names, internal paths, bookmarks, recording names or vehicle identifiers anywhere in code, docs, tests, screenshots or git history. This needs a scrubbed history, or a fresh repository.
  - The reference-specific adapters (capture hooks, the Loomy loaders, 1v5r configs, the Model Forensic bridge) move to a private plug-in that is not part of the product.

### PR3. Model and dataset adapter SDK ⬜ (the plugin API of decision 0013; public proof = PLUGIN_MIGRATION_PLAN P8.1)
- **Why:** today the workbench only works with one internal model family and one internal data stack. A customer must be able to plug in their own.
- **Acceptance:**
  - A documented, versioned adapter API for query-based detectors, using PyTorch forward hooks, with no edits to the customer's model code:
    - a DETR / sparse-query example on a public model, e.g. from mmdet3d or an open detector;
    - an example on a public dataset (nuScenes and one of Waymo, Argoverse 2 or KITTI).
  - A public demo project that runs end to end on a laptop with that public data.
  - The bundle schema (`schemas/`) is frozen as v1, with a compatibility test.

### PR4. Install and release ⬜
- **Acceptance:**
  - Install in one command on Linux and Windows: a pip/uv package and a Docker image.
  - Versioned releases with a changelog and signed artifacts.
  - The existing Software Update reads the release channel.
  - Offline install for air-gapped customers.

### PR5. CI and quality gates ⬜
- **Acceptance:**
  - CI on every push:
    - ruff, pyrefly, the full pytest suite on Linux and Windows;
    - the frontend suite in headless Chrome and Firefox;
    - the integrity check.
  - Coverage reported. Flaky tests fixed: `test_hardware_guard` hang watchdog under load, and the `test_aeb_isolation` one-second argv race.
  - A release is blocked on red.

### PR6. Real-data validation 🎯 ⬜
- **Acceptance:** every 🎯 item in REQUESTS.md is checked on the A6000 and recorded:
  - capture and eval;
  - surround (same `kept` count);
  - `-1` frames;
  - AEB report;
  - shuffle;
  - MF download;
  - profiling;
  - storage on real runs.

  Plus a 24 h soak run with no leak, and a measured performance on 1000+ frame runs (backlog #3).

### PR7. Multi-user server mode ⬜
- **Why:** today a team shares results by SSH tunnel to one person's workbench.
- **Acceptance:**
  - An opt-in server mode with login: OIDC/SSO, plus a local admin.
  - Roles: viewer, analyst, admin. Launches, downloads and deletes are admin or analyst only.
  - HTTPS.
  - An audit log of who launched, deleted or changed what.
  - Per-user settings and layouts.
  - Loopback single-user stays the default.
- **Security review and an external penetration test before release.**

### PR8. User guide and onboarding ⬜ (backlog #2)
- **Acceptance:**
  - User guide with screenshots: install, first run on the demo data, an FP investigation, Run Control, layouts.
  - Admin guide: server mode, storage, GPU.
  - API and adapter docs.
  - A 10-minute "first insight" tutorial.

### PR9. Sharing and reports ⬜
- **Acceptance:**
  - A shareable link to a run, frame and selection (server mode).
  - Export of an investigation or session as a PDF or HTML report.
  - A "Publish layout" action (W46 P6).
  - Comments on findings.

### PR10. Commercial plumbing ⬜ (only after PR1 says yes)
- **Acceptance:**
  - Licence keys or seat counting that also work offline.
  - A trial mode.
  - A support channel and an SLA.
  - Opt-in crash reporting, never on by default and never with customer data.

### PR11. Automotive customer requirements ⬜
- **Acceptance:**
  - A data-handling statement: all data stays on the customer's machines, and no telemetry by default.
  - Answers ready for TISAX-style questionnaires.
  - A tool-classification note for ISO 26262 / SOTIF users. The workbench is an analysis tool, not in the vehicle; state its intended use and limits.

## Done

| Item | Commit |
|---|---|
| Isolated workspace, rules, integrity baseline and guard | `f6f1b9f`, `25625ed` |
| Phase 1 discovery notes and report | `bbaa4ce`, `0168acf` |
| Findings register, architecture overview | `ff14f7f` |
| Research roadmap P0-P4, workbench design | `6fc60e9` |
| Artifact schema v1 and API contract | `cfa5213` |
| GT documentation 02-08, 10 | `d2eb14c` |
| GT documentation 09, 12, prior-work survey | `7620c49` |
| Capture adapter (stdlib-tested) | `86bc646` |
| Backend and synthetic generator (72 tests) | `4f7303a` |
| Roadmap folder | `903e557` |
| Frontend verified in browser, 4 bugs fixed, 60 frontend tests, READMEs | `856cc42` |
| Independent-vendor philosophy, integration package and patch builder | this commit (see `git log -- integration_package`) |

## Real-time debugging gaps (review 2026-11-29, after W18)

Everything up to W18 is post-hoc: a bundle is captured, then inspected. These items close the loop between
looking and testing a hypothesis. Ranked by expected difference in day-to-day debugging.

### W19. Live what-if replay (interventions) ✅ synthetic; real model server needs GPU validation L0-L6
- **Why:** the FP backtrace says "lidar drove it" or "it lost matching on the box term"; the next question is always
  "what if…". Today that needs a new capture run.
- **Scope:** a localhost replay server on the model machine holding the model and the cached head inputs of the
  selected frames (encoders run once). The UI sends an intervention and gets the re-run head output plus a diff in
  well under a second: drop/scale a sensor or feature map (globally or for one slot), clear or edit memory, move a
  query's reference point or inject a query at a clicked BEV location, change score threshold / top-k / memory size,
  shift Δt (2 Hz vs 15 Hz) or ego pose/calibration, disable self-attention between two slots. A synthetic backend
  with the same API makes it usable and testable here.
- **Acceptance:** What-if tab; interventions round-trip on the synthetic server; diff view (detections appear /
  vanish / move, score deltas, matching changes); the model server never writes outside its output root, binds to
  127.0.0.1 only, and asserts weights unchanged.

### W20. FP population search by trace signature ✅ synthetic
- **Why:** one explained FP becomes actionable when you know it is one of 300 of the same kind.
- **Scope:** materialise each FP's trace factors (and key measured values) into the evidence store; "find similar"
  from a trace; FP clusters by signature with counts, examples and cohort context (distance, class, ego motion).
- **Acceptance:** from a trace, one click lists similar FPs across the run/dataset; cluster table per run.

### W21. Trace diff between two runs (regression explanation) ✅ synthetic
- **Why:** "why does checkpoint B produce this FP and A not?"
- **Scope:** align the same object/slot region across runs A/B and diff the evidence chain link by link
  (contributions, matching margins, funnel, memory).
- **Acceptance:** trace diff view reachable from Compare and FP Backtrace.

### W22. Flight recorder (triggered capture for long and 15 Hz runs) ✅ synthetic (features/flight_recorder.md); GPU run pending
- **Scope:** ring buffer in the capture adapter; persist the N frames around trigger events (track birth with no
  support, score spike, sensor disagreement, kept-by-boost FP, ego yaw-rate spike) so long or GT-less online runs
  can be debugged without capturing everything; live tail mode in the workbench.

### W23. Feature patches at sampled locations ✅ synthetic (features/feature_patches.md); Evaluate a checkpoint: 'Feature patches' (2026-12-04)
- **Scope:** store the camera crop / lidar BEV patch / radar cell around each sampled point of selected slots, so
  "what did the query actually see" is visible, not only its norm.

## Configuration, diagnostics and training (owner requests 2026-11-30)
Design: `docs/architecture/SETTINGS_DIAGNOSTICS_TRAINING_PROBE_DESIGN.md`.

### W24. Data cache and resource management 🟢 (2026-12-04: frame / player read-ahead, L3, start-up attach wired; capture wiring open)
Fixed cache folder, RAM/disk budgets, prefetch, Resources tab; captures write into the cache during eval (Loomy does the remote loading). Design: `docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md`.

### W25. Settings: every tool parameter in one place ✅ (features/settings.md)
Settings registry + Settings tab: theme, plot/performance (max points, decimation, filters), camera rectified-to-pinhole view from calibration, evaluation thresholds, local AI, resource budgets.

### W26. Diagnostics panel ✅ (features/diagnostics.md); Server guard section ✅ 2026-12-06 (`502f84b`)
Live health checks (backend, extensions, runs, real-data sanity, resources, performance, frontend errors, AI endpoint, integrity, running captures), one-click self-test, diagnostics export, header status dot.

### W27. Training probe: see the learning process 🔵
Probe set evaluated at checkpoints / every N steps via the capture adapter (rank 0, eval mode, no grad), optional training-batch snapshots of Hungarian/DN; Training timeline view across steps.

## GPU use (owner questions 2026-11-30)

### W28. Saved head inputs ("eval and save feature maps") 🟢 save + head-only re-run built 2026-12-04 (features/head_only_rerun.md); A6000 parity check pending; feature-map viewer ✅ (#7); open: What-if reading saved inputs instead of recomputing
Capture encoder outputs and the other head inputs (queries, memory state, odometry) for selected frame ranges into the cache (fp16), so head recompute (What-if, ablations, attribution, DN) is instant and repeatable after restarts, feature maps can be viewed, and head variants can be compared on identical encoder features. Checkpoint download and dataset selection reuse the Loomy browser's code on the model machine (no duplication). Size per frame to be measured by the GPU validation script.

### W29. GPU-aware head replay and hardware profiles 🟢 backend + model server + Resources GPU / guard card (2026-12-04); Diagnostics Server guard panel ✅ 2026-12-06 (`502f84b`, also fixes the tray's Pin payload)
VRAM as a managed tier in the ResourceRegistry (GPU → pinned host RAM → disk cache, clear-VRAM action); batched ablation replay (all variants of a detection in one forward); bf16/fp16 autocast and optional torch.compile / CUDA graphs with fp32 equivalence checks; auto-detected hardware profile (VRAM → resident frames, replay batch size, precision). Targets: A6000 48 GB (model server + workbench host) and a 12 GB laptop GPU (head-only replay, browser WebGL).

### W30. Persistent results tier (RAM ↔ SSD/SATA) 🟢 built (`5a5e44b`, features/resource_management.md "Persistent results tier"); owner request 2026-11-30
Expensive computed results (derived point fields, frame contexts, player stats, studies, explain internals/signatures/clusters, trainprobe aggregates) are written to the cache's `derived` namespace on disk (content key = input hash + parameters + code version) and loaded into RAM on demand (mmap on SSD, read-ahead on SATA/HDD). They survive app restarts and stay until the user wipes them in the Resources widget (per run / all, dry-run first); disk quotas + LRU keep it bounded. Today the `derived` namespace exists but is unused: these results live in RAM only.

### W31. Stage timing and CPU/GPU parallelism 🟡 backend + model server done (2026-11-30); GPU-box verification pending
Done: `backend/gtdebug_backend/stages.py` (exclusive stages, Server-Timing on every backend / model-server response,
forwarded through the live proxy), `parallel.py` (spawn / forkserver process pool: studies sensor tables, FP
signatures, evidence extraction, trainprobe steps; serial on the light tier, identical output), `guard.pace()` in
studies / evidence / summary / explain / trainprobe loops, `run_capture --max-wall-s`, probe `max_wall_s`, batched
ablation replay in the live sweep (`ModelEngine.evaluate_many`). Docs: features/diagnostics.md "Stage timing",
features/what_if_replay.md "Batched sweep". Open: explain internals stays serial (cross-frame state), real-model
batched replay + CUDA-event stages to verify on the A6000, player requests are not yet part of the frontend's
frame-load stage aggregation.
- **Server-Timing on every response** (backend + model server), fixed stage vocabulary: ram_hit, nvme_read, ssd_read, hdd_read, net_read, mmap, decode, compute, derive, db_query, queue_wait, gpu_h2d, gpu_compute, gpu_d2h, encode. Frontend shows per-frame stacked stage bars with the bottleneck highlighted and a Performance section in Diagnostics.
- **Process pool** for pure-Python batch work (studies, evidence materialisation, sequence-wide aggregates) sized by the hardware policy (`server.process_workers`); threads stay for I/O and numpy (GIL released). Measure speed-up per stage on real-scale synthetic data; free-threaded Python 3.13t evaluated later (experimental).
- **Batched ablation replay** in the live sweep (one forward for all variants of a detection).

### W33. Evaluation throughput on the A6000 🟡 steps 1-3 built (2026-11-30); A6000 measurement and the 0-vs-8-workers equivalence pending (owner report 2026-11-30: 1v5r eval uses ~1 GB VRAM, GPU mostly idle)
Built: per-frame timing (`timing.py`, log + `_env/timing.json`), `--num_workers` with sequence-order restore
(`ordering.py`), `--shard i/N` + `run_parallel` (N captures, one shard each), options in commands / Run Control /
validator (`EVAL_WORKERS`, `EVAL_PARALLEL`, `SENSOR_WORKERS`, `VAL_WORKERS`). Defaults stay 0 workers / 1 process
until measured. Open: step 4 (local NVMe mirror), batch N.
Measured on the A6000 (quick validation, 1v5r trifocal, remote TEST split, one split SHA): S1 reads **0.38 frames/s**
(~2.6 s per frame) and S2 captures take **~11 s per frame**, while the model holds ~1 GB of the 48 GB. Cause: the
capture runs like Lightning predict with `batch_size_val = 1` and `--num_workers 0`, so each frame is read from Azure,
decoded and moved to the GPU in the main process between forward passes. The GPU waits for data. Batch 2 alone would
not help while data is the bottleneck. Order of work (each step measured before the next):
1. **Per-frame timing in the capture log**: data wait / transfer / forward / hooks + convert / write per frame and a
   summary at the end (stage vocabulary of W31). Acceptance: the log says which part dominates.
2. **DataLoader workers + prefetch with sequence-contiguous order.** The temporal model must see each sequence's
   frames in order: with plain worker sharding Loomy interleaves recordings across workers and the new-sequence check
   would reset the memory mid-sequence. Assign whole recordings to workers and re-order in the capture (small
   per-sequence buffer), or one worker per sequence. Acceptance: identical bundles (V1 equivalence) with
   `--num_workers 0` and `8`; frames/s on remote data several times higher.
3. **Several sequences at once.** Simplest and safe: N capture processes on one GPU, each with its own share of the
   sequences (`--sequences` / split SHAs), one bundle each (the workbench lists them; optional merge). ~1 GB per
   model, so 8-16 processes fit in 48 GB. Later, if worth it: batch N with one temporal-memory slot per sequence
   (the model supports per-slot reset; the capture hooks would need per-slot extraction; today the capture refuses
   `batch_size_val > 1`). Acceptance: N sequences take about the time of one.
4. **Local NVMe mirror of a remote split / split SHAs** 🟡 built 2026-11-30, first run on the A6000 pending
   (owner idea: download once, evaluate many times; also removes the repeated reads of the validation steps).
   `gtdebug_capture.mirror` + `commands/16_mirror_split.sh` (dry run by default, `MIRROR_RUN=1` downloads) and
   `EVAL_DATA=mirror` in `25_eval_capture.sh` / Run Control. Uses the reference's own downloader
   (`loomy.tools.download_dataset.download_dataset`, as in `loomy_usecases/ada/pipelines/download_ada_dataset.py`):
   it selects by split hash + partition and copies catalog and raw data. The partition converter was not used (catalog
   only, no split SHA selection). Filters on the dataset's own recording type (the ADA helper's hard-coded
   `AdaRecording` filter would be silently ignored and download the whole split). Manifest + lock, reuse when
   complete, self-check that the capture config points at the mirror. Unverified until it runs against Azure: the
   remote index columns / latest version, `download_dataset` with a non-Ray pipeline config, the local layout and
   version the data module reads, the `local_dataset_version.<SPLIT>` dotlist override, time and size. Acceptance
   still: second run without network reads, bundles identical to the remote run.
Run Control gets "workers" and "parallel processes" options once 2 and 3 land.

### W32. Stack upgrades from the scale benchmark 🟡 items 1-4 and 6 done 2026-12-01 (owner request 2026-11-30: "see if the tools and frameworks we use are modern/advanced enough … upgrade the setup for a hassle-free experience")
Done (2026-12-01; measured on the Windows dev box / WSL):
- **1 Vectorised kernels** (`studies/kernels.py`, `evidence/extraction.py`): all 670 studies on a 60-frame GT
  sequence 70 s -> 13 s, FP box counts ~25-30x, sensor frame stats ~10x, evidence extraction 35 -> 11 s; results
  identical (numpy vs stdlib path, `GTWB_NO_NUMPY=1`). Open: `_det_tensor` re-reads tensor files (store I/O).
- **2 Evidence store on DuckDB + Parquet** (`evidence/parquet_store.py`, default when duckdb is installed, SQLite
  fallback, `GTWB_EVIDENCE_STORE`): at 10,240 frames query p95 8.1 s -> 0.26 s, store 4.1 GB -> 137 MB, identical
  results; existing SQLite datasets keep working and are converted on the next materialisation. User SQL now uses
  DuckDB's dialect. Open: cohort-eval aggregations still in Python (only ~20 % faster); docs still naming
  `evidence.sqlite` (schemas/evidence_v1.md, EVIDENCE_PLATFORM_DESIGN.md).
- **3 Sequence-wide results as persisted background jobs** (`jobs/`, `/api/x/jobs/`, `frontend/js/api/jobs.js`,
  JobsTray): the heavy endpoints answer 202 + job, the UI polls with progress, results are persisted in the derived
  tier (instant after a restart). Measured on synth_real (60 GT frames): summary 1.2 s -> 0.04 s, FP signatures 18.8 s -> ~0.07 s,
  670 studies 30-79 s -> ~0.14 s after a restart. Resume at start-up done 2026-12-04 (jobs/resume.py: a
  request answered 202 is recorded until its job ends and replayed after a restart). Open: studies split per study, not per sequence; summary / tracks /
  studies still compute in a server thread unless `studies.workers` / `server.process_workers` > 1; signatures past
  the 5000 cap are computed then dropped at merge; tracks and FP clusters are single-unit jobs (progress 0/1 -> 1/1);
  the 600-frame run that produced the 504s and the A6000 are not measured yet.
- **4 CPU work out of the server process** (`parallel.py`, setting `server.offload_cpu`), `TCP_NODELAY` on backend
  and live server (Linux small requests 44 -> ~1 ms), interactive p50 during a heavy job 79 -> ~1 ms (Windows). The
  "guard per-run cost" was not the guard: Windows' on-access scan of freshly written manifests (12-18 ms per first
  open); cold run listing now opens runs on 8 threads (~4 ms/run). Also fixed: a self-deadlock in the RAM registry
  (RLock), pool workers exit with their parent.
- **6 RAM budget from the hardware layer** (no pins in config/*.toml; a test guards it): A6000 host 64 GB, 32 GB
  laptop ~11 GB, 12 GB laptop 4 GB.
Still open: 5 (compressed point blobs), 7 (GPU point kernels), later items as listed below.
Evidence: `docs/research/scale_benchmark.md` (tooling `tools/bench/`, raw numbers `tools/bench/results/`). The first
thing that breaks at production scale is pure-Python per-point / per-frame loops: all studies on one 60-frame GT
sequence take 96 s. The HTTP server, file formats, SQLite and disk come later. Next: explain FP signatures / clusters
return 504 at the 120 s deadline for 600 GT frames; SQLite evidence queries pass 300 ms at ~1-2k frames; the cold
GT frame switch is p95 1.5 s (numpy derive). Ranked list (measured gain / cost × risk):
1. **Vectorised point kernels** (numpy now, numba later) for `studies.s_sensors._fp_box_counts`,
   `studies.context._sensor_frame_partial`, the evidence sensor counts and the per-frame `TensorArray` loops
   (`ld.late_layer_rise`, `sc.best_threshold`, `du.dist_sweep`, `sa.dup_mutual_attention`), stdlib fallback kept.
   Measured 15-18x (box counts) and 60-90x (field stats) with identical results. Studies ~96 s → ~10-15 s per GT
   sequence on the dev box. **Adopt now.**
2. **Evidence store on DuckDB + Parquet** (`stores.py` swap as planned in features/query_and_cohorts.md). SQLite is
   linear at ~0.4-1 ms per frame (19,200 frames: query p95 8.3 s, max 18.4 s, cohort-eval 6.6 s). The columnar
   prototype (pyarrow) is 3-400x faster on the same queries and 10x smaller. Needs the `duckdb` wheel. **Adopt now.**
3. **Sequence-wide results as persisted background jobs** (summary, tracks, explain signatures / clusters, studies):
   chunked per sequence, progress, resumable, W30 tier. This removes the 504s; after a restart: studies 96 → 9 s,
   signatures 14 → 0.06 s. **Adopt now.**
4. **CPU work out of the server process + fix the guard's per-run cost.** A CPU job in a server thread makes
   interactive requests 0.8 → 126 ms (GIL); in a worker process they stay at 0.8 ms. On the light tier, run heavy
   jobs in one worker process. Set `TCP_NODELAY` (`disable_nagle_algorithm = True`) on the handler: on Linux (WSL)
   every small response on a reused keep-alive connection waits ~44 ms (Nagle + delayed ACK). On Windows, cold
   `/api/runs` is ~22 ms per run with the guard watchdog on and ~2 ms off (Linux: 0.65 ms; cause to isolate).
   **Adopt now.** Free-threaded CPython 3.13t / 3.14t: **later.**
5. **Compressed binary for point blobs / derived columns** (Arrow IPC + lz4 or shuffle + lz4; optional f16 / int16
   on the wire). Lidar 9.5 → 5.4 MB at 5 ms per read: halves disk (~0.8 → ~0.45 TB per 60k GT frames) and remote
   traffic. **Later.**
6. On the target, drop the `config/cache.toml` RAM pins (use the hardware "auto" budget) so a whole sequence stays
   RAM-warm (GT warm switch here: 330 ms p50 because the light budget evicts). **Adopt now (config).**
7. GPU point kernels (CuPy / torch) for the player derive (cold GT switch: 300-375 ms per derive route). **Later.**
8. Not now: ASGI / FastAPI / HTTP/2 (the stdlib threaded server does 2.1k small req/s and ~1.2 GB/s of points, ahead
   of an asyncio server; use a reverse proxy for remote HTTP/2 + compression), orjson (encode ≤ 12 ms per request),
   Pillow / simplejpeg (synth realism only), Web Workers (later, when the browser probe shows long tasks).
To confirm on the A6000 host: pool speed-up with 8+ workers and its memory (~700 MB per signature worker), mmap
tier reads on ext4 NVMe, RAM-warm switching with the 64 GB budget, signatures for 10 × 450-frame 1v5r sequences
against the 120 s deadline, guard overhead with many runs on Linux, and the browser probe on a discrete GPU.

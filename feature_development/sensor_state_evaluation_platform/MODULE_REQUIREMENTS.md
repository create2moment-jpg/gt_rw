# Requirements: sensor state as a self-contained module

**Status:** proposals S-1 to S-6 **agreed by the owner on 2026-12-21**. Next: review of the interface, [MODULE_INTERFACE.md](MODULE_INTERFACE.md); no implementation before that. Working name of the module: `sensor_state`.
Reasons and background: [concept/archive/FRAMEWORK.md](concept/archive/FRAMEWORK.md). This file replaces the *home* of the platform from 2026-12-12 (inside gt_rw's `evidence/`,
design/ARCHITECTURE.md section 8). The requirements R-01 to R-08 in [REQUIREMENTS.md](REQUIREMENTS.md) stay valid; section 8 maps them.

## 1. Owner request (2026-12-21)
> Formulate requirements first, before implementation. Keep this development as a self-contained module with a defined interface that I can plug into gt_rw, similar to MF
> (communication via a defined interface), so that I can also easily connect it to my project folder if I want to bring this module to the project first.

## 2. Purpose and boundary

**Purpose:** compute once what was there and what each sensor could see, add the output of any model, and answer questions about it.

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        direction TB
        A["Project dataset<br/>(Loomy)"] ~~~ B["Project predictions<br/>(Parquet)"] ~~~ C["gt_rw runs<br/>(bundles)"]
    end
    subgraph M["sensor_state module"]
        direction TB
        R["Readers"] --> K["Core<br/>facts, matching, questions"] --> S["Tables<br/>with manifest"]
    end
    subgraph H["Users"]
        direction TB
        G["gt_rw plugin"] ~~~ P["Project"] ~~~ D["Notebook,<br/>Databricks"]
    end
    IN --> M --> H
```

| In the module | Not in the module |
|---|---|
| facts per recording, second, frame, object, track | training, running a model, recompute (gt_rw and project do that) |
| reading datasets and predictions through readers | downloading runs from Azure (MF does that) |
| matching, relaxed rules, measures, fair comparison | graphical interface (gt_rw brings the tab) |
| questions as files, answers as tables with example scenes | judging the car's behaviour (simulation) |
| its own command line and Python interface | finding a cause inside the network (gt_rw's analysis) |

## 3. Three ways to use it: all equal

| Host | How | Needs |
|---|---|---|
| **A Alone** | command line or notebook | module + data |
| **B Project first** | the module gets the path of the project's data and its prediction files; optionally started after an evaluation | module + project environment; **no gt_rw** |
| **C gt_rw** | small plugin that starts the module and shows its answers, like the MF bridge | module + gt_rw; **no project code** |

A result computed in one host can be opened in the others without conversion.

## 4. Requirements

**MUST** = needed for version 1 · **SHOULD** = planned, may come later. Every requirement has a check.

### 4.1 Independence

| ID | Requirement | Level | Check |
|---|---|---|---|
| M-01 | Own package with own version, tests and documentation; works when copied to another place | MUST | tests pass on a copy of `modules/sensor_state/` in an empty folder outside gt_rw. **This keeps the later move cheap** |
| M-02 | The core imports nothing from gt_rw, MF or the project | MUST | automatic import test |
| M-03 | Everything specific to a host or data format lives in a reader or a host adapter | MUST | same test; core has no project names or paths |
| M-04 | Works on Python 3.12 (project: exactly 3.12, gt_rw: 3.12 or newer), on Linux and Windows | MUST | tests on both |
| M-05 | Uses only libraries the project already uses (numpy, pyarrow, duckdb); no torch, no GPU | MUST | dependency list |
| M-06 | Removing the module leaves gt_rw and the project working as before | MUST | both start without it |

### 4.2 Interfaces

| ID | Requirement | Level | Check |
|---|---|---|---|
| M-10 | **Tables are the main interface**: Parquet files plus one manifest, with a published, versioned schema | MUST | a file written by host B opens in host C |
| M-11 | Command line with JSON output and fixed exit codes for every action (section 5) | MUST | contract test |
| M-12 | Small Python interface with the same actions, for notebooks and the project | MUST | same results as the command line |
| M-13 | Reader interface for datasets: recordings, frames, objects, ego motion, points, calibration, metadata | MUST | two readers pass the same test set: Loomy and synthetic |
| M-14 | Reader interface for predictions: the project's Parquet files and gt_rw runs | MUST | same model through both ways gives the same matches |
| M-15 | A new fact is one file: description + function; no change in the core | MUST | example fact added in a test |
| M-15a | Settings in checked TOML files with layers: default, profile, own file, command line; the effective config is stored with the result (owner 2026-12-21) | MUST | misspelled key is refused; changed setting recomputes only what depends on it |
| M-15b | Design with documented patterns and diagrams; dependencies point only towards the core (owner 2026-12-21) | MUST | `modules/sensor_state/docs/DESIGN.md`; import test |
| M-16 | A new question is one file with the six slots; no code | MUST | the 10 starter questions |
| M-17 | Schema rules: adding is a small version step, changing or removing a big one; an unknown big version is refused with a clear message | MUST | tests with old and too new files |
| M-18 | Host adapters contain no calculation, only start, read, show | MUST | review |

### 4.3 Data

| ID | Requirement | Level | Check |
|---|---|---|---|
| M-20 | Stable keys: recording (`split_hash`) + label set + clock + time + track, 128 bit, parts also stored as columns (DR-04) | MUST | two builds, same keys; two label sets never share a key |
| M-21 | Label, camera and prediction times are linked by a frame table, never by equal numbers. *Real sample: camera and label are up to 13 ms apart* | MUST | all 20 sample frames linked |
| M-22 | "Unknown" is stored as unknown, never as 0 or "no"; every answer shows the unknown share | MUST | test with a missing sensor |
| M-23 | All labels are kept, also outside the model range; the range belongs to the run (`not_supported`), other filters to the question. *Sample: 52 of 237 are outside* | MUST | 237 objects in the table |
| M-24 | Every fact has unit, level, source, version, trust level and unknown rule | MUST | schema test |
| M-25 | Facts are stored once per (fact group, recording) and shared by dataset versions; a new model, fact or recording recomputes only itself (DR-01) | MUST | second build does nothing; one added recording computes only that recording |
| M-26 | Every run records its limits: score limit, maximum boxes, range, settings, parent run | MUST | manifest; unknown limits are shown |
| M-27 | No location, street or vehicle number in any table, log or answer | MUST | schema test |
| M-28 | Facts about the world never use a model's output | MUST | source column |
| M-29 | Shapes other than boxes and new levels (second, event, pair) can be added later without changing the keys: level registry (DR-07) | MUST (registry) / SHOULD (new levels) | a test level added without core change |

### 4.4 Function (version 1)

| ID | Requirement | Level | Check |
|---|---|---|---|
| M-30 | Sensor state step 1: radar points as counted and **moved with the object**, scans, radars, age, signal to noise, track speed, seen by, time offsets | MUST | same numbers as the trial (237 objects) |
| M-30a | Lane, direction and path of each object. *Moved into version 1 on 2026-12-21: 7 of the 10 starter questions need them* | MUST | 20 scenes checked by eye |
| M-31 | Recording metadata from Loomy joined to every object | MUST | "at night in rain" works |
| M-32 | Several matching rules per run, strict and relaxed | MUST | error budget table |
| M-33 | Six-slot questions with count, uncertainty by recording, unknown share, example scenes | MUST | 10 starter questions |
| M-34 | Compare two runs on exactly the same objects | MUST | same objects proven by a hash |
| M-35 | Official score reproduced for one run before other numbers are trusted | MUST | agreed tolerance |
| M-36 | Data per second, scenarios, events, gates, improvement finder | SHOULD | later versions |

### 4.5 Quality, speed, safety

| ID | Requirement | Level | Check |
|---|---|---|---|
| M-40 | Full test set (350 recordings, about 21,000 frames; W36 also named the ~48k-frame Loomy test set) builds in one night on one machine; can be continued after a stop, per (fact group, recording). *Trial: 2.5 s per frame; part 1: 1.15 s per frame, about 6.7 hours on one core* | MUST | measured **S1.10 (2026-12-22):** lidar/radar decode and facts faster with identical values: real sample, 1 worker, 20 frames, 3 runs on a busy PC: 1.43 s per frame best / 1.76 median before, 0.88 / 0.93 after (4 workers: 0.94 / 0.95 before, 0.69 / 0.76 after; the sample has only 2 recordings). Full set: 21,000 frames at 0.9 s is about 5.3 hours on one core, below 1.5 hours with 4 workers, on a PC that is not busy |
| M-40a | Recordings are computed in parallel by workers on one machine; the layout allows many machines (DR-01, DR-18) | MUST (layout) / SHOULD (workers) | same result with 1 and 4 workers **S1.10:** own worker pool (`runtime/pool.py`): a recording that kills or hangs its worker (`build.recording_timeout_s`) is ended, retried once alone, then reported, the others finish; Ctrl+C ends all workers; `--workers auto`; `build --shard I/N` + `combine` equal one build (tested; 1000 recordings in 2 shards combined in 3 s); same result with 1, 4 workers (tested) |
| M-41 | A typical question answers within 5 seconds on that set | SHOULD | measured **S1.10 measured at 1000 recordings (2,000,000 objects), question = object joined to 5 object-level tables and frame:** per-recording files: views 9-34 s to create, question 10-12 s; after `compact` (10 files, 390 MB): views 0.2-0.45 s, question 2.8 s in the quieter of two runs, 5.0 s when the PC was fully loaded (limit 5 s; at 100 recordings 0.5 s) |
| M-42 | A run that was interrupted never looks complete | MUST | stop test |
| M-43 | Inputs are opened read-only; output goes only to a chosen folder, never into the project's source tree | MUST | test |
| M-44 | No network access by itself, no secrets in files or logs, nothing leaves the company | MUST | test |
| M-45 | An error in one fact or recording is reported and does not stop the rest | MUST | test |
| M-46 | Text queries are read-only with a time and row limit | MUST | test |

### Carried over from W36 (owner 2026-12-21: W47 must not lose anything of W36, see [W36_TO_W47.md](W36_TO_W47.md))
| M-50 | **Metric definitions** (from W36 G-03): name, version, meaning, unit, which direction is better, interval method (Wilson for shares, bootstrap by recording otherwise); written as SQL, or as Python reviewed in code and never uploaded. A changed definition is a new version; old answers stay reproducible | MUST | a new SQL measure works without code change; version test |
| M-51 | Before `evidence/` is replaced: the built-in measures give exactly today's `cohort-eval` numbers on the same data | MUST before takeover | regression test |
| M-52 | Comparison shows paired significance (McNemar for found/missed per object, as `cohort-eval` today) next to the intervals | MUST | test with a known example |
| M-53 | Matches and answers are kept by key (question and measure versions, object hash, rule fingerprint, run, dataset version, module version, seed); asking again starts no new matching (DR-02, DR-12) | MUST | second ask takes no matching time |
| M-54 | More matching methods (Hungarian, overlap of boxes); track association separate from frame matching | SHOULD | same objects through two methods |
| M-55 | Track measures: survival, fragmentation, id switch, recovery | SHOULD | hand-counted example |
| M-56 | False positive forensics as today in `evidence/`: kinds, clusters, example scenes with Player links | MUST before takeover | same cases found as today |
| M-57 | Store raw values; groups (distance bands, night, ...) are formed when asking, never stored for every combination | MUST | design review |
| M-58 | `build --dry-run` shows what would be computed and why, and writes nothing | MUST | store unchanged byte by byte |
| M-59 | Storage place does not matter: local folder now, object storage (Azure) later; manifest written last and read by version | SHOULD | test with a second storage type |
| M-60 | Databricks reads the same tables without conversion code; the questions are tested on DuckDB and Databricks | SHOULD | D8 step 3 |
| M-61 | **Shared read-only service** (W36 R-07): login, limits per user, several readers at once, no build or write route, read-only SQL guard, query log, only inside the company network; builds are separate jobs with write rights; runbook and smoke test; own decision record; data classification confirmed first (U-05) | SHOULD | W36 security checklist |
| M-62 | **Into the standard evaluation** (W36 R-08): a measure stable on 2 or more dataset versions and agreed by the owner becomes an additive change set in `integration_package/changesets/`; parity test within an agreed tolerance; the definition records where it was promoted | SHOULD | one measure promoted |
| M-63 | **No loss when taking over `evidence/`**: each of its functions (materialize, query, cohort-eval, forensics, validate, schema, list, web routes, tab "Query & Cohorts") is switched off only after an equal replacement passes the same examples | MUST before takeover | list with test per function |
| M-64 | Camera facts: blur, exposure, saturation | SHOULD | catalogue entry checked by eye |
| M-66 | Plug-ins declare the plug-in API range they support; nothing is enabled implicitly; a failing plug-in is reported and does not stop others (DR-16) | MUST | test with a too new and a broken plug-in |
| M-67 | CLI contract: `contract_version`, `capabilities`, `--result-file`, JSON Schema per result, contract tests in host and module (DR-17) | MUST | contract test |
| M-65 | Documentation: purpose, inputs and outputs with units, errors and an example for each public function; the table documentation is generated from the schema in code | MUST | test compares documentation and schema |

## 5. Interfaces in short
Details and final names: [MODULE_INTERFACE.md](MODULE_INTERFACE.md). It wins where the two differ.

**Command line.** Every command supports `--json`. Exit codes: 0 done, 1 finished with reported problems, 2 wrong use or input, 3 version does not fit.

| Command | Does |
|---|---|
| `doctor` | checks libraries, access to the data, versions |
| `build --reader loomy --data PATH --out STORE` | facts, once per dataset version |
| `add-run --reader project_parquet --predictions PATH --store STORE` | adds and matches one model |
| `ask QUESTION.toml --store STORE [--run A --against B]` | answers one question or a set |
| `list` · `schema` | datasets, runs, facts, questions · columns with units |
| `validate --store STORE` | checks a store for completeness and rules |

**Tables:** `recording`, `second`, `frame`, `object`, `track`, `run`, `prediction`, `match_rule`, `match`, `answer`, one extra table per added fact, and `manifest.json`.

**Fact and question files (sketch, not final):**

```toml
[fact]
name = "radar_points_moved"
level = "object"
unit = "count"
needs = ["radar_points", "track_speed"]
unknown_when = "no radar data, or no track speed"
trust = "A"
```

```toml
[question]
name = "oncoming_next_lane_40m"
who = "class = 'PassengerCar' AND direction = 'oncoming' AND abs(lane_rel) = 1 AND distance_m < 40"
rule = "strict"
measure = ["recall", "speed_error"]
split = ["night", "radar_generation"]
against = "baseline"
```

**What each host adds**

| Host | Adapter | Content |
|---|---|---|
| gt_rw | plugin (`plugin.toml`, routes, one tab) | finds the module (setting, environment, neighbouring folder), starts the command line as its own process, shows answers, opens scenes in the player |
| Project | one start script, later an optional call after evaluation | passes data and prediction paths; the prediction saver already exists and is only switched on by configuration |

## 6. How similar to MF

| | MF today | sensor_state |
|---|---|---|
| Own folder, environment, version | yes | yes |
| Started by gt_rw as its own process, JSON answers | yes | yes |
| gt_rw works without it | yes | yes |
| gt_rw imports its code | no | no |
| **New:** published table schema | - | yes, because several teams read the tables |
| **New:** contract tests run by both sides | - | yes. MF's record names its unstable command line as a dependency risk |

Starting another program from gt_rw needed a decision record for MF (0010). This module needs its own one before the plugin is built.

## 7. What this means for existing code
- gt_rw's `evidence/` already does part of this (tables, matching, queries; about 5,300 lines). It uses more than ten other gt_rw modules, so it **cannot be copied out as it is**.
- **Rule: one truth.** Two programs must not compute the same number differently. Proposal: the module takes over building and matching step by step, reusing tested code from
  `evidence/`; gt_rw's own queries then read the module's tables. Until a part has moved, a test compares both on the synthetic data.
- Known limits of the project saver: one GPU only, ignore regions are missing, `prediction_id` is a track number and not a unique box number. The
  reader must handle this and record it (M-26).
- The project stays read-only from here. Anything for the project is delivered as an added file in `integration_package/changesets/`.

## 8. Mapping to older requirements
Complete trace of W36 (requirements, brief, gaps, open questions, steps, design, scope): [W36_TO_W47.md](W36_TO_W47.md).

| Older | Now |
|---|---|
| R-01 state once per test set | M-20 to M-25, M-30, M-31 |
| R-02 readable in Databricks | M-10, M-60 |
| R-03 evaluation stores predictions | exists in the project (saver), M-14 |
| R-04 custom metrics without code changes | M-16, M-33, M-50 |
| R-05 compare two runs | M-34, M-52 |
| R-06 local first | hosts A and B |
| R-07 shared service | M-61 |
| R-08 move a metric into the standard evaluation | M-62, M-35 |

## 9. Decisions (all proposals agreed, 2026-12-21)

| # | Question | Proposal |
|---|---|---|
| **S-1** | Where does the module live? | **Changed by the owner later the same day:** for now inside gt_rw, as `modules/sensor_state/`, one of a collection of modules that each run alone. Later its own repository or part of another one. (Before: own folder and git history.) Model Forensic was the other option; gt_rw was chosen because the Loomy reader, the libraries and the test tools are there |
| **S-2** | Which host first? | **project first** (B): real data and predictions are there, and gt_rw is being restructured |
| **S-3** | Libraries allowed? | numpy, pyarrow, duckdb (the project code already uses all three); gt_rw's own process stays free of them |
| **S-4** | Relation to `evidence/`? | module takes over step by step (section 7) |
| **S-5** | Version 1 scope? | section 4.4 MUST only: boxes, 1v5r, sensor state step 1, 10 questions |
| **S-6** | Name? | `sensor_state` until a better one is found |

## 10. Version 1 is accepted when
1. The local sample builds in hosts A and B with the same tables, and gt_rw opens them.
2. One real 1v5r run on the target answers the 10 questions, and its official score is reproduced.
3. The GT model runs through the same steps **without a change in the core**.
4. All MUST checks pass on Linux.

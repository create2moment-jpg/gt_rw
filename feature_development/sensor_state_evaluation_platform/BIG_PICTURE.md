# The big picture: systems, interfaces, ideas

**Purpose:** one page that shows everything the sensor state framework touches, through which interface, and where each idea plugs in. Details live in the linked
documents; concrete problems are parked at the end and solved when their step comes. Owner direction (2026-12-21): **define interfaces and ideas first; concrete
challenges later.**

## 1. Everything around it

```mermaid
flowchart LR
    DS["Datasets<br/>Loomy, others"] --> F
    MD["Metadata and scenarios<br/>Loomy, behaviour team"] --> F
    AN["Human judgements<br/>label errors, reviews"] --> F
    PR["Model outputs<br/>project saver, gt_rw, Azure"] --> R
    QF["Questions, rules,<br/>measures, gates"] --> Q
    subgraph CORE["sensor_state"]
        F["Facts<br/>once per dataset"] --> R["Runs and matches<br/>once per model"] --> Q["Answers<br/>on demand"]
    end
    Q --> GW["gt_rw<br/>Player, tabs"]
    Q --> MF["Model Forensic<br/>why this box"]
    Q --> LB["Loomy Browser<br/>scene by split_hash"]
    Q --> NB["Notebooks, Databricks"]
    Q --> RL["Release and teams<br/>scorecards, gates"]
    Q --> SEL["Data selection<br/>more examples of X"]
```

## 2. The interfaces

Each line is a contract with a version. **Status:** ✅ defined · 🟡 defined, being built · ⬜ idea, place reserved

| ID | Interface | Direction | Form | Who is on the other side | Status |
|---|---|---|---|---|---|
| IF-01 | **Dataset reader** | in | Python plug-in (`DatasetReader`): recordings, frames, labels, points, ego motion, metadata, fingerprint | Loomy plug-in; synthetic; any other dataset | 🟡 |
| IF-02 | **External facts** | in | a table keyed by recording + time (or time range) + a description file (units, trust, owner) → becomes a fact group | Loomy per-second metadata, behaviour team scenarios (cut-in, oncoming, lane change), map data | ⬜ |
| IF-03 | **Prediction reader** | in | Python plug-in: run entry with limits, evaluated frames (also empty ones), boxes | project saver (Parquet), gt_rw runs, Azure evaluation dumps, other teams' models | ✅ |
| IF-04 | **Human judgements** | in | annotation file keyed by object, prediction or scene key (primary data, never rebuilt) | label review, "this is a label error", scene tags | ⬜ |
| IF-05 | **Questions, rules, measures, gates** | in | TOML files with SQL conditions; measures as SQL or reviewed Python | every user | ✅ |
| IF-10 | **Tables** | out | Parquet + manifests + catalog; `views` for DuckDB and Spark | notebooks, Databricks, any SQL tool | 🟡 |
| IF-11 | **Command line and Python** | both | JSON envelope with contract version, `capabilities`, result schemas | gt_rw plug-in, project, scripts | 🟡 |
| IF-12 | **Answers and scorecards** | out | answer tables + example scenes; one-page scorecard | release, teams, reports | ✅ |
| IF-13 | **Scene links** | out | recording key (`split_hash`) + time + object; link templates set per host, never hard-coded | gt_rw Player, **Loomy Browser** (opens everything known about a `split_hash`) | ✅ |
| IF-14 | **Hand-over to Model Forensic** | out | scene + prediction or object key → MF explains why the model did this | Model Forensic | ⬜ |
| IF-15 | **Data selection export** | out | list of recordings and time ranges for a weak spot, in a form Loomy dataset creation can filter on | data selection, training | ⬜ |
| IF-16 | **Publishing** | out | same tables to Databricks (Delta) | team analysts | ⬜ |
| IF-17 | **Shared read-only service** | out | web/SQL access with login, no write route | everyone in the company | ⬜ |
| IF-18 | **Into the standard evaluation** | out | change set with a measure and a parity test | project evaluation, release | ⬜ |
| IF-19 | **Back into Loomy** | out | a proven fact group becomes a Loomy processor and stream | Loomy team | ⬜ |

**Inside the module** the same rule holds: each extension is a plug-in with a version, and nothing else changes when one is added.

| Extension point | Example |
|---|---|
| fact | radar points moved with the object, lane of the object |
| level | second, event, pair of objects, lane |
| matching strategy | centre distance, Hungarian, box overlap, track association |
| measure | recall, speed error, frames until found |
| table format, storage place | Parquet, Delta; local, Azure |
| host adapter | gt_rw tab, project call, notebook helper |

## 3. Keys connect everything

```mermaid
flowchart LR
    SH["split_hash<br/>= recording_key"] --> LBr["Loomy Browser<br/>all data of the recording"]
    SH --> FR["frame<br/>+ clock + time"]
    FR --> OB["object<br/>+ label set + track"]
    FR --> RF["run_frame<br/>model time to frame"]
    OB --> MA["match<br/>per run and rule"]
    RF --> MA
    MA --> AN2["answer<br/>example scenes"]
    AN2 --> SH
```

**`split_hash` is the bridge to Loomy:** with it, the Loomy Browser shows all recorded data, metadata and labels of a recording. That makes it our strongest link,
and it also means: inside the company it is an ordinary identifier; it never leaves the company (it opens everything about a drive).

## 4. Ideas and where they plug in

| Idea | Uses | New interface needed? |
|---|---|---|
| Where does the model lose quality (error budget, pain-point ranking) | IF-03, IF-05, IF-12 | no |
| Improvement finder: target in, confirmed weak spots out | IF-05, IF-12 | no |
| What if the predictions were different (no retraining) | IF-03 (derived runs) | no |
| Release gates and scorecard | IF-05, IF-12, later IF-18 | no |
| Regression watch: every new run answers all saved questions | IF-11 | no |
| Label error finder: objects that all models disagree with | IF-03, IF-12, IF-04 | no |
| Scenario questions with the behaviour team's tables | IF-02 | IF-02 |
| How many training examples of a weak situation exist, and where are more | IF-01 on training data, IF-15 | IF-15 |
| From a weak spot straight into Model Forensic | IF-13, IF-14 | IF-14 |
| What does each sensor add (radar, lidar, cameras) | facts + IF-05 | no |
| Shared definitions with an owner ("next lane", "occluded") | facts, IF-05 | no |
| Drift between dataset versions or label versions | IF-10 (several label sets) | no |
| Same answers for every team without our help | IF-16, IF-17 | IF-16, IF-17 |
| Proven facts become part of every Loomy dataset | IF-19 | IF-19 |

## 5. Concrete challenges, parked on purpose

Each has an owner question or a step where it is solved; none blocks the interfaces above.

| Challenge | Solved when |
|---|---|
| Can `split_hash` be shared outside a single team, and in which tools? | before IF-16 / IF-17 |
| Where in Databricks, which storage, who may read labels and predictions (U-02, U-05) | before IF-16 / IF-17 |
| Which official score to reproduce (I-4) | before version 1 is accepted |
| Do 1v5r labels use the same track ids and times as GT labels; which clock defines a frame (I-2) | first 1v5r data |
| Occlusion of automatic labels is always 0 | first fact check by eye |
| Lane of an object without a map (driven path only) | lane fact, step D2 |
| Reading point clouds is slow | workers and cache (DR-18) |
| Behaviour team contact, coverage of 1v5r recordings | before IF-02 |

## 6. Where to read on

| For | Read |
|---|---|
| why this matters, for other teams | [concept/archive/VISION.md](concept/archive/VISION.md) |
| the idea in depth, loops, trust | [concept/archive/CONCEPT.md](concept/archive/CONCEPT.md), [concept/archive/FRAMEWORK.md](concept/archive/FRAMEWORK.md) |
| what is required | [MODULE_REQUIREMENTS.md](MODULE_REQUIREMENTS.md), [W36_TO_W47.md](W36_TO_W47.md) |
| exact tables and commands | [MODULE_INTERFACE.md](MODULE_INTERFACE.md) |
| how it is built, binding decisions | [design](../../modules/sensor_state/docs/DESIGN.md), [decisions](../../modules/sensor_state/docs/DECISIONS.md) |
| the plan | [concept/PLAN_W47.md](concept/PLAN_W47.md) |
| who builds what, card by card | [IMPLEMENTATION_CARDS.md](IMPLEMENTATION_CARDS.md) |

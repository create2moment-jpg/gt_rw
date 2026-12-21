# Design decisions of sensor_state

**Why this page:** decisions that are expensive to change later are taken once, written down here, and only changed by a new record. Source: architecture review of
2026-12-21 (code at `86d39ef`, all requirement and concept documents, gt_rw's `evidence/` and plugin system). Accepted by the owner's instruction "solve it in the best way
possible, spend time on design to avoid rework" (2026-12-21). Where the owner had to choose, the recommended default was taken; these are marked **(default, owner may change)**.

| # | Decision | Instead of | Why now |
|---|---|---|---|
| DR-01 | **Unit of work and storage = one fact group of one recording.** Each file is written once; its name is its fingerprint (group fingerprint + recording content fingerprint). A dataset version is a manifest that lists files; versions share files | one file per group | a 14-hour build can be continued after a stop, recordings run in parallel on one or many machines, a new recording computes only itself, training data scale |
| DR-02 | **Separate commit units:** dataset version, run, match set (run x rule x dataset version), answer set. Each has its own manifest, written last. A catalog of small append-only entries lists them; no file is rewritten, no lock needed | one commit for everything | an `add-run` during a build is never lost; services and hosts read without locks |
| DR-03 | **Consumers read through the manifest** or generated views (`sensor_state views --dialect duckdb|spark`), never through path patterns | fixed file paths | layout, compaction and Delta can change without breaking anyone |
| DR-04 | **Keys:** 128 bit (32 hex characters); the natural key parts are also stored as columns; `object_key` and `track_key` contain the `label_set` (label stream + version); every frame table has one declared clock (`frame_clock`) | 64 bit, one label set, mixed clocks | 64 bit collides at ~10^9 prediction rows; 1v5r and GT labels of one recording must never join by accident |
| DR-05 | **Fact contract:** `compute(ctx)` with `ctx.recording`, `ctx.input(name)` (lined up by key by the engine), `ctx.params`, `ctx.problem()`; returns lists, numpy or Arrow arrays; every spec declares `key`, `level` and `scope` (`recording` now; `dataset` in SQL across recordings; `run` for facts that use model output) | `compute(data, inputs, params)`, inputs by row position | once other teams write facts, a change of this contract breaks all of them |
| DR-06 | **Identity in the core:** recording, frame, object and track rows (the spine) are made by the core from the reader, never by a fact | `object` as a fact | keys cannot differ between facts |
| DR-07 | **Levels from a registry** with key columns and parent level: recording, frame, object, track now; second, event, pair, lane later | fixed list | new kinds of facts without core change |
| DR-08 | **Predictions do not depend on labels:** keyed by run, recording, prediction time and number (order: score, x, y). Links (`run_frame`), matches and answers belong to (run, dataset version). `run_id` is a fingerprint of the source files, reader, settings and limits; `run_name` is only a label | prediction key from the label frame | one run against 1v5r and GT labels without copying it |
| DR-09 | **Match results:** hit, miss, false, below_score, ignored, not_supported, with a written mapping from `evidence/` (HIT, MISS, FP, BELOW, ...) | no below_score | "was there a box under the threshold?" (cause test) and parity with `cohort-eval` |
| DR-10 | **Matching:** strategy = code with a version; rule = TOML values; rule fingerprint = cache key. Version 1: `greedy_center_bev` exactly as `evidence/` (strict `<` on distance, score threshold in the rule) | rules as code | Hungarian, overlap and track association added later as strategies |
| DR-11 | **Derived runs (Change slot):** a run has `parent_run_id` and a change fingerprint; filters are views, changed values are written as a new run | copies | what-if without copying data |
| DR-12 | **Measures** return statistics per recording and a `combine` function (hits/n for recall, sums or values for errors, score/correct lists for average precision). Intervals by bootstrap over recordings, paired comparison on the same draws, seed stored; McNemar per object | measures that return one number | intervals, paired tests, gates, error budget and improvement finder all use one building block |
| DR-13 | **Question SQL:** portable subset (comparisons, AND/OR/NOT, IN, BETWEEN, IS NULL, LIKE, CASE, abs), checked by a whitelist on DuckDB's syntax tree and `evidence/`'s predicate guard, read-only connection. "Who" has three results: in, out, unknown (SQL NULL) | free SQL | same questions on DuckDB and Databricks; unknown share comes for free |
| DR-14 | **Six version numbers:** store layout, core tables, each fact group, CLI contract, plug-in API, package | one schema version | plug-ins and hosts can check what they depend on |
| DR-15 | **Primary vs rebuildable data:** only imported predictions, question, rule and annotation files are primary. Everything else is rebuilt after a major version step, never migrated | migrations | small effort for big changes |
| DR-16 | **Plug-ins:** entry points or an explicit list in the config; each declares the plug-in API range it supports; nothing is enabled implicitly; a failing plug-in is isolated and reported by `doctor` | all installed plug-ins | reproducible builds; one broken plug-in does not stop others |
| DR-17 | **CLI contract v1:** JSON envelope with `contract_version`, command `capabilities`, `--result-file PATH` (the gt_rw runner merges error output into standard output), JSON Schema files per command, contract tests in both repositories | ad-hoc JSON | hosts never break silently |
| DR-18 | **Speed is the engine's and the reader's job, facts stay pure:** each (frame, sensor) decoded once per recording and only for facts that declare the sensor; optional cache of decoded points in the reader plug-in; process pool over recordings (`build.workers`) | speed tricks inside facts | ~6.7 h on one core becomes ~1 h with 8 workers, without touching facts |
| DR-19 | **Delta is a publishing target**, not the main format (until the Databricks place, U-02, is known) | Delta first | no new dependency in the core |
| DR-20 | **gt_rw host:** separate process, no builds from the web process (as for Model Forensic, gt_rw decision 0010) | import | errors and libraries stay apart |
| DR-22 | **Approach: side-car fact store + saved predictions.** Facts are computed once per test set on CPU from the existing Loomy data and stored next to it; evaluations only save predictions with the project's existing saver; both join by keys. A Loomy dataset with these facts (IF-19) is the end state once the facts are proven | a new test dataset now; facts computed by callbacks during every evaluation | no change in the reference project; a new model costs only its predictions; facts are never mixed with model output |
| DR-21 | **Takeover of `evidence/` is tested, not assumed:** its predicate guard, Wilson and exact McNemar, matching, false positive order (duplicate > ghost track > persistent > single), cohorts (`where` + `fp_where` + population hash) and `pred_as_object` are carried over or tested against; a comparison on synthetic data must pass before any part is switched off | rewrite from the documents | no loss (W36 to W47 rule) |

## Owner choices taken as default (owner may change)

| # | Question | Default taken |
|---|---|---|
| O-1 | Several label sets (1v5r, GT, re-labelling) of the same recordings in one store? | yes, kept apart by `label_set`; compared only by time, never by key |
| O-2 | Scale for training data | about 10^5 recordings and 10^7 frames on one machine with workers; Spark later |
| O-3 | `split_hash`: the Loomy Browser shows all data of a recording from it (owner 2026-12-21) | an ordinary identifier inside the company and our link to the Loomy Browser; never leaves the company. Who may see it in shared tools is decided before IF-16/IF-17 |
| O-4 | Measures from other teams | SQL for everyone; Python only as reviewed plug-in packages, never uploaded |
| O-5 | Storage work in progress | stopped and redone with DR-01/DR-02 in the same change |

## Can wait, as long as these stay true

| Can wait | Must stay true |
|---|---|
| Delta, Databricks | everyone reads through manifests or views (DR-03) |
| Spark, many machines | one recording = one task; only the coordinator writes the manifest |
| events, pairs, lanes, occupancy, per second | level registry (DR-07); box columns are not part of identity |
| Hungarian, overlap matching, track association | strategy plug-in with version (DR-10) |
| what-if beyond `score_min` | parent run + change fingerprint (DR-11) |
| cache of decoded points, process pool | points only through the engine (DR-18) |
| gates refusing experimental columns | trust level per column; question columns found from the syntax tree |
| shared read-only service | the CLI never needs to write to answer |
| fingerprint of fact code | a test fails when a fact's source changes without a version step |

**Data check I-2 (GT sample, 2026-12-21):** label times sit on the lidar sample (0.0 and 4.3 ms), camera, radar and ego motion are 8-12.5 ms earlier. Default `frame_clock` stays the label stream; repeat for 1v5r data (card S1.6).

**Implementation notes (part 1b):** Spark views are written as `UNION ALL BY NAME` over `parquet.` paths instead of `USING parquet` (same result, works with a file list); the plug-in enable list is `[plugins] enabled`.

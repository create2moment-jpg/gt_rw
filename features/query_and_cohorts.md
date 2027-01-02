# Query & Cohorts (evidence platform) 🟡 (extension tab "Query & Cohorts")

## What it answers
Not "the model scores 0.92" but **which objects, scenes, sensor conditions and temporal states** produce the score, and how two models compare on exactly the same population. Examples:
- How does the model perform on cars beyond 30 m with more than five lidar points while the ego vehicle turns?
- Which false positives are ghost tracks, which are duplicates, and where do they concentrate (distance, ego motion, camera visibility, sensor evidence, confidence, track lifetime)?
- Did model B fix the misses of model A on post-occlusion frames, and is the difference significant?

## How it works
1. **Materialise once per dataset version.** Bundles (runs) are turned into a versioned evidence store (Parquet files queried with DuckDB; SQLite as the fallback, see [Storage](#storage-duckdb--parquet-and-sqlite)): scene, frame, object and track state (dataset-derived, model-independent), predictions per model, versioned matches, canonical evaluation records and FP forensics. Unchanged stages are never recomputed (content hashes + versions).
2. **Query.** Arbitrary populations are SQL predicates over the stored state; no inference or matching is rerun.
3. **Evaluate a cohort.** Recall, precision, localisation/velocity/yaw/size errors and tracking continuity per model with Wilson 95 % intervals, on the identical population for every model (population sha256 shown), plus an exact McNemar test on the paired GT boxes.
4. **FP forensics.** Categories (instantaneous, persistent, ghost track, duplicate), the eight FP hypotheses, concentrations by context (lift over the overall FP rate) and representative cases with deep links into the workbench.

## How to use
**Materialise** (from the workspace root; or the "Materialise" form in the tab for runs the backend knows):
```powershell
py -3.13 -I -B backend\gtdebug_backend\evidence\__main__.py materialize --runs synthetic_baseline synthetic_improved --dataset-version synthetic_v1 --match dist=2,score=0.3 --match dist=4,score=0.3,class_aware=0
py -3.13 -I -B backend\gtdebug_backend\evidence\__main__.py materialize --runs synthetic_baseline synthetic_improved --dataset-version synthetic_v1 --dry-run
```
Add `--signatures` to also materialise `fp_signature` (FP backtrace signature + FP cluster per FP record, stage
`sig:<model>:<match_config>`; `features/fp_population.md`); on an existing dataset version only that stage is computed.
`--runs` takes run ids under `artifacts/runs` (`--runs-dir`) or bundle directories. Running it again with the same inputs prints `cached` for every stage and leaves the files byte-identical; adding a `--match` computes only the new evaluation stages. A run whose GT/scene differs from the dataset version is refused (exit 3); use a new `--dataset-version` or `--force`.

**Tab views** (`#/cohorts`):

| View | What you do |
|---|---|
| SQL | Write read-only SQL (Ctrl+Enter), browse the schema (click a column to insert it, units shown), pick one of the 31 example queries. Rows with `seq_id` + `frame_index` get an **open** link to the FP / FN Investigation tab (`#/investigation?run=..&seq=..&frame=..&det=..`). "Use as cohort" takes the WHERE of an `object_state` query. CSV export. |
| Cohort metrics | Predicate over `object_state` (or a saved cohort), model A (baseline) and B, match config, FP restriction mode. Shows the comparison table with deltas, per-class recall, FP categories and the McNemar test. Save the cohort. |
| FP forensics | Model, optional baseline (regressions), optional predicate over `fp_forensics`. Categories, hypotheses, top concentrations, per-feature bins, representative cases (highest confidence, longest lived, high sensor evidence, high ego motion, ghost track, boundary, success, model regression) and regressed GT boxes, each with deep links. |
| (from FP Backtrace / Sparse Internals) | "Open as cohort" on similar FPs or an FP cluster saves a cohort (`where` = their frames, `fp_where` = exactly those predictions, FP mode `predicate`) and opens Cohort metrics. |
| Saved cohorts | Logical datasets (predicate + dataset version, never copies) with population size and hash; evaluate, list objects, delete. |

**CLI** for CI / Azure ML: `query`, `cohort-eval`, `forensics`, `validate`, `schema --markdown`, `list` (all with `--json`).

**FP restriction for precision** (`fp_mode`): `auto` applies the cohort predicate to predictions (view `pred_as_object`); if the predicate uses GT-only columns (`track_age_s`, `manual`, `occlusion_fraction`, …) it falls back to `near_cohort` (FPs within 2 × dist_thr of a cohort object) and says so. `predicate` uses your own FP predicate; `all` counts every FP of the covered frames. FPs inside ignore boxes are excluded by default.

## Metrics for any selection (data source "Sensor state") 🟡 (tried on two recordings with synthetic boxes; larger stores pending)
**Data source** at the top of the tab switches between the evidence store (everything above) and the [sensor state store](sensor_state.md); the
choice is remembered in the browser. It is there when the sensor state plug-in is on. You describe objects in SQL and get precision, recall, F1, false
boxes, AP and errors for exactly these; it is SQL, no AI.

| What you want | How |
|---|---|
| Start from an example | click one under **Queries**; `+ and` adds it to the condition that is there |
| Write your own | a condition as after WHERE (`class = 'PassengerCar' AND distance_m < 40`), Ctrl+Enter. **Facts** lists every column (meaning on hover, a click inserts it and offers its values). "Labels only" facts give recall only: a false box does not have them |
| A table of your own | a complete SELECT (views `match_v`, `label_v`, `box_v`, `frame_v`); a row with a `recording_key` opens in the player |
| Match more or less strictly | **Within** 0.5 / 1 / 2 / 4 m, or click a distance in the chart. The main numbers change at once, the rest follows |
| Another score limit | **Score ≥**; below the lowest stored score there is nothing to show |
| Why are objects missed | the bar: score too low, wrong class, too far off, nothing near. Each miss counts once, in this order; a click lists them |
| See one | click a row of the list: the player opens at its frame with the object selected and the predicted box dashed, with its score. **Back to the metrics** returns to the same list |
| Compare two runs | **compare with**: same frames, same labels, at the same score limit and at equal false boxes. The better value is bold; an interval needs 20 recordings |
| Put three or four models side by side | **+ Model** beside *compare with*: one table, a row per model, all counted on the frames and objects every one of them covers. In the Sensor Player: **Analyse these 3 in all sequences** |
| Look into one of them | **Open against A** in its row: the comparison of two with causes and lists, counted on what these two cover. **Back to the table** returns; **Make first** compares the others with this one |
| Automatic or manual labels | **Labels**, in Weak spots and in Query (only when the store has both) |
| Keep a query | **Save query**: `commands/queries/<name>.sql`, the folder the command line reads too |

**How to read it**
- The line above the numbers says what was counted: distance, score, objects, recordings, share unknown, kind of labels. Automatic and manual labels are never mixed.
- "If unknown counted" is the range the number could have if the store knew the missing facts (a far object often has no known lane). It is no confidence interval.
- "At the edge" are pairs with only one side in the selection. The object decides, the box is not counted as false.
- Nothing selected? The page says which part no recording fits and offers to run without it.
- A distance the run was not matched with: **Match again** adds a match set with 0.5, 1, 2 and 4 m, with the rules and score limits the run had. The old one stays.
- Three or four models: under each value is the difference to A with its 95 % interval (from 20 recordings on), not corrected for the number of models or queries. The score
  limits and the sensor set of A hold for all, so the values can change with another first model or one more model. What a model has alone is left out and said above the table. "Found at A's number of
  false boxes" moves the score limit of each model until it has no more false boxes than A. mAP has no difference; the position error has no interval. No best value is marked.
- Runs judged within different ranges, or matched before ignore areas were left out: the page names each one and offers to match it.
- "Synthetic boxes": the run was made from the labels plus noise. The numbers say nothing about a model.

**How it works:** the backend starts the `sensor_state` module as a separate process (argument list, no shell) and reads its JSON. One calculation at a
time; a newer question of the same browser tab replaces the older one; the last 50 answers are kept until the store changes. A condition is given as its
AND parts, so that a scene part counts on its own (frames for "per 100 frames", "0 of 2 recordings"); a file run on the command line stays one part, so its
"per 100 frames" can differ. The SQL is checked and locked by the module (`design/METRICS.md` section 2). Settings: `sensor_state.metrics_timeout_s`, `sensor_state.match_timeout_min`.

**Who may calculate and save:** only a browser on this computer (or where `GTWB_ALLOW_LAUNCH=1` is set), same origin, JSON. A query name is plain (letters,
digits, `_`). Files written from here carry `-- saved: workbench`; only those can be replaced, after a question. Examples and files written by hand are never changed.

**Time from click to answer** (2 recordings, development PC with other work running): new query or score limit 1.9 to 2.5 s, about half of it the start of
Python; another distance 4 to 8 ms for the main numbers, 2.1 to 2.3 s for all; other kind of labels 2 ms; seen before below 0.1 s; two runs 3.1 to 3.6 s;
match again 4 s. Not measured on a large store (the module's target is 10 s for 1000 recordings).

**Limits:** a list holds the first 200 rows (the module's limit; it says how many there are). "Approaching a roundabout" needs facts per second, which the store
does not have yet. The chart of the distances and the groups show run A when two are compared. A product export without `modules/` and `commands/` has the switch, but says what is missing.

## What it needs
Bundles of schema 1.0–1.2. Without GT the state tables are empty and metrics say so. Sensor columns (`lidar_points_in_gt_box`, `radar_points_in_gt_box`, RCS, Doppler residual, points in predicted boxes, `sensor_disagreement`) need schema-1.2 point tensors (`s0.<sensor>.points`, e.g. synthetic `--sensors` runs or a `--no-model` sensor export); otherwise they are NULL. Ego motion needs `ego_pose`; FoV flags need camera calibration in the frames.

## Limits
- **Storage:** DuckDB + Parquet by default, SQLite (stdlib) as the fallback, behind the same store interfaces (see below). Analysis loads populations into Python; fine for ~48 000 frames on a workstation, not for much more.
- **Matching:** one strategy (`greedy_center_bev`, mirrors the reference); class-aware or agnostic, any distance/score threshold. No Hungarian/IoU matcher, no AP curves (the curve-based metrics stay in Overview/evil).
- **Occlusion** is a geometric BEV proxy, not a label; `visible` is "in a camera FoV or has lidar points".
- **Tracking continuity** is computed from frame-level matches (MT/PT/ML, fragmentation, ID switches as in `tracks.py`); it is not motmetrics/HOTA.
- **Ghost tracks** need predicted track ids; non-temporal models get persistent "spatial chains" instead.
- **Concentrations** are correlations (lift), not causes. Quartile bins are used for features without natural edges.
- Materialisation over HTTP is limited to runs the backend already lists.

## Storage: DuckDB + Parquet and SQLite
Two implementations of the same store interface (`evidence/stores.py`, `evidence/parquet_store.py`; W32 item 2);
extraction, matching, evaluation, enrichment and analysis do not know which one runs.

| | DuckDB + Parquet (default) | SQLite (fallback) |
|---|---|---|
| Files | `artifacts/evidence/<dv>/parquet/`: `_catalog.json` + zstd Parquet per table and partition | `artifacts/evidence/<dv>/evidence.sqlite` |
| Partitions | dataset tables: one; `prediction`, `model_frame`: per model; `match`, `evaluation_record`, `fp_forensics`, `fp_signature`: per (model, match config); small tables rewritten whole | one file |
| Atomic stage | new files, then `_catalog.json` replaced (write, fsync, rename); unlisted files are deleted by the next writer | one SQLite transaction |
| Writers | one per dataset version (`parquet/.lock`, waits up to 60 s) | SQLite file lock |
| Reads | in-memory DuckDB per dataset version, cached per catalog version (RAM registry `evidence.duckdb`), a view per table | fresh read-only connection per query |

- **Choice:** `$GTWB_EVIDENCE_STORE` = `auto` (default: DuckDB when `duckdb` and `pyarrow` are importable, else SQLite) |
  `duckdb` | `sqlite`; per run `materialize --store ...` or `MaterializeRequest.store`. A query uses whatever store the
  dataset version has on disk. Materialising a dataset version that exists in the other format copies it over first
  (one transaction; the old files are then deleted), so its stage caches carry over: nothing is recomputed.
- **Read-only user SQL on DuckDB:** the same text check as SQLite, DuckDB's parser must see exactly one SELECT, file
  access outside the dataset's `parquet/` directory, extensions and configuration changes are off
  (`enable_external_access = false`, `allowed_directories`, `lock_configuration = true`), plus timeout and row limit.
- **SQL dialect:** the DuckDB engine is set up like SQLite where they differ: integer division (`7 / 2 = 3`), NULLs
  first in ascending order, comparison results returned as 0/1, "no such column" errors worded as in SQLite.
  Remaining differences: DuckDB has no `AVG()` over a comparison (write `AVG(CAST(status = 'TP' AS INT))`),
  `CAST(x AS INT)` rounds (use `CAST(trunc(x) AS INT)`; the SQLite engine provides `trunc` too), `LIKE` is case
  sensitive, non-aggregated columns must be in `GROUP BY`, and rows without `ORDER BY` can come back in another
  order. The examples are written in the common subset; the tests run every example, cohort-eval and forensics on
  both stores and require identical results.
- **Measured** (synthetic_v1 store doubled up to 10,240 frames, every example + 6 cohort-evals, Windows dev box):

| frames | SQLite MB | Parquet MB | query p95 SQLite / DuckDB ms | query max SQLite / DuckDB ms | cohort-eval p95 SQLite / DuckDB ms |
|---|---|---|---|---|---|
| 80 | 29 | 3 | 32 / 26 | 168 / 35 | 82 / 98 |
| 640 | 245 | 14 | 279 / 38 | 1,304 / 40 | 215 / 261 |
| 2,560 | 1,003 | 42 | 1,411 / 82 | 5,030 / 97 | 907 / 743 |
| 10,240 | 4,112 | 137 | 8,097 / 262 | 53,572 / 270 | 3,860 / 3,068 |

  Queries stay interactive (p95 0.26 s at 10k frames, 31x faster than SQLite; 30x smaller files). Cohort-eval
  gains only ~20 %: it loads the population into Python (`analysis.py`), which now dominates. A first query after a
  new materialisation builds the DuckDB views (p95 ~0.1-0.3 s). Each query costs ~2 ms fixed overhead (SQLite 0.2 ms).

## Why missed (finer)
**Report** (right of "Weak spots | Query") makes one page about the chosen run, or about the "compare with" run against run A: Open it, or Save it for a colleague. It is a file of its own without recording names; nothing is written into the store. The night writes the same page as `export/report.html`.

In the result view the card "Why missed" shows the finer split of the module command `why` under the four old groups (score too low, wrong class, too far off, nothing near): each cause with count, share, share among all objects of the same classes, who has to act (label, sensor, model, tracking) and, when opened, one sentence on what to look at next. A click on a group or a cause lists its objects and opens the player. False boxes get their own card. The weak spot rows show their two largest causes. If the module cannot answer `why`, the old coarse bar stays. Causes, order and limits: `modules/sensor_state/docs/WHY.md`. The night run writes `export/why.csv`.

## Related
- [sensor_state.md](sensor_state.md) (the store and the player), `commands/queries/README.md` (query files), `feature_development/sensor_state_evaluation_platform/design/METRICS.md` (formulas)
- Code of the sensor state source: `frontend/js/tabs/ext/metrics_{view,result,many,many_logic,list,charts,logic,style,weak,weak_logic,why,why_logic,report,report_logic}.js`, `backend/gtdebug_backend/sensor_state_view/{metrics,metrics_run,metrics_cli,metrics_text,metrics_weak,metrics_why,query_files,results}.py`; tests `tests/backend/test_sensor_state_metrics.py`, `tests/frontend/test_metrics.js`, `tests/frontend/test_metrics_many.js`, `tests/backend/test_sensor_state_weakspots.py`, `tests/frontend/test_metrics_weak.js`, `tests/backend/test_sensor_state_why.py`, `tests/frontend/test_metrics_why.js`; the first view of the sensor state source is **Weak spots** (`sensor_state weakspots`): the situations that cost the most, confirmed on a second half of the recordings, a click opens the condition in the query view with its list
- `schemas/evidence_v1.md` (tables, columns, units, versions), `backend/gtdebug_backend/evidence/` (code), `backend/gtdebug_backend/ext/evidence.py` (routes)
- `docs/research/briefs/sensor_state_evaluation_platform_prompt.md`, `docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §3
- `docs/ground_truth/deep_dives/DD-07_evaluation_pipeline.md` (metric definitions mirrored)
- [fp_fn_investigation.md](fp_fn_investigation.md) (deep-link target), [run_comparison.md](run_comparison.md)

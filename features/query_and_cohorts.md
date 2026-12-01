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

## Related
- `schemas/evidence_v1.md` (tables, columns, units, versions), `backend/gtdebug_backend/evidence/` (code), `backend/gtdebug_backend/ext/evidence.py` (routes)
- `docs/research/briefs/sensor_state_evaluation_platform_prompt.md`, `docs/architecture/EVIDENCE_PLATFORM_DESIGN.md` §3
- `docs/ground_truth/deep_dives/DD-07_evaluation_pipeline.md` (metric definitions mirrored)
- [fp_fn_investigation.md](fp_fn_investigation.md) (deep-link target), [run_comparison.md](run_comparison.md)

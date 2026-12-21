# Requirements and status

> **W36 record, continued in W47.** Everything here stays valid unless [W36_TO_W47.md](W36_TO_W47.md) names an owner decision that changed it.

> 2026-12-21: the platform becomes a self-contained module. New requirements and the mapping of R-01 to R-08: [MODULE_REQUIREMENTS.md](MODULE_REQUIREMENTS.md) (agreed).

Status vocabulary: see `../README.md`. "Synthetic" = verified on synthetic bundles only. Evidence paths are relative to
the workspace root. Last reviewed: 2026-12-12 (by reading code and docs; **tests were not re-run in this review**).

## A. Owner request (2026-12-12)

| ID | Requirement | Acceptance criterion | Status | Evidence / gap |
|---|---|---|---|---|
| R-01 | Build sensor/object state once for a Loomy test set | One command turns a dataset version into state tables; re-run is a no-op | synthetic; real: small test split only | `evidence/materialize.py`, `adapters/loomy_direct`; gap G-01 |
| R-02 | State is queryable from Databricks | Same tables readable by Databricks without conversion code | not started | Parquet exists; Delta/ABFS publish missing: G-05 |
| R-03 | A normal evaluation stores predictions **and** GT | One run of the standard evaluation leaves a persisted, versioned prediction+GT artifact | not started | Standard-eval output format unknown: U-01, G-02 |
| R-04 | Custom metrics computed on the fly from GT + predictions | A metric is defined once (name, version, definition) and evaluated on any population without code changes to the platform | partial | Cohort metrics are fixed in `analysis.py`; no registry: G-03 |
| R-05 | Compare two runs on the custom metrics | Same population (hash shown), per-metric values, deltas and significance | synthetic, fixed metric set | `cohort-eval`, McNemar; generalise: G-04 |
| R-06 | Test locally first | Whole flow runs on a workstation, no network | synthetic | `features/query_and_cohorts.md` |
| R-07 | Host on a compute instance for anyone | Read-only multi-user service, authenticated, bounded resources | not started | Current backend is single-user loopback: G-06 |
| R-08 | Easy path to integrate a useful metric into the standard evaluation | Promotion procedure produces a reviewable change set; metric value in the standard eval equals the platform value on the same population | not started | G-07 |

## B. Owner brief (PDF), by section

| Brief § | Requirement | Status | Evidence |
|---|---|---|---|
| 3 | scene/frame/object/track state, prediction, match, evaluation_record | synthetic | `schemas/evidence_v1.md` |
| 4 | Raw measurable quantities, buckets at query time (ego motion, camera, LiDAR, temporal) | synthetic; camera blur/exposure/saturation absent; no intersection/road attributes | `evidence/schema.py` (grep: blur, exposure, saturation, intersection = 0 hits) — G-09 |
| 5 | Object/track questions; occlusion, survival, fragmentation, ID switch, recovery | synthetic; occlusion is a geometric proxy | `features/query_and_cohorts.md` Limits |
| 6 | Predictions persisted; matching once per config, versioned; detection matching vs track association | synthetic; one matcher (`greedy_center_bev`); track association not separate | `evidence/matching.py` — G-08 |
| 7 | Context enrichment after base evaluation; no combinatorial materialisation | synthetic | `evidence/enrichment.py` |
| 8 | FP forensics: categories, concentrations, representative cases, visual inspection | synthetic | Query & Cohorts tab, deep links |
| 9 | SQL/DataFrame-like querying; join to evaluation records | synthetic (SQL; no DataFrame API) | `evidence/stores.py` read-only engine |
| 10 | Immutable dataset versions with manifest; logical cohorts as queries | synthetic | `manifest.json`, `cohorts/<id>.json` |
| 11 | Parquet + DuckDB behind store interfaces; storage-location agnostic; ~48k frames on a workstation | measured to 10,240 frames only; no remote storage | `features/query_and_cohorts.md` Storage — G-05, G-10 |
| 12 | Version-keyed caches; re-query triggers no inference or re-matching | synthetic | `stage_cache` |
| 13 | Python 3.10+, typed, tested, CLI/API, dry-run, provenance | largely (stdlib + optional duckdb/pyarrow) | `evidence/cli.py`, `tests/backend/test_evidence*.py` |
| 14-15 | Interfaces and definition of done | interfaces exist as Protocols; DoD met on synthetic only | `evidence/domain.py:236-330` |

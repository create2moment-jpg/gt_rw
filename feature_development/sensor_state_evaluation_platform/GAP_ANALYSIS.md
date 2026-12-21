# Gap analysis

> **W36 record, continued in W47.** Everything here stays valid unless [W36_TO_W47.md](W36_TO_W47.md) names an owner decision that changed it.

## Exists today (read from the code, 2026-12-12)
- `backend/gtdebug_backend/evidence/`: extraction, matching, evaluation, enrichment, analysis, Parquet/DuckDB + SQLite
  stores behind `Protocol`s (`domain.py`), CLI (`materialize`, `query`, `cohort-eval`, `forensics`, `validate`, `schema`,
  `list`), HTTP routes (`ext/evidence.py`), UI tab "Query & Cohorts".
- Versioning and caching: dataset fingerprint, stage keys (`dataset`, `pred:`, `eval:`, `sig:`), immutable dataset versions.
- Real-data entry for tests: `adapters/loomy_direct` (stdlib reader of the shipped test split).
- A separate prediction exchange format and evaluator in `backend/gtdebug_backend/modelbench/` (`schemas/modelbench_v1.md`).

## Missing
| ID | Gap | Why it matters | Closed by |
|---|---|---|---|
| G-01 | State materialisation from the **full real Loomy test set** (~48k frames), not the shipped 20-frame test split | R-01; no real-data validation yet | SSP-1 |
| G-02 | Sink that persists predictions + GT from the **standard evaluation** run | R-03; today predictions arrive as capture bundles | SSP-2 |
| G-03 | **Metric registry**: versioned custom metric definitions evaluated on any population | R-04; metrics are hard-coded in `analysis.py` | SSP-3 |
| G-04 | Run comparison for registry metrics (paired deltas, CIs for non-binary metrics, saved comparison report) | R-05 | SSP-3 |
| G-05 | Shared storage: object-store paths (Azure), atomic catalog commit without POSIX rename, Delta/Databricks publish | R-02, brief §11 | SSP-4 |
| G-06 | Multi-user hosted service: authentication, per-user limits, concurrent readers, no write routes, deployment recipe | R-07 | SSP-4 |
| G-07 | Promotion path into the standard evaluation (change set, parity test, versioning) | R-08 | SSP-5 |
| G-08 | Matching strategies beyond greedy BEV (Hungarian/IoU), temporal track association distinct from frame matching | brief §6 | SSP-3+ |
| G-09 | Missing state fields: camera blur/exposure/saturation, intersection/road attributes; occlusion is a proxy | brief §4 | SSP-1 (as data allows) |
| G-10 | Scale proof at 48k frames; cohort-eval loads populations into Python (`analysis.py`) and dominated time at 10k frames | brief §11 | SSP-1 / SSP-4 |

## Unknowns (do not guess; need an answer before the dependent phase)
| ID | Question | Blocks | Who can answer |
|---|---|---|---|
| U-01 | What does the **standard evaluation** emit today (files, schema, where stored, are predictions kept)? Can it write a hook or file at the end of a run? | SSP-2 | Owner / evaluation code owner |
| U-02 | Which Databricks workspace/catalog and which storage account hold the Loomy test set; can state tables be written next to it (Delta) or only to a separate store? | SSP-1, SSP-4 | Owner / data platform |
| U-03 | Does the full test set (~48k frames) already exist as a Loomy dataset reachable from the compute instance, and in which environment can Loomy run (decision 0001; roadmap B1/B3)? | SSP-1 | Owner |
| U-04 | Which custom metrics does the owner want first (candidate list for SSP-3 acceptance)? | SSP-3 | Owner |
| U-05 | Hosting target (AzureML compute instance? VM?), identity provider, who may read GT and predictions (data classification) | SSP-4 | Owner / IT |
| U-06 | Is the "standard evaluation set" the reference `evaluate` run, modelbench, or both? | SSP-5 | Owner |

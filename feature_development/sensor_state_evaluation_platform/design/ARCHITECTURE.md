# Architecture (target)

> **W36 record, continued in W47.** Everything here stays valid unless [W36_TO_W47.md](../W36_TO_W47.md) names an owner decision that changed it.

Design intent: **keep the existing evidence core; add narrow, named seams for the real-data source, the evaluation sink,
the metric registry and the hosted service.** No rewrite. Facts about the existing code are cited; everything else is a
proposal and marked *(proposal)*.

## 1. Layers and ownership

| Layer | Responsibility | Exists | Interface (`evidence/domain.py`) |
|---|---|---|---|
| Source | Read a dataset (Loomy) and expose scenes/frames/GT/sensor evidence | bundles + `loomy_direct` | `DatasetAdapter`, `SourceBundle` |
| Extraction | Compute scene/frame/object/track state (model independent) | yes | `StateExtractor` |
| Prediction sink *(proposal)* | Persist predictions + GT of a standard evaluation run | no | new `PredictionSink` *(proposal)* |
| Matching | GT↔prediction, once per config, versioned | greedy BEV only | `MatchingEngine` |
| Evaluation | Canonical `evaluation_record` | yes | `EvaluationEngine` |
| Enrichment | Context join after base evaluation | yes | (module `enrichment.py`) |
| Metrics *(proposal)* | Registry of versioned custom metrics over populations | no (fixed in `analysis.py`) | new `Metric`, `MetricRegistry` *(proposal)* |
| Analysis | Cohorts, comparison, forensics | yes | `QueryEngine`, `CohortDefinition` |
| Storage | Parquet+DuckDB / SQLite behind stores | yes | `SensorStateStore`, `ObjectStateStore`, `PredictionStore`, `EvaluationStore` |
| Service | HTTP/CLI over analysis | single-user loopback | `ext/evidence.py`, `cli.py` |

Dependency rule: analysis and metrics depend on stores and domain types only; no layer imports a concrete storage engine
(already enforced by tests running every example on both stores).

## 2. Data flow and keys

1. **State (A):** `materialize` hashes inputs and writes `scene_state, frame_state, object_state, track_state` under a
   dataset version. Immutable; key = dataset fingerprint (`schemas/evidence_v1.md`, stage `dataset`).
2. **Prediction (B):** stage `pred:<model>` keyed by prediction content sha256. *(proposal)* The sink writes the same
   bundle/exchange format the stage already consumes, so no new ingestion path is needed; the open question is what the
   standard evaluation can emit (U-01).
3. **Match + record (C):** stage `eval:<model>:<match_config_id>`; recomputed only when an upstream key changes
   (brief §12).
4. **Metrics (D)** *(proposal)*: result key = sha256(metric id + metric version + population sha256 + match config id +
   `pred:` key + evaluator version). Re-asking is a cache hit; no inference, no re-matching.
5. **Comparison:** run A vs run B only if both share the dataset version; the population (set of `obj_key`) is identical
   and its hash is printed with every result (already done in `cohort-eval`).

## 3. Metric registry *(proposal, closes G-03/G-04)*

A metric is data plus a pure function:

```
MetricSpec { id, version, description, unit, population: object_state|pred_as_object|track, 
             definition: SQL over canonical tables  |  python callable (id@version, registered in code),
             aggregation, ci_method: wilson|bootstrap|none, higher_is_better }
```
- SQL metrics run through the existing read-only engine, so they are safe to accept from users on the hosted service.
- Python metrics are registered in code only (reviewed), never uploaded.
- Changing a definition requires a new `version`; old results stay valid and reproducible.
- Built-in metrics (recall, precision, localisation/velocity/yaw error, continuity) are re-expressed as registry entries
  and must reproduce today's `cohort-eval` numbers exactly (regression test).

## 4. Hosting *(proposal, SSP-4; U-05 open)*

- One read-only service process: loads dataset versions from shared storage, exposes query, cohort-eval, compare,
  forensics. **No materialise route** in hosted mode; materialisation is a batch job on a compute instance with write access.
- Storage behind existing store interfaces: local Parquet today; object storage path needs an atomic-commit strategy
  (today: write files then replace `_catalog.json` by rename, `parquet_store.py`) — on object storage use a versioned
  catalog file written last and read by version (G-05).
- Databricks reads the Parquet tables directly (or a Delta registration of the same files) so SQL there and DuckDB here
  see identical columns (`schemas/evidence_v1.md` is the contract).
- Resource control reuses the existing guard/registry (`AGENTS.md` §5); hosted limits per user are new work.

## 5. Integration with the standard evaluation *(proposal, SSP-5)*

1. A metric earns promotion by: agreed definition, stable across ≥2 dataset versions, owner sign-off.
2. Promotion artifact = a change set under `integration_package/changesets/` adding the metric as an **additive** module
   in the evaluation code (reference stays read-only; decision record required for any edit of an existing file).
3. Parity test: the standard evaluation's value equals the platform's on the same population within a stated tolerance.
4. The registry entry records `promoted_in: <evaluator version>`.

## 6. Security checklist (hosted mode)
Authentication in front of the service; read-only SQL guard already present (single SELECT, no file access, timeout, row
limit); no write or capture routes; no real data in git; audit log of queries; data classification of GT and predictions
confirmed (U-05); no exposure outside the company network. The LAN-sharing preference applies to static documentation
only, never to this service.

## 7. Risks
| Risk | Mitigation |
|---|---|
| Real Loomy cannot run where the platform runs (decision 0001, B1/B3) | Materialise in the model environment, ship Parquet; the platform never needs Loomy |
| Standard eval output differs from capture bundles | Adapter boundary + parity test (SSP-2) |
| Python-side population load limits scale | Push metric SQL into the engine (registry SQL metrics) before optimising |
| Metric definition drift across runs | Version + population hash in every result |

## 8. Home and re-evaluation (owner decision, 2026-12-12)
> Replaced by owner decision 2026-12-21: self-contained module, for now in `modules/sensor_state/` of this repository ([../MODULE_REQUIREMENTS.md](../MODULE_REQUIREMENTS.md)).

The platform lives in this workspace (`gt_rw`), next to the debugging workbench: code in
`backend/gtdebug_backend/evidence/`, records in this folder. Consequences:
- A new or re-trained model is evaluated on the **existing** dataset version: capture its predictions (GPU machine,
  `adapters/capture`), then `evidence materialize --runs <new run> --dataset-version <dv>` adds only the `pred:` and
  `eval:` stages; scene/object/track state is not recomputed (stage cache, `schemas/evidence_v1.md`).
- Any model or config is accepted (decision 0002, config-agnostic runs), so the same sensor-state populations compare
  GT, 1v5r and release models, within the modelbench scope limits.
- Hosted multi-user use (SSP-4) is a separate step with its own decision record; the debugging servers stay on loopback.

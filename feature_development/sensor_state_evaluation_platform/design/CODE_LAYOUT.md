# Code layout

> **W36 record, continued in W47.** Everything here stays valid unless [W36_TO_W47.md](../W36_TO_W47.md) names an owner decision that changed it.

Existing code stays where it is (moving it would break imports and 3 test modules for no gain). New code is added in
the same package under clear sub-packages, and a feature page is written when each phase ships.

| Concern | Existing path | Planned addition *(proposal)* |
|---|---|---|
| Domain types and Protocols | `backend/gtdebug_backend/evidence/domain.py` | `PredictionSink`, `Metric` protocols |
| Source adapters | `adapters/loomy_direct/`, `adapters/capture/` | `adapters/loomy_state/` (model-env job writing state Parquet) |
| Extraction | `evidence/extraction.py` | new fields behind extractor version bump (G-09) |
| Matching | `evidence/matching.py` | `hungarian_iou`, track association (G-08) |
| Evaluation records | `evidence/evaluation.py` | — |
| Enrichment / forensics | `evidence/enrichment.py` | — |
| Metrics | `evidence/analysis.py` (fixed) | `evidence/metrics/` registry + built-ins + compare |
| Storage | `evidence/stores.py`, `evidence/parquet_store.py` | object-storage backend |
| CLI | `evidence/cli.py` | `metrics list|run|compare` |
| HTTP | `backend/gtdebug_backend/ext/evidence.py` | hosted read-only profile |
| Schema contract | `schemas/evidence_v1.md`, `evidence/schema.py` | `evidence_schema` minor bump per added table/column |
| Tests | `tests/backend/test_evidence*.py` | `test_metrics_registry.py`, `test_prediction_sink.py` |
| User docs | `features/query_and_cohorts.md` | `features/sensor_state_evaluation_platform.md` at ship |
| Development record | this folder | `status/*.md` per change |

Documentation standard for new code: public API purpose, inputs/outputs with units/shapes, assumptions, errors, a
runnable example; schema docs regenerated from `schema.py`, never hand-edited.

# Roadmap

> **W36 record, continued in W47.** Everything here stays valid unless [W36_TO_W47.md](W36_TO_W47.md) names an owner decision that changed it.

Phases are ordered by dependency. Each has exit criteria that can be checked by command. A phase starts only when its
*unknowns* (GAP_ANALYSIS.md) are answered. Commands below are PowerShell on the dev box; run Linux equivalents on the target.

| Phase | Goal | Needs | Exit criteria | Verify with |
|---|---|---|---|---|
| **SSP-0** Baseline and structure | Folder, requirements, gap analysis, design; confirm the existing core still passes | nothing | Docs reviewed; evidence tests pass (27 + 15 passed on 2026-12-12; `test_evidence_crafted.py` pending); roadmap row added | `py -3.13 -I -B tests\backend\run_tests.py` (re-run and record in `status/`) |
| **SSP-1** Real state | Materialise state from the real Loomy test set; query it (locally, then from Databricks) | U-02, U-03 | State for the full set exists as a dataset version; `validate` clean; 5 owner questions answered by SQL; 48k-frame timing recorded; NULL-rate report per column | `evidence materialize --dry-run` then real run; `evidence validate`; timings in `status/` |
| **SSP-2** Prediction + GT sink | A normal evaluation leaves predictions + GT in the platform exchange format | U-01 | One standard run produces the artifact; `materialize` ingests it without manual steps; headline metric of the standard eval is reproduced from `evaluation_record` within a stated tolerance | parity test + `cohort-eval` on the whole population |
| **SSP-3** Metric registry and run comparison | Custom metrics defined once, evaluated on any population, two runs compared on identical populations | U-04 | Registry with versioned definitions; ≥3 owner metrics implemented; compare two runs with population hash, deltas, CIs; results cached by (metric version, population, match config, run) | new `tests/backend/test_metrics_registry.py`; CLI `metrics compare` |
| **SSP-4** Shared hosting | Read-only team service on a compute instance; shared storage | U-02, U-05 | Authenticated read-only service; no write route reachable; resource limits; storage behind the existing store interfaces on object storage; runbook | deployment smoke test, security checklist in `design/ARCHITECTURE.md` §6 |
| **SSP-5** Promotion into standard evaluation | A chosen metric is added to the standard evaluation set reviewably | U-06 | Promotion procedure documented; one metric promoted as an `integration_package/changesets/` change set; parity test platform == standard eval on the same population | change-set validation procedure from `integration_package/README.md` |

## Definition of done (feature)
All phases exit; `features/sensor_state_evaluation_platform.md` written from the template in `features/README.md`;
`roadmap/README.md` row marked done with evidence; this folder's status set to `shipped`.

## Not in scope
Model-improvement automation (brief §16); the online 1v5r model (decision `modelbench-scope`); uploading any data or
results outside the company.

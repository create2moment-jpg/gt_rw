# Guide for AI coding assistants (Copilot, Claude, others)

This workspace studies and debugs a multimodal sparse 3D detection and tracking model. Read this before answering questions or proposing changes.

## 1. Two codebases, different rules
| | Path | Rule |
|---|---|---|
| **Reference** (the model code) | `C:\Users\aneesh\work\projects\collection\project` (see `config/reference_project.toml`) | **Read-only.** Never edit, format, run, test or `git` anything there. Proposed changes go into `integration_package/changesets/` as patches (`integration_package/README.md`). |
| **Workspace** (this repo) | `GT_Research_Workspace/` | All new code, docs, tests and experiments. |

`project/tmp/` is the owner's personal collection, **not** part of the model codebase; never treat it as a source of truth about the model.

## 2. Where knowledge lives
| Question type | Start here |
|---|---|
| "What does module X do / what shape is tensor Y?" | `docs/ground_truth/` (01 overview … 12 eval infra), `09_code_navigation.md` maps concepts to files |
| "Why is it designed like this, what are the options, what should we change?" | `docs/design_study/` (decision records DC-Q/F/T/E/R-xx, separate GT and 1v5r verdicts) |
| "Is this a known bug?" | `docs/ground_truth/11_findings.md` (F-xx, with status) |
| "What should we try next?" | `docs/design_study/SUMMARY.md` (OPP-01..34, start here), `scenario_study/04_improvement_plan.md`, `docs/research/ROADMAP.md` (P0-P4), `docs/sensors/IDEAS.md` |
| "Exactly how does X behave / what number is Y?" | `docs/ground_truth/deep_dives/DD-01..08` (data pipeline, worked frame, code walkthrough, maths, compute, temporal dynamics, evaluation, failure modes) |
| "How does the online 1v5r model do X?" | `docs/online_1v5r/01-12` (mirrors `docs/ground_truth/`) |
| "How do we cope with scenario X / at level Ln?" | `scenario_study/` (capabilities, operating conditions, SC-01..14, expectation matrix, improvement plan) |
| "Where is file/concept/ID X discussed?" | `docs/KNOWLEDGE_INDEX.md` |
| "How do lidar/radar/camera behave, classical methods?" | `docs/sensors/` |
| "What can the tool do / how do I use feature X?" | `features/README.md` (catalogue, one page per feature) |
| "How does the debugging tool work?" | `docs/architecture/DEBUGGER_DESIGN.md`, `SENSOR_EXPLORER_DESIGN.md`, `schemas/README.md`, `backend/README.md`, `frontend/README.md`, `adapters/capture/README.md` |
| Decisions taken | `docs/decisions/` |
| Status | `roadmap/README.md`, `roadmap/BACKLOG.md` |

Path aliases used in docs: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`.

## 3. Two consumers of one head
The sparse-detection head `SD/` serves:
- **DYO ground truth (GT):** offline, lidar + cameras, quality-first. The north star is the best possible ground truth.
- **1v5r online model:** 1 camera + 5 radars, QNN-quantised, latency-bound.

Every recommendation must state its effect on **both**: "good for GT, not exportable for 1v5r" is a valid and useful answer.

## 4. How to answer well
1. **Ground every claim in code:** cite `path:line` in the reference. If you infer, say "(inference)".
2. **Reuse the decision records:** cite DC-xx / F-xx IDs instead of re-deriving.
3. **Separate observation, correlation and hypothesis** (the workbench uses the same labels).
4. **For an improvement, give:**
   - the change (files, config keys)
   - the expected effect (as a hypothesis)
   - the cost (compute, latency, QNN/ONNX export)
   - the risk
   - an experiment (metric, data, ablation)
   - how to observe it in the workbench
5. **Respect the export constraints for 1v5r:** static shapes, no data-dependent control flow, QNN-friendly ops; see the DC-R records.

## 5. Working on the workspace code
- **Python:** workbench code runs on the stdlib; numpy (in `.venv`, `uv sync`) is optional acceleration with a stdlib
  fallback that must give the same results (sensor player: `backend/gtdebug_backend/sensors/vec.py`; test both paths).
  Start the backend with `.venv/bin/python -I -B backend/run_backend.py` (Linux, the target) or
  `.venv\Scripts\python.exe -I -B backend\run_backend.py` (Windows); `py -3.13 -I -B …` exercises the fallback. Every
  in-memory cache registers with `resources/registry.py` (bounded, one RAM budget). Tests:
  - `tests/test_integrity.py`
  - `tests/backend/run_tests.py`
  - `tests/capture/run_tests.py`
  - frontend tests at `/tests/frontend/` with the backend running
- **Frontend:** build-free ES modules with `// @ts-check` JSDoc; no npm or CDN.
- **Data:** only via Loomy and the config's data module (decision 0001). The tool is config-agnostic (decision 0002): never hard-code GT sizes; use the run's manifest profile.
- **Git:** local history only. The pre-commit hook verifies the reference is unchanged; never bypass it.

## 6. Ready-made prompts
- "Using `docs/design_study/fusion_decoder/README.md` (DC-F-xx on sampling) and `SD/deformable_cross_attention.py`, propose a multi-point weighted sampling variant that stays QNN-exportable for 1v5r and estimate its cost."
- "From `docs/ground_truth/11_findings.md`, list the confirmed findings that affect GT recall and write the change set for the two cheapest fixes."
- "Given an FP detection id from a workbench session export, explain which evidence supports each hypothesis and what capture would disambiguate them."
- "Using `docs/sensors/radar.md` and the radar fields in the data, suggest radar preprocessing for 1v5r that reduces ghost FPs, with the workbench statistic that would measure it."

# Guide for AI coding assistants (Copilot, Claude, others)

This workspace studies and debugs a multimodal sparse 3D detection and tracking model. Read this before answering questions or proposing changes.

## 1. Two codebases, different rules
| | Path | Rule |
|---|---|---|
| **Reference** (the model code) | per machine: `config/reference_project.local.toml` (git-ignored) or `$GTDEBUG_REFERENCE_PATH` | **Read-only.** Never edit, format, run, test or `git` anything there. Proposed changes go into `integration_package/changesets/` as patches (`integration_package/README.md`). |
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
**Default setup (decision 0006):** a run without `--config_name` is the **1v5r trifocal** config (1 camera + 5 radars, no
lidar); the lidar GT config is selected explicitly and stays supported and tested. Never assume lidar or several cameras
in workbench code: read the run's profile / manifest (slot groups, cameras, feature maps, `fov_metric_ranges_deg`).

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

### Non-negotiable rules (enforced in code and tests; never weaken them)
- **Reference is read-only.** Never write, format, run, test or `git` inside it; no `pip install -e` of it. The
  integrity guard (`tools/integrity/integrity.py`) and the pre-commit hook check it; never bypass the hook.
- **Linux (Ubuntu) is the target**, Windows only a dev box. Write Linux-first code: XDG paths, fcntl locks, `/proc` and
  cgroup probes, `os.path.join` / `pathlib` (never backslash joins). **No machine-specific paths in committed files**:
  the reference path lives in `config/reference_project.local.toml` or `$GTDEBUG_REFERENCE_PATH`; an empty path means
  "not configured" and tools must refuse, never fall back to the current directory.
- **Real data never enters git.** Bundles live under `artifacts/` and the cache root (both git-ignored); tests read real
  data from the reference path and skip if it is absent.
- **Never crash or hang.** Every in-memory cache registers with `resources/registry.py` (one RAM budget); heavy work
  goes through guard admission and deadlines (`guard/**`); long loops call `guard.pace()`; waits are bounded
  (`guard/singleflight.py`); CPU-heavy batch work runs in the process pool (`parallel.py`), never in server threads.
- **Settings, not constants.** Tunables are declared in the settings registry (`settings/catalog.py`); performance
  defaults come from the hardware profile (`hardware/**`, `config/hardware.toml`). Don't pin values in `config/*.toml`
  that the hardware layer should decide.
- **Observability.** Wrap new expensive steps in `stages.stage(...)` (Server-Timing). Results that are expensive to
  recompute go through the persistent tier (`resources/persist.py`: content-keyed, wipeable).
- **No installs without the owner's OK.** Dependencies go through `uv add` (pyproject + `uv.lock`).

### Map of the workbench (`backend/gtdebug_backend/` unless noted)
| Area | Where |
|---|---|
| HTTP server, routes, start-up and ports | `server.py`, `startup.py`, `ext/*` (extensions) |
| Run store and caches | `store.py`, `resources/{registry,persist,disk,config,api}.py` |
| Hardware profile, guard (memory, hangs, advisor) | `hardware/**`, `guard/**` |
| Settings, diagnostics, stage timing | `settings/**`, `diagnostics/**`, `stages.py` |
| Run Control: start / follow / stop the `commands/` scripts from the UI | `launcher.py`, `ext/launcher.py` (`features/run_control.md`) |
| Sensor player, explain / FP backtrace, evidence, studies, What-if, recorder, patches, training probe | `sensors/`, `explain/`, `evidence/`, `studies/`, `live/` + `adapters/live/`, `recorder/`, `patches/`, `trainprobe/` |
| Capture on the model machine | `adapters/capture/gtdebug_capture/**` (runs in the model environment; torch imported lazily) |
| Real Loomy test-data reader | `adapters/loomy_direct/**` |
| Synthetic data (tiny … real … stress) | `tools/synth/**`, `config/synth_profiles.toml` |
| GPU validation, benchmark | `tools/validate/**` (`docs/runbooks/GPU_VALIDATION.md`), `tools/bench/**` (`docs/research/scale_benchmark.md`) |
| Frontend | `frontend/js/**`: build-free ES modules with `// @ts-check` JSDoc; no npm or CDN |

### Run and test
- **Backend:** `.venv/bin/python -I -B backend/run_backend.py` (Linux, the target) or
  `.venv\Scripts\python.exe -I -B backend\run_backend.py` (Windows). A busy port moves to the next free one. Remote use:
  `sh commands/60_workbench.sh` (detached over SSH) plus an SSH tunnel (`features/remote_access.md`).
- **Tests:** each suite's runner uses pytest when available:
  - `tests/backend/run_tests.py`, `tests/capture/run_tests.py`, `tests/live/run_tests.py`
  - `tests/loomy_direct/run_tests.py`, `tests/integration/run_tests.py`, `tests/synth/run_tests.py`
  - `tests/validate/run_tests.py`, `tests/test_integrity.py`
  - frontend at `http://127.0.0.1:<port>/tests/frontend/index.html?base=/static/`
  - everything at once: `uv run python tools/dev/check.py`
- **Synthetic fixture runs are cached** (`tests/backend/fixture_cache.py`). Tests must treat them as read-only; use
  `private_copy` to modify one.
- **Commit gate (pre-commit hook):** reference integrity, no new ruff findings, no new pyrefly errors in staged files.
  Fix findings; don't add blanket `noqa` or ignores.
- **Data:** only via Loomy and the config's data module in production (decision 0001). The tool is config-agnostic
  (decision 0002): never hard-code GT sizes; use the run's manifest profile.

## 6. Fix round after the GPU validation (on the model machine)
1. Open the report's `report.md` (verdict, blockers, MANUAL items) and `probes/*.json` for the failing check.
2. Find the check in `tools/validate/gpuval/stages/*.py` and the code it exercises. Decide whether the **check** or the
   **workbench / adapter** is wrong: the checks were written from reading the reference and had never run before.
   Ground the decision in the reference code (`path:line`).
3. Fix it in the workspace only. Add or adjust a unit test (fakes are fine) so the case stays covered off-GPU.
4. Re-run just that stage: `python tools/validate/validate_gpu.py --stages S3 …` (same arguments as the full run).
   Then run the full suites, then commit (the gate must pass).
5. Record any changed tolerance or interpretation, with its reason, in the matching validation doc:
   `adapters/capture/EXPLAIN_VALIDATION.md`, `adapters/live/VALIDATION.md` or `features/training_timeline.md`.

## 7. Ready-made prompts
- "Using `docs/design_study/fusion_decoder/README.md` (DC-F-xx on sampling) and `SD/deformable_cross_attention.py`, propose a multi-point weighted sampling variant that stays QNN-exportable for 1v5r and estimate its cost."
- "From `docs/ground_truth/11_findings.md`, list the confirmed findings that affect GT recall and write the change set for the two cheapest fixes."
- "Given an FP detection id from a workbench session export, explain which evidence supports each hypothesis and what capture would disambiguate them."
- "Using `docs/sensors/radar.md` and the radar fields in the data, suggest radar preprocessing for 1v5r that reduces ghost FPs, with the workbench statistic that would measure it."

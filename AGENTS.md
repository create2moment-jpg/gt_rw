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
| "How is feature F being built, what is open, what is unknown?" | `feature_development/README.md` (one folder per feature: requirements, gaps, design, roadmap, status notes) |
| "How does the debugging tool work?" | `docs/architecture/DEBUGGER_DESIGN.md`, `SENSOR_EXPLORER_DESIGN.md`, `schemas/README.md`, `backend/README.md`, `frontend/README.md`, `adapters/capture/README.md` |
| Decisions taken | `docs/decisions/` |
| Current work on the target machine (sensor state, model evaluation): state, next tasks | `worklog/HANDOVER_TARGET.md` |
| Plans to improve the models, evaluation and debugging; every brainstorm | `docs/improvement_plans/README.md` (its rules say where an idea and a result go) |
| Status | `docs/OVERVIEW.md` (the only status page; keep it current), archive: `roadmap/BACKLOG.md` |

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
| Run Control: start / follow / stop the `commands/` scripts from the UI | `launcher.py`, `integrations/gtwb_integ_ref/launch_commands.py`, `ext/launcher.py` (`features/run_control.md`) |
| Sensor player, explain / FP backtrace, evidence, studies, What-if, recorder, patches, training probe | `sensors/`, `explain/`, `evidence/`, `studies/`, `live/` + `adapters/live/`, `recorder/`, `patches/`, `trainprobe/` |
| Capture on the model machine | `adapters/capture/gtdebug_capture/**` (runs in the model environment; torch imported lazily) |
| Real Loomy test-data reader | `adapters/loomy_direct/**` |
| Synthetic data (tiny … real … stress) | `tools/synth/**`, `config/synth_profiles.toml` |
| GPU validation, benchmark | `tools/validate/**` (`docs/runbooks/GPU_VALIDATION.md`), `tools/bench/**` (`docs/research/scale_benchmark.md`) |
| Frontend | `frontend/js/**`: build-free ES modules with `// @ts-check` JSDoc; no npm or CDN |

### Feature packages (switchable extensions)
Target architecture (plugins, configurator, supplier separation): `docs/architecture/PRODUCT_ARCHITECTURE.md`,
steps with owners (Copilot / review / Opus): `roadmap/PLUGIN_MIGRATION_PLAN.md`. New code follows its layer rules.

The reference integration is its own package, `integrations/gtwb_integ_ref/` (manifests `plugin.toml` and `plugin.d/*.toml`, installable
as `gtwb-integ-ref`); the core never imports it and starts without it (`tests/backend/test_core_alone.py`). Workspace root:
`gtdebug_backend/workspace.py` (`GTWB_WORKSPACE`, else the checkout).

Each feature is its own package with a plugin manifest in `backend/gtdebug_backend/builtin_plugins/<id>.toml` (routes, settings,
job kinds, tabs; `plugins/` loads them). How to add one, or a private plugin: `docs/runbooks/WRITE_A_PLUGIN.md`. Users switch
plugins off on the Solution page (setting `plugins.disabled`). A missing or broken extension leaves the rest of the workbench unchanged and its routes answer 404; the tab hides. One
page per feature in `features/` (`features/README.md` is the catalogue).

| Extension | Backend package | Feature page |
|---|---|---|
| `player` | `sensors/` | `sensor_player.md` |
| `sensor_state` (off by default; facts in the Sensor Player, original data as a run) | `sensor_state_view/`, `store_virtual.py` (a run without files: check `run.virtual` before reading files of a run) | `sensor_state.md` |
| `label_review` (needs `sensor_state`; judging bar in the Sensor Player, started on GT quality) | `label_review/` | `label_review.md` |
| `evidence` | `evidence/` | `query_and_cohorts.md` |
| `insights` | `studies/` | `insights_and_ai.md` |
| `training`, `trainprobe` | `training_logs/`, `trainprobe/` | `training_and_loss.md`, `training_timeline.md` |
| `explain` | `explain/` | `fp_backtrace.md`, `sparse_internals.md` |
| `live` | `live/` + `adapters/live/` | `what_if_replay.md`, `head_only_rerun.md` |
| `recorder`, `patches`, `featuremaps` | `recorder/`, `patches/`, `featuremaps.py` | `flight_recorder.md`, `feature_patches.md`, `feature_maps.md` |
| `resources`, `jobs` | `resources/`, `jobs/` | `resource_management.md` |
| `launcher` | `launcher.py`, `launcher_browse.py`, `launcher_memory.py` | `run_control.md` |
| `update` | `ext/update.py` | `workbench_basics.md` |
| `aeb`, `aeb_review` | `aeb/` | `aeb_simulator.md` |
| `radar_attrs` (+ `radar_scans/`, the radar point filter) | `radar_attrs/`, `radar_scans/` | `radar_attributes.md`, `model_capture.md` |
| `negative_effects` | `negative_effects/` | `negative_effects.md` |
| `run_diff` (optional, off by default) | `run_diff/` | `run_diff.md` |
| `mf_bridge` | `integrations/gtwb_integ_ref/mf_bridge/`, `integrations/gtwb_integ_ref/mf_bridge_ext.py` | `mf_bridge.md` |
| `docs` (read and search the Markdown documents) | `docs_pages/` | `docs_viewer.md` |
| `storage` | `storage/` | `storage.md` |
| `refpoints` | `refpoints/` | `refpoints.md` |
| `layouts` (+ gadgets) | `layouts/` | `layouts.md`, `gadgets.md` |
| `solution` (configurator: active solution, plugin switches) | `solutions/` | `solutions.md` |
| `performance` (a page only; reads `report/performance.json` of a run) | `tools/sensor_state/performance.py`, `stage_functions.py` | `performance.md` |
| profiling (capture side) | `perf/`, `adapters/capture/gtdebug_capture/perf_gate.py` | `profiling.md` |

Terminal sessions that survive an SSH drop: `commands/70_session.sh` (the tool's own, no tmux/screen needed).

### Product rules
- **A new feature is a switchable package**, isolated like the ones above. No feature creep inside existing packages;
  a feature must never destabilise the rest of the tool.
- **Everything is fixable from the GUI.** Every error message the user sees names an in-GUI fix (a button, a setting,
  a Run Control field). No "set this env var" or "run this in a terminal" as the only fix. Security gates stay.
- **Keep each file's line endings** (some files are CRLF, most LF). Never reformat a whole file in a feature change.

### Danger zones (ask before changing; review line by line)
| Zone | Where | Rule |
|---|---|---|
| 1. Capture adapter and model hooks | `adapters/capture/**`, `adapters/live/**`, head replay, surround, `radar_scans/`, the radar point filter | A wrong hook silently changes the model's input or output. Every change needs the bit-identity check: the same CPU synthetic capture before and after must give identical frame JSON and tensors (`python tools/dev/bundle_diff.py <before> <after>`: exit 0 = identical, 1 = differences listed; only the allowlisted `VOLATILE` timing/id fields are ignored); on the A6000 the same `kept` count and detections (`compare_bundles`). |
| 2. Security-gated bridges | `launcher.py`, `ext/launcher.py`, `procrun.py`, `integrations/gtwb_integ_ref/mf_bridge/`, `integrations/gtwb_integ_ref/mf_bridge_ext.py`, `storage/` (trash, slim, empty), `aeb/` jobs, `ext/update.py` | Never loosen path containment, the `is_special` screen, program-identity confirmation (`_require_confirmed`), the launch gate, same-origin checks, the single job slot, or argv handling (never through a shell; user text after `--`). Add a test for every new path or text input. |
| 3. Jobs, caches, concurrency | `jobs/`, `resources/`, `parallel.py`, `guard/` | Bounded waits only; every cache registered. Deadlocks and leaks only show under load. |
| 4. Schema and evidence store | `schemas/`, `evidence/` materialisation | A change needs a schema version bump and a compatibility test with an old bundle. |
| 5. Reference changes | `integration_package/` | Change sets only (PROJECT_RULES §4); never edit the reference. |

**Escalation:** a failing target check in zone 1 or 2, or a fix of more than about 50 lines across packages, goes to a
stronger model or a line-by-line human review before merging. Never "fix" a flaky test by loosening a timeout or an
assertion, adding a retry or a skip: find the race.

### Run and test
- **Backend:** `.venv/bin/python -I -B backend/run_backend.py` (Linux, the target) or
  `.venv\Scripts\python.exe -I -B backend\run_backend.py` (Windows). A busy port moves to the next free one. Remote use:
  `sh commands/60_workbench.sh` (detached over SSH) plus an SSH tunnel (`features/remote_access.md`).
- **Tests:** each suite's runner uses pytest when available:
  - `tests/backend/run_tests.py`, `tests/capture/run_tests.py`, `tests/live/run_tests.py`
  - `tests/loomy_direct/run_tests.py`, `tests/integration/run_tests.py`, `tests/synth/run_tests.py`
  - `tests/validate/run_tests.py`, `tests/test_integrity.py`
  - frontend at `http://127.0.0.1:<port>/tests/frontend/index.html?base=/static/`
  - everything at once: `uv run python tools/dev/check.py` (lint, types, every pytest suite one by one, and the
    frontend runner in headless Chrome / Chromium / Edge on a free loopback port; `--only-frontend` runs just that,
    `--strict` fails when no browser is found). **Run it green before every commit**: there is no CI yet.
  - Layers (decision 0013): `tests/backend/test_layers.py` fails on any import from a lower layer into a higher one
    (api < kernel < data < feature < app) and on adapter↔backend imports outside its allowlist. Never add an
    allowlist entry to get green: move the code down or invert the dependency. L0 contracts live in
    `backend/gtdebug_backend/api/` (stdlib only: errors, capability tokens, Protocols, contract kit `api.testing`).
  - `check.py --supplier-report` prints where supplier names still appear in tracked files (`tools/dev/supplier_scan.py`, report only; `--enforce DIR` there fails per clean folder).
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

## 8. Agents and skills
Roles (`.github/agents/*.agent.md` for Copilot, `.claude/agents/` for Claude Code) and step-by-step procedures (`.claude/skills/*/SKILL.md`, read by both) for the work in this file: cards, checks, plugins, capture changes, GPU fix rounds, flaky tests, reference change sets, model questions, decision records, and the `sensor_state` module. Overview and rules for keeping them current: [docs/runbooks/AGENTS_AND_SKILLS.md](docs/runbooks/AGENTS_AND_SKILLS.md). This file stays the source of truth; a skill only points to it.

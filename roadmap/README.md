# Project roadmap: GT Research Workspace

> **The current state is in [docs/OVERVIEW.md](../docs/OVERVIEW.md).** This page shows the milestones until 2026-12-06.

What is implemented, what is in progress and what is still to do. It was the status page until 2026-12-06.

- **Guiding philosophy:** the workbench is built like an independent vendor's product and delivered to the GT project as reviewable patches. See [BACKLOG.md](BACKLOG.md#guiding-philosophy-build-it-like-an-independent-vendor-integrate-it-as-a-patch) and [../integration_package/README.md](../integration_package/README.md).
- **Detailed backlog** with acceptance criteria: [BACKLOG.md](BACKLOG.md)
- **Feature catalogue** (what each feature does and how to use it): [../features/README.md](../features/README.md). Status lives here; feature pages link back.
- **Model-improvement research** (P0-P4 proposals for the GT model itself): [../docs/research/ROADMAP.md](../docs/research/ROADMAP.md)

Last updated: 2026-12-06 (Feature maps tab, Diagnostics Server guard, label review; stale rows corrected). Workstream detail W24-W34 lives in [BACKLOG.md](BACKLOG.md).

## Legend

| Mark | Meaning |
|---|---|
| ✅ Done | Implemented, committed and verified (tests or review) |
| 🟡 Partial | Implemented but not fully verified, or verified only here and not on the model machine |
| 🔵 In progress | Work started, not finished or not committed |
| ⬜ To do | Not started |
| ⛔ Blocked | Needs a decision, approval or resource (see "Blockers") |

## Milestones

| # | Milestone | Status | Evidence |
|---|---|---|---|
| 0 | Isolated workspace, reference integrity | ✅ Done | `PROJECT_RULES.md`, `tools/integrity/`, baseline in `integrity/manifests/`, pre-commit guard |
| 1 | Discovery: complete repository understanding | ✅ Done | `docs/ground_truth/PHASE1_DISCOVERY_REPORT.md`, `docs/research/discovery/01-05` |
| 2 | Reverse engineering: verified architecture | 🟡 Partial | Docs 01-08; 9 findings hand-confirmed, the rest "reported" (`docs/ground_truth/11_findings.md`). Tensor shapes marked *(inference)* await a real capture |
| 3 | Comprehensive technical documentation | ✅ Done | `docs/ground_truth/00-12` (about 260 KB) |
| 4 | Research: ranked improvement proposals | 🟡 Partial | `docs/research/ROADMAP.md` (P0-P4) written; no experiments run; the "Advanced Research Challenge" pass is not done |
| 5 | Debugger design (backend, frontend, instrumentation) | ✅ Done | `docs/architecture/DEBUGGER_DESIGN.md`, `schemas/README.md` (artifact schema v1 + API) |
| 6 | MVP: detection, evaluation, FP investigation | 🟡 Partial | Backend + frontend verified in the browser on **synthetic** runs; real-model data pending (B1, B2) |
| 7 | Advanced visualisation: queries, sampling, features, attention, denoising | 🟡 Partial | Queries, microscope, self-attention, learned-vs-tracked verified on synthetic data; feature maps ✅ synthetic (2026-12-06); denoising view ⬜ |
| 8 | Tracking analysis: temporal views, query lineage | 🟡 Partial | Track analytics, lineage and tracking tab verified on synthetic data |
| 9 | Validation: performance, correctness, regression | 🟡 Partial | 190 tests pass here (7 integrity, 50 capture, 73 backend, 60 frontend); V1-V5 need the GPU machine |
| 10 | Final platform: fully documented research workstation | ⬜ To do | |

## Workstreams (owner vision, 2026-11-29)

The goal is a competitive edge: understand the sparse-detection head deeply, analyse and debug models fast, and get concrete improvement ideas for DYO ground truth and the 1v5r online model.

| WS | Workstream | Output | Status |
|---|---|---|---|
| W1 | **Design-choice study of the detection and tracking head** (`MM/tasks/sparse_detection`, shared by GT and 1v5r): per decision, what is implemented, the options, the likely motivation, a verdict and improvements | `docs/design_study/` | ✅ Done (DC-Q, DC-F, DC-T) |
| W2 | **1v5r camera-radar online model study**: same head, lighter online config; its design choices and deltas versus GT | `docs/design_study/1v5r/` | ✅ Done (DC-R) |
| W3 | **Copilot-ready knowledge base**: docs indexed by file, class and decision, plus assistant instructions, so anyone can ask Copilot/Claude for grounded improvements | `AGENTS.md`, `.github/copilot-instructions.md`, `docs/KNOWLEDGE_INDEX.md` | ⬜ To do |
| W4 | **Classical sensor processing, fusion and tracking**: lidar and radar properties and artefacts, classical fusion and tracking (KF/IMM, JPDA/MHT/PMBM, CFAR, ghosts, multipath, …) mapped to ideas, preprocessing layers and debugger checks for this model | `docs/sensors/` | ✅ Done (32 ideas) |
| W5 | **Sensor data explorer in the workbench**: read data at the needed place (raw inputs, encoder outputs, head inputs, sampled features) and plot statistics | capture points + workbench tab | ⬜ To do (design first) |
| W6 | **Config-agnostic workbench**: any Loomy sparse-detection config and task (decision 0002) | schema 1.1, backend, frontend, capture | ✅ Done on synthetic gt/release/non-temporal runs (all 30 tab×run combinations clean in the browser; 97 backend, 77 capture, 85 frontend tests). Capture side unverified on a real model (B1) |
| W7 | **Encoder study**: existing camera (YOLOv4-tiny), lidar (PointPillars/UNet, DLE) and radar (DeepRadarNet) encoders vs the most appropriate encoders for best-possible GT (offline) and for 1v5r (online); builds on the owner's ConvNeXt camera-encoder study | `docs/design_study/encoders/` | ✅ Done (DC-E) |
| W8 | **Data clean-up** (label quality, ghost/duplicate labels, auto vs manual label noise, sensor-data defects) | [features/label_quality.md](../features/label_quality.md), Insights → Label review | 🟡 Label-quality tooling done on synthetic (planted defects found on 3 seeds); real dataset ranking + decision record open |
| W9 | **GT deep dives**: data pipeline, one frame worked example, code walkthrough, math appendix, compute/memory budget, temporal dynamics, evaluation pipeline, failure-mode catalogue | `docs/ground_truth/deep_dives/DD-01..08` | ✅ Done |
| W10 | **Online 1v5r documentation**, mirroring the GT set (starting point `sparse_detection_temporal_1v5r/model.py`) | `docs/online_1v5r/01-12` | ✅ Done |
| W11 | **Scenario study**: SAE levels and 39 capabilities, operating conditions (2 Hz training vs 15 Hz inference), 14 scenarios, expectation matrix, improvement plan | `scenario_study/` | ✅ Done |
| W12 | **Sensor player** (Loomy points with all properties, 3D labels, inspection, 83 interpretation hints, no-model/no-GT mode) | `ext/player`, Player tab | ✅ Done on synthetic (`4e48af3`); real export ⛔ B1 |
| W13 | **Evidence platform** (owner brief): versioned SQLite state, read-only SQL, cohorts, Wilson CIs, model comparison, FP forensics | `evidence/`, Query & Cohorts tab | ✅ Done on synthetic (`d6232f7`) |
| W14 | **Studies (no AI) + local AI assistant** (670 studies, 371 prompts, 127.0.0.1:8081/v1 localhost-only) | `studies/`, Insights tab | ✅ Done on synthetic; real local model not yet exercised |
| W15 | **Loss-balancing study + Training & Loss tool** | `docs/research/loss_balancing_study.md`, Training tab | ✅ Done (`2d81f34`) |
| W16 | **Evaluation and metrics study** | `docs/research/evaluation_study.md` | ✅ Done (`7cd9f33`) |
| W18 | **Explainable sparse detection — TOP PRIORITY (owner, 2026-11-29)**: internals capture (logits, top-k funnel, memory selection, Hungarian cost terms, DN replay, exact per-sensor contributions, ablations/attribution) and FP backtrace + Sparse internals tabs | `docs/architecture/EXPLAIN_DESIGN.md`, capture `explain` level, Explain + Internals tabs | ✅ Done on synthetic (capture `fc08cd2`, tabs `50e8189`; trace recovers 99/99 planted FP causes). ⛔ GPU checklist `adapters/capture/EXPLAIN_VALIDATION.md` E0-E7 (B1) |
| W19-W21 | **Real-time debugging**: live what-if replay (synthetic engine + localhost model server), FP population search by trace signature, trace diff between runs | What-if tab, Similar FPs / FP clusters, diff mode | ✅ Done on synthetic; model server ⛔ GPU validation L0-L6 |
| W22-W23 | **Flight recorder** (8 triggers, windows, live following) and **feature patches** at sampled locations; ego motion read from the Loomy odometry; What-if ego presets | Recorder tab, patch strip, schema 1.4 | ✅ Done on synthetic; ⛔ GPU steps R0-R6, P0-P5 |
| W17 | **Rerun export** (optional; own GUI stays primary) | backlog | ⬜ To do |
| W47 | **Performance diagnosis** (owner 2026-12-21): find where the model loses quality, rank the weak spots by cost, test the cause, then fix. Pilot on 1v5r, then the GT model; Model Forensic + gt_rw only; the improved W36: keeps all of it (item by item: feature branch, `W36_TO_W47.md`) | [BACKLOG.md](BACKLOG.md) W47 | ⬜ planning only until the restructuring is done; then sensor state + question catalogue on the existing dumps; end goal: release questionnaire with gates |
| W38 | **1v5r as the default setup, done right** (default config, per-sector FOV metrics, camera-count aware FOV border, radar-aware studies and evidence, `tiny_1v5r_gt` fixture; GT stays supported) | [decision 0006](../docs/decisions/0006-1v5r-default-setup.md), `roadmap/BACKLOG.md` W38 | 🟡 pass 1 built 2026-12-18; pass 2 (radar_off, preset filtering, L2.2, radar proposals, reference metrics) and A6000 verification pending |
| W36 | **Sensor state & evaluation platform, production path**: real Loomy state, standard-eval prediction sink, metric registry, hosted read-only service, promotion into the standard evaluation | [feature_development/sensor_state_evaluation_platform](../feature_development/sensor_state_evaluation_platform/README.md) | ➡️ **replaced by W47** (owner 2026-12-21). Nothing dropped: every step has its place in W47, see [PLAN_W47](../feature_development/sensor_state_evaluation_platform/concept/PLAN_W47.md) |
| W37 | **Model improvement: false AEB activations of the 1v5r model** (truck yaw, spray, vegetation as pedestrian, pedestrian velocity): analysis, ideas register, study protocol, tools MI-T-01..06 | [docs/model_improvement](../docs/model_improvement/README.md), `roadmap/BACKLOG.md` W37 | ⬜ analysis done 2026-12-18; first step owner check H-VEG-1 |
| W1-W7 synthesis | Ranked opportunities across all studies (OPP-01..34), week-1 checks, sequences, conflicts | `docs/design_study/SUMMARY.md` | ✅ Done |

**Runtime checks that can reorder every ranking** (model machine; no checkpoint needed for most):
1. **Frame-spacing histogram** (`relative_ego_pose_timestamps_s` over about 200 training batches): GT is likely about 2.14 Hz and 1v5r about 2 Hz; rule out the legacy 0.25 Hz data.
2. **F-58 lidar `delta_t`**: `gtdebug_capture.check_lidar_nan`. It is now likely benign because NaN is cast into the integer intensity type, but the value must be checked.
3. **F-94 camera init**: is `AZUREML_DATAREFERENCE_ingest_init` set in GT jobs?
4. **250-box label cap**: how often frames exceed it.
5. **1v5r at the deployment rate**: FP/h at 15 Hz.
All five, with every other GPU check (E0-E7, R/P, L0-L6, T0-T3, W28/W29), run in one command with one report: `docs/runbooks/GPU_VALIDATION.md`.

**North star:** the best ground truth possible. Every workstream ranks its proposals by expected impact on GT quality, with 1v5r transfer as a secondary column.

**Scope note:** `project/tmp/` is the owner's personal collection (productivity tooling, notes), **not part of the project**. Docs may mention it as background, never as a source of truth about the model. `tmp/.../model_forensic_pipeline_v2` is a separate project built by another Claude session.

## Component status

### Workspace and safety
| Item | Status | Notes |
|---|---|---|
| Workspace structure, README, rules, `.gitignore` | ✅ Done | |
| Reference path config (`config/reference_project.toml`) | ✅ Done | Includes the GT entry-point config |
| Baseline manifest (SHA-256 of 94,377 files, 28 GB) | ✅ Done | `integrity/manifests/baseline_20261129T022019.*` |
| Integrity verify (quick and full) | ✅ Done | Reference **UNCHANGED** at every commit so far |
| Pre-commit guard blocking commits if the reference changed | ✅ Done | `tools/git-hooks/pre-commit` |
| Integrity tool tests | ✅ Done | 7 tests |

### Documentation (`docs/ground_truth/`)
| Doc | Status |
|---|---|
| 00 Plan, discovery report | ✅ Done |
| 01 Architecture overview | ✅ Done |
| 02 Configuration reference | ✅ Done |
| 03 Module reference | ✅ Done |
| 04 Query lifecycle | ✅ Done |
| 05 Feature extraction and sampling | ✅ Done |
| 06 Training and losses | ✅ Done |
| 07 Inference and tracking | ✅ Done |
| 08 Tensor reference | 🟡 Partial: some shapes are inferences until a capture confirms them |
| 09 Code navigation | ✅ Done |
| 10 Glossary | ✅ Done |
| 11 Findings register (F-01..F-55) | 🟡 Partial: 9 hand-confirmed, the rest reported |
| 12 Evaluation and visualisation infrastructure | ✅ Done |
| User guide for the workbench (setup, workflows) | ⬜ To do |

### Workbench
| Component | Status | Notes |
|---|---|---|
| Artifact schema v1 + API contract | ✅ Done | `schemas/README.md` |
| Synthetic run generator | ✅ Done | `tools/synth/`; runs `synthetic_baseline`, `synthetic_improved` (generated locally, git-ignored) |
| Backend (stdlib): store, matching, hypotheses, lineage, tracks, compare, summary, sessions, HTTP API | ✅ Done | 72 tests; frame analysis ~31 ms cold |
| Capture adapter (forward hooks, bundle writer, geometry mirror, safety) | 🟡 Partial | 50 stdlib tests pass; torch-side code **unverified** until run on the GPU machine |
| Equivalence tooling (V1-V3) | 🟡 Partial | Written, not run (needs torch + GPU) |
| Frontend shell (store, router, top bar, inspector, keyboard, themes) | ✅ Done | Verified in browser; boot TDZ crash, wheel trap, asset 404s fixed |
| Tab: Overview | ✅ Done | Verified on synthetic runs |
| Tab: Detections | ✅ Done | Verified on synthetic runs |
| Tab: FP / FN Investigation | ✅ Done | Verified: evidence cards, hypotheses, layer evolution, lineage, sensor contributions, sampling |
| Tab: Queries | ✅ Done | Verified on synthetic runs |
| Tab: Learned vs Tracked | ✅ Done | Verified on synthetic runs |
| Tab: Sampling Microscope | ✅ Done | Verified on synthetic runs |
| Tab: Self-attention | ✅ Done | Verified on synthetic runs |
| Tab: Tracking | ✅ Done | Verified: evictions vs explicit deaths (F-32) |
| Tab: Compare | ✅ Done | Verified baseline vs improved |
| Tab: Sessions and export | ✅ Done | Renders; save/export not exercised end to end in the browser |
| Tab: Feature maps | ✅ Done on synthetic | `6828604`, [features/feature_maps.md](../features/feature_maps.md); real capture ⛔ B1 |
| Tab: Denoising explorer | ⬜ To do | Needs training-mode capture (not supported yet) |
| Tab: Training diagnostics | ✅ Done | Training / loss balancing (W15) and training probe (W27) |
| Frontend tests page | ✅ Done | 60/60 pass at `/tests/frontend/` |
| Frontend README | ✅ Done | `frontend/README.md` |

### Validation (from `DEBUGGER_DESIGN.md` §10)
| ID | Check | Status |
|---|---|---|
| V1 | Predictions unchanged with capture on/off | ⛔ Blocked (GPU machine) |
| V2 | Captured shapes match tensor reference | ⛔ Blocked (GPU machine) |
| V3 | Recomputed projections equal the model's sampling grid | ⛔ Blocked (GPU machine) |
| V4 | Overlays align with images | ⬜ To do (synthetic here, real data later) |
| V5 | Workbench matching equals reference matcher | ⛔ Blocked (GPU machine) |
| V6 | Schema, backend, frontend tests | ✅ Done (73 backend, 50 capture, 60 frontend) |
| V7 | Large sequence performance (1000 frames) | ⬜ To do |

### Model improvements (from `docs/research/ROADMAP.md`)
| Item | Status |
|---|---|
| P0-1..P0-8 correctness fixes (DN factor, 256 vs 300, camera out-of-view leak, warmup, `prioritise_tracks`, GT filter, DN masks, focal params) | ⬜ To do: proposals only; any reference change needs a written proposal and approval |
| P1 architectural (lidar query init, iterative refinement, multi-point weighted sampling, offline temporal refinement, ID-consistent supervision) | ⬜ To do |
| P2-P4 | ⬜ To do |

### Integration package
| Item | Status |
|---|---|
| Integration guide (apply, validate, rollback) and change-set template | ✅ Done: `integration_package/README.md`, `integration_package/docs/` |
| Patch builder: change set to patch + manifest, pre-apply check | ✅ Done: `tools/integration/make_patch.py`, tests in `tests/integration/` |
| First change set: capture adapter into `gt_workbench/` (backlog 14a) | 🟡 Partial: patch built, checked and rehearsed (applies and reverts cleanly), integrated mode tested; awaiting owner review, GPU validation blocked (B1) |
| Approved patches | ⬜ To do (nothing approved yet) |

## Blockers and decisions needed

| # | Blocker | Unblocks |
|---|---|---|
| B1 | **GPU/Linux model environment** to run capture (this PC has no torch, no GPU) | V1-V3, V5, real captures, confirming inferred shapes |
| B2 | **Location of a trained GT checkpoint** (none in the repo) | Meaningful debugging of real model behaviour |
| B3 | **Approval to download tools**: the package list per step T0-T4 in `docs/decisions/0003-technology-stack.md` §5 (uv, ruff, pyright, pytest; FastAPI, numpy; Arrow, DuckDB, Polars; Node.js LTS + React/TS/Vite) | The move to the best-in-class stack (backlog 14); v1 works without them |
| B4 | Class names of `boxes_generic_extended_vru_veh_only_5class`; camera image sizes; which variant is production (default vs `_5v5r1l` / 1V5R) | Accurate labels and docs |
| B5 | Approval for any change to the reference project (P0 fixes) | Model experiments |

## How to update this page
1. Change the status mark in the relevant row and put evidence (file, test count, commit) in Notes.
2. Move finished items' acceptance criteria in `BACKLOG.md` to "Done".
3. Commit with the change it describes.

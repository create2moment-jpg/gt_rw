# Evidence platform, sensor player, studies and AI assistant: design

**Owner requests (2026-11-29):**
1. A sensor player that reads data through Loomy, shows radar/lidar points with all their properties next to the 3D labels, and gives interpretation hints.
2. An offline evaluation run that produces one debug file, which the tool opens, also **without GT**.
3. Hundreds of automated studies (no AI) and a local AI assistant (`http://127.0.0.1:8081/v1`) with hundreds of prepared prompts.
4. A loss-balancing study and tool.
5. An evaluation and metrics study.
6. A query-first evaluation over an indexed test set (owner brief "Sensor State & Evaluation Intelligence Platform", `docs/research/briefs/sensor_state_evaluation_platform_prompt.md`).

**Constraints:**
- The workstation has no numpy/torch/pyarrow/duckdb; downloads need approval (roadmap B3).
- Loomy runs only in the model environment (decision 0001).
- The workbench is config-agnostic (decision 0002).

## 0. Decisions
- **Storage: stdlib `sqlite3` behind store interfaces.**
  - SQL over materialised state works today with no downloads. The brief's Parquet + DuckDB can replace the backend later without touching the domain or analysis code (brief §11).
  - The schema uses wide tables with continuous values; buckets and cohorts are derived at query time (brief §4).
- **Data entry: only via bundles.** The model machine writes schema bundles (capture with model, or the new `--no-model` sensor export through Loomy); the workstation reads bundles. The player, evidence store and studies all build on bundles, never on Loomy directly.
- **Own GUI, Rerun as an export target.** See §6 for why.
- **Extensions:** each feature is a backend module `backend/gtdebug_backend/ext/<name>.py` (routes `/api/x/<name>/…`, contract in `ext/__init__.py`) and a frontend tab `frontend/js/tabs/ext/<name>.js` (pre-registered in `js/tabs/registry.js`). Features do not edit shared core files beyond that.

| Feature | Backend ext | Frontend tab | Other |
|---|---|---|---|
| Sensor player | `ext/player.py` | `tabs/ext/player.js` | schema 1.2 sensor tensors; synthetic sensor profile; capture `--no-model` export; `knowledge/sensor_hints.json` |
| Evidence platform (query & cohorts) | `ext/evidence.py` (+ `backend/gtdebug_backend/evidence/`) | `tabs/ext/cohorts.js` | `artifacts/evidence/<dataset_version>/parquet/` (DuckDB + Parquet, default) or `evidence.sqlite` (fallback); `schemas/evidence_v1.md` |
| Studies + AI assistant | `ext/insights.py` (+ `backend/gtdebug_backend/studies/`) | `tabs/ext/insights.js` | `knowledge/prompts/*.json` (prompt library); `config/ai.toml` |
| Loss balancing | `ext/training.py` | `tabs/ext/training.js` | `docs/research/loss_balancing_study.md`; training-log parser |
| Evaluation study | - | - | `docs/research/evaluation_study.md` |

## 1. Sensor player
**Question it answers:** what did each sensor deliver in this frame, and what do the point properties mean?

- **Input:** bundles with schema 1.2 sensor tensors:
  - `s0.<sensor>.points` `[K, F]`, with field names, units and descriptions in `manifest.model.sensors[]`
  - camera images
  - GT boxes, ego pose
- **Producing bundles on the model machine:** `run_capture --no-model` (sensor export through the config's Loomy data module, no checkpoint), or with the model. Fields are passed through **as loaded** (radar: `radial_velocity_over_ground`, `rcs`, `delta_t`, `device_role`, `device_model`, and SNR/quality flags when the loader provides them; lidar: `intensity`, `delta_t`, ring/time if present).
- **Views:**
  - BEV and a 3D orbit view (Canvas/WebGL, no libraries) with colour-by any field, size-by, per-sensor toggles and value-range filters
  - camera images with projected points and boxes
  - GT boxes; detections when present
  - time scrubbing with the shared frame timeline
- **Inspect:**
  - **Point:** click a point to see all its raw fields, derived quantities (range, azimuth, elevation, radial velocity compensated vs raw, expected static Doppler at that azimuth given ego speed, height above ground), the box it falls in, and an interpretation card.
  - **Box:** click a box to see its point statistics (counts per sensor, RCS/intensity distribution, Doppler consistency with the box velocity), plus hints.
- **Hints:** `knowledge/sensor_hints.json` is a curated, cited knowledge base (from `docs/sensors/*.md`). Its entries are rules with conditions, e.g. "RCS > 20 dBsm and \|v\| ≈ 0 near a guard rail: likely static structure or a multipath ghost". Each is shown as **hint/hypothesis** with the physics behind it, never as a classification.
- **Statistics panel:** histograms and 2D scatter of any two fields (e.g. Doppler vs azimuth with the static-world curve, RCS vs range by class), and per-class property distributions inside GT boxes. These are the "how to distinguish objects" view.

## 2. Offline evaluation run → one debug artifact
- **Already exists:** the capture adapter runs the model over one or more sequences and writes one bundle per task, with predictions and internals (schema 1.1). The new parts are the sensor fields (schema 1.2) and the evidence materialisation below.
- **Without GT:** bundles may have empty `gt`. All GT-free views and studies still work: query distributions, scores, sampling, tracks, sensor statistics, self-attention. Matching-based views say "no GT".

## 3. Evidence platform: query-first evaluation (owner brief)
- **Materialise once per dataset version:** `python -m gtdebug_backend.evidence materialize --runs <bundle dirs> --dataset-version <id> [--dry-run]` builds `artifacts/evidence/<dataset_version>/parquet/` (or `evidence.sqlite` without duckdb, W32 item 2) with a manifest (dataset version, extractor version, schema version, source bundle hashes).
- **Tables** (brief §3; continuous values, units in column names):

| Table | Content |
|---|---|
| `scene_state` | Per sequence: ego speed stats, density |
| `frame_state` | ts, `frame_interval_s`, `sampling_frequency_hz`, ego speed, accel, yaw rate, counts, sensor point counts |
| `object_state` | Per GT box: class, x/y/z, `distance_m`, `azimuth_deg`, side (left/right), lateral/longitudinal, size, yaw, `speed_m_s`, `cams_visible`, `in_tv_fov`, `in_fc1_fov`, `lidar_points_in_gt_box`, `radar_points_in_gt_box`, `rcs_sum`, `doppler_consistency`, `manual` |
| `track_state` | Per GT track: age_s, gaps, occlusion episodes |
| `model` | Registered models and runs |
| `prediction` | Per detection: model_id, scores, box, slot, slot type, track id |
| `match` | Versioned: `match_config_id`, strategy, threshold, cost, status |
| `evaluation_record` | TP/FP/FN, `loc_err_m`, `vel_err`, `yaw_err`, association |
| `fp_forensics` | FP category: instantaneous / persistent / ghost track / duplicate, plus context |

- **Query API:**
  - `POST /api/x/evidence/query`: **read-only** SQL. Only `SELECT`/`WITH`; the connection is opened read-only (`mode=ro`) with an authoriser that denies writes and `ATTACH`; row limit and timeout.
  - `POST /api/x/evidence/cohort-eval`: a cohort (SQL `WHERE` over `object_state`, or a saved cohort) × model × match config → recall, precision (FPs restricted by a spatial cohort predicate), localisation/velocity/yaw errors, tracking continuity, with counts and Wilson confidence intervals.
  - Saved cohorts are logical datasets (query + dataset version), never copies (brief §10).
- **FP forensics** (brief §8): categories, concentrations by context (class, distance, ego motion, visibility, sensor evidence, confidence, track lifetime), representative cases (highest-confidence FP, longest-lived FP, high-sensor-evidence FP, high-ego-motion FP, regression FPs between two models), each with a deep link to the workbench frame.
- **Model comparison on identical populations** (brief §15): the same cohort and match config for two models.
- **UI (Query & Cohorts tab):** SQL editor with schema browser and example queries; result table with deep links; a cohort-metrics panel comparing models; FP forensics dashboard.

## 4. Studies (no AI) and the AI assistant
- **Studies engine:** `backend/gtdebug_backend/studies/`, a registry of deterministic analyses. Each study declares:
  - id, title, category, required capabilities/data, a function that returns findings (metric, evidence, severity), and a short **"how to read this / what to do"** hint
  - **evidence levels:** each result is labelled observation, correlation or hypothesis
  - **categories:** query/slot statistics, scores and calibration, decoder-layer dynamics, sampling and sensor contributions, temporal/tracking, detection errors (with GT), sensors, evidence cohorts, run comparison
- **Scale:** the target is hundreds. Many studies are parametrised templates (e.g. "metric X by bin of Y" across classes, ranges and sensors), so the registry grows by data, not code.
- **Running studies:** `POST /api/x/insights/run`; results are cached per run with a content key.
- **AI assistant:**
  - **Endpoint:** a local OpenAI-compatible endpoint (`config/ai.toml`: `base_url = "http://127.0.0.1:8081/v1"`, model, timeouts). The backend proxies `POST /api/x/insights/chat` and builds context from run metadata, the profile, selected study results, the current selection and doc excerpts.
  - **Nothing leaves the machine:** the base URL must be localhost unless the owner changes the config deliberately.
- **Prompt library:** `knowledge/prompts/*.json` holds hundreds of templated prompts by category, with placeholders filled from the run (e.g. "Explain why slot {slot} became an FP using the evidence card JSON"). Each prompt lists the context it needs.
- **UI (Insights & AI tab):** study catalogue and run-all; findings ranked by severity with drill-down links; prompt library browser; chat panel with the context shown and editable before sending.

## 5. Loss balancing study and tool
- **Data:**
  - Lightning CSV logs (per-subloss values, UW log-sigmas if logged, LR, grad norm)
  - or a capture of the loss dict per step (model machine)
  - plus config (UW mode, post-UW weights, task weights 42 etc.)
- **Analyses:**
  - effective weight per subloss over time (`w·e^{-2s}/c`)
  - contribution shares
  - equilibrium check (`L·e^{-2s}` → c/2)
  - correlation between sub-losses
  - plateaus and spikes
  - clipping activity (if grad norm is logged)
  - LR schedule vs epoch length (F-04)
  - imbalance diagnostics
  - suggestions (GradNorm, DWA, fixed weights from equilibrium, per-type shared sigma)
- **Doc:** `docs/research/loss_balancing_study.md`, code-grounded on `uncertainty_weighted_task_loss.py`, `SD/task.py` and DD-04, aligned with the owner's forensic tool.
- **UI (Training & Loss tab):** a run picker over training-log folders under `artifacts/training/`; interactive charts.

## 6. Own GUI vs Rerun
**Rerun strengths:**
- excellent, fast generic 3D/time-series viewer
- great for raw sensor streams
- already integrated (`VisualizationCallbackMultiModal` → Rerun writer)

**Limits for our purpose:**
- **Generic entities:** it doesn't know model concepts (query slots, decoder layers, sampling points per camera, memory lineage, matching, hypotheses), and its selection is per entity, not across our linked analyses.
- **Analytics:** analysis panels (SQL cohorts, studies, effective loss weights, evidence cards) would need a separate app anyway.
- **Extending:** extending the viewer means Rust/blueprint work; versions of the SDK must match the recording.

**Our GUI:**
- **Domain-specific and linked:** everything is linked to one selection (a detection → its query → its samples → the sensor points → the cohort it belongs to).
- **Easy to extend:** in plain ES modules; it runs offline and is config-agnostic.

**Recommendation:**
- **Own GUI as the primary debugging environment.**
- **Rerun export as an option:** add "Export to .rrd/Rerun" for a frame range (using the reference's existing Rerun writer on the model machine, or a workspace exporter later) for anyone who wants Rerun's 3D viewer for raw streams.
- **Not duplicated:** generic 3D quality is matched only as far as debugging needs (BEV + simple 3D orbit + camera overlays).

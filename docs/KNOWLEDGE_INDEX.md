# Knowledge index

Entry point for people and coding assistants. It says where each piece of knowledge about the sparse-detection head lives, for both consumers: DYO ground truth (GT, offline, lidar + 5 cameras) and the online 1v5r model (FC1 + 5 radars, QNN). Read `../AGENTS.md` first for the working rules: the reference is read-only, ground every claim in code, and state the effect on both GT and 1v5r.

**Paths:**
- All links are relative to `docs/`; `../` leaves it.
- Code aliases, as in `../AGENTS.md`:
  - `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`
  - `SD/` = `MM/tasks/sparse_detection/`
  - `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`
  - `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`
  - `S1/` = `MM/configs/model/sparse_detection_temporal_1v5r/model.py`
  - `R1/` = `MM/configs/model/release_temporal_1v5r/model.py`
- The 1v5r docs also write `V5/` (= S1's directory), `RT5/` (= R1's directory) and `SDT/` (= `MM/configs/model/sparse_detection_temporal/`).
- Further aliases are defined at the top of `ground_truth/11_findings.md` and of each deep dive.

**Status words** used throughout: Confirmed / Reported / Hypothesis / Rejected (findings, `ground_truth/11_findings.md`), and observation / correlation / hypothesis (workbench). The ID counters live in one place each: next free finding is **F-177** (`ground_truth/11_findings.md`).

## 1. Where knowledge lives

| Area | Files | Use it for |
|---|---|---|
| **GT reference** | `ground_truth/01`-`12`: [01 architecture overview](ground_truth/01_architecture_overview.md), [02 configuration reference](ground_truth/02_configuration_reference.md), [03 module reference](ground_truth/03_module_reference.md), [04 query lifecycle](ground_truth/04_query_lifecycle.md), [05 feature extraction and sampling](ground_truth/05_feature_extraction_and_sampling.md), [06 training and losses](ground_truth/06_training_and_losses.md), [07 inference and tracking](ground_truth/07_inference_and_tracking.md), [08 tensor reference](ground_truth/08_tensor_reference.md), [09 code navigation](ground_truth/09_code_navigation.md), [10 glossary](ground_truth/10_glossary.md), [11 findings register](ground_truth/11_findings.md), [12 evaluation and visualisation infra](ground_truth/12_evaluation_and_visualization_infra.md); plan [00](ground_truth/00_DOCUMENTATION_PLAN.md), [Phase 1 report](ground_truth/PHASE1_DISCOVERY_REPORT.md) | "What does module X do, what shape is tensor Y, where is concept Z in the code" for the GT config |
| **GT deep dives** | [README](ground_truth/deep_dives/README.md); [DD-01 data pipeline](ground_truth/deep_dives/DD-01_data_pipeline.md), [DD-02 one frame worked example](ground_truth/deep_dives/DD-02_one_frame_worked_example.md), [DD-03 code walkthrough](ground_truth/deep_dives/DD-03_code_walkthrough.md), [DD-04 math appendix](ground_truth/deep_dives/DD-04_math_appendix.md), [DD-05 compute and memory budget](ground_truth/deep_dives/DD-05_compute_memory_budget.md), [DD-06 temporal dynamics](ground_truth/deep_dives/DD-06_temporal_dynamics.md), [DD-07 evaluation pipeline](ground_truth/deep_dives/DD-07_evaluation_pipeline.md), [DD-08 failure-mode catalogue](ground_truth/deep_dives/DD-08_failure_mode_catalogue.md) | Line-level walkthroughs, equations, budgets, temporal scenarios, the FM-xx failure-mode catalogue and the symptom → mechanism flowchart |
| **1v5r reference** | `online_1v5r/01`-`12`: [01](online_1v5r/01_architecture_overview.md), [02 config](online_1v5r/02_configuration_reference.md), [03 modules](online_1v5r/03_module_reference.md), [04 query lifecycle](online_1v5r/04_query_lifecycle.md), [05 sampling](online_1v5r/05_feature_extraction_and_sampling.md), [06 training](online_1v5r/06_training_and_losses.md), [07 inference/tracking](online_1v5r/07_inference_and_tracking.md), [08 tensors](online_1v5r/08_tensor_reference.md), [09 code navigation](online_1v5r/09_code_navigation.md), [10 glossary](online_1v5r/10_glossary.md), [11 findings pointer](online_1v5r/11_findings.md), [12 export, quantisation, evaluation](online_1v5r/12_export_quantisation_and_evaluation.md); plan [00](online_1v5r/00_DOCUMENTATION_PLAN.md) | The same questions for `sparse_detection_temporal_1v5r` (mono and trifocal), plus QNN export and eval variants |
| **Design study** | [README](design_study/README.md), [SUMMARY (OPP-01..34)](design_study/SUMMARY.md), [queries_temporal (DC-Q)](design_study/queries_temporal/README.md), [fusion_decoder (DC-F)](design_study/fusion_decoder/README.md), [training (DC-T)](design_study/training/README.md), [encoders (DC-E)](design_study/encoders/README.md), [1v5r (DC-R)](design_study/1v5r/README.md) | "Why is it designed like this, what are the options, what should change", with separate GT and 1v5r verdicts |
| **Findings** | [ground_truth/11_findings.md](ground_truth/11_findings.md): triage, F-01..F-176, merge maps, rejected candidates | "Is this a known bug or limitation?" |
| **Model improvement (1v5r false AEB)** | [README](model_improvement/README.md), [radar input today](model_improvement/01_radar_input_today.md), [issues MI-01..04 and levers](model_improvement/02_issues_and_levers.md), [AEB information](model_improvement/03_aeb_information.md), [vegetation as pedestrian](model_improvement/04_vegetation_as_pedestrian.md), [study protocol](model_improvement/05_study_protocol.md), [ideas register (MI-I, MI-T, H-VEG)](model_improvement/06_ideas_register.md) | Field issues of the online model (truck yaw, spray, vegetation, pedestrian velocity), what radar data can fix, and how to prove it |
| **AEB simulator (surrogate)** | [feature page](../features/aeb_simulator.md), [decision 0007](decisions/0007-aeb-surrogate-simulator.md) | Would an AEB activate on the model's predictions without GT, and which prediction is wrong |
| **Sensors** | [README](sensors/README.md), [lidar](sensors/lidar.md), [radar](sensors/radar.md), [camera](sensors/camera.md), [fusion and tracking (H-1..H-14)](sensors/fusion_and_tracking.md), [IDEAS (I-01..I-32)](sensors/IDEAS.md) | Classical sensor physics and processing mapped to the model; ranked ideas |
| **Scenario study** | [README](../scenario_study/README.md), [01 levels and capabilities (CAP-01..39)](../scenario_study/01_levels_and_capabilities.md), [02 operating conditions (frame rate, Δt, sync)](../scenario_study/02_operating_conditions.md), [SC-01..SC-14](../scenario_study/scenarios/), [03 expectation matrix](../scenario_study/03_expectation_matrix.md), [04 improvement plan](../scenario_study/04_improvement_plan.md) | Driving scenarios against automation-level requirements; what each setup can and cannot do |
| **Research** | [research/ROADMAP.md (P0-P4)](research/ROADMAP.md), [research/discovery/01-05](research/discovery/) (config chain, forward, losses, inference/eval/viz, prior owner work) | What to try next, and the original discovery notes |
| **Tool features** | [../features/README.md](../features/README.md) (one page per workbench feature, e.g. [fp_fn_investigation](../features/fp_fn_investigation.md), [tracking_analysis](../features/tracking_analysis.md), [query_explorer](../features/query_explorer.md), [sampling_microscope](../features/sampling_microscope.md), [model_capture](../features/model_capture.md), [assistant_guide](../features/assistant_guide.md)) | "Can the workbench show X, and how do I use it?" |
| **Tool architecture** | [architecture/DEBUGGER_DESIGN.md](architecture/DEBUGGER_DESIGN.md), [architecture/SENSOR_EXPLORER_DESIGN.md](architecture/SENSOR_EXPLORER_DESIGN.md), [architecture/OPERATING_MODES.md](architecture/OPERATING_MODES.md) | How the workbench and the sensor explorer are built |
| **Decisions** | [0001 data loading via Loomy](decisions/0001-data-loading-via-loomy.md), [0002 config-agnostic workbench](decisions/0002-config-agnostic-workbench.md) | Decisions taken; fixes to the reference are proposals only |

**Reading order for a newcomer:**
1. `ground_truth/01` → `04` → `07`.
2. `ground_truth/deep_dives/DD-02` (one frame end to end) → `DD-06` (time).
3. The triage at the top of `ground_truth/11_findings.md`.
4. `design_study/SUMMARY.md`.
5. For 1v5r, `online_1v5r/01` and `online_1v5r/09`.

## 2. By reference code file

Columns are computed from the docs: which documents cite the file, which decision records discuss it, which findings cite it in their register row, and which OPP items build on those findings or records. Abbreviations in the "Docs" column:
- `GTdoc/NN` = `ground_truth/NN_*.md`; `GTdd/DD-NN` = `ground_truth/deep_dives/DD-NN_*.md`
- `1v5r/NN` = `online_1v5r/NN_*.md`; `DS/x` = `design_study/x/README.md`
- `SS/NN`, `SS/SC-NN` = `../scenario_study/…`

Use `ground_truth/09_code_navigation.md` and `online_1v5r/09_code_navigation.md` for the file → concept direction.

| File | Docs (most mentions first) | DC records | F-ids | OPP |
|---|---|---|---|---|
| `SD/head.py` | 1v5r/08, 1v5r/03, GTdoc/03, DS/training, DS/fusion_decoder, GTdoc/02, DS/1v5r, GTdoc/08 | DC-R-01, DC-R-02, DC-R-03, DC-R-05, DC-R-06, DC-R-08, DC-R-11, DC-E-02 (+17) | F-15, F-56, F-57, F-63, F-64, F-65, F-67, F-75, F-112, F-114, F-128, F-140 | OPP-05, OPP-06, OPP-08, OPP-11, OPP-13, OPP-16, OPP-17, OPP-22 (+6) |
| `SD/fusion_head.py` | GTdoc/08, 1v5r/08, GTdoc/04, 1v5r/03, 1v5r/04, DS/queries_temporal, GTdoc/11, GTdoc/02 | DC-R-07, DC-R-08, DC-R-11, DC-F-05, DC-F-12, DC-F-13, DC-F-14, DC-F-15 (+18) | F-15, F-18, F-32, F-47, F-66, F-73, F-77, F-78, F-80, F-100, F-107, F-111, F-112, F-113 (+3) | OPP-04, OPP-05, OPP-06, OPP-07, OPP-08, OPP-09, OPP-11, OPP-14 (+11) |
| `SD/fusion_head_loss.py` | GTdoc/06, DS/training, GTdoc/11, 1v5r/06, GTdoc/02, GTdoc/04, research/discovery/03, 1v5r/04 | DC-F-14, DC-F-15, DC-F-17, DC-Q-10, DC-T-02, DC-T-03, DC-T-04, DC-T-05 (+7) | F-17, F-24, F-49, F-78, F-84, F-85, F-112, F-125, F-143 | OPP-05, OPP-06, OPP-07, OPP-08, OPP-15, OPP-16, OPP-19, OPP-20 (+7) |
| `SD/deformable_cross_attention.py` | DS/fusion_decoder, GTdoc/08, 1v5r/08, GTdoc/05, GTdoc/02, 1v5r/03, GTdd/DD-02, GTdoc/11 | DC-R-05, DC-R-08, DC-E-05, DC-E-15, DC-F-01, DC-F-02, DC-F-03, DC-F-04 (+4) | F-48, F-73, F-79, F-80, F-115, F-128, F-139 | OPP-08, OPP-14, OPP-25, OPP-27, OPP-28, OPP-34 |
| `SD/denoising.py` | GTdoc/08, DS/training, GTdoc/11, GTdoc/04, GTdoc/06, 1v5r/04, GTdd/DD-03, GTdd/DD-04 | DC-Q-02, DC-Q-13, DC-T-03, DC-T-09, DC-T-17 | F-18, F-76, F-113, F-124, F-174 | OPP-06, OPP-07, OPP-16, OPP-18, OPP-22, OPP-24, OPP-34 |
| `SD/memory_manager.py` | DS/queries_temporal, GTdoc/07, GTdd/DD-06, GTdoc/04, GTdoc/08, GTdoc/11, 1v5r/08, 1v5r/04 | DC-R-04, DC-R-08, DC-Q-01, DC-Q-04, DC-Q-05, DC-Q-06, DC-Q-07, DC-Q-08 (+6) | F-32, F-45, F-66, F-77, F-102, F-110, F-111, F-112, F-165 | OPP-04, OPP-05, OPP-08, OPP-11, OPP-16, OPP-17, OPP-18, OPP-22 (+3) |
| `SD/transformer.py` | GTdoc/02, DS/fusion_decoder, GTdoc/03, GTdoc/08, GTdoc/12, GTdoc/04, GTdd/DD-02, GTdoc/05 | DC-F-05, DC-F-06, DC-F-08, DC-F-09, DC-F-10, DC-F-11, DC-F-12, DC-F-16 (+4) | F-50, F-82, F-116 | OPP-08, OPP-09, OPP-14, OPP-16, OPP-18, OPP-22, OPP-23, OPP-28 (+2) |
| `SD/loss.py` | 1v5r/06, DS/training, GTdoc/08, DS/1v5r, GTdoc/11, GTdoc/06, 1v5r/03, GTdd/DD-03 | DC-R-03, DC-R-06, DC-R-11, DC-T-01, DC-T-11, DC-T-12, DC-T-13, DC-T-15 (+1) | F-62, F-64, F-117 | OPP-05, OPP-13, OPP-20, OPP-27, OPP-28, OPP-33 |
| `SD/task.py` | GTdoc/02, GTdd/DD-07, GTdoc/12, DS/training, GTdoc/11, 1v5r/02, 1v5r/06, 1v5r/12 | DC-R-03, DC-R-11, DC-E-16, DC-T-06, DC-T-08, DC-T-09, DC-T-10, DC-T-18 | F-01, F-67, F-117, F-129, F-133, F-144, F-154 | OPP-05, OPP-06, OPP-12, OPP-15, OPP-16, OPP-27, OPP-28 |
| `SD/definitions.py` | GTdoc/06, 1v5r/06, GTdoc/02, GTdoc/11, DS/training, 1v5r/02, 1v5r/04, SS/SC-09 | DC-R-05, DC-T-01, DC-T-04, DC-T-05 | F-24, F-98, F-173 | OPP-06, OPP-08, OPP-22, OPP-28 |
| `SD/sparse_detection_parameters.py` | 1v5r/02, GTdoc/02, DS/fusion_decoder, DS/1v5r, GTdoc/04, GTdoc/11, 1v5r/04, SS/SC-09 | DC-R-02, DC-R-03, DC-R-08, DC-R-11, DC-F-05, DC-F-06, DC-F-08, DC-F-09 (+8) | F-70, F-79, F-81, F-140, F-159 | OPP-05, OPP-08, OPP-11, OPP-14, OPP-15, OPP-25, OPP-27, OPP-28 (+2) |
| `SD/gt_builder.py` | 1v5r/06, DS/training, GTdoc/11, GTdd/DD-01, research/discovery/03, GTdoc/06, GTdd/DD-03, GTdoc/09 | DC-T-01, DC-T-18 | F-62, F-119, F-143 | OPP-05, OPP-27, OPP-28 |
| `SD/gt_filter.py` | SS/SC-04, GTdoc/11, DS/training, GTdoc/06, research/discovery/03, GTdd/DD-01, GTdd/DD-03, GTdoc/09 | DC-T-01 | F-25, F-160 | OPP-03, OPP-28 |
| `SD/data_converter.py` | DS/training, GTdoc/06, 1v5r/06, GTdd/DD-01, GTdoc/11, GTdd/DD-03, decisions/0001-data-loading-via-loomy.md, GTdoc/09 | DC-T-01, DC-T-18 | F-62 | OPP-05, OPP-27, OPP-28 |
| `SD/bev_auxiliary_head.py` | DS/1v5r, GTdd/DD-03, GTdoc/11, 1v5r/03, 1v5r/04, 1v5r/02, 1v5r/05, 1v5r/07 | DC-R-03, DC-R-11 | F-74, F-140 | OPP-27, OPP-28 |
| `SD/camera_head.py` | 1v5r/08, GTdd/DD-03, 1v5r/03 | — | — | — |
| `SD/camera_head_loss.py` | 1v5r/06, DS/training, GTdd/DD-03, GTdoc/11 | DC-T-11 | F-143 | OPP-13 |
| `SD/callbacks.py` | GTdd/DD-07, GTdoc/12, GTdoc/07, 1v5r/07, GTdoc/02, GTdoc/11, 1v5r/12, research/discovery/04 | — | F-01, F-136 | OPP-27 |
| `SD/metrics/access_functions.py` | DS/1v5r | DC-R-07 | — | OPP-27, OPP-33 |
| `SD/metrics/detection_metric.py` | GTdd/DD-07, GTdoc/12, research/discovery/04, research/discovery/05, DS/1v5r | DC-R-11 | — | OPP-27 |
| `SD/metrics/detection_matcher.py` | GTdoc/12, GTdd/DD-03, architecture/DEBUGGER_DESIGN.md, GTdoc/09, GTdoc/PHASE1_DISCOVERY_REPORT.md, research/discovery/04, research/discovery/05, SS/SC-13 | — | — | — |
| `SD/metrics/class_confusion_metric.py` | — | — | — | — |
| `SD/metrics/detection_metric_utils.py` | — | — | — | — |
| `SD/metrics/detection_plots.py` | — | — | — | — |
| `SD/visualization/visualize_worst_case_frames.py` | GTdoc/12 | — | — | — |
| `SD/autolabel_filter/ (ghost list JSON)` | SS/SC-04, SS/SC-06, SS/SC-05 | — | — | — |
| `TC/ (task_config.py)` | GTdoc/02, 1v5r/02, DS/1v5r, GTdoc/11, DS/training, DS/queries_temporal, 1v5r/01, 1v5r/04 | DC-R-01, DC-R-03, DC-R-04, DC-R-05, DC-R-06, DC-R-08, DC-R-09, DC-R-11 (+16) | F-54, F-61, F-64, F-65, F-67, F-74, F-98, F-102, F-107, F-124, F-125, F-154, F-159, F-167 (+1) | OPP-03, OPP-04, OPP-05, OPP-06, OPP-08, OPP-11, OPP-12, OPP-13 (+10) |
| `GT/ (GT model.py)` | GTdoc/02, DS/encoders, GTdd/DD-01, DS/training, DS/queries_temporal, GTdoc/03, DS/fusion_decoder, GTdoc/06 | DC-R-01, DC-R-03, DC-R-08, DC-E-01, DC-E-02, DC-E-04, DC-E-05, DC-E-06 (+21) | F-37, F-65, F-80, F-87, F-89, F-94, F-101, F-119, F-133 | OPP-01, OPP-02, OPP-05, OPP-08, OPP-10, OPP-11, OPP-12, OPP-13 (+8) |
| `S1/ (1v5r SD-only model.py)` | 1v5r/02, DS/1v5r, 1v5r/01, GTdoc/11, 1v5r/03, 1v5r/09, 1v5r/12, 1v5r/10 | DC-R-01, DC-R-02, DC-R-04, DC-R-05, DC-R-06, DC-R-08, DC-R-10, DC-R-11 (+11) | F-61, F-71, F-72, F-73, F-74, F-75, F-141, F-150, F-163 | OPP-05, OPP-08, OPP-12, OPP-16, OPP-20, OPP-22, OPP-25, OPP-27 (+5) |
| `R1/ (1v5r release model.py)` | DS/1v5r, DS/training, GTdoc/11, 1v5r/02, DS/fusion_decoder, DS/queries_temporal, 1v5r/01, sensors/radar.md | DC-R-01, DC-R-02, DC-R-04, DC-R-05, DC-R-06, DC-R-07, DC-R-08, DC-R-09 (+20) | F-04, F-61, F-70, F-72, F-73, F-74, F-75, F-83, F-101, F-114, F-145, F-155, F-163 | OPP-05, OPP-07, OPP-08, OPP-11, OPP-13, OPP-16, OPP-22, OPP-23 (+8) |
| `RT/ (release_temporal/model.py)` | 1v5r/02, GTdoc/02, 1v5r/12, GTdoc/11, 1v5r/01, DS/1v5r, 1v5r/06, SS/02 | DC-R-01, DC-R-07, DC-E-01, DC-E-02, DC-E-03, DC-E-04, DC-E-12, DC-E-15 (+5) | F-04, F-41, F-65, F-99, F-101, F-106, F-120, F-139, F-145, F-146, F-148, F-149, F-152, F-155 (+1) | OPP-02, OPP-05, OPP-07, OPP-12, OPP-23, OPP-27, OPP-28, OPP-30 (+3) |
| `QD/ (sparse_detection_temporal/definitions.py, QNN overrides)` | DS/1v5r, 1v5r/02, DS/queries_temporal, GTdoc/11, 1v5r/01, 1v5r/10, SS/SC-05, 1v5r/03 | DC-R-02, DC-R-03, DC-R-08, DC-R-11, DC-Q-02, DC-Q-03, DC-Q-05, DC-Q-06 (+1) | F-75 | OPP-04, OPP-05, OPP-08, OPP-11, OPP-17, OPP-18, OPP-25, OPP-27 (+2) |
| `XT/.../track_id_manager.py (TIM)` | GTdd/DD-06, GTdoc/07, 1v5r/07, DS/queries_temporal, SS/02, GTdoc/11, GTdoc/02, GTdoc/04 | DC-Q-09 | F-45, F-102, F-108, F-111 | OPP-05, OPP-17 |
| `XE/.../hungarian_matcher.py` | GTdoc/06, GTdoc/11, research/discovery/03, GTdoc/02, GTdoc/04, DS/training, GTdd/DD-03, GTdoc/00 | DC-T-04, DC-T-05 | F-17, F-84 | OPP-06, OPP-22, OPP-25, OPP-34 |
| `XT/.../uncertainty_weighted_task_loss.py (UW)` | DS/training, GTdoc/06, GTdoc/02, GTdoc/11, GTdd/DD-03, 1v5r/06, research/discovery/03, DS/fusion_decoder | DC-F-15, DC-T-08, DC-T-10, DC-T-18 | F-17, F-22 | OPP-05, OPP-15, OPP-25, OPP-27, OPP-34 |
| `PPV/ (PointPillars voxeliser)` | DS/encoders, GTdoc/11, GTdd/DD-02, 1v5r/03, 1v5r/05, sensors/lidar.md, SS/SC-14, 1v5r/08 | DC-E-06, DC-E-07, DC-E-09, DC-E-16 | F-80, F-86, F-93, F-127, F-174, F-176 | OPP-01, OPP-10, OPP-12, OPP-25 |
| `RPV/ (radar voxeliser)` | DS/encoders, 1v5r/05, GTdoc/11, 1v5r/03, SS/SC-02, SS/SC-07, sensors/radar.md, SS/02 | DC-E-11, DC-E-13, DC-E-16 | F-75, F-91, F-92, F-97, F-105, F-156, F-158, F-164 | OPP-12, OPP-30, OPP-31, OPP-32 |
| `MM/components/lidar/lidar_encoder.py, lidar_unet.py` | DS/encoders, GTdd/DD-05, GTdoc/02, GTdd/DD-02, GTdoc/11, GTdoc/03, sensors/lidar.md, GTdoc/08 | DC-E-06, DC-E-08, DC-E-09, DC-E-10, DC-E-16 | F-17, F-37, F-80, F-127 | OPP-01, OPP-10, OPP-12, OPP-25, OPP-34 |
| `DLE/ (deep_lidar_encoder.py)` | DS/encoders, GTdoc/11, sensors/lidar.md | DC-E-07, DC-E-09, DC-E-10, DC-E-16 | F-87, F-88, F-89 | OPP-01, OPP-10, OPP-12, OPP-25 |
| `MM/components/multimodal_encoder.py` | DS/encoders, 1v5r/02, 1v5r/03, DS/1v5r, GTdoc/03, 1v5r/08, GTdoc/11, 1v5r/09 | DC-R-01, DC-E-03, DC-E-10, DC-E-12, DC-E-15, DC-E-16, DC-F-01 | F-62, F-89, F-149 | OPP-12, OPP-25, OPP-28, OPP-31, OPP-32 |
| `MM/components/camera/vision_multiview_camera_backbone.py` | DS/encoders, GTdoc/11, GTdd/DD-05, GTdd/DD-02, 1v5r/03, GTdoc/03, GTdoc/05, GTdoc/08 | DC-E-01, DC-E-02, DC-E-03, DC-E-04, DC-E-16 | F-94, F-95, F-126, F-139 | OPP-02, OPP-12, OPP-30 |
| `BBL/ (bev_box3d_loader.py)` | GTdoc/11, GTdd/DD-01, SS/SC-09, SS/SC-12, SS/SC-11, SS/SC-08, SS/SC-10, SS/SC-13 | — | F-25, F-98, F-104, F-121, F-166, F-171, F-174 | OPP-03 |
| `XC/.../loader/lidar.py (Loomy lidar loader)` | GTdd/DD-01, GTdoc/11, sensors/lidar.md, SS/SC-02, SS/SC-10, SS/01, SS/SC-01, sensors/IDEAS.md | — | F-157, F-167 | — |
| `LMD/ (loomy multimodal_dataset.py)` | GTdd/DD-01, GTdoc/11, GTdd/DD-07, SS/02 | — | F-104, F-118, F-122 | — |
| `ROP/ (relative_odometry_processor.py)` | SS/02, GTdd/DD-01, SS/SC-01, GTdoc/11, GTdd/DD-06, SS/SC-08 | — | F-103, F-104, F-122 | — |
| `IT/ (loomy iterator.py)` | SS/02, GTdoc/11, GTdd/DD-06, GTdoc/06, GTdoc/07, GTdd/DD-01, GTdoc/02, GTdd/DD-07 | — | F-99, F-103, F-109, F-134 | — |
| `RFT/ (radar_fov_transformation.py)` | DS/1v5r, 1v5r/01, 1v5r/10, GTdoc/11, 1v5r/09, 1v5r/06, SS/01, 1v5r/02 | DC-R-07, DC-R-11 | F-64, F-68, F-69, F-70, F-73, F-114, F-120 | OPP-27, OPP-28, OPP-33 |
| `evil DYO configs (offline_ground_truth.yml, offline_multimodal.yml)` | GTdoc/11, SS/SC-06, SS/SC-11, SS/SC-13, 1v5r/12, SS/SC-12, SS/SC-14, GTdoc/12 | — | F-129, F-161, F-162, F-168, F-169, F-170, F-173 | — |

## 3. By concept

| Concept | Start here | Decision records | Findings | Opportunities / ideas |
|---|---|---|---|---|
| Query types and layout `[DN \| R \| Q \| TR]` | `ground_truth/04`, `online_1v5r/04`, `ground_truth/08` | DC-Q-01, DC-Q-02, DC-Q-03, DC-Q-13 | F-14, F-46, F-112, F-140 | OPP-11, I-32 |
| Reference points and refinement | `ground_truth/05`, `DD-04` | DC-Q-01, DC-F-12 | F-13, F-14, F-113 | OPP-09, P1-2 |
| Cross-attention sampling (one point, fixed sum) | `ground_truth/05`, `DD-02`, `online_1v5r/05` | DC-F-05, DC-F-06, DC-F-07 | F-12, F-16, F-48, F-79, F-128 | OPP-14, P1-3, I-22 |
| Camera projection and visibility | `ground_truth/05`, `DD-02` §6, `sensors/camera.md` | DC-F-02, DC-F-03, DC-F-04, DC-R-05 | F-10, F-11, F-73, F-115, F-139 | OPP-08, I-31 |
| "No data" encoding (out of view, dropout, outage) | `DD-03`, `design_study/fusion_decoder` | DC-F-02, DC-F-17, DC-T-13, DC-R-06 | F-10, F-56, F-57, F-63, F-64, F-114, F-164 | OPP-08, OPP-28 |
| Lidar input and encoder | `sensors/lidar.md`, `design_study/encoders`, `DD-05` | DC-E-06..DC-E-10 | F-58, F-86, F-87, F-88, F-93, F-127, F-157, F-176 | OPP-01, OPP-10, OPP-25, I-01, I-10, I-24 |
| Radar input, encoder, latency window | `sensors/radar.md`, `online_1v5r/05` | DC-E-11..DC-E-14, DC-R-01, DC-R-02 | F-59, F-60, F-91, F-92, F-97, F-138, F-156, F-158 | OPP-31, OPP-32, I-02, I-07, I-08, I-17 |
| Radar head and radar queries | `online_1v5r/03`, `online_1v5r/04` | DC-R-03, DC-Q-03, DC-T-12 | F-56, F-62, F-74, F-140, F-144, F-159 | OPP-28, I-13 |
| Camera backbone and init | `design_study/encoders`, `DD-05` | DC-E-01..DC-E-04 | F-94, F-95, F-96, F-126 | OPP-02, OPP-12, OPP-30 |
| Temporal memory and propagation | `ground_truth/07`, `DD-06`, `design_study/queries_temporal` | DC-Q-04..DC-Q-08, DC-Q-11 | F-20, F-28, F-32, F-47 (rejected), F-61, F-66, F-77, F-100, F-110, F-165 | OPP-04, OPP-18, OPP-23, H-1, H-2, I-04, I-06 |
| Frame rate, Δt, sync, sequences | `../scenario_study/02_operating_conditions.md`, `DD-06` §5, §7 | DC-Q-06, DC-T-14 | F-99, F-101, F-103, F-104, F-105, F-106, F-109, F-137 | OPP-03, OPP-33 |
| Track IDs, birth, death, coasting | `ground_truth/07`, `online_1v5r/07`, `DD-06` §6, `sensors/fusion_and_tracking.md` | DC-Q-09, DC-Q-10, DC-Q-12 | F-29, F-45, F-102, F-107, F-108, F-111 | OPP-05, OPP-17, OPP-26, I-05, I-11, H-4 |
| Matching and the memory cost bias | `ground_truth/06`, `DD-04` §12 | DC-T-03, DC-T-04, DC-T-05, DC-Q-10 | F-21, F-29, F-37, F-125 | OPP-22, OPP-24 |
| Losses and uncertainty weighting | `ground_truth/06`, `online_1v5r/06`, `DD-04` §15 | DC-T-06..DC-T-10, DC-T-17 | F-02, F-22, F-27, F-36, F-83, F-144 | OPP-06, OPP-07, OPP-15 |
| Denoising (DN) | `ground_truth/06`, `DD-04` §14 | DC-T-09, DC-Q-13 | F-02, F-23, F-30, F-49, F-76, F-124 | OPP-06, OPP-16 |
| Targets, ignore regions, label caps | `ground_truth/06`, `DD-01` | DC-T-01, DC-T-02 | F-24, F-85, F-98, F-121, F-166, F-171, F-174 | OPP-19 |
| Labels and label noise (manual/auto, ghosts) | `DD-01`, `SC-04`, `SC-11`, `SC-13` | DC-T-15 | F-25, F-26, F-118, F-119, F-160, F-169 | OPP-20, I-21 |
| Data loading (Loomy) | `DD-01`, `decisions/0001` | — | F-05, F-34, F-122, F-123, F-147 | — |
| Modality dropout | `DD-06` §8.3, `design_study/training` | DC-T-13, DC-F-17, DC-R-06 | F-56, F-57, F-65, F-114, F-149 | OPP-28, OPP-33, I-16 |
| Decoding top-k and output counts | `ground_truth/07`, `DD-07` | DC-T-18, DC-Q-05, DC-R-04 | F-01, F-61, F-67, F-154 | OPP-27 |
| Evaluation and metrics (torch, evil, combined) | `ground_truth/12`, `DD-07`, `online_1v5r/12` | DC-R-11 | F-54, F-55, F-129..F-137, F-161, F-162, F-168, F-170, F-173 | OPP-03 |
| Radar subsets, FOV masking, eval variants | `online_1v5r/12`, `design_study/1v5r` | DC-R-07, DC-R-11 | F-68, F-69, F-70, F-73, F-120, F-145 | OPP-27 |
| QNN export and quantisation | `online_1v5r/12`, `online_1v5r/08` | DC-R-08, DC-R-09 | F-75, F-106, F-146, F-150, F-152, F-153 | OPP-30 |
| Compute and memory | `DD-05` | DC-F-09, DC-F-10, DC-E-16 | F-17, F-40, F-48, F-76, F-81, F-84, F-117, F-126, F-127 | OPP-34 |
| Configuration chain and overrides | `ground_truth/02`, `online_1v5r/02`, `research/discovery/01` | DC-R-10 | F-04, F-33, F-41, F-71, F-72, F-146..F-152, F-175 | OPP-07 |
| Range, BEV extent, elevation | `SC-12`, `SC-14` | DC-E-06 | F-170, F-171, F-172, F-174, F-175, F-176 | — |
| Capacity in dense scenes | `SC-09`, `DD-06` §6.3 | DC-Q-05 | F-01, F-32, F-61, F-98, F-159 | OPP-04 |
| Failure-mode diagnosis | `DD-08` (FM-S/Q/T/L/D, §7-8), `../features/fp_fn_investigation.md` | — | — | — |
| Workbench, capture and introspection | `architecture/DEBUGGER_DESIGN.md`, `../features/README.md`, `ground_truth/12` §5 | — | F-51, F-52, F-53, F-55, F-108, F-116 | — |

## 4. By ID

### 4.1 Decision records (DC)

**DC-Q: Queries and temporal** (`design_study/queries_temporal/README.md`)

| ID | Decision record |
|---|---|
| [DC-Q-01](design_study/queries_temporal/README.md#dc-q-01-learned-static-3d-reference-point-queries-with-zero-content) | Learned static 3D reference-point queries with zero content |
| [DC-Q-02](design_study/queries_temporal/README.md#dc-q-02-query-positional-embedding-and-query-type-embeddings) | Query positional embedding and query-type embeddings |
| [DC-Q-03](design_study/queries_temporal/README.md#dc-q-03-radar-dynamic-queries-far3d-like) | Radar dynamic queries (Far3D-like) |
| [DC-Q-04](design_study/queries_temporal/README.md#dc-q-04-temporal-memory-as-propagated-top-k-queries-streampetr-like) | Temporal memory as propagated top-k queries (StreamPETR-like) |
| [DC-Q-05](design_study/queries_temporal/README.md#dc-q-05-memory-size-and-score-based-selection) | Memory size and score-based selection |
| [DC-Q-06](design_study/queries_temporal/README.md#dc-q-06-ego-motion-and-constant-velocity-propagation) | Ego-motion and constant-velocity propagation |
| [DC-Q-07](design_study/queries_temporal/README.md#dc-q-07-memory-content-is-the-raw-last-layer-embedding-no-motion-or-time-conditioning) | Memory content is the raw last-layer embedding (no motion or time conditioning) |
| [DC-Q-08](design_study/queries_temporal/README.md#dc-q-08-memory_num_frames--1-onnx-constraint) | `memory_num_frames = 1` (ONNX constraint) |
| [DC-Q-09](design_study/queries_temporal/README.md#dc-q-09-track-id-management-motr-style-thresholds-on-query-scores) | Track ID management (MOTR-style thresholds on query scores) |
| [DC-Q-10](design_study/queries_temporal/README.md#dc-q-10-memory-cost-bias-in-matching-as-implicit-track-supervision) | Memory cost bias in matching as implicit track supervision |
| [DC-Q-11](design_study/queries_temporal/README.md#dc-q-11-no-bptt-detached-temporal-state) | No BPTT, detached temporal state |
| [DC-Q-12](design_study/queries_temporal/README.md#dc-q-12-first-frame-handling) | First-frame handling |
| [DC-Q-13](design_study/queries_temporal/README.md#dc-q-13-hybrid-self-attention-over-dn--r--q--tr-and-its-mask) | Hybrid self-attention over `[DN / R / Q / TR]` and its mask |

**DC-F: Fusion and decoder** (`design_study/fusion_decoder/README.md`)

| ID | Decision record |
|---|---|
| [DC-F-01](design_study/fusion_decoder/README.md#dc-f-01-sparse-query-based-fusion-instead-of-bev-fusion) | Sparse query-based fusion instead of BEV fusion |
| [DC-F-02](design_study/fusion_decoder/README.md#dc-f-02-where-each-sensor-is-embedded-and-the-out-of-view-leak-f-10) | Where each sensor is embedded, and the out-of-view leak (F-10) |
| [DC-F-03](design_study/fusion_decoder/README.md#dc-f-03-calibration-embedding-as-learned-per-camera-conditioning) | Calibration embedding as learned per-camera conditioning |
| [DC-F-04](design_study/fusion_decoder/README.md#dc-f-04-camera-projection-models-cylinder-only-deformed-cylinder-mapped-to-cylinder-no-pinhole) | Camera projection models (cylinder only; deformed cylinder mapped to cylinder; no pinhole) |
| [DC-F-05](design_study/fusion_decoder/README.md#dc-f-05-one-sampling-point-per-query-and-layer-metric-offsets-from-a-linear) | One sampling point per query and layer; metric offsets from a Linear |
| [DC-F-06](design_study/fusion_decoder/README.md#dc-f-06-aggregation-over-sensors-fixed-sum-vs-learned-weights-vs-softmax-heads) | Aggregation over sensors: fixed sum vs learned weights vs softmax; heads |
| [DC-F-07](design_study/fusion_decoder/README.md#dc-f-07-bev-sampling-levels-for-lidar-and-radar) | BEV sampling levels for lidar and radar |
| [DC-F-08](design_study/fusion_decoder/README.md#dc-f-08-decoder-layer-structure-post-norm-layernorm-or-dyt-dropout) | Decoder layer structure: post-norm, LayerNorm or DyT, dropout |
| [DC-F-09](design_study/fusion_decoder/README.md#dc-f-09-ffn-with-batchnorm-f-18-width-2048) | FFN with BatchNorm (F-18), width 2048 |
| [DC-F-10](design_study/fusion_decoder/README.md#dc-f-10-activation-checkpointing-of-every-decoder-layer-f-40-f-50) | Activation checkpointing of every decoder layer (F-40, F-50) |
| [DC-F-11](design_study/fusion_decoder/README.md#dc-f-11-number-of-decoder-layers) | Number of decoder layers |
| [DC-F-12](design_study/fusion_decoder/README.md#dc-f-12-no-iterative-reference-refinement-and-the-10-m-residual-clip-f-13) | No iterative reference refinement, and the ±10 m residual clip (F-13) |
| [DC-F-13](design_study/fusion_decoder/README.md#dc-f-13-one-prediction-head-shared-across-decoder-layers) | One prediction head shared across decoder layers |
| [DC-F-14](design_study/fusion_decoder/README.md#dc-f-14-box-parameterisation) | Box parameterisation |
| [DC-F-15](design_study/fusion_decoder/README.md#dc-f-15-quality-head-implemented-off) | Quality head (implemented, off) |
| [DC-F-16](design_study/fusion_decoder/README.md#dc-f-16-token-halting-implemented-off) | Token halting (implemented, off) |
| [DC-F-17](design_study/fusion_decoder/README.md#dc-f-17-modality-dropout-as-fusion-regulariser) | Modality dropout as fusion regulariser |

**DC-T: Training** (`design_study/training/README.md`)

| ID | Decision record |
|---|---|
| [DC-T-01](design_study/training/README.md#dc-t-01-target-construction) | Target construction |
| [DC-T-02](design_study/training/README.md#dc-t-02-ignore-region-strategy) | Ignore-region strategy |
| [DC-T-03](design_study/training/README.md#dc-t-03-one-to-one-hungarian-per-layer) | One-to-one Hungarian per layer |
| [DC-T-04](design_study/training/README.md#dc-t-04-matching-cost-composition) | Matching cost composition |
| [DC-T-05](design_study/training/README.md#dc-t-05-jumbo-hungarian-cuda-kernel) | Jumbo Hungarian CUDA kernel |
| [DC-T-06](design_study/training/README.md#dc-t-06-classification-loss) | Classification loss |
| [DC-T-07](design_study/training/README.md#dc-t-07-regression-losses) | Regression losses |
| [DC-T-08](design_study/training/README.md#dc-t-08-deep-supervision-with-a-shared-head) | Deep supervision with a shared head |
| [DC-T-09](design_study/training/README.md#dc-t-09-denoising-design) | Denoising design |
| [DC-T-10](design_study/training/README.md#dc-t-10-uncertainty-weighted-multi-task-loss) | Uncertainty-weighted multi-task loss |
| [DC-T-11](design_study/training/README.md#dc-t-11-auxiliary-camera-focal-heads) | Auxiliary camera focal heads |
| [DC-T-12](design_study/training/README.md#dc-t-12-auxiliary-radar-bev-head-and-radar-queries) | Auxiliary radar BEV head and radar queries |
| [DC-T-13](design_study/training/README.md#dc-t-13-modality-dropout) | Modality dropout |
| [DC-T-14](design_study/training/README.md#dc-t-14-temporal-training-without-bptt) | Temporal training without BPTT |
| [DC-T-15](design_study/training/README.md#dc-t-15-label-sources-manual-vs-auto-and-label-noise) | Label sources (manual vs auto) and label noise |
| [DC-T-16](design_study/training/README.md#dc-t-16-optimiser-schedule-and-warmup) | Optimiser, schedule and warmup |
| [DC-T-17](design_study/training/README.md#dc-t-17-precision-gradient-clipping-and-nan-tolerance) | Precision, gradient clipping and NaN tolerance |
| [DC-T-18](design_study/training/README.md#dc-t-18-decoding-and-export-top-k-without-nms) | Decoding and export: top-k without NMS |

**DC-E: Encoders** (`design_study/encoders/README.md`)

| ID | Decision record |
|---|---|
| [DC-E-01](design_study/encoders/README.md#dc-e-01-camera-backbone-family-yolov4-tiny) | Camera backbone family (YOLOv4-tiny) |
| [DC-E-02](design_study/encoders/README.md#dc-e-02-camera-resolution-sampled-strides-neck-and-the-64-channel-bottleneck) | Camera resolution, sampled strides, neck and the 64-channel bottleneck |
| [DC-E-03](design_study/encoders/README.md#dc-e-03-multi-view-weight-sharing-and-camera-identity) | Multi-view weight sharing and camera identity |
| [DC-E-04](design_study/encoders/README.md#dc-e-04-camera-pretraining-and-initialisation) | Camera pretraining and initialisation |
| [DC-E-05](design_study/encoders/README.md#dc-e-05-camera-to-head-interface-image-space-sampling-vs-bev-lifting) | Camera-to-head interface: image-space sampling vs BEV lifting |
| [DC-E-06](design_study/encoders/README.md#dc-e-06-lidar-representation-dense-pointpillars-at-0125-m-one-z-layer) | Lidar representation (dense PointPillars at 0.125 m, one z layer) |
| [DC-E-07](design_study/encoders/README.md#dc-e-07-pillar-feature-encoding-vfe--mape-channel-softmax) | Pillar feature encoding (VFE + MAPE, channel softmax) |
| [DC-E-08](design_study/encoders/README.md#dc-e-08-lidar-backbone-unet-stride-1-stem-strides-432-no-neck) | Lidar backbone (UNet, stride-1 stem, strides 4/32, no neck) |
| [DC-E-09](design_study/encoders/README.md#dc-e-09-lidar-temporal-input-single-sweep-intensity-handling-and-pretraining) | Lidar temporal input (single sweep), intensity handling and pretraining |
| [DC-E-10](design_study/encoders/README.md#dc-e-10-the-dle-deep-lidar-encoder-variant) | The DLE deep lidar encoder variant |
| [DC-E-11](design_study/encoders/README.md#dc-e-11-radar-representation-and-point-features) | Radar representation and point features |
| [DC-E-12](design_study/encoders/README.md#dc-e-12-radar-backbone-dro-lh5resnet--fpn-and-output-level) | Radar backbone (DRO LH5ResNet + FPN) and output level |
| [DC-E-13](design_study/encoders/README.md#dc-e-13-multi-sweep-radar-time-window-and-latency-rule) | Multi-sweep radar, time window and latency rule |
| [DC-E-14](design_study/encoders/README.md#dc-e-14-radar-specific-encoder-alternatives) | Radar-specific encoder alternatives |
| [DC-E-15](design_study/encoders/README.md#dc-e-15-encoder-level-fusion-vs-late-sampling-fusion) | Encoder-level fusion vs late sampling fusion |
| [DC-E-16](design_study/encoders/README.md#dc-e-16-encoder-training-regime-checkpointing-freezing-bn-augmentation) | Encoder training regime (checkpointing, freezing, BN, augmentation) |

**DC-R: 1v5r online** (`design_study/1v5r/README.md`)

| ID | Decision record |
|---|---|
| [DC-R-01](design_study/1v5r/README.md#dc-r-01-radar-representation-and-encoder) | Radar representation and encoder |
| [DC-R-02](design_study/1v5r/README.md#dc-r-02-narrow-radar-embedder-with-post-sampling-projection) | Narrow radar embedder with post-sampling projection |
| [DC-R-03](design_study/1v5r/README.md#dc-r-03-auxiliary-radar-bev-head-and-its-grid) | Auxiliary radar BEV head and its grid |
| [DC-R-04](design_study/1v5r/README.md#dc-r-04-decoder-capacity-embed-dim-256-256-queries-192-memory-tokens) | Decoder capacity (embed dim 256, 256 queries, 192 memory tokens) |
| [DC-R-05](design_study/1v5r/README.md#dc-r-05-single-fc1-camera-handling) | Single FC1 camera handling |
| [DC-R-06](design_study/1v5r/README.md#dc-r-06-radar-only-modality-dropout-with-camera-fov-gt-filtering) | Radar-only modality dropout with camera-FOV GT filtering |
| [DC-R-07](design_study/1v5r/README.md#dc-r-07-radar-sensor-subsets-fov-based-gt-masking-and-eval-variants) | Radar sensor subsets, FOV-based GT masking and eval variants |
| [DC-R-08](design_study/1v5r/README.md#dc-r-08-quantisation-driven-choices) | Quantisation-driven choices |
| [DC-R-09](design_study/1v5r/README.md#dc-r-09-latency-budget-and-deployment-partitioning) | Latency budget and deployment partitioning |
| [DC-R-10](design_study/1v5r/README.md#dc-r-10-multi-task-release-config-sharing) | Multi-task release config sharing |
| [DC-R-11](design_study/1v5r/README.md#dc-r-11-evaluation-setup-and-fov-sector-metrics) | Evaluation setup and FOV-sector metrics |

### 4.2 Findings (F)

The full list, statuses and evidence are only in the register: [ground_truth/11_findings.md](ground_truth/11_findings.md). Do not copy it; cite F-ids.

| Range | Origin | Where in the register |
|---|---|---|
| F-01..F-32 | Discovery notes | Summary table; details under *Details (confirmed)* |
| F-33..F-43 | `ground_truth/02_configuration_reference.md` §3 (authoritative detail there) | Summary table |
| F-44..F-60 | Reference docs 03-12 and `sensors/` | Summary table; F-58 details below the table |
| F-61..F-97 | Design studies (DC-Q/F/T/E/R candidates) and `sensors/`, merge map 1 | *Details (F-61 onward)* |
| F-98..F-176 | Deep dives DD-01..08, `online_1v5r` 03-12, scenario study 02 and SC-01..14, merge map 2 | *Details (F-98 onward)* |
| next free | **F-177** | |

The ~20 findings that matter most today (statuses as of the 2026-11-29 triage):

| F-id | Consumer | Short title | Status |
|---|---|---|---|
| [F-98](ground_truth/11_findings.md#f-98-250-box-label-cap) | both | 250-box label cap: surplus boxes become background, ignore boxes lost | Confirmed |
| F-94 | GT | Camera weight init `None` unless an AzureML env var is set; ReLU6 vs ReLU | Hypothesis |
| [F-99](ground_truth/11_findings.md#f-99-gt-frame-spacing) | both | GT frames ≈ 0.467 s apart (2.14 Hz), set by the dataset | Confirmed (static) |
| F-100 | both | No Δt, track-age or ego-motion input to the decoder | Confirmed |
| F-101 | 1v5r | No KPI at the deployment rate; training recurrence depth ≤ 9 | Confirmed |
| F-102 | both | Frame-counted track rules, no confirmation, no resurrection | Confirmed |
| [F-32](ground_truth/11_findings.md#f-32-implicit-track-death-via-memory-eviction) | both | Active tracks evicted from top-256 memory | Confirmed mechanism |
| [F-01](ground_truth/11_findings.md#f-01-top-256-vs-300-detections) | GT | Decode 256 vs task 300; metrics 256, saver/evil 300 | Confirmed |
| [F-85](ground_truth/11_findings.md#f-85-ignore-radial-tolerance-at-long-range) | both | Ignore radial tolerance 15% of range | Hypothesis |
| F-24 | both | Zero-padded ignore rows act as an ignore box at the ego origin | Confirmed |
| [F-10](ground_truth/11_findings.md#f-10-camera-out-of-view-leak) / F-114 | both | "No data" encoded as a learned constant; dropout ≠ real outage | Confirmed mechanism |
| [F-13](ground_truth/11_findings.md#f-13-no-iterative-refinement) | both | No iterative reference refinement | Confirmed |
| F-49 | both | Negative DN queries get motion L1 | Reported |
| F-58 | GT | Loomy lidar `delta_t` NaN (likely benign for uint intensity) | Hypothesis |
| [F-145](ground_truth/11_findings.md#f-145-r1-qnn-radar-filter-after-the-converter) | 1v5r | R1 QNN radar subset filter runs after the QNN converter | Confirmed (mechanism) |
| F-56 | 1v5r | Radar-dropout guard never fires at B ≥ 2 | Confirmed |
| [F-61](ground_truth/11_findings.md#f-61-1v5r-decode-k-256--memory-size-192) | 1v5r | Decode 256 vs memory 192 | Confirmed |
| [F-62](ground_truth/11_findings.md#f-62-radar-aux-head-loss-on-dropped-samples) | 1v5r | Radar-head loss lacks the dropout mask (`valid_frame` is respected) | Confirmed |
| [F-64](ground_truth/11_findings.md#f-64-gt-deleted-not-ignored-on-radar-dropout) | 1v5r | GT deleted, not ignored, on radar dropout | Hypothesis |
| [F-69](ground_truth/11_findings.md#f-69-fc1_mrr_crr-radar-set-omits-mrr_front) | 1v5r | `fc1_mrr_crr` radar set omits `MRR_FRONT` | Confirmed |
| F-02 / F-36 | both | DN class factor not passed / post-UW weight; both largely cancelled by UW (DD04-C2) | Confirmed (code) / Hypothesis |
| F-47 | both | 3x2 velocity block: **rejected as a bug** (exact rotation of a planar velocity) | Rejected |

Candidate labels from the source docs (`DD01-C4`, `SC09-C1`, `03:1V-C2`, `OC-C1`, …) are mapped to F-ids in the register's two merge maps; in the source tables the label now reads `F-xx (label)`.

### 4.3 Other ID families

| Family | Range | Where |
|---|---|---|
| OPP (ranked opportunities) | OPP-01..OPP-34 | [design_study/SUMMARY.md §2](design_study/SUMMARY.md#2-ranked-opportunity-table); §2.1 tracked but not ranked; §3 recommended sequence for GT and 1v5r |
| P (roadmap) | P0-1..P0-8, P1-1..P1-5 (incl. P1-4A), P2-1..P2-8, P3, P4 | [research/ROADMAP.md](research/ROADMAP.md) |
| I (sensor ideas) | I-01..I-32 | [sensors/IDEAS.md](sensors/IDEAS.md) (summary table, then details) |
| H (tracking hybrids) | H-1..H-14 | [sensors/fusion_and_tracking.md](sensors/fusion_and_tracking.md) |
| CAP (capabilities) | CAP-01..CAP-39 (detection 01-11, state 12-18, tracking 19-23, robustness 24-27, temporal 28-30, safety 31-34, offline GT 35-39) | [../scenario_study/01_levels_and_capabilities.md](../scenario_study/01_levels_and_capabilities.md) |
| SC (scenarios) | SC-01..SC-14 | [../scenario_study/scenarios/](../scenario_study/scenarios/), index in [../scenario_study/README.md](../scenario_study/README.md) |
| OC (operating conditions) | §0-§4 of the doc; candidates OC-C1..C9 → F-99..F-106 | [../scenario_study/02_operating_conditions.md](../scenario_study/02_operating_conditions.md) |
| DD (deep dives) | DD-01..DD-08 | [ground_truth/deep_dives/](ground_truth/deep_dives/README.md) |
| FM (failure modes) | FM-S (inputs), FM-Q (queries/sampling), FM-T (temporal), FM-L (training/labels), FM-D (decoding/eval) | [ground_truth/deep_dives/DD-08_failure_mode_catalogue.md](ground_truth/deep_dives/DD-08_failure_mode_catalogue.md) §2-§6 |
| X-E (design-study experiments) | X-E1..X-E12 | `design_study/*/README.md` and `design_study/SUMMARY.md` (first-experiment column) |
| CF / C / CF-R / encoders #n | First-pass design-study candidate labels | Mapped to F-56..F-97 in the register's first merge map |

## 5. Ready-made assistant prompts

Each prompt names the files to read, so an assistant can answer from the docs and the reference code without re-deriving.

1. **Explain a module.** "Using `docs/ground_truth/03_module_reference.md`, `docs/ground_truth/deep_dives/DD-03_code_walkthrough.md` and `SD/fusion_head.py`, explain what `_temp_prediction` does, which tensors it reads and writes (shapes from `08_tensor_reference.md`), and list the F-ids that touch it."
2. **Triage an FP.** "Given this FP from a workbench session export (slot type, frame, distance to the nearest GT), walk the flowchart in `DD-08_failure_mode_catalogue.md` §8. Name the FM codes and F-ids that fit, the evidence for each, and the capture that would separate them."
3. **Dense-scene audit.** "From `docs/ground_truth/11_findings.md` (F-98, F-32, F-01, F-61, F-159) and `scenario_study/scenarios/SC-09_dense_traffic_capacity.md`, write the loader-only check for frames with > 250 in-range boxes. Then propose the smallest change set (files, config keys) for GT, and state its effect on 1v5r."
4. **Frame-rate impact.** "Using `scenario_study/02_operating_conditions.md`, `DD-06_temporal_dynamics.md` §5 and F-99..F-106, list every threshold in `TC/` and `XT/nn/heads/object_detection/track_id_manager.py` that is implicitly tied to the 0.467 s spacing. Give its value in seconds at 2.14 Hz and at 15 Hz, and propose a time-based alternative that stays QNN-exportable for 1v5r."
5. **1v5r eval correctness.** "From F-145, F-68, F-69 and F-73 and `docs/online_1v5r/12_export_quantisation_and_evaluation.md`, write the change set (as patches for `integration_package/changesets/`) that makes torch and QNN radar-subset KPIs comparable. List the check that confirms each finding before the patch."
6. **Improvement proposal.** "Pick OPP-09 from `docs/design_study/SUMMARY.md`. Using DC-F-12 and `SD/fusion_head.py`, write the change, the expected effect (as a hypothesis), the compute/latency/QNN cost, the risk, an ablation, and how to observe it in the workbench (AGENTS.md §4)."
7. **Is it known?** "Search `docs/ground_truth/11_findings.md` (summary table, both merge maps, rejected candidates) for anything about `<symptom or code location>`. Report the F-id and status, or say it is new; if new, take the next free F-id and draft the register row in the register's format (Impact cell starts with GT / 1v5r / both)."
8. **Runtime check plan.** "From the 'Runtime checks pending' table in the triage of `docs/ground_truth/11_findings.md`, write a one-page plan for the model machine. Order the checks by cost, give the exact command or hook for each, and say which F-ids each check closes. Do not run anything in the reference repository."
9. **Sensor-specific.** "Using `docs/sensors/radar.md`, F-59, F-60, F-156, F-158 and F-159, suggest radar preprocessing or query changes for 1v5r that reduce ghost FPs and starvation in clutter. Name the workbench statistic that would measure each."
10. **GT label quality.** "For DYO GT label quality, combine F-98, F-121, F-118, F-25, F-26, F-166 and F-169 into a label-pipeline audit. For each item give what to count, where (file:line), and the expected signature if the finding holds."

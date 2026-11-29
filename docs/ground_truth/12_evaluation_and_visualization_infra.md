# 12 Evaluation and visualization infrastructure

Scope: the evaluation, metric, persistence, visualization and introspection machinery around the GT temporal sparse-detection model, and what of it a debugging workbench can reuse without touching the reference project.

Method: read-only static reading of the reference project, 2026-11-29. Every claim in note `docs/research/discovery/04_inference_eval_viz.md` was re-read in code. Corrections are listed in section 0. "(inference)" marks a statement that was not read directly in code.

Path aliases:
- `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`
- `SD/` = `MM/tasks/sparse_detection/`
- `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`
- `SDT/` = `MM/configs/model/sparse_detection_temporal/`
- `EVIL/` = `evil/src/evil/`
- `XE/` = `xtorch_extensions/src/xtorch_extensions/`
- `INTRO/` = `MM/scripts/introspection/`

Related material:
- The owner's system book already covers metric internals in depth: `tmp/scripts_collection/_docu/book/35-metrics-internals.md`, 33a-33f and `39-evil-evaluation-configs.md`.
- This chapter does not repeat that formula-level detail. It concentrates on what is computed, what is persisted, what is lost, and how to reuse it. See `docs/research/discovery/05_prior_owner_work.md`.

---

## 0. Corrections to note 04

| Note 04 said | Code says | Evidence |
|---|---|---|
| Enable tags with `INTROSPECTION_TAGS=+tracking,attention` | This setting drops the two **untagged** traces, `frame_meta_data` and `fusion_head_params`. `frame_meta_data` is the frame delimiter that the example scripts depend on. Use `+no_tags,tracking,attention` or `all` instead. | `INTRO/introspection_tracer.py:83-105,344-349`; `SD/head.py:721`; `INTRO/scripts/visualize_temporal_ref_points.py:49-58,217` |
| A trace folder per process | The file is `<INTROSPECTION_OUTPUT_DIR>/process_<pid>_trace.h5` directly, with no subfolder. The module docstring at :51 is stale. | `INTRO/introspection_tracer.py:51` vs `:206,295` |
| The trace call sites are listed | One call site was missing: `layer{i}_attn_weights` (cross-attention). It is always `None` for GT, so it is stored as a pickled `None`. | `SD/transformer.py:195-199`; `SD/deformable_cross_attention.py:614`; `:159` |
| Cross-attention is a "fixed unweighted sum" | Confirmed. `ReduceConv1x1` with the default `ReductionType.SUM` has fixed weights equal to 1. | `SD/deformable_cross_attention.py:532,603-610`; `xtorch/src/xtorch/nn/blocks/reduce_conv.py:40-67` |
| `SKIP_LOADING.ckpt` gives random weights | Confirmed. In addition, a **real** checkpoint is loaded with `IGNORE_MISSING_OR_UNEXPECTED_NAMES \| IGNORE_SHAPE_AND_DTYPE_MISMATCHES`, so a mismatched checkpoint loads partially and silently. | `MM/scripts/loomy_browser/inference_backends.py:38,57-64` |

Everything else in note 04, sections 3-5, was confirmed. Line numbers are given below.

---

## 1. Data flow at a glance

```mermaid
flowchart LR
  FH["FusionHead forward<br/>(all 4 layers in train/val)"] --> DEC["InferenceBoxDecoder<br/>topk 300 (task max_num_detections)"]
  DEC --> TM1["DetectionMetric (torchmetrics)<br/>per-detection TP/FP in memory only"]
  DEC --> TM2["TrackingMetric (motmetrics)<br/>tracks only (filter_inactive_tracks)"]
  DEC --> NPZ["NumpyBevBox3DSaver<br/>per-frame .npz in a TEMP dir"]
  NPZ --> EVIL["EvilEvaluation<br/>evil preset dynamic_objects/*_ground_truth.yml"]
  TM1 --> PQ1["parquets/per_sequence_detection_metrics.parquet<br/>parquets/bin_stats.parquet"]
  TM2 --> PQ2["parquets/per_sequence_tracking_metrics.parquet<br/>tracking_matching_results.parquet (MATCH/SWITCH/MISS)"]
  PQ1 & PQ2 --> PCC["PerClassCombinedMetricCallback<br/>per_sequence_combined_metric.parquet"]
  EVIL --> JSON["evaluation/&lt;subset&gt;/&lt;class&gt;/&lt;eval&gt;/*.json<br/>incl. false_positives_analysis"]
  JSON --> WCF["WorstCaseFramesVisualizer<br/>PNG (reads JSON + NPZ)"]
  EVIL --> TCM["TaskCombinedMetrics<br/>combined_metrics_results.json/html"]
  FH -. env var .-> TR["Introspection tracer<br/>process_pid_trace.h5"]
```

---

## 2. evil library

### 2.1 Architecture

`evil` is a YAML-driven pipeline with five stages: load GT and predictions, preprocess (matching), filter, evaluate per identity/subset, and emit views (`evil/README.md:19-33`).

Top-level YAML sections (`evil/README.md:44-53`):
- `IDENTITIES`
- `DATA` (`loaders`, `filepath_providers`, `subsets`)
- `PREPROCESSING`
- `EVALUATION_GROUPS`
- `EVALUATION_RUNS`
- `VIEWS`

Evaluations are registered with `@register_evaluation` (`evil/README.md:118-127`).

The JSON view writes one file per evaluation (`evil/README.md:288-306`):

```
<PATH_OUT>/<subset>/<identity>/<evaluation_name>/<evaluation_name>__<param>=<value>....json
```

Integration into training:
- The `EvilEvaluation` callback runs `evil.modes.preset.preset(...)`.
- Its output is consumed by the combined-metrics engine through dotted selectors (`evil/README.md:368-419`).
- The hooks are `on_validation_end` and `on_predict_end`, and they run on global rank 0 only (`xtorch_common/src/xtorch_common/callbacks/evil_evaluation.py:146-157`).

Which config the GT model uses:
- `CFG/evaluate.py:148-152` selects `dynamic_objects/{online|offline}_ground_truth.yml` plus `box3d_ground_truth.yml` for combined metrics when the dataset is the GT offline dataset.
- The task config binds `Stage.VALIDATE` to the online config and `Stage.PREDICT` to the offline config (`SDT/task_config.py:270-273`).
- The combined-metrics YAML is online during training and offline otherwise (`SDT/task_config.py:274-281`).

### 2.2 `offline_ground_truth.yml` (`EVIL/config/configs/prototypes/dynamic_objects/offline_ground_truth.yml`)

| Section | Content | Lines |
|---|---|---|
| Identities | PassengerCar, LargeVehicle (11 fine selectors), RidableVehicle (16), Pedestrian, Animal (9), plus a `summary` identity whose `summary` group is not defined in this file | :8-79 |
| Data | `dataset_files` provider reading `rank*.gt.dataset` / `rank*.predictions.dataset`; loader `numpy_box3d` (the NPZ files) | :81-96 |
| Subsets | `alliance` = PR metadata datasets in {ada_auto, release_multitask, release_multitask_auto, dyo_ground_truth}; `alliance_manual_labels` = {release_multitask_manual, dyo_ground_truth_manual} | :98-118 |
| Matcher | `bounding_box_matcher` 3D, two functions run in order: (1) `box_similarity` with center distance, `max_dist: 10.0`, only the distance weight non-zero, thresholds {0.95, 0.9, 0.8, 0.6}; (2) `iop_3d_yaw_rotated` at 0.1 | :120-137 |
| Group `pre` | `determine_confidence_threshold`, F1-optimal, at match thresholds [0.95, 0.9, 0.8] | :141-148 |
| Group `main` | `working_point` at the F1 threshold; `pr_curves_detailed` over distance bins [0, 40, 80, 120, 160, 200, 300]; `pr_curves`; `bb3d_match_evaluation` at 0.8/0.9/0.95 (max_depth 50); `bb3d_mean_squared_error_evaluation` (10 m bins); `attribute_confusion_matrix` on `label`; `false_positives_analysis` (match 0.8, 200 worst frames, worst-sequence confidence 0.6, sort `worst_false_positives`); `torch_metric_evaluation` | :151-232 |
| Run | identities = the 5 labels, preprocessing MAIN, groups [pre, main], **subsets: `alliance_manual_labels` only** | :234-241 |
| Views | json, plot, summary_logger, databricks | :243-252 |

**Similarity-to-metres mapping.** The score is `1 - min(d / max_dist, 1)` (`EVIL/components/common/metrics/box_similarity.py:191`). With `max_dist = 10`, the thresholds 0.95/0.9/0.8/0.6 correspond to centre distances below 0.5/1/2/4 m, as the YAML comment at :127 states. The distance function is `calculate_center_distance_3d` (`box_similarity.py:84`). The name suggests it includes z (inference).

**Matching semantics** (`EVIL/components/preprocessing/preprocessors/detectionMatcher.py`):
- Matching functions run sequentially (:149-151).
- Within one function, matching is greedy: predictions are taken in descending confidence (:389-449, sort at :420) and each takes its best unmatched relevant GT.
- `box_similarity` is one-to-one.
- `iop_3d_yaw_rotated` only considers **GT ignore regions** and is one-to-many. It soaks up still-unmatched predictions that overlap an ignore region with IoP ≥ 0.1, so they are not counted as FP (`EVIL/components/preprocessing/preprocessors/extensions/matching_functions.py:405-438`, default relevance rule at :139-142).

### 2.3 `online_ground_truth.yml` (validation during training)

Differences from the offline config:
- The only subset is `alliance` (:123-134, run at :209-212).
- Thresholds are {0.95, 0.9, 0.8} with no 0.6 (:144, :153).
- The `main` group has only `working_point`, `pr_curves_detailed`, `pr_curves` and `torch_metric_evaluation` (with `remove_suffix: "_epoch"`) (:166-193). There is no bb3d, confusion or FP analysis.
- There is no databricks view (:214-220).

Subset pitfall: the `alliance` subset selects datasets by name. The owner documented that the regex `dyo_ground_truth` also matches `dyo_ground_truth_manual` (`tmp/scripts_collection/_dev/_bugfix/fix_eval_issue/analysis/root-cause-and-fix.md:13`). I did not re-verify the selector implementation (inference). If it holds, the online `alliance` numbers mix manual and auto labels.

### 2.4 Persisted vs lost (evil)

**Persisted** (under `<evaluation_folder>/evaluation/`, `PATH_OUT: "evaluation"`):
- The JSON results per subset/identity/evaluation.
- Plots.
- `false_positives_analysis/*.json`, with keys `worst_sequences`, `worst_frame_timestamp`, `worst_false_positives`, `average_false_positives` and `worst_sequences_confidence_threshold`, as read back by `SD/visualization/visualize_worst_case_frames.py:128-156`.

**Lost:**
- The per-detection match extras that evil computes (`match`, `match_score` per prediction and GT per threshold; `detectionMatcher.py:271-282`).
- These are never persisted, because the GT configs do not configure a `data_writer` evaluation with a `pickle` view (`evil/README.md:113,279`).
- **Reuse:** a workspace-side *clone* of the offline config that adds `data_writer` plus `pickle`, run with `evil preset` on retained NPZ files, would persist the per-detection evil assignment (inference: untested).

---

## 3. In-process torchmetrics

Both metrics are registered for `Stage.VALIDATE` with backends torch/onnx/qnn (`SD/task.py:1231-1268`, `:1295-1320`). Their parquet storage folder is set only in evaluate pipeline steps (`SD/task.py:1322-1326`).

### 3.1 `DetectionMetric` (`SD/metrics/detection_metric.py`)

**Definition** (docstring `:380-404`):
- nuScenes-style evaluation, computed per class, so a misclassification counts as FP plus FN.
- A TP is decided by centre distance against thresholds {0.5, 1, 2, 4} m.
- mAP is averaged over the four thresholds.
- The TP error metrics (mATE, mASE, mAOE, mAVE, mAAE, mAMSE, light errors) use the 2 m threshold. `dist_th_tp` is the second-largest threshold (`:775-779`).

**Inputs and filtering:**
- Predictions come from `head.decoder.get_filtered_boxes(score_threshold=eval_objectness_threshold=5e-5, bev_layout)` (`SD/metrics/access_functions.py:203-237`; `SDT/task_config.py:282`). The pool is the task-level `max_num_detections=300` (`GT/model.py:225`).
- `update()` (`:593-697`) can optionally drop predictions and GT inside ignore regions and outside a FOV sector. For GT, prediction ignore-filtering is off (`SDT/task_config.py:104`). `filter_ground_truth_in_ignore_regions` keeps its dataclass default `False` (`SD/definitions.py:772-773`).
- A frame token is `hash(sequence_name + str(timestamp_ns))` (`:627-630`).
- Boxes are 21-wide (`:613-625`).
- `compute()` filters by class range (`:785-799`). For GT the range is `int(bev_layout.x_max)` for every class (`SDT/task_config.py:90-93`), i.e. 192 m.
- Subclasses are mapped to parents before matching (`:801-805`).

**Matching** (`SD/metrics/detection_matcher.py`):
- `_accumulate_frames` (`:417-499`) sorts predictions per frame by score (`:459`) and computes **BEV 2D** distance `cdist(centers_xy)` (`:463`), unless a `distance_fn` is given.
- `_match_boxes` (`:241-294`, numba) is greedy. Each prediction in confidence order takes the nearest *untaken* GT. It is a TP if `min_dist < dist_threshold`, otherwise an FP.
- Its outputs are per-prediction `_tps`/`_fps` arrays (indexed by the original prediction index) and matched id pairs.
- `_calculate_global_metrics` (`:502-572`) re-sorts globally by score, and `_calculate_metrics` (`:297-414`) builds 101-point PR and TP-error curves.
- An optional elliptic distance (`:200-238`, `sigma_x = clip(1 + r/60, 1, 4)`) is wired only into a second metric instance that requires `camera_filtering_data_ids` (`SD/task.py:1448-1486`). Base GT does not set it (inference: GT does not override `camera_filtering_data_ids`; default `()` at `SD/task.py:210-212`).

**Outputs:**
- A metrics dict is returned to Lightning.
- `parquets/per_sequence_detection_metrics.parquet` holds per sequence: `seq_metric` plus `num_gt`, `num_pred`, `num_tp`, `num_fp`, `num_fn` (`detection_matcher.py:575-641`; storage `detection_metric.py:882-906`).
- `bin_stats` is a parquet of 5 m BEV bins at working point 0.3 (`SDT/task_config.py:95-102`; `detection_metric.py:908+`).
- Plots are written only if a plot folder is set (`:840-880`).

**Not persisted:**
- The per-prediction TP/FP flag.
- The matched GT id.
- The match distance.
- The query slot index; the decoded boxes do not even carry it.

### 3.2 `TrackingMetric` (`XE/metrics/tracking/tracking.py`)

Parameters (`:100-189`):
- `max_distance = 2.0` m (nuScenes tracking).
- Metrics: motchallenge set plus `num_detections`, `num_matches`, `hota_alpha`, `deta_alpha`, `assa_alpha`, with custom aggregation implementations (`:144-162`).
- GT is built with `min_score = metric_configs.tracking.min_threshold = 0.3` (`SDT/task_config.py:106`), `dump_matching=True`, `filter_predictions_in_ignore_regions=True` and `evaluate_attributes=True` (`SD/task.py:1297-1305`).

**Input:**
- Only predictions with an **active track** are used: `get_filtered_boxes(..., filter_inactive_tracks=True)` (`SD/metrics/access_functions.py:106-112`).
- Scores must be ≥ 0.3.
- Labels are mapped to parent classes (`:125`).

**Matching:**
- Per class and per video, a `CustomMOTAccumulator` is fed with **3D centre** distances (`torch.cdist` on `[:, :3]`, `tracking.py:563,648`).
- Distances above 2 m are set to NaN, meaning do-not-pair (`:649`).
- motmetrics does the per-frame assignment (inference: its default Hungarian behaviour with track continuity).

**Outputs** (`:711-768`):
- `per_sequence_tracking_metrics.parquet`.
- `tracking_matching_results.parquet`, with `Type` ∈ {MATCH, SWITCH, MISS} only (`XE/metrics/tracking/attribute_evaluation.py:269`). **FP events are not dumped.**
- `per_track_attribute_errors.parquet` and `per_sequence_attribute_errors.parquet`.
- Class aggregation averages rates and sums counts (`:661-709`).
- There is no AMOTA.

### 3.3 Metric-design differences that matter for debugging

| Aspect | `DetectionMetric` | `TrackingMetric` | evil offline |
|---|---|---|---|
| Distance | BEV 2D centre (`detection_matcher.py:463`) | 3D centre (`tracking.py:563,648`) | `center_distance_3d` normalised by 10 m (`box_similarity.py:84,191`) |
| Assignment | Greedy by score, nearest untaken GT | motmetrics | Greedy by score, best similarity; then IoP to ignore regions |
| Prediction pool | score ≥ 5e-5 within the BEV layout | active tracks, score ≥ 0.3 | NPZ objectness ≥ 5e-5 |
| Subset | each identifier subset | each subset | offline: `alliance_manual_labels` only |
| Ignore regions | off | predictions in ignore regions removed | IoP absorbs predictions |

The same detection can therefore be a TP in one metric and an FP in another. A debugger must say which metric's definition it uses.

---

## 4. Where per-detection TP/FP/FN exists, and what survives

| Stage | Per-detection info computed | Persisted? | Location |
|---|---|---|---|
| `_match_boxes` | TP/FP flag, matched GT id per prediction, per threshold | **No.** Only aggregates and per-sequence counts | `SD/metrics/detection_matcher.py:241-294,575-641` |
| evil matcher | `match` / `match_score` per PR and GT per threshold | **No.** No `data_writer`/`pickle` view configured | `EVIL/.../detectionMatcher.py:255-282` |
| evil `false_positives_analysis` | worst sequences/frames by FP count | **Yes.** JSON | `offline_ground_truth.yml:217-227` |
| motmetrics | MATCH/SWITCH/MISS rows (GT id, hypothesis id) | **Yes.** Parquet, but without FP rows | `XE/metrics/tracking/attribute_evaluation.py:269`; `tracking.py:736-737` |
| `NumpyBevBox3DSaver` | per-frame decoded predictions | **Temporary.** Written to a `tempfile.TemporaryDirectory` when `delete_predictions_afterwards=True` (GT: `SD/task.py:730`), removed at the next validation/predict start or process exit | `xtorch/src/xtorch/callbacks/savers/prediction_saver.py:158-162,210-229,280-295` |
| `BBox3DPredictionAndGroundtruthSaver` | per-box parquet incl. track id (`prediction_id`) and confidence | **Disabled** for GT (`SDT/task_config.py:304-309`); predict/test stage only | `XE/callbacks/savers/bbox3d_prediction_saver.py:119-126,415-467,530-575` |

**NPZ content.** Each NPZ holds per prediction (`SD/callbacks.py:268-329`):
- 8 box corners
- AIR class id (subclass mapped to parent)
- objectness
- `is_ignore = 0`
- velocity, acceleration and yaw rate
- metadata and input identifier

Decoding uses `to_tracked_box3d_inference_decoding(max_num_detections=300, reorder_topk=False, ...)` (`SD/callbacks.py:199-207`).

**Absent from the NPZ:**
- track id
- query/slot index
- per-class scores
- decoder-layer outputs

`replay_evil_standalone.py` in `tmp/` requires `delete_predictions_afterwards=False`; see note 05.

**Consequence.** No persisted artifact links a prediction to its query slot or labels it TP/FP/FN, so FP investigation must recompute matching. The cheapest faithful options are listed in section 9.

---

## 5. Callback order (GT, evaluate steps)

`SD/task.py:691-817` returns callbacks only for TRAIN, QAT and EVALUATE_{TORCH,QNN,ONNX} (`:697-704`), in this order:

1. `PerClassCombinedMetricCallback`. Reads the detection and tracking parquets and writes `per_sequence_combined_metric.parquet` (`SD/callbacks.py:662-746`). Hooks: `on_validation_end`, `on_predict_end` (`:708,714`). The combined score is 0.67 × detection + 0.33 × tracking (`SD/callbacks.py:678-679`, per the owner's note).
2. `NumpyBevBox3DSaver`. Objectness threshold 5e-5, `delete_predictions_afterwards=True`, `max_num_detections=300`, `store_gt_in_airbox=True` (`SD/task.py:722-740`). It writes per batch and wraps up at `on_validation_end`/`on_predict_end` (`prediction_saver.py:383-390`).
3. `EvilEvaluation`. Must follow the saver, which only writes the dataset files at epoch end (comment `SD/task.py:741-742`).
4. `TaskCombinedMetrics`. `combined_metrics_yaml`; Databricks sync only in evaluate steps with views enabled (`SD/task.py:751-761`).
5. `WorstCaseFramesVisualizationCallback`. Evaluate steps only, if `enable_worst_case_frames_visualization` (default True, `SD/task.py:228`). Hook: `on_predict_end` (`SD/callbacks.py:656`). It must follow evil because it reads evil JSON (`SD/task.py:763-776`).
6. `BBox3DPredictionAndGroundtruthSaver`. Only if enabled; disabled for GT.
7. `ImageWriterCallbackSparseDetection`. Only if `image_writer_callback_config` is set. That happens only when focal heads are enabled (`SDT/task_config.py:255-263`), and GT disables focal heads, so it is not added.

Run-level visualization callbacks (`VisualizationCallbackMultiModal`, one per enabled writer) are appended separately by `MM/configs/run.py:423-490` (inference: they are placed after the task callbacks).

Lightning runs `on_*_end` hooks in list order (inference: standard Lightning behaviour). The torchmetrics `compute()`, which writes the parquets, runs in the module's epoch-end, before `on_validation_end` (inference). That is why callback 1 can read them.

---

## 6. Visualization writers

**Topic publishers** (`SD/task.py:915-1126`):
- GT boxes.
- Predicted tracking boxes (centre/size/quaternion).
- Tracking lines with ego poses.
- Cylindrical camera projections for FC1, the trifocal mid/far/wide cameras and TV (`:969-1038`).
- Signal plots for velocity, acceleration and position x/y. These use a `TrackingMetric` instance to match per frame, with a shared cache and score threshold 0.3 (`:939-943,1042-1106`).
- An optional radar feature-map publisher (`:1124-1125`).

The extractors use `reorder_topk` and `num_memory_tokens`. The trifocal ones omit `max_num_detections` and fall back to the default (`:982-1023`).

**Writers.**
- `MM/configs/run.py:380-421` builds the writer factories from the flags `enable_writer_foxglove` (`VisWriterFoxglove`, MCAP), `enable_writer_rerun` (`VisWriterRerun`, `.rrd`), `enable_writer_fiftyone` and `enable_writer_alf`.
- `:423-490` appends one `VisualizationCallbackMultiModal` per writer to `<output_artifacts>/visualizations`.
- Stages: VALIDATE/TEST/PREDICT. Fiftyone and ALF are PREDICT only.
- The batch selector is `idx % log_eval_image_every_n_sample == 0`.
- A `ParallelSequenceVisManager` handles sequential data.
- The writer registry is at `XE/visualization/callbacks/visualization.py:100-103`, and the base callback lifecycle at `:63-300`.

**Standalone MCAP GT visualization:** `MM/scripts/create_mcap_gt_visu.py:187-193` (Foxglove, max 5 scenes).

**`WorstCaseFramesVisualizer`** (`SD/visualization/visualize_worst_case_frames.py`):
- Reads `<eval>/<label>/false_positives_analysis/*.json` (`:105-156`).
- Takes the top 10 frames per class by `worst_false_positives` (`:251-252,279-302`).
- Reopens the Loomy dataset (`:304-332`) and reloads predicted boxes from the NPZ files (`:161-240,399`).
- Renders a BEV plus camera PNG to `false_positives_analysis_visualization/<split_hash>_<ts>.png` (`:273,619-704`).
- It does not show track ids, query slots or which GT was missed.

---

## 7. Loomy Browser (`MM/scripts/loomy_browser/`)

**Architecture.** A Dash/Flask application with a Rerun backend:
- Dash on `localhost:8050`, Rerun gRPC on `:9876`, web viewer on `:9090` (`README.md:194-197`).
- Code by role:
  - `loomy_browser.py`: entry point
  - `loomy_browser_layout.py`: UI, 3235 lines
  - `backend.py`: state, 1354 lines
  - `actors.py`: async data handling and inference workers, 1257 lines (`process_batch` :176, `_run_inference_worker` :1002, `process_sequence` :1145)
  - `dyo_specific_data_loading.py`, `downloader.py` (Azure ML checkpoints and scenes), `notifications.py`
- Callback modules live in `callbacks/`: datasets, recordings, polling, visualization, publishers, parquets, comparison, cliff, favorites, frame_selection, scenes, report_issue, notifications.
- The README's component tree is **stale** (`README.md:103-120`). It lists top-level `callbacks_*.py` and `rerun_blueprint.py`, while the code has a `callbacks/` package and no local `rerun_blueprint.py` (the blueprint lives in `XE/visualization/rerun_blueprint.py`). It also does not mention `plugins/` or `inference_backends.py`.
- Model configs are discovered from `MM/configs/model/release/` (`README.md:274-280`). I did not check whether GT configs are listed (inference: they may need a manual config location).

**Inference backends** (`inference_backends.py`):

| Backend | Construction | Notes |
|---|---|---|
| torch | `get_config(config, PipelineStep.VISUALIZATION_TORCH)` → `MultiModalUseCaseInferenceModule` → `backends[0]`, eval mode, deep-copied (`:41-70`) | `SKIP_LOADING.ckpt` = no weights (`:38,57`). Real checkpoints load with mismatch tolerance (`:59-64`), so **check the load log**. |
| onnx | `OnnxTemporalInferenceBackend` with the input/output adapters and the initial temporal state from the module (`:73-100`) | Temporal state round-trips (note 04 §2) |
| qnn | `MultiModalQnnInference`, optionally over SSH to a QCB target (`:103-127`) | Not relevant locally |

**Plugins:**
- `plugins/sparse_detection.py` only provides UI callbacks for DYO GT and prediction colours and palettes (`:27-274`).
- It has no task-specific analysis.

**Other useful features:**
- `callbacks_comparison.py` is a tensor-comparison tab. It flattens nested outputs of two recordings/batches into paths and compares common tensor keys (`:29-200,346-470`). This is useful for torch vs ONNX equivalence.
- `callbacks_parquets.py` browses metrics parquets, including from Azure.

**Fit for the workbench.** Loomy Browser is a reference for loading Loomy recordings and building backends, not a base for the new UI. It requires the full model environment (torch, Dash, Rerun, Azure SDK).

---

## 8. Visual Inspection Tool (`MM/scripts/visual_inspection/`)

**Stack.** Flask plus SocketIO on `localhost:5000` (`README.md:6-21`). Modules:
- `visual_inspection_tool.py`, `socketio_handlers.py`, `state.py`, `chunk_store.py`, `action_queue.py`, `templates/`
- `loomy_dataset.py`, `prediction_loader.py`
- `loomy_filter_dsl.py`

**Data.**
- Datasets are given as `loomy:<ver>:[index]:<name>:<split>:<n>`, with full or lazy loading (`README.md:25-58`).
- The DSL filters work on sequences and objects: `class`, `per_sequence_track_id`, `confidence`, `x`, `occlusion`, and so on, with operators `contains`, `contains any`, `contains all` and comparisons (`README.md:76-175`).

**Predictions.**
- Predictions are loaded as parquet, or through a manifest locally or from Azure (`prediction_loader.py:31-120`).
- They are associated by `sequence_id`/`frame_id` (`:138-185`).
- Column renames from the `PredictionDumper` format: `prediction_id → object_id`, `class_name → class` (`:259-263`).
- This is the format written by `BBox3DPredictionAndGroundtruthSaver` (`XE/callbacks/savers/bbox3d_prediction_saver.py:448-467,530-575`, `dataset_manifest.json`).
- A debugger export in that schema would be viewable in this tool unchanged (inference: the column list was not fully enumerated).

---

## 9. Introspection tracer (critical for the debugger)

### 9.1 Mechanism (`INTRO/introspection_tracer.py`)

**Activation is decided at import time.**
- `TRACE = _trace if _is_tracer_enabled() else _trace_noop` (`:595`).
- `_is_tracer_enabled` caches `INTROSPECTION_OUTPUT_DIR is not None` on first call (`:527-540`).
- `SD/fusion_head.py:38`, `SD/head.py:40` and `SD/transformer.py:27` bind `TRACE` at their own import.
- **So the environment variable must be set before any `xtorch_usecases.multimodal` import**, i.e. in the shell or at the very top of the launcher.

**Environment variables:**

| Variable | Meaning | Lines |
|---|---|---|
| `INTROSPECTION_OUTPUT_DIR` | Enables tracing; output directory | :49-57, :197-206 |
| `INTROSPECTION_TAGS` | Unset means untagged calls only (`ONLY_UNTAGGED`). `+a,b` includes calls with any listed tag; untagged calls are excluded unless `no_tags` is listed. `-a,b` excludes. `all` keeps everything. | :83-105, :171-184, :297-352 |
| `INTROSPECTION_TIMEOUT` | Seconds of idle time before the writer closes the file (default 3.0) | :108-115, :218-237 |

**Writing:**
- `TRACE(value, name=None, tags=None)` (`:354-391`) checks the tags, then converts the value. Only exact type `torch.Tensor` is converted, via `.detach().cpu().numpy()`, with bfloat16 cast to float32 (`:164-168,246,379-381`).
- The type test is exact, so `nn.Parameter` or dataclasses are **pickled**.
- `.cpu()` forces a device sync on every call (inference: performance impact on GPU).
- The call stack (8 frames) is captured, and the name is inferred from the source text if not given (`:393-424`).
- A queue feeds a background writer thread.
- One file per process: `<dir>/process_<pid>_trace.h5`. Forked processes get their own file (`:206,285-295,365-366`).

**HDF5 layout** (`:434-485`):
- The file root has attribute `trace_format_version = "1.0.0"`. The file is opened in append mode with SWMR.
- One **group per call**, named `"{counter:09d}_{name}"`. The counter continues across re-opens (`counter = len(file)`, :441), and the limit is 1e9.
- Group attributes: `timestamp` (float), `trace_call` (source line), `call_stack` (string), `tags` (UTF-8 string array).
- The data is the dataset `value`:
  - int/float as a scalar
  - str as UTF-8
  - ndarray gzip level 4
  - anything else is pickled bytes (`dtype S<n>`)

**Reader API** (`INTRO/introspection_trace_reader.py`):
- `IntrospectionTraceReader(path)` (`:203-221`) supports `__iter__`, `__len__`, `__getitem__(group_name)`, `iloc(idx)`, `get_messages_iterator(name, start_idx, stop_at_name)`, `get_message(...)` and `print()` (`:222-345`).
- `IntrospectionTraceMessage` exposes `trace_call_name`, `index`, `group_name`, `value` (unpickled when dtype kind is `S`), `attrs`, `get_next_message(name, stop_at_name)`, `get_next_messages(names, stop_at_name, strict)` and `get_next_message_iterator` (`:66-200`).
- **Caveat:** each message loads its full value eagerly when constructed (`:91-104`). `__iter__` over a file with attention matrices therefore reads everything. Prefer `get_messages_iterator(name)`, which only constructs matching names (`:305-321`).
- Unpickling requires the reference package importable, for example for `FusionHeadParams` and the frame-metadata types (inference).

**Example scripts** (`INTRO/scripts/`):
- `print_trace_file.py`
- `plot_mean_attn.py`, which uses `value[0]`, the first batch element (`:57`)
- `visualize_temporal_ref_points.py`. It iterates `frame_meta_data` messages, finds the batch index by `sequence_name`, and collects the next tracking messages with `stop_at_name="frame_meta_data"` (`:35-73,214-226`).

### 9.2 Call sites and what they capture (GT default variant)

Notation:
- B = batch size, Q = 896 learned queries, TR = 256 tracked/memory queries, N = Q + TR = 1152.
- K = number of logits classes (inference: 5 parent classes when `predict_subclasses=False`, not checked against the label set).
- D = number of denoising queries in training (0 in eval).
- Shapes come from the code's own shape comments and docstrings.

| # | Name in file | Tag | Site | Value / shape | Per | Notes |
|---|---|---|---|---|---|---|
| 1 | `fusion_head_params` | none | `SD/fusion_head.py:669` | pickled `FusionHeadParams` dataclass | once, at construction | Includes `detection_range`, used by the example script (`visualize_temporal_ref_points.py:214`) |
| 2 | `frame_meta_data` | none | `SD/head.py:721` | pickled frame-metadata object (`.sequence_name` list per batch, among others) | head-input forward, i.e. per frame | **Frame delimiter.** Only traced if `InputDataId.FRAME_META` is in the inputs (`:718`) |
| 3 | `layer{i}_self_attn_weights`, i = 0..3 | attention | `SD/transformer.py:181-185` | float `(B, D+N, D+N)`, **averaged over heads**, post-softmax (`xtorch/src/xtorch/nn/blocks/sliced_multihead_attention.py:466-473`, default `average_attn_weights=True`). Keys equal queries because `memory_num_frames=1` adds no extra memory keys (`SD/transformer.py:153-160`; `GT/model.py:220`) | layer, per frame | About 5.3 MB per layer per sample in float32 before gzip (inference). The attention-mask effect (DN groups) is visible in training only |
| 4 | `layer{i}_attn_weights` | attention | `SD/transformer.py:195-199` | `None` (pickled) for GT: `compute_weights=False` and `inputs.attention` is never set (`SD/deformable_cross_attention.py:603-614,159`) | layer, per frame | Carries no information for GT |
| 5 | `box_logits_last_layer` | tracking | `SD/fusion_head.py:1082` | float `(B, N, K)` **raw logits**, last decoder layer, after DN slices are removed (`:1049`) | frame | Includes the subclass logits if they are predicted |
| 6 | `box_position_last_layer` | tracking | `SD/fusion_head.py:1083` | float `(B, N, 3)`. Last layer, `reference + clip(Δ, ±10)` (`:1468`), in the frame the head regresses in (inference: metric vehicle frame, as the example script plots it without rescaling, `visualize_temporal_ref_points.py:71`) | frame | |
| 7 | `all_track_indices` | tracking | `SD/fusion_head.py:1106` | int32 `(B, N)`. Track id after `TrackIdManager`; `-1` = inactive (`xtorch/.../track_id_manager.py:18`; `SD/fusion_head.py:1196,1213-1220`) | frame | Temporal mode only (`:1086`) |
| 8 | `mem_num_misses` | tracking | `SD/fusion_head.py:1107` | int32 `(B, N)`. Miss counters for **all** slots, despite the name (`:1236-1237`) | frame | |
| 9 | `curr_ref_points3d` | tracking | `SD/fusion_head.py:1306` | float `(B, Q, 3)`, **normalised** [0, 1] learned reference points (the example script rescales them, `visualize_temporal_ref_points.py:68`) | frame | Identical every frame for learned queries (inference: parameter) |
| 10 | `memory_ref_points3d_before_motion_compensation` | tracking | `SD/fusion_head.py:1309-1313` | float `(B, M, 3)`, M = 256, metric | frame | `memory_state.reference_points` |
| 11 | `memory_ref_points3d_after_motion_compensation` | tracking | `SD/fusion_head.py:1315-1319` | float `(B, M, 3)`, metric, after ego-motion and constant velocity | frame | Normalised afterwards at `:1322` |

**Per-frame message order** in eval with `INTROSPECTION_TAGS=all`:
1. `frame_meta_data`
2. `curr_ref_points3d`, then the memory reference points before and after motion compensation
3. For each of the 4 layers: self-attention weights, then cross-attention weights
4. The last-layer logits and positions
5. Track indices and misses

This order follows the forward order (inference: `_temporal_alignment` runs before the decoder).

**Side effects of enabling the tracer:**
- `need_weights=is_tracer_active()` (`SD/transformer.py:174`). In **training** this disables the SDPA fast path (`sliced_multihead_attention.py:289-297`), which slightly changes numerics. In **eval** the same `_forward_inference` path is used either way, so eval outputs are unchanged.
- With gradient checkpointing in training (`SD/transformer.py:223-227`), recomputation fires the layer TRACE calls a second time (inference). Capture should be done in eval.

### 9.3 What is NOT captured

| Missing | Where it lives | How to get it without editing the reference |
|---|---|---|
| **Deformable sampling locations.** 3D points per query per layer, `(B, 1, N·P, 3)` metric, P = 1 | `PositionPredictor.forward` output (`SD/deformable_cross_attention.py:185-200`), called at `:581` | `register_forward_hook` on `decoder.layers[i]._cross_attn._position_predictor` (inference: exact attribute path from `transformer.py:65` and the decoder layer list) |
| **Projected 2D sampling positions** per feature map, normalised [-1, 1] (camera `(u, v)`, invalid u = 1.1; lidar BEV in **(y, x)** order) | `PositionProjector.forward` output, a tuple of `[B, 1, N·P, 2]` (`:307-361`; invalid at `:289`; yx swap at `:358`) | Forward hook on `_cross_attn._position_projector` |
| **Per-sensor sampled feature vectors** (7 maps × 512 per query; GT: 4 TV + 1 FC1 camera maps + 2 lidar levels, per Phase 1 report) | input to `_reducer` (`ReduceConv1x1`), `(B, P·n_maps·C, 1, N)`, channel blocks ordered cameras → radar → lidar (`:601-609`) | `register_forward_pre_hook` on `_cross_attn._reducer`. `_sample_features` is a static method and cannot be hooked (`:651-701`) |
| Cross-attention output / residual delta | `_output_proj` (`:612-613`) | Forward hook on `_cross_attn._output_proj` |
| Per-layer queries and all predictions of layers 0-2, plus dims, yaw, velocity, acceleration, lights | `FusionHeadOutput`, all L layers in train/val (note 04 §5; `SD/fusion_head.py:275-367,570-592`) | Read the module output (forward hook on `FusionHead`) or call `to_tracked_box3d_inference_decoding(layer_index=...)` |
| Which slots survived into memory (top-256 selection), memory token embeddings | `MemoryManager` (`SD/memory_manager.py:462-496`); `selection_indices` is `None` for GT (`prioritise_tracks=False`, `SD/fusion_head.py:1225-1230`) | Forward hook on `FusionHead._memory_manager` (output `MemoryState`); recompute the top-k from the traced logits |
| Track-manager inputs/outputs separately | `self._track_id_manager(...)` (`SD/fusion_head.py:1218-1220`) | Forward hook on `_track_id_manager` |
| DN queries/targets, Hungarian assignment, per-query loss | `SD/denoising.py`, `SD/fusion_head_loss.py` | Hooks on the loss module in a training-mode capture (inference) |
| Encoder feature maps, images, point clouds, GT boxes | encoders / batch | `return_input_feature_maps` flag (`SD/head.py:618`, note 04) or hooks on the encoders; GT from the batch |
| Per-detection TP/FP/FN, query slot of each decoded box | section 4 | Recompute with `_match_boxes` (importable) on the captured decoded boxes |

---

## 10. Reuse for the debugging workbench

Ground rule: the reference project is imported, never edited. All outputs go to a directory outside the reference, set through environment variables or arguments.

| Asset | What it provides | How to reuse without modifying the reference | Gaps |
|---|---|---|---|
| Introspection tracer `TRACE` + `IntrospectionTraceReader` | Per frame: last-layer logits/positions, track ids, misses, learned and memory reference points before/after motion compensation, per-layer self-attention (head-averaged), frame metadata, head params | Set `INTROSPECTION_OUTPUT_DIR=<workspace>/captures/<run>/traces` and `INTROSPECTION_TAGS=all` (or `+no_tags,tracking,attention`) **before** importing; run in eval mode. Read with the reference reader (import read-only) or plain `h5py` using the layout in §9.1 | No sampling points, sampled features, per-layer predictions, memory selection or per-head attention (§9.3). Eager value loading in the reader. Pickled values need the reference importable. One file per process |
| Workspace-side forward hooks | Everything in §9.3: sampling points, projected positions, per-sensor features, per-layer outputs, memory state | A capture adapter in the workspace builds the model through the reference config API, then calls `register_forward_hook` / `register_forward_pre_hook` on `_position_predictor`, `_position_projector`, `_reducer`, `_output_proj`, `_memory_manager`, `_track_id_manager` and `FusionHead`. Write NPZ/HDF5 into the workspace | Attribute names are private (`_`-prefixed) and may drift; pin to a reference commit. There is no hook point inside the static `_sample_features`. Run a capture-equivalence test (hooks on vs off) |
| `FusionHeadOutput` (all 4 layers) | Decoder-layer evolution without instrumentation | Use the train/val-mode module output; decode with `layer_index` | Not available in the INFERENCE-state output (decoded top-k only, note 04 §1) |
| `SD/metrics/detection_matcher.py` `_match_boxes`, `compute_elliptic_distance` | The exact in-process TP/FP rule | Import read-only in an adapter; feed it per-frame score-sorted predictions and GT. This yields the per-detection TP/FP and matched GT id that the reference discards | numba/numpy needed. BEV 2D distance only. Class-wise and range filtering must be replicated (`detection_metric.py:785-805`) |
| `DetectionMetric` / `TrackingMetric` classes | Same aggregate numbers as the official run | Instantiate in the adapter with `storage_folder=<workspace>` | Tracking parquet has no FP rows; add FP events from motmetrics `acc.events` (Type `FP`) in the adapter (inference) |
| evil `offline_ground_truth.yml` | Official offline KPIs (PR, F1 working point, distance bins, confusion, worst-FP frames) | Copy the prototype into the workspace, change `PATH_OUT`, optionally add `data_writer` + `pickle` views for per-detection matches, and run `evil preset` on NPZ files written by the adapter. `tmp/scripts_collection/replay_evil_standalone.py` shows the pattern | Needs NPZ files in `NumpyBox3DLoader` format plus `rank*.dataset` manifests. The offline config evaluates `alliance_manual_labels` only |
| `NumpyBevBox3DSaver` NPZ format | evil-compatible prediction files | Write NPZ files with the same keys from the adapter (`SD/callbacks.py:300-327`), or run the reference eval with `--overrides` setting `delete_predictions_afterwards=False` and the evaluation folder outside the reference (inference: override key path) | No track id or slot index; extend the workspace format, keeping an evil-compatible subset |
| `tracking_matching_results.parquet`, per-sequence parquets | MATCH/SWITCH/MISS per GT/hypothesis; per-sequence counts | Read from an existing eval run's `parquets/` folder (copied into the workspace) | No FP; hypothesis id is the track id, not the slot |
| evil `false_positives_analysis` JSON | Worst sequences/frames by FP count | Seed the workbench's "FP investigation" frame list from it | Frame-level only, no box-level info |
| `WorstCaseFramesVisualizer` | BEV + camera PNG for given frames | Reference implementation for Loomy frame and camera loading (`visualize_worst_case_frames.py:416-618`); call it read-only with an evaluation folder in the workspace | Static PNG; needs Loomy access and the NPZ files |
| Foxglove/Rerun writers, topic publishers | MCAP/RRD export of GT and prediction boxes, projections, signal plots | Optional export target: run the reference visualization pipeline with output artifacts redirected (`run.py:464`) | Heavy dependencies; no query-level data |
| Loomy Browser `inference_backends.py`, `callbacks_comparison.py` | Recipes to build torch/ONNX backends from a config name; tensor comparison | Copy the construction logic into the capture adapter (or import `create_torch_backend`) | Silent tolerant checkpoint loading (§7): the adapter must log missing/unexpected keys. Full model environment required |
| Visual Inspection Tool | Parquet browsing with a DSL filter | Export workbench predictions in the `BBox3DPredictionAndGroundtruthSaver` schema; open with the tool, run from the reference read-only | Flask-only; no model internals |
| `INTRO/scripts/visualize_temporal_ref_points.py` | Worked example of frame-delimited trace parsing | Template for the backend trace parser | Uses batch index via `sequence_name`; assumes all tags are on |

### Candidate findings (not yet in `11_findings.md`)

| Proposed ID | Type | Finding |
|---|---|---|
| F-51 | DOC | The introspection docstring says there is a per-process subfolder, but the code writes `process_<pid>_trace.h5` in the output directory (`INTRO/introspection_tracer.py:51` vs `:206`). |
| F-52 | DEBUG | The documented tag filter `+tracking,attention` silently drops the frame delimiter `frame_meta_data` (`introspection_tracer.py:344-349`; `SD/head.py:721`). |
| F-53 | DEBUG | Loomy Browser loads checkpoints with name and shape mismatch tolerance and no hard failure (`inference_backends.py:59-64`). A wrong checkpoint can look like a weak model. |
| F-54 | EVAL | The three matchers use different distance definitions: BEV 2D greedy in `DetectionMetric`, 3D motmetrics with a 2 m gate in `TrackingMetric`, and 3D similarity plus IoP to ignore regions in evil (§3.3). TP/FP labels are metric-specific. |
| F-55 | EVAL | No persisted artifact carries a per-detection TP/FP flag or a query slot index (§4). |

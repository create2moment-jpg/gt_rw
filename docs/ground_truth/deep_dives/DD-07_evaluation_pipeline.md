# DD-07 Evaluation pipeline (GT config)

Status: written 2026-11-29 from read-only static analysis of the reference project. Nothing was executed. **(inference)** = reasoned from code but not traced end to end. This file adds depth to `../12_evaluation_and_visualization_infra.md` (§2-§5 there) and does not repeat its tables. It corrects 12 where noted.

Aliases as in DD-01, plus:

| Alias | Path |
|---|---|
| `EVIL/` | `evil/src/evil/` |
| `PROTO/` | `EVIL/config/configs/prototypes/dynamic_objects/` |
| `CM/` | `MM/configs/combined_metrics/` |
| `XCM/` | `XE/combined_metrics/` |
| `MET/` | `SD/metrics/` |

---

## 0. Key results

1. **The in-process metrics decode top-256, evil decodes top-300 (DD07-C1, corrects 12 §3.1).**
   - `DetectionMetric` and `TrackingMetric` get their predictions from `head.decoder.get_filtered_boxes`. That decoder is the head's `InferenceBoxDecoder(max_num_detections=params.max_detections)` (`SD/head.py:208-213,322-324`; `SD/fusion_head.py:606-662`), and `max_detections = 256` (`TC/:454`).
   - The NPZ saver feeding evil re-decodes with the task `max_num_detections = 300` (`SD/task.py:732`; `SD/callbacks.py:199-207`; `GT/model.py:225`).
   - This is F-01 inside one evaluation run.
2. **The evaluate step runs `Stage.PREDICT` only** (`MM/evaluate.py:107-115`; `XT/training/runner.py:325-362`).
   - The **offline** evil YAML and the in-process metrics run on `Usage.TEST`, which holds manual labels only (DD-01 §3.1).
   - The **online** YAML is bound to `Stage.VALIDATE` (`TC/:270-273`). It runs only if validation runs. Validation is disabled in TRAIN (`GT/model.py:466-467`) and is not part of `evaluate.py`. So for default GT it is effectively dormant, except in LOCAL runs that re-enable validation (`../02_configuration_reference.md` §1.3).
3. **The subsets mean different things in evil and in torchmetrics (DD07-C2).**
   - In torchmetrics, `alliance` = identifier suffix `_auto` only, and `alliance_manual_labels` = `_manual` (`SD/task.py:1161-1179`).
   - In evil, `alliance` is a **prefix regex** list, so `dyo_ground_truth` matches `_manual` and `_auto` (`EVIL/components/datasets/subset_selectors/metadataSubsetSelector.py:91,154-155`; `PROTO/offline_ground_truth.yml:98-109`). This confirms the owner's pitfall cited in 12 §2.3.
4. **evil matching is class-agnostic (DD07-C3).** Relevance rules check only "already matched" and "ignore region" (`EVIL/components/preprocessing/preprocessors/extensions/matching_functions.py:126-155`). By the matcher's own docstring, a matched pair whose GT and PR fall into different identities is **excluded** from both identities (`EVIL/components/preprocessing/preprocessors/detectionMatcher.py:41-58`). A misclassified detection is then neither FP nor FN in evil's per-class AP/F1. In `DetectionMetric` the same detection is FP + FN (12 §3.1).
5. **The headline combined score covers mAP at ≤ 120 m only (DD07-C4).**
   - The offline `box3d_ground_truth.yml` gives impact 1.0 only to the mAP group. The F1, recall, precision, yaw, centre and size groups all have impact 0.0 (`CM/offline/box3d_ground_truth.yml:6-8,394-396,445-447,496-498,549-551,595-597,641-643`).
   - Inside mAP, only the 0-40, 40-80 and 80-120 m bins have impact 1.0; 120-300+ have 0.0 (e.g. `:17-49` vs `:57-85`).
   - The GT model covers x up to 192 m.
   - NaN KPIs (e.g. a class with no GT) are dropped from the reduction (`XCM/evaluation.py:420-426`).

---

## 1. Callback order and outputs

Callbacks exist only for TRAIN, QAT and EVALUATE_{TORCH,QNN,ONNX} (`SD/task.py:697-704`). In TRAIN they are inert because validation is off.

| # | Callback | Hook(s) | Reads | Writes | Evidence |
|---|---|---|---|---|---|
| 1 | `PerClassCombinedMetricCallback` | `on_validation_end`, `on_predict_end` | `parquets/per_sequence_detection_metrics.parquet`, `per_sequence_tracking_metrics.parquet` | `per_sequence_combined_metric.parquet`; formula in §5.3 | `SD/task.py:714-720`; `SD/callbacks.py:662-840` |
| 2 | `NumpyBevBox3DSaver` | per batch (`on_validation_batch_end`, `on_predict_batch_end`); wrap-up at epoch end | model output, `batch["multiviewbox3d_embd"]` (GT after ghost filter, F-26) | `*.npz` pred + `_gt.npz` per frame in a temp dir; `rank*.predictions.dataset` / `rank*.gt.dataset` manifests | `SD/task.py:721-740`; `SD/callbacks.py:186-375`; `MM/tasks/box3d/callbacks.py:218-316` |
| 3 | `EvilEvaluation` | `on_validation_end` (online YAML), `on_predict_end` (offline YAML), rank 0 | manifests, NPZ, CSV log (torch metrics) | `evaluation/<subset>/<identity>/<eval>/*.json`, plots, summary log, databricks rows | `SD/task.py:741-750`; `XC/callbacks/evil_evaluation.py:146-157` |
| 4 | `TaskCombinedMetrics` | after evil | evil JSON | `combined_metrics_results.json/html` (+ Databricks sync in evaluate steps with views enabled) | `SD/task.py:751-761` |
| 5 | `WorstCaseFramesVisualizationCallback` | `on_predict_end`, evaluate steps | `false_positives_analysis` JSON + NPZ + Loomy | PNG per worst frame | `SD/task.py:763-776`; `SD/callbacks.py:644-660` |
| 6 | `BBox3DPredictionAndGroundtruthSaver` | - | - | disabled for GT (`enabled=False`) | `TC/:304-309`; `SD/task.py:778-803` |
| 7 | `ImageWriterCallbackSparseDetection` | - | - | not added (focal heads off) | `SD/task.py:805-815` |

In-process metrics are not callbacks.
- In PREDICT they run in the inference module: `InferenceMetricContainer.update` per backend per step (`XT/inference/inference_module.py:97`).
- At predict-epoch end they are computed, logged to the console and the logger, then reset (`:104-118`).
- The registry stage `Stage.VALIDATE` (`SD/task.py:1257,1310`) applies to the training module; the inference module updates its metrics regardless **(inference: the `stages` group is not consulted in `InferenceMetricContainer`)**.
- Parquet storage is enabled only in evaluate steps (`SD/task.py:1322-1326`).

Ordering assumption (inference): Lightning runs `on_predict_epoch_end` (metric compute → parquets + CSV) before the callbacks' `on_predict_end`. Callbacks 1 and 3 depend on it.

---

## 2. Savers

### 2.1 `NumpyBevBox3DSaver` (prediction side)

| Parameter | GT value | Effect | Evidence |
|---|---|---|---|
| `objectness_threshold` | 5e-5 | keeps practically every decoded box | `TC/:282`; `MM/tasks/box3d/callbacks.py:277-278` |
| `max_num_detections` | **300** (task) | re-decode top-300 of 1152 slots when the output is a `SparseDetectionHeadOutput` (torch). An ONNX tuple output is used as given, i.e. **256** (F-01) | `SD/callbacks.py:197-214` |
| `reorder_topk` | False | score order | `SD/task.py:733` |
| `delete_predictions_afterwards` | True | NPZ in a `TemporaryDirectory`, removed later (12 §4) | `SD/task.py:730` |
| `store_gt_in_airbox` | True | GT is written as `_gt.npz`, so evil does not reload labels | `TC/:283` |
| `gt_key` | `multiviewbox3d_embd` | the **loader** `BevBox3dGTTuple` after the in-place ghost filter (F-26). Ignore boxes are saved with `is_ignore = ~box_mask` | `TC/:284`; `SD/callbacks.py:358` |
| `bev_layout` / `camera_data_ids` | None / () | no extra GT filter (`gt_filter_fn = None`) | `SD/task.py:738-739`; `SD/callbacks.py:165-166` |
| valid flag | frames with `VALID=False` labels are skipped for both GT and PR | | `MM/tasks/box3d/callbacks.py:245-258,278` |

- Background boxes (`labels == background_id`) are dropped.
- Subclasses are mapped to parents (no-op for GT); class → AIR class via `box3d_label_id_to_air_class_mapping`.
- Prediction `is_ignore = 0` (`SD/callbacks.py:288-305`).
- NPZ keys: 8 corners, class, confidence, is_ignore, velocity, acceleration, yaw rate, metadata, input identifier (`:300-329`). There is no track id and no slot index (12 §4).

The `input_identifier` is the label identifier `…:dyo_ground_truth_{manual|auto}` (DD-01 §4.3). evil's `metadata.dataset` comes from it, which is how the subsets select frames **(inference: exact parsing in `numpy_box3d` loader not traced)**.

### 2.2 Caps that bound recall

| Path | Candidates per frame | Evidence |
|---|---|---|
| memory | top-256 of 1152 by max sigmoid (F-32) | `SD/memory_manager.py:462-463` |
| DetectionMetric / TrackingMetric | top-**256** (head decoder) | §0.1 |
| evil (torch eval) | top-**300** | §2.1 |
| evil (ONNX eval) | top-256 (ONNX output) | F-01 |
| some publishers | 224 (`DEFAULT_MAX_NUM_DETECTIONS`) | `SD/fusion_head.py:66` (02 §2.1) |

GT per frame is capped at 250 by the loader (DD-01 §5.5). In frames with more than 256 objects in range, the in-process recall has a hard ceiling below 1, while the evil recall at 300 does not.

---

## 3. evil configs line by line

### 3.1 `PROTO/offline_ground_truth.yml` (Stage.PREDICT)

| Lines | Section | Content | Notes |
|---|---|---|---|
| 5-6 | header | `PATH_OUT: "evaluation"` | output root |
| 8-79 | IDENTITIES | PassengerCar (3 selectors), LargeVehicle (12), RidableVehicle (17), Pedestrian (2), Animal (10), `summary` (group `summary`, not defined in this file) | selectors are AIR class names and source labels. "Truck" is under LargeVehicle |
| 81-91 | filepath provider | `dataset_files`: `rank*.gt.dataset`, `rank*.predictions.dataset`, regex loading | written by the saver |
| 93-96 | loader | `numpy_box3d`, specialization `box_3d_embedding` | reads the NPZ |
| 98-109 | subset `alliance` | metadata (PR) datasets `ada_auto, release_multitask, release_multitask_auto, dyo_ground_truth`; **prefix regex** | includes `dyo_ground_truth_manual` and `_auto` |
| 110-118 | subset `alliance_manual_labels` | `release_multitask_manual, dyo_ground_truth_manual` | |
| 120-137 | matcher `MAIN` | `bounding_box_matcher` 3D: (1) `box_similarity`, centre criterion, `max_dist 10`, only distance weight 1, thresholds {0.95, 0.9, 0.8, 0.6} → 0.5/1/2/4 m (3D Euclidean, `EVIL/components/common/metrics/box_similarity.py:189-191`); (2) `iop_3d_yaw_rotated` at 0.1 against GT ignore regions, one-to-many | greedy by confidence (12 §2.2); class-agnostic (§0.4) |
| 141-148 | group `pre` | `determine_confidence_threshold`, `f1_score`, match thresholds [0.95, 0.9, 0.8] | threshold = argmax F1 over all unique confidences (`EVIL/components/evaluation/evaluations/bb/determineConfidenceThreshold.py:178-227`) |
| 155-161 | `working_point` | thresholds [0.95, 0.9, 0.8] at the F1 threshold (`identity: None`, `data_subset: None`) | YAML `None` is the **string** "None"; meant as "same identity and subset as evaluated" **(inference)** |
| 164-169 | `pr_curves_detailed` | `measure: distance`, thresholds [0.95, 0.9, 0.8, 0.6], bins [0, 40, 80, 120, 160, 200, 300] | per-bin AUC; KPI key `auc@<thr>@<bin_start>` |
| 171-174 | `pr_curves` | same thresholds, no bins | overall AP |
| 177-193 | `bb3d_match_evaluation` x3 | match 0.8 / 0.9 / 0.95, `max_depth 50`, F1 threshold, distance bins | yaw similarity, centre RMSE, size RMSE; limited to depth ≤ 50 m |
| 195-200 | (commented) | `performance_histogram` | off |
| 202-206 | `bb3d_mean_squared_error_evaluation` | match 0.8, ≥ 10 matches per bin, 10 m distance bins | |
| 209-214 | `attribute_confusion_matrix` | attribute `label`, values [Animal, LargeVehicle, PassengerCar, Pedestrian, RidableVehicle], thresholds [0.95, 0.9, 0.8], F1 threshold | the **only** evil output that shows class confusion (§0.4) |
| 217-227 | `false_positives_analysis` | match 0.8 (2 m), attribute label, 200 worst frames, worst-sequence threshold 0.6, sort by `worst_false_positives`, fixed confidence 0.6 | feeds the worst-case PNGs |
| 230-232 | `torch_metric_evaluation` | `metric_group_selector` `(?:[a-zA-Z]+)_sparse_detection_(?:motmetrics_tracking|nuscenes_detection)` | bridge, §3.3 |
| 234-241 | EVALUATION_RUNS | identities = the 5 labels; preprocessing MAIN; groups [pre, main]; **subsets: `alliance_manual_labels` only** | |
| 243-252 | VIEWS | json, plot, summary_logger (console + azure), databricks | no `data_writer`/pickle, so per-detection matches are lost (12 §2.4) |

### 3.2 `PROTO/online_ground_truth.yml` (Stage.VALIDATE)

The differences from the offline file (`diff`):
- the only subset is `alliance` (`:123-134`), used in the run (`:209-212`);
- thresholds {0.95, 0.9, 0.8}, no 0.6 (`:144,153`);
- `main` holds only `working_point` (`:170-174`), `pr_curves_detailed` over the same bins (`:178-181`), `pr_curves` (`:185-188`) and `torch_metric_evaluation` with `remove_suffix: "_epoch"` (`:190-193`);
- no bb3d, MSE, confusion or FP analysis; no databricks view (`:214-220`);
- commented occlusion filters per identity (`:17-22` etc.).

### 3.3 torch_metric bridge

- `TorchMetricEvaluation` reads the Lightning CSV log (`csv/` next to the summaries). It uses **only the last row** (`EVIL/components/evaluation/evaluations/torch_metric_evaluation.py:109-148`).
- It keeps the columns matching `^<selector>\.`, strips the prefix (`:158-168`), and splits `subset.identity.metric` by dots (`:196-214`).
- CSV logging is forced on for GT (`GT/model.py:390`).
- Consequence: the torch numbers in evil's JSON are the in-process metrics of the **same** predict run (top-256, BEV-2D greedy matching, torchmetrics subsets). They are not evil's numbers re-computed. If the CSV is not yet flushed when evil runs, the bridge logs an error and skips (`:137-146`) **(inference: flush timing)**.

### 3.4 Combined metrics (`CM/{offline,online}/box3d_ground_truth.yml`)

- Selected by `get_evil_config_dyo("ground_truth")`, which returns `box3d_ground_truth.yml` (`MM/configs/evaluate.py:148-150`). The combined YAML is "online" for TRAIN and "offline" otherwise (`TC/:274-281`).
- Offline tree: 7 groups under `alliance_manual_labels/all/` (lines in §0.5). Only mAP has impact 1.0.
- mAP per class uses `pr_curves_detailed.auc` at class-specific thresholds:

| Class | Threshold | Matching radius |
|---|---|---|
| PassengerCar | 0.9 | 1 m |
| LargeVehicle | 0.8 | 2 m |
| RidableVehicle | 0.9 | 1 m |
| Pedestrian | 0.95 | 0.5 m |
| Animal | 0.95 | 0.5 m |

  (7 KPIs each, grep of `auc@`.) LargeVehicle is written `0.80000000`, but keys are parsed with `float()`, so it still matches (`XCM/loading/task_metrics_loader.py:136-150,255,272-283`).
- Reduction: weighted average.
- Values are clipped to [0, 1] with a warning (`XCM/evaluation.py:437-443`).
- NaN KPIs are excluded (`:420-426`).
- The online tree has only mAP, F1, recall and precision on subset `alliance` (`CM/online/box3d_ground_truth.yml:7,395,447,499`).

---

## 4. Subsets and data selection end to end

| Consumer | Subset name | Frames it contains (GT) | Evidence |
|---|---|---|---|
| evil offline | `alliance_manual_labels` | identifier dataset prefix `dyo_ground_truth_manual` | YAML :110-118, :241 |
| evil offline/online | `alliance` | prefix `dyo_ground_truth`, i.e. manual + auto + no-task-info | YAML :98-109; selector :155 |
| DetectionMetric / TrackingMetric | `alliance_manual_labels` | suffix `_manual` | `SD/task.py:1170-1177` |
| same | `alliance` | suffix `_auto` **only** | same |
| same | `unknown_identifier` | no task info | same |
| evaluate data | all of the above | `Usage.TEST` = manual-only recordings (v14), full sequences, B = 8, round-robin, `drop_last` | DD-01 §3 |

The task info comes from the first interval of the recording (DD01-C3). In the evaluate step every recording passed the manual filter. A recording whose first interval is `auto` still appears as `_auto`: in torchmetrics' `alliance`, and in neither offline evil subset (DD07-C5, inference).

Multi-rank caveat (DD07-C6, inference):
- `DetectionMetric` and `TrackingMetric` encode subsets as integers from per-process dicts (`subset_to_id.setdefault(...)`, `MET/detection_metric.py:660`; the tracking metric uses the same pattern, `XE/metrics/tracking/tracking.py:543-548`).
- Frame tokens use Python `hash(str)`, which is salted per process (`MET/detection_metric.py:627-630`).
- `frame_token_to_sequence_hash` and `frame_token_to_timestamp_ns` are plain attributes, not synced states (`:495,503,696-697`).
- If torchmetrics gathers the list states across ranks, subset ids and sequence maps from different ranks can disagree.

---

## 5. In-process metric definitions

### 5.1 DetectionMetric (`MET/detection_metric.py`, `MET/detection_matcher.py`)

- **Inputs.**
  - Predictions: top-256 boxes with score ≥ 5e-5 (§0.1). There is no BEV filter (`fusion_bev_layout=None`, `SD/task.py:1365`).
  - GT: `multiviewbox3d_embd` after the ghost filter, `box_mask` True only (`MET/detection_metric.py:640-645`; `MET/access_functions.py:259-285`).
  - The label `VALID` flag is not checked in `update` (`:600-697`). Dummy-label frames would contribute predictions without GT **(inference: frequency small, ≤ 5 corrupt per loader)**.
  - Ignore regions are not passed (`include_ignore_regions=False`, because both filter flags are False: `TC/:104`; `SD/definitions.py:772-773`; `SD/task.py:1257-1262`). **Predictions on ignore regions count as FP.**
- **Range filter.** Radial `‖centre‖ < 192 m` for every class (`MET/detection_metric_utils.py:173-178`; `TC/:89-92`). The front corners of the BEV (radius up to 197.9 m) are partly cut.
- **Matching per class.** For each prediction in descending score order, take the nearest untaken GT by **BEV 2D** centre distance d. It is a TP if d < τ, otherwise an FP (`MET/detection_matcher.py:241-294,463`). τ ∈ {0.5, 1, 2, 4} m (nuScenes `detection_cvpr_2019`, `MET/detection_metric.py:771-779`).
- **Curves.**
  - TP_c and FP_c are cumulative counts in global score order.
  - P = TP_c / (TP_c + FP_c), R = TP_c / N_gt (`MET/detection_matcher.py:390-394`).
  - P is interpolated onto 101 recall points with `right = 0` (`:395-398`).
- **AP** (nuScenes `calc_ap`, `MET/detection_metric.py:311`; formula from the devkit, external **(inference)**):

  AP_τ = (1/|R'|) Σ_{r ∈ R', r > 0.1} max(P(r) − 0.1, 0) / (1 − 0.1)

  mAP_c = mean_τ AP_τ; `all.mAP` = mean over classes.
- **TP errors** at τ_tp = 2 m (`:316-320,779`). They are the cumulative mean of the error over TPs, evaluated on the confidence curve (`MET/detection_matcher.py:399-414`):

| Error | Definition |
|---|---|
| mATE | BEV L2 of centre (xy) |
| mASE | 1 − scale IoU |
| mAOE | yaw difference |
| mAVE | L2 of velocity |
| mAAE (accel) | L2 of acceleration |
| motion-state | GT state ≠ predicted state |
| lights | FN/FP errors per light |

  (`MET/detection_matcher.py:363-385`)
- **Outputs.**
  - Logged dict: `all.mAP`, `all.m<ERR>`, `<class>.AP`, `<class>.<ERR>`, `<class>.AP_per_distance_<τ>` (`MET/detection_metric.py:359-372`).
  - Parquets: per-sequence and `bin_stats` (5 m bins, working point 0.3), see 12 §3.1.

### 5.2 TrackingMetric (`XE/metrics/tracking/tracking.py`)

- **Inputs.** Top-256 predictions, active tracks only, score ≥ 0.3 (twice: access function and `min_score`). Predictions in ignore regions are removed (`SD/task.py:1297-1305`; `MET/access_functions.py:99-133`; `tracking.py:636-641`).
- **Matching.** Per class and video: `acc.update(gt_ids, pred_track_ids, D)` with D = 3D centre `cdist` and NaN for D > 2 m (`tracking.py:643-654`). motmetrics then keeps matches from the previous frame when still within the gate and solves the rest with min-cost assignment **(inference: motmetrics standard behaviour)**.
- **GT ids.** The GT ids are the loader's `per_sequence_track_id` (DD-01 §5.5) **(inference)**.
- **Skipped videos.** A video with mixed subset ids is skipped (`:543-549`).
- **Formulas** (CLEAR/ID metrics, motmetrics):

| Metric | Formula |
|---|---|
| MOTA | 1 − (FN + FP + IDSW) / N_gt |
| MOTP | mean matched distance |
| IDF1 | 2·IDTP / (2·IDTP + IDFP + IDFN) |
| HOTA_α | √(DetA_α · AssA_α) at the fixed gate. DetA_α = TP / (TP + FN + FP); AssA_α = mean over TPs of TPA / (TPA + FNA + FPA) |

  Custom aggregations for `deta_alpha`, `hota_alpha` and `motp` (`:144-162`). There is no AMOTA. Class aggregation averages rates and sums counts (12 §3.2).
- **Outputs.** `tracking_matching_results.parquet` holds only MATCH/SWITCH/MISS rows, no FP (12 §3.2).

### 5.3 Per-class combined metric (parquet only)

For each sequence and class (`SD/callbacks.py:748-840`):
- DetectionScore = mean( mean_τ AP_τ , mean_attr (1 − err_attr) )
- TrackingScore = mean(AssA_α, IDF1, MOTA)
- Combined = (0.67·DetectionScore + 0.33·TrackingScore) / 1.0

Errors in metres or radians are not bounded by 1, so `1 − err` can be negative. MOTA can be negative too. This score is not the headline combined metric (§3.4).

### 5.4 Matcher comparison (extends 12 §3.3, F-54)

| Aspect | DetectionMetric | TrackingMetric | evil offline |
|---|---|---|---|
| pool | top-256, score ≥ 5e-5 | top-256 active tracks, score ≥ 0.3 | top-300 (torch) / 256 (ONNX), score ≥ 5e-5 |
| distance | BEV 2D | 3D, gate 2 m | 3D, sim = 1 − d/10 |
| assignment | greedy, nearest untaken GT, per class | motmetrics, per class | greedy, best similarity, **class-agnostic**, then IoP ≥ 0.1 to ignore |
| misclassification | FP + FN | FP + FN (per class) | excluded from both identities |
| ignore regions | not used (FP) | predictions removed | absorbed (not FP) |
| ghost-filtered GT | absent → FP | absent → FP | absent → FP |
| subset | suffix map | suffix map | prefix regex |

---

## 6. Ignore-region handling across the pipeline

| Stage | Ignore source | Handling | Evidence |
|---|---|---|---|
| loader | JSON `ignore_regions` | class −1, `box_mask=False`, dims > 0; after regular boxes, under the 250 cap (DD01-C4) | DD-01 §5.5 |
| training loss | `DenseFusionGT.ignore_boxes` | predictions near ignore boxes excluded from negatives (tolerance 0.15 relative radius, 1 m transverse) | `../06_training_and_losses.md`; `SD/fusion_head_loss.py:192-193,257-258` |
| DetectionMetric | not passed | ignore boxes masked out of GT; predictions on them are FP | §5.1 |
| TrackingMetric | passed | predictions with centre inside are removed | `SD/task.py:1302` |
| NPZ / evil | `is_ignore = ~box_mask` in `_gt.npz` | IoP ≥ 0.1 absorbs unmatched predictions (one-to-many) | `SD/callbacks.py:358`; 12 §2.2 |
| 5v5r1l | boxes outside the radar FOV | become ignore boxes in every stage (DD01-C6) | DD-01 §6 |

The same prediction on an ignore region is an FP in DetectionMetric, invisible in TrackingMetric, and neutral in evil.

---

## 7. What each headline number means and how to reproduce it

| Number | Meaning | Data | Reproduce |
|---|---|---|---|
| `combined_metrics_results.json` combined value (offline) | weighted mean of per-class `pr_curves_detailed` AUC at the class threshold (§3.4), over the 0-40, 40-80 and 80-120 m bins only; NaN classes dropped | evil, `alliance_manual_labels`, TEST v14, top-300 | run evaluate (torch) with the checkpoint; or replay `evil preset dynamic_objects/offline_ground_truth` on retained NPZ (`delete_predictions_afterwards=False`, 12 §10) and then the combined-metrics engine with `CM/offline/box3d_ground_truth.yml` |
| evil `<subset>/<class>/working_point` F1, precision, recall | at the F1-optimal confidence per class and match threshold | evil | same JSON |
| evil `pr_curves` AP | AP at 0.5/1/2/4 m (3D), class-agnostic matching | evil | same |
| `bb3d_match_evaluation` yaw / centre / size | matched pairs with depth ≤ 50 m at the F1 threshold | evil | same |
| `…_nuscenes_detection.<subset>.all.mAP` (CSV, also in evil via the bridge) | nuScenes mAP, BEV-2D, top-256, ignore regions = FP, subset by suffix | in-process | CSV `csv/` last row; or instantiate `DetectionMetric` in an adapter (12 §10) |
| `…_motmetrics_tracking.<subset>.<class>.mota/idf1/hota_alpha` | CLEAR/ID metrics at 2 m 3D, score ≥ 0.3, active tracks | in-process | same, `TrackingMetric` |
| `per_sequence_combined_metric.parquet` | §5.3 | parquets | read the parquet |
| `false_positives_analysis` worst frames | FP count at 2 m and confidence 0.6 | evil | JSON |

For any comparison:
- fix the checkpoint, the dataset version (TEST v14) and the backend (torch 300 vs ONNX 256);
- note the world size (`drop_last`, C6);
- copy the evaluation folder before the temp NPZ is deleted.

---

## 8. Where numbers can mislead

1. **Different matchers (F-54, extended):** BEV vs 3D distance, per-class vs class-agnostic, different ignore handling (§5.4, §6). A single detection can be TP, FP or neutral depending on the tool.
2. **Top-K caps:** in-process 256 vs evil 300 vs ONNX 256 (§2.2). Torch-vs-ONNX evil differences include the cap, not only numerics (F-01).
3. **Subsets:**
   - torchmetrics `alliance` = auto only, while evil `alliance` = everything (§4);
   - the offline headline is manual-only;
   - the TEST split itself is manual-only, so `alliance` metrics in the evaluate step only contain recordings mislabelled `_auto` (C5).
4. **Misclassification hidden in evil** (§0.4): class confusion appears only in `attribute_confusion_matrix`. A model that swaps LargeVehicle ↔ PassengerCar loses recall in neither class's AP.
5. **Thresholds:** the F1 working point is re-optimised per class, match threshold and run. The F1/precision/recall numbers of two checkpoints are therefore taken at different confidences. The tracker uses fixed 0.35/0.25 and the metric 0.3; FP analysis uses 0.6; `bin_stats` uses 0.3.
6. **Range:** the headline covers ≤ 120 m (impact 0 beyond). DetectionMetric uses radial < 192 m. bb3d uses depth ≤ 50 m.
7. **Ghost filter at evaluation (F-26):** sign-bridge GT boxes are deleted, not ignored, so predictions on them are FPs in all tools.
8. **Dropped and dummy frames:** `drop_last=True` drops up to `B × workers − 1` tail frames per rank. Frames with invalid labels are skipped by the saver but not by DetectionMetric (§5.1).
9. **NaN exclusion and clipping** in the combined score (§3.4). An absent class (e.g. Animal in a manual set without animals) changes the denominator silently.
10. **Online YAML numbers rarely exist for GT** (§0.2). An "online" result from a LOCAL run uses the test dataset and LOCAL layouts (F-33).

---

## 9. Sanity checks for the workbench

| ID | Check | Expect |
|---|---|---|
| E1 | count decoded boxes per frame in the metric path vs NPZ | ≤ 256 vs ≤ 300 |
| E2 | frames with ≥ 256 GT in range; recall at K = 256 vs 300 on the same raw outputs | quantifies F-01 / C1 |
| E3 | identifier suffix histogram in the TEST run | all `_manual`; any `_auto` = C5 |
| E4 | re-run matching three ways (DetectionMetric `_match_boxes`, motmetrics, evil-style class-agnostic 3D) and diff TP/FP labels per detection | size of the F-54 disagreement |
| E5 | predictions overlapping GT ignore boxes: FP in DetectionMetric vs absorbed in evil | |
| E6 | evil matched pairs with GT class ≠ PR class | C3 magnitude |
| E7 | number of frames evaluated vs frames in the TEST recordings | `drop_last` loss |
| E8 | combined score with all range bins and all groups | headline vs full-range view |

---

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-01 (DD07-C1) | EVAL (corrects 12 §3.1) | DetectionMetric/TrackingMetric decode with the head decoder (top-**256**), while the NPZ saver/evil re-decode top-**300**; one evaluation run compares two candidate pools | `SD/head.py:208-213`; `SD/fusion_head.py:606-662`; `TC/:454`; `SD/callbacks.py:199-207`; `SD/task.py:732` | Confirmed (static) |
| F-129 (DD07-C2) | EVAL | Subset `alliance` means "auto only" in torchmetrics (suffix map) but "all dyo_ground_truth*" in evil (prefix regex) | `SD/task.py:1170-1177`; `metadataSubsetSelector.py:91,155`; `PROTO/offline_ground_truth.yml:98-109` | Confirmed |
| F-130 (DD07-C3) | EVAL | evil matching is class-agnostic; GT/PR pairs from different identities are excluded from both, so misclassifications are neither FP nor FN in per-class AP/F1 (DetectionMetric counts FP+FN) | `matching_functions.py:126-155`; `detectionMatcher.py:41-58` | Confirmed mechanism (identity filtering path not fully traced) |
| F-131 (DD07-C4) | EVAL/CFG | Headline offline combined metric = mAP only, range bins ≤ 120 m only; F1/precision/recall/yaw/centre/size groups have impact 0; NaN KPIs dropped | `CM/offline/box3d_ground_truth.yml:6-8,17-85,394-643`; `XCM/evaluation.py:420-443` | Confirmed |
| F-118 (DD07-C5) | EVAL | Evaluate uses TEST = manual-only recordings, but subset labels come from the first interval's task_info; recordings tagged `_auto` drop out of `alliance_manual_labels` (offline headline) | DD01-C3; `GT/data_filters.py:26-33`; `LD/multimodal_dataset.py:1541-1555` | Hypothesis (needs E3) |
| F-132 (DD07-C6) | BUG (latent, multi-GPU) | Metric subset ids and sequence/timestamp maps are per-process dicts and frame tokens use salted `hash()`; gathered states across ranks can mix subsets/sequences | `MET/detection_metric.py:495-503,627-630,660,696-697`; `tracking.py:543-548` | Hypothesis (DDP sync path not traced) |
| F-133 (DD07-C7) | EVAL | Evaluate step is PREDICT-only, so the online evil YAML / online combined YAML are effectively unused for GT (val disabled in TRAIN) | `MM/evaluate.py:107-115`; `TC/:270-281`; `GT/model.py:466-467` | Confirmed |
| F-134 (DD07-C8) | EVAL | `drop_last=True` (default) also applies to TEST/VALIDATION iteration; up to `batch × workers − 1` frames per rank are not evaluated | `LD/config/data_module.py:114`; `LD/data_module.py:306`; `XE/datasets/loomy/iterator.py:667-671` | Confirmed mechanism; count per rank inference |
| F-135 (DD07-C9) | EVAL (minor) | DetectionMetric does not check the label `VALID` flag; dummy-label frames add predictions without GT (saver skips them) | `MET/detection_metric.py:600-697` vs `MM/tasks/box3d/callbacks.py:245-258` | Hypothesis |
| F-54 (DD07-C10) | EVAL | Same prediction on an ignore region is FP (DetectionMetric), removed (TrackingMetric), absorbed (evil) | §6 | Confirmed |
| F-136 (DD07-C11) | EVAL (minor) | Per-class combined parquet uses `1 − error` with unbounded metre/radian errors and MOTA (can be negative) | `SD/callbacks.py:811-821` | Confirmed |
| F-136 (DD07-C12) | EVAL | torch_metric bridge takes only the last CSV row; it silently skips if the CSV is absent/unflushed | `torch_metric_evaluation.py:137-148` | Confirmed (flush timing inference) |

# Evaluation and metrics study: DYO ground-truth model (with 1v5r differences)

Status: written 2026-11-29 from read-only static reading of the reference project and the workspace documents. Nothing was executed or measured. **(inference)** = reasoned from code, not traced end to end. **(new)** = not yet in `../ground_truth/11_findings.md`.

Scope: every path that produces an evaluation number for the GT model `sparse_detection_temporal_ground_truth`, what each number means, where the tools disagree, and what a **label-quality** evaluation needs that the current stack does not provide. The 1v5r online model is covered where it differs.

Builds on (and does not repeat):
- `../ground_truth/deep_dives/DD-07_evaluation_pipeline.md` (callback order, evil configs line by line, matcher comparison)
- `../ground_truth/12_evaluation_and_visualization_infra.md` (persistence, reuse)
- `../ground_truth/deep_dives/DD-01_data_pipeline.md` (splits, label sources, caps)
- `../online_1v5r/12_export_quantisation_and_evaluation.md` (1v5r torch/ONNX/QNN evaluation)
- `../../scenario_study/01_levels_and_capabilities.md` (CAP-35..39, "required of GT labels") and `03_expectation_matrix.md`
- `briefs/sensor_state_evaluation_platform_prompt.md` and `../architecture/EVIDENCE_PLATFORM_DESIGN.md` §3-§4

Path aliases (as DD-07):

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `MET/` | `SD/metrics/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `CFG/` | `MM/configs/` |
| `CM/` | `MM/configs/combined_metrics/` |
| `XE/` | `xtorch_extensions/src/xtorch_extensions/` |
| `XCM/` | `XE/combined_metrics/` |
| `EVIL/` | `evil/src/evil/` |
| `EVC/` | `EVIL/config/configs/prototypes/dynamic_objects/` |
| `EVE/` | `EVIL/components/evaluation/evaluations/` |

---

## 0. Key results

1. **The GT model is evaluated like a detector, not like a label source.** Every number is a ranking metric (AP/AUC) or a threshold-optimised F1, on manual labels, with absolute centre-distance gates. Nothing states whether a label is *acceptable*: there are no per-attribute tolerances, no per-track consistency, no calibration, no confidence intervals and no paired regression test (§4).
2. **The headline number is narrow.** The offline combined metric is the plain mean of 12 KPIs: evil `pr_curves_detailed` AUC for 4 classes × 3 range bins (0-40, 40-80, 80-120 m), each at one class-specific gate (`CM/offline/box3d_ground_truth.yml:6-382`). Animal has impact 0 (`:317`, **new detail**). F1, recall, precision, yaw, centre and size have impact 0 (`:396-648`). Far range (120-192 m), box quality and tracking never move it (F-131).
3. **Four tools, four definitions of "TP".** DetectionMetric (BEV 2D, per class, greedy), TrackingMetric (3D, 2 m gate, motmetrics), evil (3D/10 m similarity, class-agnostic with identity exclusion, ignore absorption) and the per-class combined parquet. They use different candidate pools (256 / 256 / 300 / 256 ONNX; 1v5r torch 100), different ignore handling and different subset semantics (F-01, F-54, F-129, F-130). A detection can be TP, FP or neutral depending on the tool (§3).
4. **Two corrections to earlier notes (new).**
   - **TrackingMetric does run in the evaluate (PREDICT) step.** The inference module adds every task metric grouped by `inference_backends` and ignores `stages` (`MM/modules/training.py:734-751`; the training module uses `group=metric.stages`, `:401-414`). F-133's clause "no torch tracking metric in the GT evaluate step" is therefore probably wrong; DD-07 §1 already suspected this.
   - **Empty bins give AUC = 0, not NaN.** evil `recall()` returns 0 when the GT count is 0 and `auc()` returns 0.0 for empty curves (`EVIL/components/evaluation/utils.py:209-224,302-327`). "NaN KPIs are dropped" (DD-07 §3.4) therefore applies only to KPIs that are missing from the JSON, not to class/bin cells without GT. A class with no manual GT in 80-120 m pulls the headline down by 1/12 of its weight instead of being excluded (inference: no upstream skip in `prDetailedEvaluation.py:212-268`).
5. **Per-detection evidence is discarded** (F-55). No tool persists TP/FP/FN per detection with its matched GT, so no two models can be compared on identical objects, no confidence interval can be computed after the run, and no FP can be explained. The evidence platform `match` / `evaluation_record` tables (EVIDENCE_PLATFORM_DESIGN §3) are the fix; evil already has a `data_writer` evaluation (`EVE/dataWriter.py:82-83`) that the GT config does not use.
6. **evil already implements several missing metrics** that the GT config does not enable: confidence calibration (`EVE/bb/calibrateEvaluation.py:285`), attribute calibration (`EVE/bb/attributeCalibrateEvaluation.py:196`), risk-coverage / AURC (`EVE/bb/riskCoverageEvaluation.py:303`), per-track attribute consistency (`EVE/bb/trackAttributeConsistency.py:181`), attribute regression MAE/MSE (`EVE/bb/attributeRegressionEvaluation.py:290`) and MOTA (`EVE/mota.py:174`). A workspace clone of `offline_ground_truth.yml` can switch them on without touching the reference (inference: their 3D/BB3D compatibility is not verified; several docstrings mention 2D boxes).
7. **Proposed GT evaluation protocol v1** (§6): one versioned matcher, one candidate pool, fixed operating points (export threshold and fixed precision), label-acceptance rates per class × range bin against manual labels, confident FP/h, track-consistency metrics, calibration, completeness curves over sensor evidence, sequence-bootstrap confidence intervals and paired regression tests on identical populations.

---

## 1. Inventory of evaluation paths

### 1.1 Overview

```mermaid
flowchart LR
  M["GT model forward<br/>(torch / ONNX)"] --> HD["head.decoder<br/>top-256"]
  M --> SV["NumpyBevBox3DSaver<br/>re-decode top-300 (torch)<br/>graph top-256 (ONNX)"]
  HD --> DM["DetectionMetric<br/>nuScenes-style, BEV 2D"]
  HD --> TM["TrackingMetric<br/>motmetrics, 3D 2 m"]
  DM --> PQ["parquets: per-sequence,<br/>bin_stats"]
  TM --> PQ2["parquets: per-sequence,<br/>MATCH/SWITCH/MISS"]
  PQ --> PCC["per-class combined parquet"]
  PQ2 --> PCC
  DM --> CSV["Lightning CSV"]
  TM --> CSV
  SV --> EV["evil offline_ground_truth.yml"]
  CSV -. last row .-> EV
  EV --> JS["evaluation/&lt;subset&gt;/&lt;class&gt;/*.json"]
  JS --> CMB["TaskCombinedMetrics<br/>combined_metrics_results.json"]
  JS --> WCF["WorstCaseFrames PNG"]
```

### 1.2 Path-by-path table

| # | Path | When it runs for GT | Data / subsets | Candidate cap | Score thresholds | Matching rule | Metrics | Outputs, where |
|---|---|---|---|---|---|---|---|---|
| E1 | **DetectionMetric** (`MET/detection_metric.py`, `MET/detection_matcher.py`) | evaluate torch/ONNX (PREDICT, inference module); validation only in LOCAL | `Usage.TEST` v14 = manual-only recordings (DD-01 §3); subsets by identifier **suffix**: `_manual` → `alliance_manual_labels`, `_auto` → `alliance`, else `unknown_identifier` (`SD/task.py:1161-1179`) | top-256 (head decoder, `TC/:454`) | objectness ≥ 5e-5 (`TC/:282`) | per class; predictions in descending score take the nearest untaken GT by **BEV 2D** centre distance; TP if d < τ, τ ∈ {0.5, 1, 2, 4} m (`MET/detection_matcher.py:457-470`); radial range < 192 m for all classes (`TC/:89-92`; `MET/detection_metric_utils.py:173-178`); ignore regions **not** passed (`TC/:104`) | AP_τ (nuScenes `calc_ap`, min recall/precision 0.1, 101 points, `MET/detection_metric.py:311`), mAP = mean over τ and classes; TP errors at 2 m: ATE (BEV L2), ASE (1 − scale IoU), AOE, AVE, AAE, motion state, lights (`:316-320`) | console + logger dict; CSV; `parquets/per_sequence_detection_metrics.parquet`, `bin_stats.parquet` (5 m BEV bins, working point 0.3, `TC/:95-102`) under `<evaluation_folder>/<task>/parquets` (`SD/task.py:1322-1326`) |
| E2 | **TrackingMetric** (`XE/metrics/tracking/tracking.py`) | same as E1 (correction §0.4) | same subsets; a video with mixed subset ids is skipped (`tracking.py:543-549`) | top-256 active tracks | score ≥ 0.3 (access function and `min_score`, `TC/:106`) | per class and video: `acc.update(gt_ids, pred_ids, D)`, D = 3D centre `cdist`, NaN above 2 m (`tracking.py:648-654`); motmetrics keeps previous matches within the gate, solves the rest optimally (inference); predictions with centre in ignore regions removed | motchallenge set (MOTA, MOTP, IDF1, IDP, IDR, IDSW, FRAG, MT/PT/ML, …) + `num_detections`, `num_matches`, `hota_alpha`, `deta_alpha`, `assa_alpha` with custom aggregations (`tracking.py:144-162`); class aggregation averages rates, sums counts | CSV; `per_sequence_tracking_metrics.parquet`, `tracking_matching_results.parquet` (MATCH/SWITCH/MISS only, no FP rows), `per_track_attribute_errors.parquet`, `per_sequence_attribute_errors.parquet` |
| E3 | **Per-class combined parquet** (`SD/callbacks.py:662-840`) | after E1/E2 parquets, evaluate steps | per sequence × class | inherits E1/E2 | inherits | none (reads parquets) | DetectionScore = mean(mean_τ AP_τ, mean(1 − ATE, ASE, AOE, AVE, AAE)); TrackingScore = mean(AssA_α, IDF1, MOTA); Combined = 0.67·Det + 0.33·Trk (`SD/callbacks.py:67-75,776-790`) | `per_sequence_combined_metric.parquet` |
| E4 | **evil offline** `EVC/offline_ground_truth.yml` | `on_predict_end`, rank 0 | NPZ from E-saver; run subset **`alliance_manual_labels` only** (`:234-241`) = prefix `dyo_ground_truth_manual`, `release_multitask_manual` (`:110-118`) | torch: top-**300** re-decode (`GT/model.py:225`; `SD/callbacks.py:197-206`); ONNX: graph top-256 (F-01) | NPZ objectness ≥ 5e-5; working point = F1-optimal per class/gate; FP analysis 0.6 | `bounding_box_matcher` 3D: (1) `box_similarity` = 1 − min(d/10, 1), centre 3D distance only (`weight_size_score 0`, yaw 0), gates 0.95/0.9/0.8/0.6 = 0.5/1/2/4 m, greedy by confidence, **class-agnostic**, pairs across identities excluded from both (`detectionMatcher.py:38-58`); (2) `iop_3d_yaw_rotated` ≥ 0.1 to GT ignore regions, one-to-many (absorbs FPs) (`:120-137`) | `determine_confidence_threshold` (argmax F1); `working_point` P/R/F1; `pr_curves_detailed` AUC per distance bin [0, 40, 80, 120, 160, 200, 300] (3D radial `distance_center`, `EVIL/components/common/data/bb3d.py:168-170`); `pr_curves` overall AUC; `bb3d_match_evaluation` ×3 (yaw similarity, centre RMSE, size RMSE, depth ≤ 50 m); `bb3d_mean_squared_error_evaluation` (10 m bins, ≥ 10 matches); `attribute_confusion_matrix` on label; `false_positives_analysis`; `torch_metric_evaluation` bridge | `evaluation/<subset>/<identity>/<eval>/*.json`, plots, summary log (console/azure), databricks rows; per-detection matches **not** persisted |
| E5 | **evil online** `EVC/online_ground_truth.yml` | `on_validation_end` only; validation is off for GT TRAIN (`GT/model.py:466-467`) and absent from evaluate → **dormant** except LOCAL runs (F-133) | subset `alliance` = prefix `dyo_ground_truth` → manual + auto | as E4 | as E4 | as E4, gates 0.95/0.9/0.8 | working point, PR curves (binned + overall), torch bridge | as E4, no databricks |
| E6 | **Combined metrics** `CM/{offline,online}/box3d_ground_truth.yml` via `TaskCombinedMetrics` | after evil | offline: `alliance_manual_labels/all/…` | - | - | - | weighted-average tree; offline headline = mAP group only (impact 1), bins 0-120 m only, Animal impact 0; values clipped to [0, 1], missing KPIs dropped (`XCM/evaluation.py:420-443`) | `combined_metrics_results.json/html`, Databricks in evaluate steps |
| E7 | **torch_metric bridge** (`EVE/torch_metric_evaluation.py`) | inside E4/E5 | Lightning CSV, **last row only** (`:109-148`) | E1/E2 | E1/E2 | E1/E2 | re-exports E1/E2 numbers under evil keys | evil JSON; skipped with an error log if the CSV is missing (F-136) |
| E8 | **Worst-case / FP analysis** (`false_positives_analysis` + `SD/visualization/visualize_worst_case_frames.py`) | evaluate steps (`enable_worst_case_frames_visualization=True`, `SD/task.py:228`) | E4 subset | E4 | fixed confidence 0.6; worst-sequence threshold 0.6 | E4 at gate 0.8 (2 m) | per frame/sequence FP counts: `worst_false_positives`, `average_false_positives` (`EVE/bb/falsePositivesAnalysis.py:47-49,116-117`); 200 worst frames; top 10 per class rendered | JSON + `false_positives_analysis_visualization/*.png` (BEV + cameras; no track id, no slot, no missed GT) |
| E9 | **ONNX evaluation** (`EVALUATE_ONNX`) | evaluate step with ONNX backend | as E1/E4 | E1: 256; E4: **256** (tuple output used as given, `SD/callbacks.py:207-211`) | as E1/E4 | as E1/E4 | as E1/E4 | as E1/E4; torch-vs-ONNX differences include the cap (F-01), not only numerics |
| E10 | **QNN evaluation** | **none for GT** (GT clears overrides, no QNN path; `../online_1v5r/12…` §7) | - | - | - | - | - | - |

### 1.3 What each path is good for (GT view)

| Path | Useful for | Not useful for |
|---|---|---|
| E1 | per-class ranking quality on BEV, TP-error trends, per-sequence counts | label acceptance (errors are means over TPs at 2 m, not tolerance pass rates); ignore-region-aware FP |
| E2 | ID behaviour at 2 m | separating localisation from identity (F-137); FP tracks (no FP rows) |
| E3 | nothing reliable (unbounded `1 − err`, negative MOTA, F-136) | any decision |
| E4 | official KPIs; distance-binned PR; class confusion (only here); worst-FP frames | misclassification inside per-class AP (F-130); regression quality beyond 50 m |
| E6 | the number people quote | far range, box quality, tracking, FP rate |
| E8 | seeding FP inspection | FP/h, FP categories, persistence |

---

## 2. Metric definitions and their properties

### 2.1 Detection ranking metrics

| Metric | Definition (as implemented) | Rewards | Penalises | Sensitivity |
|---|---|---|---|---|
| **nuScenes AP_τ** (E1) | P(r) on 101 recall points with `right=0`; AP = mean over r > 0.1 of max(P − 0.1, 0)/0.9 (`MET/detection_matcher.py:390-398`; nuScenes `calc_ap`) | ranking TPs above FPs; low-recall precision is clipped away | FPs anywhere above the last TP; ignore-region predictions (FP, §2.4) | **cap**: AP cannot exceed the recall reachable in the top-256; **τ**: absolute metres, so far objects are judged at the same 0.5 m as near ones; BEV only, z ignored |
| **evil AUC** (E4) | area ∫ r dp over the raw PR curve, sorted by confidence, only where precision increases (`EVIL/components/evaluation/utils.py:302-327`); no min-recall/precision clipping, no interpolation | the same, but the low-precision tail counts fully | the same plus 3D z error (3D centre distance) | not numerically comparable to nuScenes AP even on identical matches; empty-GT bins give 0 (§0.4) |
| **binned AUC** (`pr_curves_detailed`) | per bin: GT by GT radial 3D distance; matched predictions follow their GT's bin; unmatched predictions by their own distance (`EVE/bb/prDetailedEvaluation.py:384-405`) | | FPs where they are, misses where the GT is | a TP whose prediction crosses a bin edge counts in the GT bin; bin 200-300 is structurally empty for GT (BEV x ≤ 192 m, F-170) |
| **working point P/R/F1** | at the confidence that maximises F1 over all unique confidences, per class, gate, subset, **re-optimised every run** (`EVE/bb/determineConfidenceThreshold.py:178-227`) | balanced P/R | | two checkpoints are compared at different thresholds; optimistic (threshold fitted on the test set itself); unrelated to the label export threshold |
| **mAP class mean** | unweighted mean over classes (E1); weighted average over classes with equal impact (E6) | rare classes count like PassengerCar | | Pedestrian/RidableVehicle at a 0.5-1 m gate with few manual samples dominate the variance |

### 2.2 Localisation and attribute errors

| Metric | Definition | Property |
|---|---|---|
| ATE/ASE/AOE/AVE/AAE (E1) | cumulative mean of the error over TPs at τ_tp = 2 m along the confidence curve, then nuScenes `calc_tp` (mean over the curve beyond min recall) (`MET/detection_matcher.py:399-414`) | an average over a curve, not over the exported set; gated at 2 m, so large errors are censored (they become FP+FN); no quantiles, no tolerance pass rate |
| `bb3d_match_evaluation` (E4) | yaw similarity, centre RMSE (3D and per axis), size RMSE for matched pairs at gate 0.8/0.9/0.95 and the F1 threshold, **depth ≤ 50 m** | regression quality is reported only near range; size does not influence matching (F-173) |
| `bb3d_mean_squared_error_evaluation` | dl/dw/dh/dz MSE per 10 m bin, ≥ 10 matches per bin | the only per-range size/z errors; MSE (no quantiles), gate 2 m censors outliers |
| Per-track attribute errors (E2 parquet) | velocity/attribute errors per GT track, distance/velocity bins optional | exists but is not aggregated into any KPI |

### 2.3 Class handling

| Tool | Misclassified detection (PassengerCar predicted as LargeVehicle) | Animal | Subclasses |
|---|---|---|---|
| E1/E2 | FP in LargeVehicle + FN in PassengerCar | not a model class | mapped to parents |
| E4 | matched class-agnostically; GT and PR in different identities → **excluded from both** (F-130). Visible only in `attribute_confusion_matrix` | identity exists, model cannot predict it → FN-only (F-168); impact 0 in the headline | RidableVehicle bundles WheelChair/Toy/Rider/BikeTrailer (F-168) |

So E4 per-class AP is blind to class swaps between matched classes, while E1 double-counts them. Neither reports "class accuracy on matched objects" as a KPI.

### 2.4 Ignore regions

| Tool | Prediction inside an ignore region | GT inside |
|---|---|---|
| E1 | **FP** | ignore boxes masked out of GT |
| E2 | removed before matching | masked |
| E4 | absorbed if IoP ≥ 0.1 and still unmatched (one-to-many) | `is_ignore = ~box_mask` |
| loader | ignore boxes share the 250-box cap and are dropped first when it is hit (F-98); unknown/UNLABELED classes become background, not ignore (F-121) | |

### 2.5 Tracking metrics (as implemented)

| Metric | Formula | Property for GT |
|---|---|---|
| MOTA | 1 − (FN + FP + IDSW) / N_gt | dominated by detection; can be negative; an ID switch costs the same as one FP |
| MOTP | mean matched distance (custom aggregation) | in metres, gated at 2 m |
| IDF1 | 2·IDTP / (2·IDTP + IDFP + IDFN) | the best existing proxy for "one ID per object" |
| HOTA_α, DetA_α, AssA_α | single gate (2 m) version: DetA = TP/(TP+FN+FP), AssA = mean over TPs of TPA/(TPA+FNA+FPA), HOTA = √(DetA·AssA) | **not** TrackEval HOTA (no average over localisation thresholds) (inference: motmetrics `hota_alpha`) |
| class aggregate | mean of per-class rates, sum of counts | macro average: Pedestrian counts as much as PassengerCar |
| gate | 2 m 3D | a vehicle coasting 3 frames at 0.467 s through a manoeuvre leaves the gate: FP + FN although the ID is right (F-137) |

Missing: AMOTA, ID switches per track-hour, fragmentation per track, track recall (share of lifetime covered), birth latency, FP-track lifetime, track-level class/size/yaw consistency.

### 2.6 Thresholds and caps in one place

| Quantity | Value | Where |
|---|---|---|
| decode cap (memory, metrics) | 256 | `TC/:454`; `SD/memory_manager.py:462-463` |
| NPZ cap GT torch / ONNX | 300 / 256 | `GT/model.py:225`; `SD/callbacks.py:197-211` |
| NPZ cap 1v5r torch / QNN | 100 / 256 | `TC/:285`; F-67 |
| GT label cap | 250 incl. ignore boxes | F-98 |
| objectness for metrics/NPZ | 5e-5 | `TC/:282` |
| tracking metric score | 0.3 | `TC/:106` |
| tracker birth / keep | 0.35 / 0.25, death on 5th miss | `TC/:421-423` |
| `bin_stats` working point | 0.3 | `TC/:95-102` |
| FP analysis | 0.6 | `EVC/offline_ground_truth.yml:222-227` |
| evil working point | F1-optimal per run (GT); precision × recall (1v5r) | `EVC/:141-161`; `EVC/offline_multimodal.yml:235-241` |
| match gates | 0.5/1/2/4 m everywhere, absolute | E1, E4 |
| range | E1 radial < 192 m; E4 bins to 300; headline ≤ 120 m; bb3d depth ≤ 50 m | §1.2 |

The label **export** threshold of the GT pipeline (the score above which a prediction becomes an auto-label) is not a parameter of any evaluation. Visualisation uses 0.35 (`TC/:266`). This is the operating point that matters for label quality and it is never evaluated directly.

---

## 3. Inconsistencies and pitfalls (cross-tool)

Each row: what differs, evidence, and the effect on conclusions. IDs EV-Pnn are local to this study.

| ID | Pitfall | Evidence | Impact on conclusions |
|---|---|---|---|
| EV-P01 | **Candidate pools differ inside one run**: E1/E2 top-256, E4 torch top-300, E4 ONNX top-256, 1v5r torch NPZ top-100 | F-01, F-67; `TC/:285,454`; `GT/model.py:225` | recall ceilings differ; torch-vs-ONNX evil gaps include the cap; dense scenes (> 256 objects) look worse in E1 than in E4 |
| EV-P02 | **Matching distance** BEV 2D (E1) vs 3D (E2, E4); absolute metres at every range | F-54, F-173, F-170 | z errors on ramps flip E4 matches but not E1; far-range objects judged by the 0.5 m gate; per-tool TP sets differ |
| EV-P03 | **Class handling** FP+FN (E1/E2) vs excluded (E4) | F-130 | E4 per-class AP/F1 cannot show class swaps; E1 shows them twice |
| EV-P04 | **Ignore handling** FP / removed / absorbed; ignore boxes lost above 250 labels | F-54, F-98, F-121 | far-range or occluded FPs count in E1 only; dense frames lose ignore protection in every tool |
| EV-P05 | **Subset names** `alliance` = auto-only (E1/E2) vs everything (E4/E5); label source from the first interval | F-129, F-118 | the same subset name means different frames; manual recordings tagged `_auto` drop out of the offline headline |
| EV-P06 | **Headline scope** mAP only, bins ≤ 120 m, 4 classes; F1/box quality impact 0 | F-131; `CM/offline/box3d_ground_truth.yml:317,396-648` | improvements at 120-192 m, in box quality or in tracking are invisible; a model can trade far range for near range and win |
| EV-P07 | **Empty bins = 0** in evil AUC; missing KPIs dropped in combined metrics | §0.4 (new); `XCM/evaluation.py:420-426` | sparse class × bin cells add noise or a hard 0; adding or removing an identity changes the denominator silently |
| EV-P08 | **Bins not aligned to the BEV** (200-300 empty; 160-200 mixes 160-192) | F-170 | near-edge performance hidden |
| EV-P09 | **Working point re-fitted on the test set** per class, gate and run; 1v5r uses P×R | DD-07 §8.5; `EVE/bb/determineConfidenceThreshold.py:178-227` | F1 is optimistic and not comparable across checkpoints or between GT and 1v5r; it is unrelated to the export threshold |
| EV-P10 | **Two AP definitions** (nuScenes clipped AP vs raw evil AUC) | §2.1 | "mAP" from E1 and E4 differ by construction even with the same matcher |
| EV-P11 | **Evaluation GT is not the raw GT**: the training ghost filter runs in place at eval; covers listed sequences only; match logic buggy | F-26, F-25 | predictions on deleted ghost boxes are FPs in all tools; eval GT quality depends on list coverage |
| EV-P12 | **Silent sample loss**: `drop_last=True` in eval; DetectionMetric ignores the label `VALID` flag; multi-rank subset ids and salted `hash()` | F-134, F-135, F-132 | frame counts differ between E1 and E4; dummy-label frames add FPs to E1; multi-GPU KPIs may mix subsets |
| EV-P13 | **Tracking gate** 2 m mixes localisation and identity; score 0.3 vs tracker 0.35/0.25 | F-137; `TC/:106,421-423` | IDF1/MOTA move with localisation quality; tracking KPIs are computed at a threshold the tracker never uses |
| EV-P14 | **No FP rows** in `tracking_matching_results.parquet`; no per-detection TP/FP anywhere | F-55; `XE/metrics/tracking/attribute_evaluation.py:269` | FP investigation must recompute matching; no paired comparison possible |
| EV-P15 | **Bridge takes the last CSV row**; skips silently if the CSV is absent | F-136 | torch KPIs in evil JSON can be missing without failing the run |
| EV-P16 | **Per-class combined parquet** uses unbounded `1 − error` and MOTA | F-136 | values can be negative; do not rank on it |
| EV-P17 | **Regression KPIs only near range** (bb3d depth ≤ 50 m) and censored at 2 m | `EVC/offline_ground_truth.yml:177-193` | far-range size/yaw quality, where autolabels are weakest, is not reported |
| EV-P18 | **No uncertainty on any number**; frames within a sequence are correlated; manual subset size unknown | - | small differences (e.g. 0.01 mAP) cannot be judged; per-class/per-bin cells may rest on tens of objects |
| EV-P19 | **Circularity of auto labels** (inference): VALIDATION uses manual + auto (DD-01 §3); auto labels are produced by an earlier GT-type pipeline, so agreement with them partly measures agreement with a previous model | DD-01 key result 3; `GT/data_filters.py:26-33` | E5/LOCAL numbers on `alliance` reward imitation of the previous labeller, including its ghosts (SC-04) |
| EV-P20 | **Train/test disjointness not verified**: TRAIN v13 includes 5% manual recordings, TEST v14 is manual-only; no check that the recording sets are disjoint | DD-01 §2 (`GT/definitions.py:119-125`) | if they overlap, manual-subset KPIs are optimistic (hypothesis) |
| EV-P21 | **Ignore of the label rate**: evaluation runs at the ~2.14 Hz labelled frames only | F-101 | 1v5r deployment-rate behaviour unmeasured; for GT, velocity/ID labels cannot be validated at the online rate |
| EV-P22 | **Torch metric in PREDICT**: earlier notes disagree (F-133 vs DD-07 §1); code says the inference module ignores `stages` | `MM/modules/training.py:734-751` (new) | settle before relying on "tracking KPIs absent" |

### 3.1 1v5r-specific differences

| Aspect | GT | 1v5r | Evidence |
|---|---|---|---|
| evil config | `offline_ground_truth.yml`, 1 subset, F1 threshold | `offline_multimodal.yml`, 17 subsets (alliance, manual, time of day, road type, country, weather), P×R threshold, driving-corridor preprocessing | `../online_1v5r/12…` §6.3 |
| bins | [0, 40, …, 300] | [0, 10, 30, 50, 70, 90, 110, 130, 150, 200] | same |
| NPZ cap | 300 / 256 | 100 torch / 256 QNN | F-67 |
| FOV sectors | none | `fc1` ±55.8°, `radar-only` complement; loader GT mask ±60° | F-73 |
| prediction FOV filter | n/a | torch only (`RadarDropoutInfo`); QNN/ONNX get none | F-68 |
| BEV filter | GT layout | off (`fusion_bev_layout=None`), radial 192 m only | F-154 |
| weather strata | none | `weather_dry` selects a road-condition value, probably empty | F-162 |
| condition strata | none (F-161) | weather/time/road, but no motion-state or corridor strata | F-161 |
| QNN | none | HTP eval, calibration on ≤ 4-frame-old states | F-106 |
| rate | ~2.14 Hz labelled frames | same; deployment ~15 Hz unmeasured | F-101 |
| track ids | compare by association | same; raw IDs shift with 1e-6 score differences | F-108 |

Like-for-like GT vs 1v5r comparison needs the same split, cap, evil config, coverage masking and matcher (`../online_1v5r/12…` §8).

---

## 4. What a ground-truth-quality evaluation needs and does not have

The GT model's job is to produce labels that train and validate the online model. The bar (scenario study `01` §3, CAP-35..39): GT error ≤ 1/3-1/5 of the strictest online tolerance, GT recall clearly above the online target, GT FPs well below the online FP budget, checked **per track and per sequence**, not only per frame.

| # | Need | Today | Gap | Capability / finding |
|---|---|---|---|---|
| N1 | **Label-acceptance metrics**: share of labels whose every attribute is within a tolerance T(class, range) of the manual label; quantiles of each error | mean TP errors gated at 2 m (E1); RMSE ≤ 50 m (E4) | no tolerance, no pass rate, no quantiles, no far range | CAP-35 |
| N2 | **Per-track consistency**: size CV per rigid track, class switches, yaw flips (≈ 180°), jerk, velocity vs position-derivative agreement | none (evil `track_attribute_consistency` exists, unused) | | CAP-37, SC-13, OPP-05 |
| N3 | **Completeness vs range, visibility, sensor evidence**: recall vs lidar points in GT box, cameras seeing it, occlusion, range to 192 m | 40 m bins, ≤ 120 m in the headline | no evidence-conditioned recall | CAP-36, SCN-08 |
| N4 | **Calibration**: reliability diagram, ECE per class/range/condition; precision at the export threshold | none (evil `calibrate` exists, unused) | | CAP-31, OPP-15 |
| N5 | **Uncertainty**: the model has no covariance output; disagreement-based uncertainty (TTA, ensembles, bidirectional pass) would need evaluating with NLL/NEES-type checks | none | | CAP-17, OPP-21, OPP-26 |
| N6 | **Temporal consistency of the label stream**: births at first evidence, no lingering, interpolated gaps flagged | none | | CAP-21/22/37, SCN-23 |
| N7 | **Statistics**: CIs on every number at the manual-label subset; minimum counts per cell; paired tests between models | none | | CAP-38 |
| N8 | **Cohorts** by sensor evidence and scene (density, ghost-list sequences, corridor, motion state, condition, ego yaw rate) | none for GT (F-161) | | SCN-08, SCN-01, brief §4-§9 |
| N9 | **FP/h and confident-FP metrics**, split by category (duplicate, misclassified, mislocalised 2-4 m, ghost > 10 m from any GT, persistent track) and by corridor | per-frame FP counts at 0.6 (E8) | no rate per hour, no categories, no persistence | CAP-32, SC-04, owner priority |
| N10 | **Regression testing on identical populations**: same frames, same GT, same matcher; per-object outcome diff | impossible: no per-detection records (F-55), working points refit per run | | brief §15 |
| N11 | **Evaluation without GT**: self-consistency, forward vs reversed pass agreement, torch vs ONNX agreement, sensor agreement (lidar points in predicted box; radar Doppler vs box velocity for `_5v5r1l`/1v5r) | none | needed for the 95% auto-labelled data where no manual label exists | CAP-38, SCN-23, EVIDENCE §2 |
| N12 | **Criticality zones**: recall in ego corridor and adjacent lanes within stopping distance | none for GT | | CAP-33 |
| N13 | **Capacity diagnostics**: frames where the top-K saturates (256th score > 0.3), frames with > 250 labels | none | | F-01, F-98, SCN-10 |
| N14 | **Label-source hygiene**: E3-type check of identifier suffixes, train/test disjointness, ghost-filter coverage of eval | none | | F-118, F-26, EV-P20 |

### 4.1 Proposed tolerances for N1 (starting values, to be agreed)

Derived from `01` §3 CAP-35 ("for L2 consumers" and "for L2+") with the 3:1-5:1 margin. They are starting values, not requirements.

| Attribute | Near (< 40 m) | Mid (40-80 m) | Far (80-192 m) | Notes |
|---|---|---|---|---|
| centre, longitudinal | 0.20 m | 0.30 m | max(0.3 m, 0.5% r) | split along/across ego ray |
| centre, lateral | 0.15 m | 0.20 m | 0.30 m | lane assignment drives this |
| z | 0.20 m | 0.25 m | 0.30 m | ramps (SC-14) |
| length | max(0.2 m, 5% l) | same | max(0.3 m, 7% l) | large vehicles (SC-13) |
| width / height | 0.15 m | 0.15 m | 0.20 m | |
| yaw (vehicles moving or > 4 m long) | 3° | 3° | 5° | flips (> 150°) reported separately |
| velocity (vector) | 0.3 m/s | 0.4 m/s | 0.6 m/s | radial / tangential split |
| class (parent) | exact | exact | exact | |

A label "passes" if all applicable attributes pass. Tighter L2+ values (`01` CAP-35: ±0.1-0.15 m) are a second tolerance set T2 reported side by side.

---

## 5. Ranked recommendations

Effort: S = config or a script on existing outputs (≤ 2 days), M = workspace code (≤ 2 weeks), L = protocol plus model-machine work. Value = expected value for GT label quality decisions. Platform = how the evidence platform (query & cohorts, `ext/evidence.py`) and the studies engine (`studies/`) implement it.

| Rank | ID | Recommendation | Type | Effort | Value for GT | Platform implementation | Links |
|---|---|---|---|---|---|---|---|
| 1 | **EV-R01** | **Persist per-detection evaluation records with one canonical, versioned matcher.** Write `prediction`, `match` (match_config_id, strategy, gate, cost, status) and `evaluation_record` rows for every run; derive all KPIs from them | new protocol | M | **Very high**: prerequisite for CIs, regression tests, FP forensics, cohorts | `evidence materialize` from capture bundles; matcher in `evidence/` reproducing E1 rules exactly (import `_match_boxes` read-only as reference, 12 §10) plus the v1 matcher; workspace evil clone with `data_writer` + `pickle` for E4 parity | F-55, F-54, OPP-03, brief §6/§15 |
| 2 | **EV-R02** | **Measurement hygiene quick fixes**: one cap for every tool (K = 300 or full 1152 for diagnostics); `drop_last=False` (or report frame counts); check `VALID`; one subset map by per-frame label source; evaluate on raw GT with the ghost filter as a cohort; check train/test disjointness | quick fix | S | High: removes silent biases | studies: "frame count E1 vs E4", "identifier suffix histogram" (DD-07 E3), "K saturation", "overlap TRAIN/TEST recordings" | F-01, F-67, F-134, F-135, F-129, F-118, F-26, F-25, EV-P20 |
| 3 | **EV-R03** | **Label-acceptance metrics** (§4.1) on `alliance_manual_labels`: pass rate per class × range bin at the export threshold, error quantiles p50/p90/p95 per attribute, along/across-ray split, yaw-flip rate | new metric | M | **Very high**: the direct answer to "is this good enough as GT" | `cohort-eval` extension: tolerance table as a versioned config; study template "pass rate of attr X by bin of Y" | CAP-35, SC-02, SC-13, SCN-04 |
| 4 | **EV-R04** | **Statistics on every number**: sequence-level cluster bootstrap (B = 1000) 95% CIs; Wilson intervals for counts; minimum 30 GT per cell else "insufficient"; paired bootstrap and McNemar for model diffs; Holm/BH across cohorts | new protocol | S-M | High: stops decisions on noise | `cohort-eval` already plans Wilson CIs; add bootstrap by `sequence_id` in `evidence/`; study "minimum detectable difference per cell" | CAP-38, brief §12 |
| 5 | **EV-R05** | **Confident FP/h and FP forensics**: FP per hour at the export threshold and at fixed precision, by category (duplicate, misclass, mislocalised, ghost, persistent), in/out of the ego corridor, plus ghost-list sequences as a cohort | new metric | M | High (owner priority; ghost mode evidenced in SC-04) | `fp_forensics` table; hours = Σ frame_interval_s from `frame_state`; representative-case queries with deep links | CAP-32, SC-04, SC-05, OPP-20, SCN-23 |
| 6 | **EV-R06** | **Fix the headline scope**: report all bins to 192 m with edges [0, 20, 40, 60, 80, 100, 120, 150, 192]; F1/P/R at a **fixed** threshold; box quality and tracking groups with non-zero impact or as a separate "label quality index"; class-aware AP | quick fix (workspace clone of combined YAML) | S | High: far range and box quality become visible | combined-metrics engine run on a workspace YAML; study "headline vs full-range view" (DD-07 E8) | F-131, F-170, EV-P07, EV-P09 |
| 7 | **EV-R07** | **Class-aware primary matching + matched-class accuracy KPI**: primary = per class (FP+FN), secondary = class-agnostic for localisation and confusion; report confusion rate on matched pairs per range | new metric | S | Medium-high: label class errors propagate into 1v5r training | two `match_config_id`s; study "E1 vs E4 TP disagreement per detection" (DD-07 E4/E6) | F-130, F-168, CAP-01 |
| 8 | **EV-R08** | **Unified ignore policy and label-cap diagnostics**: prediction centre in ignore or IoP ≥ 0.1 → neutral, for every KPI; count frames with > 250 labels and with lost ignore boxes | quick fix + diagnostics | S | Medium-high: far/occluded FP numbers become consistent | `object_state.is_ignore`; study "FP inside vs outside ignore windows > 100 m" | F-54, F-98, F-121, OPP-19, SCN-10 |
| 9 | **EV-R09** | **Track-level metrics decoupled from localisation**: IDF1/HOTA with a range-relative gate, IDSW per 100 track-minutes, fragmentation, track recall, birth latency, FP-track lifetime p95; per-track size CV, class-switch and yaw-flip counts (also GT-free) | new metric | M | High for CAP-37 and for OPP-05 smoothing decisions | `track_state` + `evaluation_record.association`; evil `track_attribute_consistency` in the workspace clone; study templates per class | F-137, F-32, F-108, CAP-19..22, CAP-37, OPP-04, OPP-05 |
| 10 | **EV-R10** | **Cohort stratification by sensor evidence and scene**: lidar points in GT box, cameras seeing it, occlusion, density, motion state, corridor, condition metadata, ego yaw rate | new protocol | M | High: explains where labels fail | `object_state` columns already designed (`lidar_points_in_gt_box`, `cams_visible`, `speed_m_s`, …); saved cohorts as logical datasets | SCN-08, SCN-01, F-161, F-162, brief §4-§9 |
| 11 | EV-R11 | **Calibration**: reliability diagram, ECE and Brier per class × range; precision at the export threshold with CI; enable evil `calibrate` and `risk_coverage` in the clone | new metric | S-M | Medium-high: label filtering by score is only safe if calibrated | study "ECE by class/range"; `cohort-eval` precision at threshold | CAP-31, OPP-15, OPP-26 |
| 12 | EV-R12 | **Regression testing on identical populations**: frozen evaluation population (frame ids + GT version hash); per-GT-object outcome diff (gained/lost TP), per-prediction FP diff; gate a new checkpoint on non-regression in every critical cohort | new protocol | M | High once EV-R01 exists | brief §15 comparison; study "regression FPs between two models" | CAP-38, OPP-03 |
| 13 | EV-R13 | **Evaluation without GT** for the 95% auto-labelled data: forward vs reversed pass agreement, TTA/checkpoint agreement, torch vs ONNX agreement, temporal self-consistency, lidar-support and (for `_5v5r1l`/1v5r) Doppler consistency per label | new metric | M-L | High: the only quality signal where no manual label exists | GT-free studies (EVIDENCE §2); `object_state.lidar_points_in_gt_box`, `doppler_consistency` applied to predictions | CAP-38, SCN-23, OPP-21, SC-04 |
| 14 | EV-R14 | **Criticality-zone recall**: ego corridor (|y| ≤ 1.75 m ahead) and adjacent lanes within stopping-distance bins, per class, with CIs | new metric | S (after EV-R10) | Medium-high for L2/L2+ GT claims | cohort predicates on `object_state` | CAP-33, SCN-11 |
| 15 | EV-R15 | **Deployment-rate evaluation (1v5r)**: FP/h, IDSW/h, birth latency, ECE at 15 / 7.5 / 2 Hz | new protocol | L | n/a for GT labels directly; high for 1v5r | `frame_state.sampling_frequency_hz` cohorts | F-101, SCN-14, CAP-29 |
| 16 | EV-R16 | **1v5r config fixes**: `weather_dry` selector, one FOV constant, FOV filter on QNN path, BEV filter, cap 100 → 256 | quick fix | S | n/a for GT; medium for 1v5r comparability | studies "frames per evil subset", "FPs outside BEV" | F-162, F-73, F-68, F-154, F-67, OPP-27 |

**Order of work.** EV-R02 and EV-R06 first (days, no new code), then EV-R01 (the substrate), then EV-R03/R04/R05 on top of it, then EV-R09/R10/R11, then EV-R12/R13.

---

## 6. GT evaluation protocol v1

### 6.1 Principles

1. One candidate pool, one matcher version, one ignore policy, one population definition per report. Everything else is a named secondary view.
2. Fixed operating points chosen **before** looking at the test set.
3. Every number carries a count and a 95% CI; cells with < 30 GT objects are reported as insufficient.
4. All KPIs derive from persisted `evaluation_record` rows (brief §15 "one source of truth").

### 6.2 Populations and subsets

| ID | Population | Definition | Use |
|---|---|---|---|
| POP-M | manual test | `Usage.TEST` v14, all frames (no `drop_last` loss), label source checked per frame (E3), raw GT (ghost filter **not** applied), recordings disjoint from TRAIN (verified) | primary for all GT-referenced KPIs |
| POP-M-G | manual test, ghost-list sequences | sequences in `sign_bridge_ghosts_in_training.json` | ghost FP cohort (SC-04) |
| POP-A | auto-labelled validation | VALIDATION v14 auto recordings | GT-free metrics only (EV-R13); never as reference |
| POP-D | dense frames | frames with > 200 GT in range or K-saturated | capacity cohort |

Frozen as a saved cohort with a manifest (dataset version, frame id list hash, GT version, extractor version).

### 6.3 Candidate pool and matching

| Item | v1 setting | Reason |
|---|---|---|
| pool | top-300 decoded, objectness ≥ 5e-5; record per frame whether the 300th score > 0.3 | removes EV-P01; flags saturation |
| range | GT and predictions inside the BEV layout (x ∈ [−96, 192], y ∈ ±48) | aligns with the model |
| primary matcher M1 | per class; BEV centre distance; gate τ(r) = max(τ₀, k·r) with τ₀ = 0.5 m (Pedestrian, RidableVehicle), 1.0 m (PassengerCar), 2.0 m (LargeVehicle) and k = 1% (Pedestrian) / 2% (vehicles); globally optimal assignment per frame (Hungarian on distance, score as tie-break) | class swaps count; far range judged fairly; no greedy artefacts |
| secondary M2 | class-agnostic, same gate | localisation, class confusion |
| reference M0 | E1 rules exactly (BEV, greedy, 0.5/1/2/4 m) | continuity with historical numbers |
| ignore | unmatched prediction with centre in an ignore box or IoP ≥ 0.1 → neutral; GT in ignore not counted | removes EV-P04 |
| tracking association | GT track id vs prediction track id over M1 matches; gate as M1 | localisation and identity separated (F-137) |

### 6.4 Operating points

| ID | Definition |
|---|---|
| OP-X | the GT export threshold (to be fixed by the owner; 0.35 until then, `TC/:421`) |
| OP-P95 / OP-P98 | per-class score at which precision ≥ 0.95 / 0.98 on a **calibration** split (VALIDATION manual), then frozen and applied to POP-M |
| curve | AP (nuScenes definition) per class and range bin, M0 and M1 |

### 6.5 Metric set

| Group | Metric | Definition | Breakdown |
|---|---|---|---|
| Detection | AP | nuScenes `calc_ap` on M1 (and M0) | class × range bin [0, 20, 40, 60, 80, 100, 120, 150, 192] |
| Detection | recall, precision @ OP-X, OP-P98 | Wilson CI | class × range × cohort |
| Acceptance | LAR (label acceptance rate) | share of POP-M GT objects with an M1 match at OP-X whose attributes all pass T (§4.1); report also with T2 | class × range |
| Acceptance | label precision | share of predictions ≥ OP-X matched to a GT and passing T | class × range |
| Acceptance | error quantiles | p50/p90/p95 of Δlong, Δlat (ego ray), Δz, Δl, Δw, Δh, Δyaw (mod π) and yaw-flip rate, Δv (radial/tangential) | class × range |
| Class | matched-class accuracy | on M2 matches, share with correct parent class; confusion matrix | range |
| FP | confident FP/h | FPs ≥ OP-X per hour of labelled frames (Σ frame interval); by category: duplicate (< 2 m from a TP of the same GT), misclass (M2 match, wrong class), mislocalised (2 m < d ≤ 4 m), ghost (no GT within 10 m), persistent (FP track ≥ 3 frames) | corridor in/out, range, ghost-list cohort |
| Completeness | recall curves | recall @ OP-X vs lidar points in GT box (0, 1-4, 5-19, 20+), number of cameras seeing it, occlusion, range | class |
| Zones | critical recall | recall @ OP-X in the ego corridor and adjacent lanes by stopping-distance bin | class |
| Tracking | IDF1, HOTA (multi-threshold where available), MOTA | on M1 association | class |
| Tracking | IDSW per 100 track-minutes, fragmentation per track, track recall (≥ 80% of lifetime), birth latency (s from first GT frame), FP-track lifetime p95 | from `track_state` / `evaluation_record` | class × range at birth |
| Consistency (GT-free too) | size CV per rigid track, class switches per track, yaw flips per track, jerk p95, |v − dp/dt| p95 | predictions only | class |
| Calibration | ECE (15 bins), Brier, reliability diagram | on M1, all predictions | class × range |
| Capacity | K-saturated frames, frames > 250 labels | counts | - |
| GT-free agreement | forward vs reversed, torch vs ONNX, TTA agreement rates; lidar support per label | on POP-A and POP-M | class × range |

### 6.6 Statistics

- **CIs:** cluster bootstrap over sequences, B = 1000, percentile 95%. Counts: Wilson.
- **Paired comparison of models A/B:** the same POP and matcher. Per GT object: McNemar on detected @ OP-X. Per KPI: paired bootstrap of Δ.
- **Decision rule:**
  - **Regression:** the CI of Δ excludes 0 and |Δ| exceeds a practical threshold. Starting values: 0.01 for recall/LAR, 10% relative for FP/h.
  - **Multiple cohorts:** apply Holm (gates) or Benjamini-Hochberg (exploration).
- **Power note:** report the minimum detectable difference per cell, so that "no change" is not read as "no effect".

### 6.7 Reporting template

```text
GT EVALUATION REPORT  protocol v1.0
Model: <checkpoint hash>   Config: <composed config hash>   Backend: torch|onnx
Population: POP-M <cohort id>  frames evaluated/expected: N/N  sequences: S  hours: H
GT version: <hash>  ghost filter at eval: off   label-source check: pass|fail
Pool: top-300 (saturated frames: n)   Matcher: M1 v1.0 (M0, M2 secondary)   Evaluator: <version>
Operating points: OP-X=<s>  OP-P98 per class=<...> (fitted on <split>)

1. Gates (pass/fail with CI)
   LAR(T) PassengerCar 0-80 m >= <target>  ...  crit-zone recall >= ...  confident FP/h <= ...
2. Detection        AP / recall / precision per class x range bin        [value, CI, n]
3. Acceptance       LAR(T), LAR(T2), label precision; error quantiles    [p50/p90/p95, n]
4. Class            matched-class accuracy, confusion matrix
5. FP               FP/h by category x corridor; top cases (deep links)
6. Completeness     recall vs lidar points / cameras / occlusion / range
7. Tracking         IDF1, HOTA, IDSW/100 track-min, fragmentation, birth latency
8. Consistency      size CV, class switches, yaw flips, jerk (GT and GT-free)
9. Calibration      ECE, Brier, reliability per class x range
10. Regression vs <baseline>: per-KPI delta [CI], McNemar p, gained/lost objects
11. Caveats         open findings affecting this report (F-ids), insufficient cells
```

### 6.8 Implementation path on the workbench

| Step | Component | Notes |
|---|---|---|
| 1 | capture adapter writes predictions (all slots, scores, track ids) + GT + ignore boxes per frame (schema 1.1/1.2 bundles) | no reference change (12 §10) |
| 2 | `evidence materialize` → `object_state`, `track_state`, `frame_state`, `prediction` | units in column names; continuous values |
| 3 | matcher M0/M1/M2 → `match`, `evaluation_record`, `fp_forensics` | versioned `match_config_id`; M0 validated against E1 numbers on one run (parity test) |
| 4 | `cohort-eval` + bootstrap; tolerance config `config/eval/tolerances_v1.toml` | tolerance table is data, not code |
| 5 | studies: parametrised templates "KPI X by bin of Y for class C" and the sanity checks DD-07 E1-E8 | hundreds of studies by data |
| 6 | parity run: workspace clone of `offline_ground_truth.yml` (with `data_writer`, `calibrate`, `track_attribute_consistency`) on retained NPZ | cross-check against official numbers |

---

## 7. Open checks before trusting any comparison

| Check | Settles | How |
|---|---|---|
| Identifier suffix histogram on TEST (DD-07 E3) | EV-P05, F-118 | count `_manual`/`_auto` per frame in one evaluate run |
| Tracking metric presence in PREDICT logs | EV-P22, F-133 | grep the CSV for `_motmetrics_tracking` keys |
| TRAIN/TEST recording overlap | EV-P20 | compare recording ids of TRAIN v13 manual and TEST v14 |
| Empty-bin AUC value | EV-P07 | read one evil JSON for a class with no GT in a bin |
| K-saturation frequency | EV-P01 | frames where the 256th/300th score > 0.3 |
| Frames lost to `drop_last` and VALID | EV-P12 | E1 vs E4 frame counts |
| Manual GT objects per class × bin | EV-P18 | counts from `object_state`; decides which cells are reportable |
| Ghost-filter coverage of TEST | EV-P11 | intersection of the ghost list with TEST sequences |

## Candidate findings (not registered)

| ID | Category | Finding | Evidence | Status |
|---|---|---|---|---|
| EV-C1 (→ F-177) | EVAL (corrects F-133) | The multimodal inference module builds metrics grouped by `inference_backends` and ignores `stages`, so TrackingMetric (registered for `Stage.VALIDATE`) also runs in the PREDICT evaluate step | `MM/modules/training.py:734-751` vs `:401-414`; `SD/task.py:1295-1320` | Confirmed by reading; runtime log not inspected |
| EV-C2 (→ F-178) | EVAL (refines F-131) | evil `recall()` returns 0 for zero GT and `auc()` 0.0 for empty curves, so empty class × bin cells enter the combined metric as 0, not as NaN (only missing KPIs are dropped) | `EVIL/components/evaluation/utils.py:209-224,302-327`; `EVE/bb/prDetailedEvaluation.py:212-268` | Hypothesis (code read; JSON not inspected) |
| EV-C3 (→ F-179) | EVAL (refines F-131/F-168) | Animal has impact 0 in the offline mAP and F1 groups, so the headline is the mean of 12 KPIs (4 classes × 3 bins) | `CM/offline/box3d_ground_truth.yml:317,437` | Confirmed |
| EV-C4 (→ F-180) | EVAL | evil AUC is the raw area under the PR curve (no min-recall/precision clipping, no interpolation), whereas DetectionMetric uses nuScenes `calc_ap`; "mAP" values from the two tools are not comparable even with identical matches | `EVIL/components/evaluation/utils.py:302-327`; `MET/detection_metric.py:40,311` | Confirmed |
| EV-C5 (→ F-181) | EVAL | In `pr_curves_detailed`, TPs are binned by the GT's 3D radial distance, unmatched predictions by their own; GT and prediction near a bin edge split between bins | `EVE/bb/prDetailedEvaluation.py:384-405`; `EVIL/components/common/data/bb3d.py:168-170` | Confirmed |
| EV-C6 (→ F-182) | EVAL/OPP | evil registers calibration, attribute calibration, risk-coverage, track attribute consistency, attribute regression, MOTA and data_writer evaluations that the GT configs never enable | `EVE/bb/calibrateEvaluation.py:285`; `EVE/bb/attributeCalibrateEvaluation.py:196`; `EVE/bb/riskCoverageEvaluation.py:303`; `EVE/bb/trackAttributeConsistency.py:181`; `EVE/bb/attributeRegressionEvaluation.py:290`; `EVE/mota.py:174`; `EVE/dataWriter.py:82`; `EVC/offline_ground_truth.yml:139-232` | Confirmed (3D applicability not verified) |
| EV-C7 (→ F-183) | EVAL | No evaluation uses the GT export (auto-label acceptance) threshold; all P/R/F1 are at a per-run F1-optimal threshold fitted on the test set | `EVC/offline_ground_truth.yml:141-161`; `EVE/bb/determineConfidenceThreshold.py:178-227` | Confirmed |
| EV-C8 (→ F-184) | EVAL/DATA | TRAIN v13 includes manual recordings and TEST v14 is manual-only; no code or doc verifies that the recording sets are disjoint | `GT/definitions.py:119-125`; `GT/data_filters.py:26-33` | Hypothesis (needs a recording-id comparison) |

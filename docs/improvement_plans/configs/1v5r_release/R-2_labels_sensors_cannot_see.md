# R-2 Sensor-visibility of labels: measure, then ignore instead of train

Status and result: [README.md](README.md) of this folder. Class: label quality + evaluation; S to measure, M to fix; certainty: medium-high.

## Plan
- **Mechanism:** a label with no radar point, outside or hidden in FC1, is a positive the model cannot derive from its input. Training on it teaches
  either guessing from context (false boxes) or lower scores everywhere. Evaluation counts it as a miss, so recall has a ceiling below 1.
- **Evidence:** no sensor-support test in the fusion GT path of any config (`SD/gt_builder.py`, `SD/gt_filter.py`; a class for it exists but is unused, see the last addition); radar dropout shows the team already
  met the problem and solved it for one case only, by deletion (`SD/head.py:825-826`).
- **Fix shape:** turn unsupported labels into **ignore** boxes for training (never delete: F-64 shows why) and report metrics in two strata
  ("supported by the release sensors" / "not supported"). Needs radar points per label at training time: a loader-side attribute, export-neutral.
- **Retrain:** yes for the gain, no for the measurement. **QNN risk:** none (labels only).
- **Kill experiment (S):** share of misses whose cause area is "sensor" in `why` (fewer than `radar_min_points` and not visible in FC1), with the
  interval by sequence. A small share kills the idea.
- **Prediction:** "the share is larger in the radar-only sector and beyond the camera range than in FC1 near range".
- **Risk:** the facts come from lidar-labelled boxes and the *reference* radar; a stationary object with zero radar points may still be visible to
  the camera. Use radar AND camera, never radar alone. Do not let the ignore rule eat real AEB targets (stopped vehicle in lane): control set of `05_study_protocol.md`.
- **GT model:** not applicable as a training change; the same strata make GT-vs-release comparisons fair.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **Evidence status.** No controlled study was found for the training effect: it stays a hypothesis. For evaluation there is a precedent [read in a paper by the study]: nuScenes removes labels without any lidar or radar point ([rules](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)).
- **The tool exists.** The ignore path of the loss (`FusionHeadLoss._calculate_ignore_mask`, `SD/fusion_head_loss.py:554-671`, applied at `:741-742`) is what the fix needs. *(corrected 2026-12-28: ignored labels get no denoising queries, so F-23 is no condition; F-24 is, see below)*
- **Order.** R-2 comes before any lever that adds positives (R-7, one-to-many): more positives on labels the sensors cannot see repeat the error.
- **Prediction, added:** after the fix, the count of false boxes with no sensor point inside falls; recall on supported labels does not fall.

## Addition of 2026-12-28 (code read again before writing the prompt)
- **A sensor-support filter exists but no config uses it:** `EmptyBoxFilterTransform` (`xtorch_common/src/xtorch_common/datasets/common/empty_box_filter.py`). It counts lidar and radar points together and does not know the camera, so it is not the rule of this plan. Its way of ignoring (clear the box mask, keep the size) is the one used below.
- **The ignore path needs no new code:** `build_gt_boxes_per_frame` (`multimodal/utils/bbox.py`) turns every box that is masked out but still has a size into an ignore box, and denoising queries come only from valid boxes. The change is one more mask in `convert_ada_box3d_gt_to_sparse_detection_gt` (`SD/data_converter.py`).
- **Condition: F-24** ([G-6](../gt_lidar_camera/G-6_repairs_and_ema.md) P5). More ignore boxes mean more padded rows, and today each acts as an ignore box at the car.
- **Side effect to know:** an ignore box forgives false boxes within 15 % of its range (F-85): 15 m at 80 to 100 m. Report the ignored share per range band before any training.
- **Evaluation does not change:** the metric reads the original labels. The validation *loss* does change.

## Prompt for Copilot (Terra)
**Use only when the error table (C4) selects R-2.** Measurement: card C4. The fix is P1; it needs G-6 P5 merged. **Review by Claude before merging: yes.**

```text
ROLE AND GOAL
Some labels cannot be seen by the camera nor by the radars of the vehicle. Training on them teaches the model to guess. You turn such labels into IGNORE
boxes in training: no target and no punishment. Off by default. A label the camera sees, for example a stopped car ahead without a
radar point, must always stay a label.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/1v5r_release/R-2_labels_sensors_cannot_see.md, integration_package/changesets/_template/*.
- Reference (read-only), MM = xtorch_usecases/src/xtorch_usecases/multimodal/ , SD = MM/tasks/sparse_detection/ :
  SD/data_converter.py (convert_ada_box3d_gt_to_sparse_detection_gt, ada_data_to_sparse_detection_converter, aggregate_camera_visibility),
  SD/gt_builder.py (GroundTruthBuilder.build_fusion_gt), MM/utils/bbox.py (build_gt_boxes_per_frame), MM/modules/data.py (_get_data_converter,
  release_data_converter), SD/task.py (SparseDetectionTaskConfig, field gt_filter_path as the pattern),
  xtorch/src/xtorch/data/definitions/bev.py (RadarPointCloudData), xtorch_common/src/xtorch_common/datasets/common/empty_box_filter.py (for comparison).
- Tests: xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_data_converter.py, test_gt_builder.py.

FACTS (verify)
- The converter runs on the collated batch. box_data: box_center (B, K, 3) metres (x forward, y left, z up), box_dimension (B, K, 3) length, width, height,
  box_rotations (B, K, 3, 3), box_mask (B, K).
- Radar: sample[InputDataId.RADAR][ValueKey.DATA] = RadarPointCloudData(point_cloud (B, N, 3), point_features (B, N, F)); [ValueKey.VALID] (B,).
  Fixed length N. Unused rows are NaN; an invalid frame is a dummy of zeros. Neither may count as points.
- camera_visibility_mask_for_training = aggregate_camera_visibility(camera_mask): (B, K) bool, or None without a camera.
- modality_based_mask (B, K) or None goes into build_fusion_gt(additional_mask=...). A box with a size that this mask removes becomes an ignore box.
- CHECK FIRST: that point_cloud and box_center are in the same axes and at the same time (empty_box_filter.py compares them directly), and how many radar
  scans one sample holds in the composed 1v5r config.
- CHECK FIRST: that the change set ignore_padding (G-6 P5) is merged and its switch mask_padded_ignore_boxes is available.

TASK (change set integration_package/changesets/label_sensor_support/ with decision record; work on copies)
1. New file SD/label_support.py (torch only, no config import):
       def radar_points_in_boxes(points_xyz, centers_xyz, dimensions_lwh, rotations, margin_m: float = 0.3) -> Tensor      # (B, K) int64
           points (B, N, 3); usable = isfinite(points).all(-1) & (points != 0).any(-1)
           yaw = atan2(rotations[..., 1, 0], rotations[..., 0, 0]);  dx, dy = point - centre, for all pairs (B, K, N)
           u = cos(yaw)*dx + sin(yaw)*dy;  v = -sin(yaw)*dx + cos(yaw)*dy
           inside = usable & (|u| <= length/2 + margin_m) & (|v| <= width/2 + margin_m);  height is not used;  return inside.sum(-1)
       def supported_by_sensors(camera_visible (B, K), camera_valid (B,), radar_count (B, K), radar_valid (B,), min_radar_points: int) -> Tensor  # (B, K) bool
           known = camera_valid & radar_valid
           return camera_visible | (radar_count >= min_radar_points) | ~known[:, None]
   A frame with a missing sensor keeps all labels: unknown is not "unsupported". If memory is a problem, loop over B, never over K in Python.
2. SD/data_converter.py: convert_... and ada_data_to_sparse_detection_converter get the keyword  min_radar_points_for_label_support: int = 0.
   In convert_..., after camera_visibility_mask_for_training is known and before build_fusion_gt, only if the value is > 0, InputDataId.RADAR is in the
   sample and the camera mask is not None:
       supported = supported_by_sensors(...)      # camera_valid = AND over the cameras used, from sample[camera_id][ValueKey.VALID]
       modality_based_mask = supported if modality_based_mask is None else modality_based_mask & supported
   If the value is > 0 and radar or camera is missing in the sample: raise ValueError (a silent "off" would fake the experiment).
   camera_visibility_mask, camera ground truth, BEV ground truth and the original labels in the sample stay as they are.
3. SD/task.py, SparseDetectionTaskConfig, below gt_filter_path:  min_radar_points_for_label_support: int = 0
   Comment: "labels no camera sees and with fewer radar points become ignore boxes in training; 0 = off".
4. MM/modules/data.py: _get_data_converter passes the value for Model.SPARSE_DETECTION_TEMPORAL (and Model.SPARSE_DETECTION) and for Model.RELEASE;
   release_data_converter gets the same keyword and hands it only to the first converter, not to the camera-only one.
5. Raise ValueError at config time if the value is > 0 and loss_config.fusion_head_loss.mask_padded_ignore_boxes is False.
6. Key: task_configs.sparse_detection.min_radar_points_for_label_support=3 (CHECK FIRST). 3 is radar_min_points of the workbench (why_config.py), so that
   the fix and the measurement in card C4 speak about the same labels. The owner decides the value; you do not try others.
7. Script for the report (no training): over 500 random TRAINING samples, the share of labels that become ignore, by class, by range 0-20, 20-40, 40-60,
   60-80, 80+ m, and by |bearing| <= 55.8 degrees or more. Counts and shares only.

TESTS TO WRITE FIRST (new file test_label_support.py)
One frame, all boxes 4 x 2 x 1.5 m, yaw 0, z 0.5:
  A (20, 0) camera yes | B (40, 10) no | C (60, -20) no | D (0, 30) no | E (1, 0) no
Radar points: (41, 10.5, 0.5), (42.2, 10, 0.5), (42.4, 10, 0.5), (60, -21.25, 0.5), (0, 0, 0), (NaN, NaN, NaN)
T1 counts: A 0, B 2, C 1, D 0, E 0. (42.4 is 2.4 m from the centre, limit 2.3 m; E would be 1 if the zero row counted.)
T2 supported, both sensors valid: minimum 1 -> [T, T, T, F, F]; minimum 2 -> [T, T, F, F, F]; minimum 3 -> [T, F, F, F, F].
T3 yaw 90 degrees, box (40, 10): (40, 12.2) is inside, (42.2, 10) is not.
T4 radar invalid, or camera invalid: all True.
T5 converter, minimum 1, boxes A to E: the fusion ground truth has 3 valid boxes (A, B, C) and 2 ignore boxes (D, E); with 0: 5 and 0. The labels the metric
   reads (the entry BOX_3D_RELEASE_TASK_ID of the sample), the camera and the BEV ground truth are identical in both.
T6 the stopped car: A has no radar point and stays a label for every minimum. This test must never be weakened.
T7 padding box (size 0, box_mask False) is neither label nor ignore box.
T8 value 0: output torch.equal to the unpatched converter. Value 1 without radar in the sample: ValueError.

ACCEPTANCE
- In the model environment: pytest on the new file, test_data_converter.py, test_gt_builder.py, test_denoising.py: all pass, none edited.
- One training step with the switch on is finite. Loader time per batch with and without the switch.
- Report: files, test output, CHECK FIRST answers, the table of step 7.

DO NOT
- Never delete a label. Never decide by radar alone. No lidar points in the rule: the vehicle has no lidar. No change of the metric, of the camera ground
  truth or of the auxiliary radar head. No training run, no tuning of the minimum or the margin. No recording names or places. Reference read-only.
  The 340 TEST sequences are never used for training and not in step 7.

STOP AND ASK WHEN
- G-6 P5 is not merged; points and boxes are in different axes; T6 or T8 fails; step 7 ignores more than half of the labels of any class within 40 m;
  a test fails twice; another reference file is needed.
```

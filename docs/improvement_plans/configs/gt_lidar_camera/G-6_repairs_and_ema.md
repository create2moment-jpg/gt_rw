# G-6 One correctness + EMA retrain for GT

Status and result: [README.md](README.md) of this folder. Class: training; M.

## Plan
F-49, F-23, F-21, F-85 with a GT-specific ignore tolerance, plus EMA as a second checkpoint of the same run. Expect little from the scale fixes
(uncertainty weighting absorbs constants, DD04-C2); the structural ones and the ignore tolerance are the content.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **EMA** is the callback of R-5 (same code, `training_config.weight_ema_decay`); raw and EMA weights of the same run are compared.
- **Not added: augmentation.** The study asks for flips and rotations in this run. Rejected for now: it would be a second change in one training; a sequence-consistent flip must mirror five images, calibration, ego motion, velocity, yaw rate and labels together; and the existing transform is commented out in the release configs (`MM/configs/model/release_temporal/model.py:556`), reason unknown (owner question). It gets its own plan when the train / validation gap on manual labels shows over-fitting.
- **Not added: rare-class sampling.** Own change, own run, after the class split of G-2.
- **Finish on manual labels:** the fine-tune stage exists (3 x 100k frames, `GT/model.py:611-707`). Evaluate the checkpoint before and after that stage in G-2 before inventing a new loss for label noise.

## Addition of 2026-12-28 (defects re-read in the code before writing the prompts)
The code is shared: every repair below acts on the GT model **and** on 1v5r. It is written once, here; R-3 and R-2 point to it.

| Finding | State | Where | Prompt |
|---|---|---|---|
| F-49 motion loss of denoising negatives | **confirmed**: the motion mask is not limited to positives, although a comment says so | `SD/fusion_head_loss.py:1175-1193`, `_compute_losses` | P1 |
| F-23 denoising loss ignores invalid frames and sample weights | **confirmed**: the call passes neither, and the denoising targets do not carry the frame index | same call; `SD/fusion_head.py:1069`, `SD/loss.py:72-77` | P2 |
| F-21 matching cost and loss use different focal values | **confirmed**: cost 0.25 / 2.0, loss 0.4 / 1.0. Whether it hurts is open | `SD/fusion_head_loss.py:252`, `SD/definitions.py:648-649` | P3 |
| F-85 ignore tolerance of 15 % of the range, not configurable | **confirmed**: 15 m at 100 m | `SD/fusion_head_loss.py:192`, `:606`; not passed in `SD/task.py:621` | P4 |
| F-24 empty rows of the ignore list act as an ignore box at the car (new in this plan) | **confirmed**: the validity mask exists but is not used | `FusionHeadLoss.forward`, `_calculate_ignore_mask` | P5 |
| F-02 `dn_class_average_factor` is configured (`TC/:499`) but never passed | **confirmed**, no prompt: only a scale, absorbed by the uncertainty weighting | `SD/task.py:621-637` | none |

The denoising negatives also get a loss for vehicle lights of their source box; the light weights are 0.0 by default, so it has no effect today.

## Prompt for Copilot (Terra)
EMA: the prompt of [R-5](../1v5r_release/R-5_weight_averaging.md). Repairs: one prompt = one change set. Order: P1, P2, P5, P4, P3 (all edit `fusion_head_loss.py`; each starts from the one before). Building may start now, the training waits for G-1 and G-2. **Review by Claude before merging: yes, each.**

### P1: motion loss only for positive denoising queries (F-49)
```text
ROLE AND GOAL
Denoising queries are noisy copies of labels; those moved too far are relabelled as background. Background must have no box target, but the
motion part of the loss (velocity, acceleration, yaw rate) is still computed for them. You add a switch, off by default, that removes it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/gt_lidar_camera/G-6_repairs_and_ema.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/fusion_head_loss.py (FusionHeadLoss: forward, block "Handle denoising loss"; _compute_losses), SD/definitions.py (FusionHeadLossConfig), SD/task.py (property SparseDetectionTask.loss).
- Tests: TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_fusion_head_loss.py, data_helpers.py.

FACTS (verify)
- N = noise groups x boxes. denoising_targets.labels (N,), background = number of classes. dn_labels (N, C) is one-hot; a background row is all 0.
  denoising_targets.motion_masks (N,) says only "the source label has valid motion".
- _compute_losses weights position, size and heading with is_matched = (class_targets > 0).any(-1), but the motion part only with motion_masks,
  and divides by the sum of these masks (at least 1). For the normal queries the mask is already limited to matches; for denoising it is not.

TASK (change set integration_package/changesets/dn_motion_positives/)
   Work on copies in the change set; base = the reference plus the change sets of this plan that are already merged. It edits existing
   reference files: write the decision record the template asks for.
1. SD/definitions.py, FusionHeadLossConfig: field  dn_motion_only_positives: bool = False  + docstring line.
2. SD/fusion_head_loss.py, FusionHeadLoss.__init__: same-named keyword argument at the end, default False, stored. In the denoising block:
       dn_motion_masks = denoising_targets.motion_masks
       if self._dn_motion_only_positives:
           dn_motion_masks = dn_motion_masks.bool() & (dn_labels > 0).any(-1)
   and use dn_motion_masks in the call. Correct the comment "The motion mask already implies a matched prediction" in _compute_losses.
3. SD/task.py, property loss: pass it from fusion_head_loss_config.
4. Key: task_configs.sparse_detection.loss_config.fusion_head_loss.dn_motion_only_positives=true (CHECK FIRST in the composed config).

TESTS TO WRITE FIRST (new file TESTS/test_dn_motion_positives.py; build the input like test_forward_with_denoising_produces_dn_losses)
T1 one decoder layer, C classes, N = 2, labels [0, C] (one positive, one background), motion masks [True, True]. All 16 target values 0; all 22
   predicted values 0 except vx (PredNormSlices.VELOCITY.start): 2.0 for the positive, 10.0 for the background. dn_loss_weight 1, weight of vx 0.25.
     off: d0_dn_loss_bbox = 0.25 * (2 + 10) / 2 = 1.5
     on:  d0_dn_loss_bbox = 0.25 * 2 / 1 = 0.5              (tolerance 1e-5; needs light weights 0, the default)
T2 the same with motion masks [False, True]: off 0.25 * 10 / 1 = 2.5; on 0.0.
T3 only positives: on == off. d0_dn_loss_cls is the same on and off in T1 to T3. The losses of the normal queries never change.

ACCEPTANCE
- In the model environment: pytest on the new file plus test_fusion_head_loss.py, test_loss.py, test_denoising.py, test_task.py: all pass, none
  edited. "Off = today": same seed, switch off, every loss value torch.equal between the unpatched reference and the patched copy.
- Report: files changed, test output, the CHECK FIRST answers.

DO NOT
- No change of any default value or loss weight, no second repair in this change, no training, no tuning, no real data or names.
- No edit of existing tests. The reference is read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently; the "off = today" test fails; a test fails twice; another reference file is needed.
```

### P2: denoising loss respects invalid frames and sample weights (F-23)
```text
ROLE AND GOAL
Frames with invalid labels are left out of the detection loss, and frames can carry a weight. The denoising loss knows neither: it trains on
every frame with weight 1. You pass both on. Switch off by default.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/gt_lidar_camera/G-6_repairs_and_ema.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/fusion_head_loss.py (FusionHeadLoss: forward, block "Handle denoising loss"; _compute_losses), SD/definitions.py (FusionHeadLossConfig), SD/task.py (property SparseDetectionTask.loss).
- Tests: TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_fusion_head_loss.py, data_helpers.py.
- Also: SD/definitions.py (DenoisingOutputs, DenoisingGT), SD/fusion_head.py (where DenoisingOutputs is built), SD/loss.py (where DenoisingGT is
  built), SD/denoising.py (batch_indices, shape (N,)).

FACTS (verify)
- Denoising tensors are flat over all frames: N = noise groups x boxes of all frames. denoise_data.batch_indices (N,) holds the frame of each
  entry, but it is not copied into DenoisingOutputs, nor into DenoisingGT.
- _compute_losses takes (L, B, Q, ...) with batch_mask (B,) bool and sample_weights (B,). The denoising call uses B = 1, Q = N and passes neither.
  Putting each entry into its own "batch" row (B = N, Q = 1) lets the existing code do the masking and weighting.
- ignore_mask=None in this call is intended (comment in the code). Leave it.
- CHECK FIRST: do frames with valid_frame False still have valid boxes in the fusion ground truth? If never, only the weights matter: say so.
- CHECK FIRST: which configs set weight_loss_groups (sample weights); without them only the frame mask acts.

TASK (change set integration_package/changesets/dn_sample_mask/)
   Work on copies in the change set; base = the reference plus the change sets of this plan that are already merged. It edits existing
   reference files: write the decision record the template asks for.
1. SD/definitions.py: DenoisingOutputs and DenoisingGT get a LAST field  batch_indices: torch.Tensor | None = None   # (G * total_gt,) int64
   FusionHeadLossConfig: field  dn_use_sample_mask_and_weights: bool = False.
2. SD/fusion_head.py: DenoisingOutputs(..., batch_indices=denoise_data.batch_indices). SD/loss.py: DenoisingGT(..., batch_indices=
   preds.denoising_data.batch_indices).
3. SD/fusion_head_loss.py: keyword argument at the end of __init__, default False, stored. In the denoising block, only if the switch is on and
   (batch_mask is not None or sample_weights is not None):
       index = denoising_targets.batch_indices
       if index is None: raise ValueError("denoising targets without batch_indices")
       self._compute_losses(
           class_preds=logits.float().unsqueeze(2),                      # (L, N, 1, C)
           bbox_preds=bboxes.float().unsqueeze(2),                       # (L, N, 1, 22)
           class_targets=dn_labels[None, :, None].expand(L, N, 1, C),
           bbox_targets=targets[None, :, None].expand(L, N, 1, 16),
           motion_masks=motion[None, :, None].expand(L, N, 1),           # motion as after P1
           class_average_factor=self._dn_class_average_factor, ignore_mask=None, camera_models=None,
           batch_mask=None if batch_mask is None else batch_mask.bool()[index],
           sample_weights=None if sample_weights is None else sample_weights[index])
   Else the call of today, unchanged. Bring index to the device of the masks.
4. SD/task.py: pass the switch. Key: task_configs.sparse_detection.loss_config.fusion_head_loss.dn_use_sample_mask_and_weights=true (CHECK FIRST).

TESTS TO WRITE FIRST (new file TESTS/test_dn_sample_mask.py)
Input of all: 2 frames, one box each, N = 2, batch_indices [0, 1], labels [0, 0], motion masks True, all targets 0, all predictions 0 except vx:
2.0 for entry 0 and 10.0 for entry 1. Weight of vx 0.25.
T1 batch_mask [True, False]: off 0.25 * 12 / 2 = 1.5; on 0.25 * 2 / 1 = 0.5.
T2 no mask, sample_weights [1.0, 3.0]: off 1.5; on 0.25 * (1*2 + 3*10) / (1 + 3) = 2.0.
T3 batch_mask [True, True], weights [1.0, 1.0]: on equals off within 1e-6 (class and box loss).
T4 batch_mask [False, False]: on: both denoising losses are 0.0 and finite, backward works.
T5 order: batch_indices [1, 0] with batch_mask [True, False]: on 0.25 * 10 = 2.5.
T6 through FusionHead.forward in train mode: denoise output batch_indices has N entries, all in [0, B).

ACCEPTANCE
- In the model environment: pytest on the new file plus test_fusion_head_loss.py, test_loss.py, test_denoising.py, test_task.py: all pass, none
  edited. "Off = today": same seed, switch off, every loss value torch.equal between the unpatched reference and the patched copy.
- Report: files changed, test output, the CHECK FIRST answers.

DO NOT
- No change of any default value or loss weight, no second repair in this change, no training, no tuning, no real data or names.
- No edit of existing tests. The reference is read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently; the "off = today" test fails; a test fails twice; another reference file is needed.
```

### P3: matching cost with the focal values of the loss (F-21)
```text
ROLE AND GOAL
Which prediction is assigned to which label is decided by a cost with focal alpha 0.25 and gamma 2.0; the loss then trains with alpha 0.4 and
gamma 1.0. You add a switch, off by default, that uses the loss values in the cost too. It is an experiment: the mismatch is a fact, the harm is not.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/gt_lidar_camera/G-6_repairs_and_ema.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/fusion_head_loss.py (FusionHeadLoss: __init__, HungarianDetectionMatcher call; BoxCost), SD/definitions.py (FusionHeadLossConfig), SD/task.py (property SparseDetectionTask.loss).
- Tests: TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_fusion_head_loss.py, data_helpers.py.
- Also: xtorch_extensions/src/xtorch_extensions/matching/hungarian_matcher.py (focal_loss_cost, HungarianDetectionMatcher): read only.

FACTS (verify)
- focal_loss_cost(preds, target_ids, alpha=0.25, gamma=2.0): alpha*(1-p)^gamma*(-log p) - (1-alpha)*p^gamma*(-log(1-p)), p = sigmoid(logit).
  FusionHeadLoss passes the bare function, so the defaults count. The function is shared with other heads: do not change its defaults.
- Class cost weight = class_loss_weight (2.0). BoxCost = weighted L1 over the first 8 box values (weight of x 0.5).

TASK (change set integration_package/changesets/match_cost_focal/)
   Work on copies in the change set; base = the reference plus the change sets of this plan that are already merged. It edits existing
   reference files: write the decision record the template asks for.
1. FusionHeadLossConfig: field  match_cost_uses_loss_focal: bool = False. FusionHeadLoss.__init__: same keyword argument, default False.
2. In __init__:  label_cost = functools.partial(focal_loss_cost, alpha=sigmoid_focal_loss_alpha, gamma=sigmoid_focal_loss_gamma) if the switch is on,
   else focal_loss_cost;  label_cost_functions=[label_cost]. CHECK FIRST that the matcher only calls the function (no module list, no name lookup).
3. SD/task.py: pass the switch. Key: task_configs.sparse_detection.loss_config.fusion_head_loss.match_cost_uses_loss_focal=true (CHECK FIRST).

TESTS TO WRITE FIRST (new file TESTS/test_match_cost_focal.py)
T1 the cost, one class, tolerance 1e-4:
     p     logit      0.25 / 2.0    0.4 / 1.0
     0.5   0.0        -0.0866       -0.0693
     0.9   2.19722    -1.3986       -1.2392
     0.1   -2.19722    0.4655        0.8226
T2 the assignment: B = 1, one label at (50, 0, 0), two queries: A with logit 0.0 at (52.8, 0, 0), B with logit -2.19722 at (50, 0, 0); all other box values
   equal to the label. Costs: off A 1.2267, B 0.9310 -> B is matched; on A 1.2614, B 1.6452 -> A is matched. Read the match from the matcher output or
   from which query gets the box loss (off: d0_loss_bbox 0; on: > 0). memory_query_cost_bias 0, image_cost_weight 0.

ACCEPTANCE
- In the model environment: pytest on the new file plus test_fusion_head_loss.py, test_loss.py, test_denoising.py, test_task.py: all pass, none
  edited. "Off = today": same seed, switch off, every loss value torch.equal between the unpatched reference and the patched copy.
- Report: files changed, test output, the CHECK FIRST answers.

DO NOT
- No change of any default value or loss weight, no second repair in this change, no training, no tuning, no real data or names.
- No edit of existing tests. The reference is read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently; the "off = today" test fails; a test fails twice; another reference file is needed.
```

### P4: ignore tolerance as a config value (F-85)
```text
ROLE AND GOAL
A prediction close to an ignore box is not punished. "Close" in range means 15 % of the range: 15 m at 100 m. That suits a camera model; for the
lidar GT model it hides real false boxes. You make the value configurable. The default stays 0.15; you do not choose a new value.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/gt_lidar_camera/G-6_repairs_and_ema.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/fusion_head_loss.py (FusionHeadLoss: __init__, _calculate_ignore_mask), SD/definitions.py (FusionHeadLossConfig), SD/task.py (property SparseDetectionTask.loss).
- Tests: TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_fusion_head_loss.py, data_helpers.py.

FACTS (verify)
- FusionHeadLoss has the constructor argument relative_r_ignore_tolerance = 0.15; SD/task.py does not pass it and the config has no field for it.
- _calculate_ignore_mask returns True = "no ignore box near". Range test: | r_ignore - r_pred | < max(r_ignore * tolerance, 1.0), together with a
  sideways test of 1.0 m / r_ignore in angle. A centre inside the ignore box counts always.

TASK (change set integration_package/changesets/ignore_tolerance/)
   Work on copies in the change set; base = the reference plus the change sets of this plan that are already merged. It edits existing
   reference files: write the decision record the template asks for.
1. FusionHeadLossConfig: field  relative_r_ignore_tolerance: float = 0.15  + docstring (unit: fraction of the range of the ignore box).
2. SD/task.py, property loss: pass it. FusionHeadLoss.__init__: raise ValueError if it is negative or not finite.
3. Key: task_configs.sparse_detection.loss_config.fusion_head_loss.relative_r_ignore_tolerance (CHECK FIRST). Set no value in any config: the value for the
   GT model is the owner's decision (OPP-19 names 0.03 as a proposal, not measured).

TESTS TO WRITE FIRST (new file TESTS/test_ignore_tolerance.py; call _calculate_ignore_mask directly, image cost off)
T1 ignore box centre (100, 0, 0), size 4 x 2 x 1.5 m (stored as logarithms), yaw 0 (sin 0, cos 1). Predictions (110,0,0), (102.5,0,0), (100,2,0):
     tolerance 0.15 -> [False, False, True];  tolerance 0.03 -> [True, False, True]
T2 ignore box (10, 0, 0), size 1 x 1 x 1 m, prediction (11.2, 0, 0): 0.15 (1.5 m) -> False; 0.03 (at least 1.0 m) -> True.
T3 task: the loss object built from the default config has relative_r_ignore_tolerance == 0.15; from a config with 0.03 it has 0.03.
T4 -0.1 and nan raise ValueError.

ACCEPTANCE
- In the model environment: pytest on the new file plus test_fusion_head_loss.py, test_loss.py, test_denoising.py, test_task.py: all pass, none
  edited. "Off = today": same seed, switch off, every loss value torch.equal between the unpatched reference and the patched copy.
- Report: files changed, test output, the CHECK FIRST answers.

DO NOT
- No change of any default value or loss weight, no second repair in this change, no training, no tuning, no real data or names.
- No edit of existing tests. The reference is read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently; the "off = today" test fails; a test fails twice; another reference file is needed.
```

### P5: empty rows of the ignore list are no ignore box (F-24)
```text
ROLE AND GOAL
Ignore boxes are stored padded: a frame with fewer of them gets rows of zeros. The loss does not look at the validity mask, so each empty row acts as an
ignore box at the origin of the car. Predictions within about 1 m of it are never punished; "parked" radar queries start exactly there. You use the mask.
Switch off by default. R-2 and R-3 P2 need this repair, because they make the padded lists longer.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/gt_lidar_camera/G-6_repairs_and_ema.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/fusion_head_loss.py (FusionHeadLoss: forward, _calculate_ignore_mask), SD/definitions.py (FusionHeadLossConfig), SD/task.py (property SparseDetectionTask.loss).
- Tests: TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_fusion_head_loss.py, data_helpers.py.
- Also: SD/definitions.py (DenseFusionGT.ignore_boxes (B, K_ig, 16), ignore_valid_mask (B, K_ig)).

FACTS (verify)
- forward passes targets.ignore_boxes to _calculate_ignore_mask (decorated with torch.compile(dynamic=True)) but never targets.ignore_valid_mask.
- An empty row has centre 0, size exp(0) = 1 m, sin = cos = 0: the range and angle test fires for |r| < 1 m and |angle| < 1 rad; the "inside" test cannot.
- There are three tests: centre (range + angle), inside the box, and 2D overlap (only with image cost). Each ends with .any over the ignore boxes.

TASK (change set integration_package/changesets/ignore_padding/)
   Work on copies in the change set; base = the reference plus the change sets of this plan that are already merged. It edits existing
   reference files: write the decision record the template asks for.
1. FusionHeadLossConfig: field  mask_padded_ignore_boxes: bool = False. FusionHeadLoss.__init__: same keyword argument, stored. SD/task.py: pass it.
2. _calculate_ignore_mask: new last argument  ignore_valid_mask: torch.Tensor | None = None . When it is given:
       valid = ignore_valid_mask[:, None, :]                                     # (B, 1, K_ig), against (B, Q, K_ig)
   and "& valid" before the .any(dim=2) of the first and of the second test. For the 2D test the overlap has shape (B, cameras, Q, K_ig):
   "& ignore_valid_mask[:, None, None, :]" before torch.any (CHECK FIRST the axis order of box2d_utils.ioa).
3. forward: pass targets.ignore_valid_mask if the switch is on, else None. If the switch is on, ignore_boxes is given and the mask is None: ValueError.
4. Key: task_configs.sparse_detection.loss_config.fusion_head_loss.mask_padded_ignore_boxes=true (CHECK FIRST).

TESTS TO WRITE FIRST (new file TESTS/test_ignore_padding.py)
T1 B = 2, K_ig = 1. Frame 0: a row of zeros, valid False. Frame 1: box (50, 0, 0), 4 x 2 x 1.5 m, yaw 0, valid True.
   Predictions in both frames: (0,0,0), (0.5,0,0), (50,0,0), (-0.5,0,0).   True = not ignored.
     mask None (today): frame 0 [False, False, True, True];  frame 1 [True, True, False, True]
     mask given:        frame 0 [True,  True,  True, True];  frame 1 [True, True, False, True]
T2 ragged input: make_dense_fusion_gt with ignore boxes per frame 0 and 2: same result per frame as each frame alone (B = 1).
T3 loss: frame without label and without ignore box beside a frame with one ignore box at (50, 0, 0); one query per frame at (0, 0, 0), logit 0, one class,
   sigmoid_focal_loss_alpha 0.4, gamma 1.0, class weight 2. Per punished query 2 * 0.6 * 0.5 * ln 2 = 0.4159.
     off: d0_loss_cls = 0.4159 (only frame 1);  on: 0.8318 (both)              (tolerance 1e-4; no match, divisor 1)
T4 image cost on (reuse an existing test with cameras): the result for a frame does not change when an empty row is appended.

ACCEPTANCE
- In the model environment: pytest on the new file plus test_fusion_head_loss.py, test_loss.py, test_denoising.py, test_task.py: all pass, none
  edited. "Off = today": same seed, switch off, every loss value torch.equal between the unpatched reference and the patched copy.
- Report: files changed, test output, the CHECK FIRST answers.
- Say in the report that parked radar queries are now trained as background; that is the intended effect.

DO NOT
- No change of any default value or loss weight, no second repair in this change, no training, no tuning, no real data or names.
- No edit of existing tests. The reference is read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently; the "off = today" test fails; a test fails twice; another reference file is needed.
```

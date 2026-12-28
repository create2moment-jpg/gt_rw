# R-3 One correctness retrain for the radar path

Status and result: [README.md](README.md) of this folder. Class: definite train / inference inconsistencies; M; certainty of the bug high, of the gain medium-low.

## Plan
- **Content:** F-56 (per-sample guard), F-62 (radar aux loss masked on dropped samples), F-64 (ignore, not delete), F-65 (steady dropout of 11
  steps vs 10-frame sequences, `TC/:443-445`), F-23 (DN masks), F-49. Add **EMA** (R-5) only as a separate arm, or the attribution is lost.
- **Honest expectation:** these touch about 10 % of the training samples. In nominal evaluation (no outage) the effect may be within seed noise.
  The value is a *sound baseline* and correct behaviour in radar outage, not a certain F1 gain. Rank it here because every later radar experiment
  (W47-R R6-R8) is uninterpretable without it (the backlog already says so: R5 before R8).
- **Retrain:** yes. **QNN risk:** none (training only).
- **Kill experiment (S):** card C5: evaluate the existing checkpoint with radar dropped at inference. If FC1-sector quality without radar is already
  close to what a camera-only model reaches, the dropout path works well enough and R-3 becomes hygiene.
- **Workbench:** two results folders side by side (needs T3), `drop_radar` / `radar_off` head-only re-runs.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (defects re-read in the code before writing the prompts)
| Finding | State | Where | Prompt |
|---|---|---|---|
| F-56 radar queries from zeroed features of dropped samples | **confirmed**: the guard asks "all samples dropped", but training always keeps one | `SD/head.py:446`, `:929-930` | P1 |
| F-62 radar auxiliary loss on dropped samples | **confirmed** | `SD/loss.py:147-152` | P1 |
| F-64 boxes no camera sees are deleted, so a box predicted there is punished as false | **confirmed** | `SD/head.py:795-826`, `SD/loss.py:86-94` | P2 |
| F-65 dropout pattern held 11 steps, sequences have 10 | **confirmed**: it changes in the middle of a sequence from the second one on | `TC/:443-445`, `configs/model/release_temporal/model.py:983` | P3 |
| F-23, F-49, F-24 (shared with GT) | **confirmed** | see [G-6](../gt_lidar_camera/G-6_repairs_and_ema.md) | G-6: P2, P1, P5 |

Side note, no prompt: BatchNorm layers of the radar head still see the zeroed features of dropped samples. Report only.

## Prompt for Copilot (Terra)
Order: P1, then G-6 P5, then P2, then P3. One prompt at a time. All switches off by default. **Review by Claude before merging: yes, each.** The training itself waits for card C5 and the error table.

### P1: a dropped sample gives no radar proposals and no radar loss (F-56, F-62)
```text
ROLE AND GOAL
In training, radar is switched off for about 10 % of the samples ("modality dropout"). Today such a sample still gets radar
queries, made from an all-zero feature map, and still pays the loss of the auxiliary radar head, which cannot be right on zeros.
You add one switch, off by default, that repairs both. Training only; nothing changes at inference or export.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/1v5r_release/R-3_radar_dropout_path.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/head.py (SparseDetectionHead.forward, _process_radar_inputs, _extract_radar_queries, class ModalityDropout),
  SD/loss.py (SparseDetectionLoss.forward), SD/definitions.py (SparseDetectionAuxiliaryOutput),
  SD/sparse_detection_parameters.py (ModalityDropoutParams),
  xtorch_usecases/src/xtorch_usecases/multimodal/tasks/box3d/loss.py (BevBox3dLoss.forward).
- Tests: TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ : test_head.py
  (test_radar_dropout_mask_for_camera_fov_respects_config_flag shows a full forward with forced radar dropout), test_loss.py,
  test_fusion_head_radar_queries.py.

FACTS (verify; lines move, names do not)
- radar_dropout is None or a bool tensor (B, 1, 1, 1), True = radar dropped. radar features are (B, C, H, W).
- _process_radar_inputs zeroes the features of dropped samples, then skips the radar head only if radar_dropout.all().
  ModalityDropout._get_modality_dropout_flags_for_training always keeps one sample (values != values.min()), so in training
  this guard never fires.
- _extract_radar_queries returns RadarQueryProposals(ref_points (B, K, 3) metres, features (B, K, C), scores (B, K)). A proposal
  below the score threshold is "parked": ref_point (0, 0, 0), score 0. Parked = the existing way to say "no proposal".
- BevBox3dLoss.forward uses only samples where target[ValueKey.VALID] is True. SparseDetectionLoss calls it as
  self._radar_head_loss(preds.radar_head_output, ground_truth.bev); ground_truth.bev is a dict with ValueKey.VALID (B,) and
  ValueKey.DATA. ValueKey comes from xcontract.data.definitions.usage and is not yet imported in SD/loss.py.
- SparseDetectionAuxiliaryOutput is a NamedTuple with defaults. Its field radar_dropout_mask_for_camera_fov is set only when
  another switch is on: do not reuse it.
- CHECK FIRST: BevBox3dLoss with a VALID that is all False: does it return finite values? The case is real: the one sample that
  keeps its radar can itself have an invalid label frame. Write down the result (test T4).
- CHECK FIRST: print the composed 1v5r config: probability 0.1, droppable_modality_indices (1,), radar head and radar queries on
  or off, and that the override path below exists.

TASK (copies inside a new change set integration_package/changesets/radar_dropout_repair/, built from _template; it edits
existing reference files, so write the decision record the template asks for; never edit the reference in place)
1. SD/sparse_detection_parameters.py, ModalityDropoutParams: new last field
       exclude_dropped_samples_from_radar_head: bool = False      (plus one docstring line)
2. SD/definitions.py, SparseDetectionAuxiliaryOutput: new LAST field  radar_dropout_mask: torch.Tensor | None = None
   Docstring: "(B, 1, 1, 1) bool, True = radar dropped; None when radar was not dropped or the switch is off".
3. SD/head.py, _process_radar_inputs, after radar_queries was built, only if the switch is on and radar_dropout is not None and
   radar_queries is not None:
       dropped = radar_dropout[:, 0, 0, 0].bool()                                  # (B,)
       radar_queries = radar_queries._replace(
           ref_points=radar_queries.ref_points.masked_fill(dropped[:, None, None], 0.0),
           features=radar_queries.features.masked_fill(dropped[:, None, None], 0.0),
           scores=radar_queries.scores.masked_fill(dropped[:, None], 0.0))
   If RadarQueryProposals is not a NamedTuple, build it with its constructor. No Python branch on tensor values.
4. SD/head.py, forward: set radar_dropout_mask=radar_dropout if the switch is on, else None, in SparseDetectionAuxiliaryOutput.
5. SD/loss.py, radar loss block:
       bev_gt = ground_truth.bev
       mask = preds.additional_output.radar_dropout_mask if preds.additional_output is not None else None
       if mask is not None:
           valid = bev_gt[ValueKey.VALID].bool()
           bev_gt = {**bev_gt, ValueKey.VALID: valid & ~mask[:, 0, 0, 0].bool().to(valid.device)}
       radar_loss_output = self._radar_head_loss(preds.radar_head_output, bev_gt)
   The dict in ground_truth must not be changed.
   If T4 shows a non-finite loss for "no valid sample": do not work around it, STOP and report.
6. Config key: task_configs.sparse_detection.head_config.fusion_head_params.modality_dropout_params.exclude_dropped_samples_from_radar_head=true

TESTS TO WRITE FIRST (new file TESTS/test_radar_dropout_repair.py)
T1 parking: call _process_radar_inputs of a head with radar queries, B = 2, radar_dropout = [[[[True]]], [[[False]]]]; patch the
   radar head / _extract_radar_queries so that it returns ref_points all 5.0, features all 1.0, scores all 0.8 (K = 3).
   Switch on: sample 0 ref_points 0, features 0, scores 0; sample 1 stays 5.0, 1.0, 0.8. Switch off: both stay.
T2 loss mask: SparseDetectionLoss with a stub nn.Module as radar_head_loss that stores its target. VALID = [True, True, False],
   mask = [True, False, False]. The stub sees VALID = [False, True, False]. The original dict still has [True, True, False].
   Without mask (None) the stub receives the very same dict object as before.
T3 forward: copy the forward test named above, once per switch value. On: additional_output.radar_dropout_mask is not None and has
   shape (B, 1, 1, 1); off: None. radar_dropout_mask_for_camera_fov behaves as before in both.
T4 BevBox3dLoss with VALID all False: every subloss is finite (this documents today's behaviour).
T5 off = today: same seed, same weights, switch False: all tensors of the head output and all loss values are torch.equal between
   the unpatched reference and the patched copy.

ACCEPTANCE
- In the model environment: pytest on the new file plus test_head.py, test_loss.py, test_fusion_head_radar_queries.py. All pass, no
  existing test edited. state_dict keys unchanged.
- Report: files changed, test output, both CHECK FIRST answers, and the share of dropped samples in 1000 calls of ModalityDropout with
  the composed config (B as in training).

DO NOT
- No change of the dropout probability, of ModalityDropout, of xtorch_usecases/multimodal/common/modality_dropout.py (another
  model's class), of loss weights or of the existing guard. No training. No tuning. No real data or names in tests.
- The reference is read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently; T4 or T5 fails; a test fails twice; another reference file is needed.
```

### P2: boxes no camera sees become ignore boxes, not background (F-64)
Needs: G-6 P5 merged (padded ignore rows) and P1.
```text
ROLE AND GOAL
When radar is dropped, ground truth boxes that no camera sees are deleted. A box the model still predicts there (from memory, or a
lucky guess) then counts as false and is trained down, although an object is there. You keep these boxes as IGNORE boxes in the
loss: no target, but no punishment either. Switch off by default. Training only.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/1v5r_release/R-3_radar_dropout_path.md, integration_package/changesets/_template/* and the change
  sets radar_dropout_repair and ignore_padding (their files are your base).
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/head.py (filter_fusion_gt_to_camera_fov and its call in SparseDetectionHead.forward), SD/loss.py (SparseDetectionLoss),
  SD/definitions.py (DenseFusionGT, left_pack_by_mask), SD/task.py (property SparseDetectionTask.loss),
  SD/fusion_head_loss.py (FusionHeadLoss._calculate_ignore_mask), SD/sparse_detection_parameters.py (ModalityDropoutParams).
- Tests: TESTS/test_filter_fusion_gt_to_camera_fov.py (helper _create_fusion_gt), TESTS/data_helpers.py (make_dense_fusion_gt),
  TESTS = xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/.

FACTS (verify)
- DenseFusionGT: label_ids (B, K), bboxes (B, K, 16), valid_mask (B, K) with the True entries first, ignore_boxes (B, K_ig, 16) or
  None, ignore_valid_mask (B, K_ig) or None, camera_visibility_mask (B, K). Ignore boxes and boxes have the same 16-value format
  (x, y, z, log l, log w, log h, sin yaw, cos yaw, 3 lights, vx, vy, ax, ay, yaw rate).
- filter_fusion_gt_to_camera_fov(fusion_gt, radar_dropout_mask (B, 1, 1, 1)) keeps camera_visibility_mask | ~dropped and calls
  DenseFusionGT.filter, which leaves the ignore boxes as they are.
- It is called twice: in head.forward for the denoising queries, and in SparseDetectionLoss.forward for the loss.
  Denoising uses only valid boxes, so the first call may stay as it is.
- left_pack_by_mask(mask (B, K), boxes (B, K, D), extras) -> (packed boxes, packed mask, packed extras).
- An unmatched prediction near an ignore box has no class loss: same direction within 1 m sideways and range within
  max(1 m, 15 % of the range), or centre inside the box. At 100 m this forgives up to 15 m in range. This is existing behaviour.

TASK (change set integration_package/changesets/radar_dropout_ignore/ with decision record)
1. ModalityDropoutParams: new last field  keep_filtered_gt_as_ignore: bool = False  (docstring line; it has an effect only together
   with filter_gt_to_camera_fov_on_radar_dropout).
2. SD/head.py:
       def filter_fusion_gt_to_camera_fov(fusion_gt, radar_dropout_mask, *, removed_as_ignore: bool = False) -> DenseFusionGT
   After keep_mask is known:
       filtered = fusion_gt.filter(keep_mask)
       if not removed_as_ignore: return filtered
       removed = fusion_gt.valid_mask & ~keep_mask                                         # (B, K)
       if fusion_gt.ignore_boxes is None:   masks, boxes = removed, fusion_gt.bboxes
       else:
           old = fusion_gt.ignore_valid_mask
           if old is None: raise ValueError("ignore_boxes without ignore_valid_mask")
           masks, boxes = torch.cat([old, removed], 1), torch.cat([fusion_gt.ignore_boxes, fusion_gt.bboxes], 1)
       ignore_boxes, ignore_valid, _ = left_pack_by_mask(masks, boxes, [])
       return filtered._replace(ignore_boxes=ignore_boxes, ignore_valid_mask=ignore_valid)
   Correct the docstring ("removed entirely (not converted to ignore boxes)") for the new mode.
3. SD/loss.py: SparseDetectionLoss.__init__ gets  keep_filtered_gt_as_ignore: bool = False  (last argument, stored); forward passes it as
   removed_as_ignore. The call in head.forward stays unchanged.
4. SD/task.py, property loss: pass keep_filtered_gt_as_ignore=
   self.head_params.fusion_head_params.modality_dropout_params.keep_filtered_gt_as_ignore to SparseDetectionLoss.
5. Raise ValueError in SparseDetectionTask.loss if keep_filtered_gt_as_ignore is on and the switch of G-6 P5
   (mask_padded_ignore_boxes) is off.
6. Config key: ...fusion_head_params.modality_dropout_params.keep_filtered_gt_as_ignore=true  (CHECK FIRST in the composed config).

TESTS TO WRITE FIRST (new file TESTS/test_radar_dropout_ignore.py)
T1 B = 2, 3 boxes each, visibility [[T, F, T], [F, F, T]], one old ignore box each (_create_fusion_gt makes it), radar dropped only in
   sample 0. removed_as_ignore=True: valid boxes per sample 2 and 3; ignore boxes per sample 2 and 1; sample 0's ignore boxes are the
   old one, then the 16 values of box 1. removed_as_ignore=False: valid 2 and 3, ignore 1 and 1 (as today).
T2 no old ignore boxes (None): result (2, 1, 16), mask [[True], [False]].
T3 the loss: FusionHeadLoss with sigmoid_focal_loss_alpha=0.4, gamma=1.0 and mask_padded_ignore_boxes=True. B = 1, one class, one GT box at
   (30, 20, 0), not visible, radar dropped. One query, class logit 0.0, predicted centre exactly on the box. Through the filter:
     deleted (today):  d0_loss_cls = 2.0 * 0.6 * 0.5 * ln 2 / 1 = 0.4159     (class_loss_weight 2, no match, divisor clamped to 1)
     as ignore:        d0_loss_cls = 0.0
   (tolerance 1e-4). CHECK FIRST that the matcher accepts zero valid boxes; an existing test has an empty frame.
T4 the same with the query at (30, -20, 0): 0.4159 in both cases (far from the ignored box, still a false box).
T5 off = today: filter output and full loss torch.equal to the unpatched code.

ACCEPTANCE
- pytest on the new file, test_filter_fusion_gt_to_camera_fov.py, test_loss.py, test_head.py, test_fusion_head_loss.py: all pass, no edit
  of existing tests. Report files, output, and the CHECK FIRST answers.

DO NOT
- No denoising queries for removed boxes. No change of the ignore tolerance. No training, no real data, no names. Reference read-only.

STOP AND ASK WHEN
- the change set of G-6 P5 is not there; ignore boxes and GT boxes have different widths; T3 or T5 fails; a test fails twice.
```

### P3: one dropout pattern per sequence (F-65)
```text
ROLE AND GOAL
Radar dropout should last a whole training sequence: "this drive has no radar". Today one counter for the whole batch holds a pattern
for 11 steps, but a sequence has 10. From the second sequence on, radar vanishes or returns in the middle of a sequence, and the memory
mixes both. You add a mode that draws the pattern per batch slot, when that slot starts a new sequence. Off by default.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/1v5r_release/R-3_radar_dropout_path.md, integration_package/changesets/_template/*, change sets
  radar_dropout_repair and radar_dropout_ignore (base, if merged).
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/head.py (class ModalityDropout; its call and is_first_frame in SparseDetectionHead.forward), SD/memory_manager.py
  (MemoryState.is_first_frame), SD/sparse_detection_parameters.py (ModalityDropoutParams),
  xtorch_usecases/src/xtorch_usecases/multimodal/modules/training.py (_is_new_sequence, _reset_temporal_state: read only).

FACTS (verify)
- ModalityDropout holds _steady_dropout_counter (int) and _steady_dropouts (3 tensors or None: camera, radar, lidar). It redraws at calls
  0, 11, 22, 33 ... when steady_dropout_iterations = 11. Sequences of 10 frames start at calls 0, 10, 20, 30.
- A draw: values = torch.rand(B); dropped = (values >= 1 - probability) & (values != values.min()); ONE modality for the whole batch.
- temporal_state.is_first_frame is a bool tensor (B,), True where max_track_id == -1. The training module resets single slots when their
  sequence changes. head.forward reads it after the dropout call; it must be read before the fusion head overwrites the state.
- CHECK FIRST: that is_first_frame is False on the second frame of a sequence also when the first frame had no confident box. If it can
  stay True, the slot is drawn twice: report it, it is no reason to stop.
- CHECK FIRST: the real training sequence length in the composed config, and whether all slots start together.

TASK (change set integration_package/changesets/radar_dropout_per_sequence/ with decision record)
1. ModalityDropoutParams: new last field  align_dropout_to_sequence: bool = False . Docstring: "draw per batch slot at the first frame of
   its sequence; steady_dropout_iterations is not used then".
2. SD/head.py, ModalityDropout:
   a. __init__: self._slot_modality: torch.Tensor | None = None      # (B,) int64; -1 = nothing dropped, else 0 camera, 1 radar, 2 lidar
      A plain attribute, NOT a buffer: checkpoints must keep their keys.
   b. def _draw(self, n: int, device) -> torch.Tensor: return torch.rand(n, device=device)     # one place, so tests can replace it
   c. def _get_sequence_aligned_flags(self, inputs, is_first_frame: torch.Tensor):
        - same early exits as _get_modality_dropout_flags_for_training (probability <= 0, one active modality, nothing droppable)
        - B from _get_active_modalities; if self._slot_modality is None or its length != B or its device differs: all slots are "new",
          else new = is_first_frame.bool()
        - u = self._draw(B, device); choice = droppable[torch.randint(len(droppable), (B,))]
          drawn = where(u >= 1 - probability, choice, -1);  slot = where(new, drawn, old)
        - one sample must keep everything (as today): if (slot >= 0).all(): among the new slots take the one with the smallest u, set -1
        - store slot.detach(); for each modality m: flag = (slot == m); return flag[:, None, None, None] if flag.any() else None
   d. forward(self, inputs, is_first_frame: torch.Tensor | None = None): in training and with the switch on: if is_first_frame is None raise
      ValueError("align_dropout_to_sequence needs a temporal state"), else call c. In every other case exactly the code of today.
3. SD/head.py, SparseDetectionHead.forward: compute is_first_frame before the dropout call, pass it, and keep using the same variable later.
4. Config key: ...fusion_head_params.modality_dropout_params.align_dropout_to_sequence=true  (CHECK FIRST in the composed config).

TESTS TO WRITE FIRST (new file test_dropout_per_sequence.py in
xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/ ; take the head_input fixture idea from test_head.py there)
Replace _draw by a function that returns prepared values. probability 0.1 (limit 0.9), droppable (1,).
T1 B = 4, first = [T, T, T, T], u = [.95, .20, .97, .50] -> radar dropped [T, F, T, F], shape (4, 1, 1, 1); camera and lidar None.
T2 nine more calls with first all False, u all .99 -> the same pattern each time.
T3 then first = [T, F, F, T], u = [.30, .99, .10, .99] -> [F, F, T, T] (slots 1 and 2 keep theirs).
T4 B = 2, first = [T, T], u = [.95, .97] -> [F, T]: all would be dropped, the smallest u is kept. Then first = [T, F], u = [.99, .00]
   -> [F, T]: only slot 0 is new, so slot 0 is the one that is kept.
T5 B = 1, u = [.99] -> None (never dropped, as today).
T6 nothing dropped: u all .10 -> (None, None, None).
T7 the old fault, as documentation: switch off, steady_dropout_iterations 11, 40 calls: the pattern object changes at calls 0, 11, 22, 33.
   Sequence 2 is calls 10 to 19: it changes after its first frame.
T8 eval mode and switch off: results equal to the unpatched code for the same seed. state_dict keys unchanged.
T9 switch on and is_first_frame None -> ValueError.

ACCEPTANCE
- pytest on the new file and test_head.py: all pass, no edit of existing tests. One forward + backward step of the head with the switch on.
- Report: files, output, CHECK FIRST answers, and the dropped share over 10,000 synthetic draws with the training batch size, old and new.

DO NOT
- No change of the probability or of steady_dropout_iterations. No distributed code. No edit of training.py. No training, no real data, no
  names. Reference read-only. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- the head is called without a temporal state in the 1v5r training; is_first_frame has another shape; T8 fails; a test fails twice.
```

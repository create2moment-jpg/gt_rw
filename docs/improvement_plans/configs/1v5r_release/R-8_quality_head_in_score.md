# R-8 Quality head into the score (existing code, switched on and wired)

Status and result: [README.md](README.md) of this folder. Class: score quality; S to wire, a head-only fine-tune to test; certainty medium-low. **New plan of 2026-12-28 (verdict).** Related: OPP-15, F-22, R-6.

## Plan
- **Problem and mechanism (code).** The score of a box is its class probability only (`_compute_scores_indices_labels_keep_slot`, `SD/fusion_head.py:126-178`). A well-placed and a badly placed box of the same class rank the same. mAP ranks by score; evil picks one score limit for the best precision x recall.
- **What exists.** `QualityHead` (`SD/fusion_head.py:1488-1522`): two logits per query, centerness and yawness, switched by `FusionHeadParams.predict_quality` (default False, `SD/sparse_detection_parameters.py:207`). Losses `d{i}_loss_centerness`, `d{i}_loss_yawness` (`FusionHeadLoss._compute_quality_losses`, `SD/fusion_head_loss.py:842-917`). Centerness target = `exp(-centre_error / (centerness_base_sigma_m + centerness_relative_sigma * range))`, defaults 1.0 m and 0.05 (`FusionHeadLossConfig`, `SD/definitions.py:654-656`).
- **What is missing.** (1) The two loss names are not in `SparseDetectionTask.subloss_configs` (`SD/task.py`), so uncertainty weighting does not know them (F-22). (2) The decoded score does not use the quality (`_to_box3d_inference_decoding`, `InferenceBoxDecoder`). (3) The head reads `output_queries` without detach (`SD/fusion_head.py:1019`): despite the loss docstring, the quality loss also trains the decoder. A head-only test needs a real freeze, with BatchNorm layers in eval mode.
- **Ruler mismatch.** With the default scale a 1.5 m error at 100 m still gets a target of 0.78. evil judges 1.0 m absolute. So two arms: default scale, and `centerness_relative_sigma = 0.0` (1 m at every range).
- **Evidence.** [read in a paper by the study] centerness alone 46.2/55.7 to 46.3/55.4 mAP/NDS, with yawness 46.9/56.1, position error .581 to .553 ([Sparse4Dv3](https://arxiv.org/pdf/2311.11722)). Small in the source. [H] here: precision at the 1 m working point rises; recall cannot rise (a box that is too far off stays a miss).
- **Change.** P1: wire the losses and an optional product in the decoded score, key `FusionHeadParams.quality_in_score: bool = False`. Decoded score = `sigmoid(class logit) * sigmoid(centerness logit)`. Top-k selection, track birth, memory and track ids keep using the class score (`_compute_max_scores`), so the temporal behaviour does not change. P2: a head-only fine-tune on a frozen checkpoint.
- **Shapes.** `box_quality_logits`: L_dec x (B, Q, 2), channel 0 centerness, channel 1 yawness (`SD/definitions.py:42-48`). Decoded score (B, K), K = `max_detections`.
- **Effect on 1v5r and on GT; export.** 1v5r: one small MLP, one sigmoid, one gather, one multiply; the product needs a 16-bit override like the class score (`_compute_max_scores` shows the pattern). The published score scale drops: `visualization_score_threshold=0.35` (`TC/:266`) and the tracking evaluation `min_threshold=0.3` (`TC/:106`) must be looked at again; evil picks its own limit. GT: the same number is a label confidence and feeds G-9.
- **Cheapest test that can kill it (no training).** Card C10: bounded oracle on stored predictions. If a *perfect* centerness cannot move F1 at 1 m or mAP by more than the interval, stop.
- **Experiment (after C10).** Frozen checkpoint of T-A, only the quality head trains, a fraction of an epoch. Arms: Q0 = no quality in the score; Q1 = default scale; Q2 = `centerness_relative_sigma = 0.0`. Metrics: evil F1 at 1 m with precision and recall apart, project mAP, AP at 0.5 / 1 / 2 / 4 m, by range band. Also: mean predicted centerness against mean true target in 10 bins (is the head calibrated?).
- **Failure signs.** Recall at the best F1 falls (the product pushes good boxes under the limit); predicted centerness nearly constant (the query features carry no error information); gain only in mAP at 0.5 m and none at 1 m.

## Prediction (write before the test)
Precision at the evil working point rises, recall stays within the interval, F1 at 1 m rises by less than the C10 bound. Q2 is better than Q1 beyond mid range and equal near. Track ids and track counts are identical in Q0, Q1 and Q2 (the tracker does not see the product).

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
P1 is below. **Review by Claude before merging.** P2 (freeze everything but the quality head, BatchNorm in eval mode, short fine-tune config): the prompt follows after P1 is reviewed and card C10 shows a material bound; it needs a design decision on how this training code freezes modules.

```text
ROLE AND GOAL
You wire an existing but unused "quality head" of the sparse detector so that (a) its two losses can be trained together
with uncertainty weighting and (b) the decoded box score can optionally be multiplied by the predicted placement quality.
It matters because our scores rank boxes by class confidence only, while the evaluation punishes badly placed boxes.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), worklog/HANDOVER_TARGET.md,
  docs/improvement_plans/configs/1v5r_release/R-8_quality_head_in_score.md, integration_package/changesets/_template/*.
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/fusion_head.py (QualityHead, FusionHeadOutput.box_quality_logits, InferenceBoxDecoder, _to_box3d_inference_decoding,
  _decode_box3d, _compute_scores_indices_labels_keep_slot, FusionHead._compute_max_scores),
  SD/fusion_head_loss.py (FusionHeadLoss._compute_quality_losses), SD/task.py (SparseDetectionTask.subloss_configs),
  SD/sparse_detection_parameters.py (FusionHeadParams), SD/definitions.py (CENTERNESS_CHANNEL, FusionHeadLossConfig),
  SD/head.py (SparseDetectionHead.__init__ builds InferenceBoxDecoder),
  xtorch/src/xtorch/losses/multi_task/uncertainty_weighted_task_loss.py (SublossConfig, UncertaintyLossType),
  tests: xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/test_fusion_head.py, test_fusion_head_loss.py.

FACTS (verify)
- FusionHeadParams.predict_quality: bool = False. When True, FusionHead returns box_quality_logits: a tuple with one
  tensor (B, Q, 2) per decoder layer; channel CENTERNESS_CHANNEL = 0, YAWNESS_CHANNEL = 1. Q counts all non-denoising queries.
- The loss returns keys "d{layer}_loss_centerness" and "d{layer}_loss_yawness" for every decoder layer.
- SparseDetectionTask.subloss_configs() lists d{i}_loss_cls, d{i}_loss_bbox, d{i}_loss_proj, d{i}_dn_loss_cls,
  d{i}_dn_loss_bbox per layer, each SublossConfig(type, post_uw_weight=fusion_head_weight). The quality keys are absent.
- _decode_box3d gets scores, box_indices, labels from _compute_scores_indices_labels_keep_slot(box_logits, ...);
  scores has shape (B, K) and is sigmoid(max class logit) of the K selected queries; box_indices (B, K) indexes the queries.
- The tracker and the memory use FusionHead._compute_max_scores, NOT the decoded score. Do not touch that path.
- CHECK FIRST: build the smallest test model with predict_quality=True and run one training step with uncertainty
  weighting. Record the exact error (expected: an unknown-subloss error). This reproduces F-22; put the message in the report.

TASK (change set integration_package/changesets/quality_in_score/ from _template; decision record needed)
1. SD/task.py, SparseDetectionTask.subloss_configs: inside the existing per-layer loop, if
   self._config.head_config.fusion_head_params.predict_quality is True, add
       f"d{i}_loss_centerness": SublossConfig(UncertaintyLossType.CLASSIFICATION, post_uw_weight=fusion_head_weight)
       f"d{i}_loss_yawness":    SublossConfig(UncertaintyLossType.CLASSIFICATION, post_uw_weight=fusion_head_weight)
   With predict_quality False the returned dict must be equal to today's.
2. SD/sparse_detection_parameters.py, FusionHeadParams: add  quality_in_score: bool = False  with a docstring line; in the
   existing validation raise ValueError if quality_in_score and not predict_quality.
3. SD/fusion_head.py:
   a. InferenceBoxDecoder.__init__: keyword argument quality_in_score: bool = False, stored; pass it on in forward to
      _to_box3d_inference_decoding, which passes x.box_quality_logits[layer_index] (or None) and the flag to _decode_box3d.
   b. _decode_box3d: new keyword arguments box_quality_logits: Tensor | None = None, quality_in_score: bool = False.
      After scores and box_indices are known:
          if quality_in_score:
              if box_quality_logits is None: raise ValueError("quality_in_score needs predict_quality")
              centerness = box_quality_logits[..., CENTERNESS_CHANNEL]            # (B, Q)
              topk_centerness = torch.gather(centerness, 1, box_indices)           # (B, K)
              scores = scores * topk_centerness.sigmoid()
      Follow the squeeze-then-gather pattern already used for box_yaw_rate in the same function (there is a comment on
      why). Nothing else in the function changes: selection, labels and order stay as they are.
4. SD/head.py, SparseDetectionHead.__init__: pass quality_in_score=fh_params.quality_in_score to InferenceBoxDecoder.
5. Config keys, both off by default:
   task_configs.sparse_detection.head_config.fusion_head_params.predict_quality=true
   task_configs.sparse_detection.head_config.fusion_head_params.quality_in_score=true
   CHECK FIRST by printing the composed config that these override paths exist.

TESTS TO WRITE FIRST (new file test_quality_in_score.py beside test_fusion_head.py)
T1 product: call _decode_box3d with B=1, Q=3, one class; class logits [2.0, 0.0, -2.0]; quality logits centerness
   [0.0, 3.0, 0.0] (yawness anything); max_num_detections=3; all other inputs zeros of the right shape.
   quality_in_score False: scores == sigmoid([2, 0, -2]) = [0.8808, 0.5, 0.1192] (tolerance 1e-4), order unchanged.
   quality_in_score True: scores == [0.8808*0.5, 0.5*0.9526, 0.1192*0.5] = [0.4404, 0.4763, 0.0596] (tolerance 1e-4);
   box_indices are the SAME as with False (selection is by class logit).
T2 missing head: quality_in_score True with box_quality_logits None raises ValueError.
T3 params: FusionHeadParams(..., quality_in_score=True, predict_quality=False) raises ValueError (use the parameter
   helper of test_fusion_head.py).
T4 loss list: subloss_configs() with predict_quality True contains d0_loss_centerness and d0_loss_yawness for every
   decoder layer; with False it equals the dict of the unpatched code (compare the key sets and values).
T5 tracker untouched: FusionHead forward in eval mode, same seed and weights, quality_in_score False against True:
   all_track_indices and the returned memory state are torch.equal.
T6 one training step with predict_quality True and uncertainty weighting runs without error and the two quality losses
   are finite (the check that failed in CHECK FIRST now passes).

ACCEPTANCE
- pytest on the new file plus test_fusion_head.py, test_fusion_head_loss.py, test_fusion_head_radar_queries.py: all pass,
  no existing test edited.
- "Identical when off": with both keys False, decoded outputs of patched and unpatched code are torch.equal for one
  fixed seed; an existing checkpoint loads with no missing or unexpected keys.
- Report: the F-22 error message found, files changed, test output, and which existing score limits read the decoded
  score (grep for visualization_score_threshold and min_threshold; list, do not change).

DO NOT
- No training, no evaluation on data, no change of thresholds, sigma values or loss weights, no change of
  _compute_max_scores, the tracker or the memory. No yawness in the score. No edit of existing tests.
- Reference read-only: deliver the change set only. No real data or names. TEST sequences never for training.

STOP AND ASK WHEN
- a named symbol is missing or shaped differently (for example box_quality_logits is not (B, Q, 2));
- the CHECK FIRST step does not fail, or fails for another reason than an unknown subloss;
- T5 fails (the product leaks into tracking); a test fails twice; a file outside the five named ones is needed;
- the export smoke test of the head fails with quality_in_score True.
```

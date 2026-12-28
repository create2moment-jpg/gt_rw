# R-4 Reference refinement per decoder layer (same code as G-7)

Status and result: [README.md](README.md) of this folder. Class: architecture; M (one training); certainty medium. **Full replacement of 2026-12-28 (verdict).**
Changed against the first version: the radar-query content step left this plan (now R-9, it hits an axis defect); the kill test no longer needs a saver change; the expected room is narrower.

## Plan
- **Problem and mechanism (code).** The decoder gets one reference tensor for all layers: `FusionHead.forward` builds `rescaled_positions` once (`SD/fusion_head.py:991`) and passes it as `reference_points` (`:1001`); `TransformerDecoder.forward` hands the same kwargs to every layer (`SD/transformer.py:305-312`). Each layer samples one point at `reference + offset(query)` (`PositionPredictor`, `SD/deformable_cross_attention.py:196-199`). The box centre is `reference + clip(delta, +-10 m)` for every layer (`PredictionHead.forward`, `SD/fusion_head.py:1468`).
- **What limits the gain [H].** (1) The offset is predicted from the query, so layers 2 to 4 can already follow the object. (2) A memory query starts at last frame's predicted box, moved by ego motion and velocity (`SD/fusion_head.py:1096,1115`). So refinement inside a frame mainly helps objects in their first frames and the 256 learned / 32 radar start points.
- **Evidence.** [read in a paper by the study] camera + radar decoder 48.2/56.4 to 49.7/57.2 mAP/NDS ([RCTrans](https://arxiv.org/html/2412.12799v1)); COCO 43.8 to 45.4 AP ([Deformable DETR](https://ar5iv.labs.arxiv.org/html/2010.04159)). Six cameras, 50 m, no such memory start: direction only.
- **Change.** After layer i the reference becomes `detach(reference_i + clip(delta_i))`; layer i+1 samples there; the box of layer i is `reference_i + clip(delta_i)`. Key `FusionHeadParams.decoder_params.refine_reference_points: bool = False` (off = today's graph and today's checkpoints). Files: `SD/sparse_detection_parameters.py`, `SD/transformer.py`, `SD/fusion_head.py`. No new weights.
- **Shapes.** `query` (B, L, C), L = denoising + radar (32) + learned (256) + memory tokens, C = 256 (1v5r) or 512 (GT). `reference_points` (B, L, 3) in metres, vehicle axes x forward, y left, z up. Output per layer unchanged: L_dec x (B, L, 3).
- **Loss.** No new term. `d{i}_loss_bbox` now trains `delta_i` against a moved reference; the detach stops the gradient of layer i+1 at the reference.
- **Effect on 1v5r and on GT; export.** Same code for both. 1v5r: three more small regression branches and adds live in the inference graph; the position chain must stay 16 bit, and new nodes shift the names of the hand-set quantisation overrides (check the override list after export). GT: must still export to ONNX (`GT/model.py:435-443`); static shapes, no new operator type.
- **Not in this plan:** recomputing the query position code from the refined reference (a second switch, only if P1 trains worse than baseline in layer losses); more sampling points (OPP-14); "look forward twice".
- **Cheapest test that can kill it (no training).** Card C9: centre error of paired boxes by track age. If boxes in the first two frames of a track are not clearly worse than later ones at the same range, the start point is not the problem: stop. Card C8: the score with 1 or 2 decoder layers dropped; if 2 layers reach the score of 4, later layers add no localisation and the reason must be understood first.
- **Experiment.** Arm A0 = baseline repeat (training T-A). Arm A1 = the same config, seed and data version with the switch on, from scratch (the shared head learned deltas for a fixed reference, so no fine-tune). Metrics: evil F1 at 1 m, project mAP, centre error of paired boxes by range band and track age (C9 on A1), per-layer `d{i}_loss_bbox`, device latency of the converted model.
- **Failure signs.** `d1..d3_loss_bbox` above the baseline curve at the end of epoch 1; centre error of layer 4 not below layer 2 (C8 on A1); recall of first-frame objects falls; quantised model loses more than the float model gained.

## Prediction (write before the test)
Centre error of paired boxes in track frames 0 and 1 falls; in frames >= 3 it stays the same within the interval. Recall does not fall. The gain shows at 0.5 m and 1 m match distance, because the lever acts on the centre; if only the 2 m and 4 m scores improve, the lever missed its aim. Nothing is claimed about size.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
P1 below is one reviewable change. **Review by Claude is required before merging and before any training.** No P2 until P1 has a result.

```text
ROLE AND GOAL
You implement an off-by-default switch that lets each decoder layer of the sparse detector sample sensor features at the
position the previous layer predicted, not at the first guess. It matters because the release score counts a box that is
1.5 m off as a miss plus a false box, and the same code serves the camera+radar model and the lidar+camera GT model.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4: edits of existing reference files need a decision record),
  worklog/HANDOVER_TARGET.md, docs/improvement_plans/configs/1v5r_release/R-4_reference_refinement.md,
  integration_package/changesets/_template/INTEGRATION.md and changeset.toml.
- Reference (read-only), prefix SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/transformer.py, SD/fusion_head.py, SD/sparse_detection_parameters.py, SD/deformable_cross_attention.py,
  tests: xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/test_transformer.py, test_fusion_head.py.

FACTS (verify each before you edit; lines move, names do not)
- SD/sparse_detection_parameters.py: dataclass TransformerDecoderParams (fields num_layers, use_unet_skip_connections,
  use_norm_layer, num_surviving_queries_per_layer, drop_last_decoder_layers). FusionHeadParams.decoder_params holds it.
- SD/transformer.py: TransformerDecoder.forward(query, *args, **kwargs) loops over the layers and passes the SAME kwargs to
  each; "reference_points" is one of these kwargs. It returns a 3-tuple (query_per_layer, score_per_layer, active_mask_per_layer).
  TransformerDecoderLayer._forward takes reference_points: Tensor (B, L, 3) in METRES and gives it to self._cross_attn.
- SD/fusion_head.py, FusionHead.forward: rescaled_positions = self._position_rescaler(ref_points3d)  -> (B, L, 3) metres,
  vehicle axes x forward, y left, z up. It is passed to self._transformer_decoder(..., reference_points=rescaled_positions, ...)
  and later to self._prediction_head(output_queries, rescaled_positions).
- SD/fusion_head.py, PredictionHead.forward(output_queries, reference_points): for every layer
  position = reference_points + self._reg_position(self._reg_branch(output_query)).clip(min=-10.0, max=10.0).
  ONE PredictionHead is shared by all layers.
- L (tokens) = denoising queries (training only) + radar queries + learned queries + memory tokens. C = 256 or 512.

TASK (work on COPIES inside a new change set folder integration_package/changesets/reference_refinement/, built from _template;
write the decision record the template asks for; never edit the reference in place)
1. SD/sparse_detection_parameters.py, TransformerDecoderParams: add field  refine_reference_points: bool = False
   with a docstring line. In __post_init__ (where the existing asserts are) raise ValueError if refine_reference_points and
   (use_unet_skip_connections or num_surviving_queries_per_layer is not None): the combination is not supported.
2. SD/fusion_head.py, PredictionHead: add
       def position_delta(self, output_query: Tensor) -> Tensor:   # (B, L, C) -> (B, L, 3) metres
           return self._reg_position(self._reg_branch(output_query)).clip(min=-10.0, max=10.0)
   and a constructor argument refine_reference_points: bool = False stored as self._refine. Change forward so that
       ref = reference_points
       for output_query in output_queries:
           reg_features = self._reg_branch(output_query)
           position = ref + self._reg_position(reg_features).clip(min=-10.0, max=10.0)
           outputs_position.append(position)
           if self._refine:
               ref = position.detach()
           ... all other outputs exactly as today, from reg_features ...
   With self._refine False the computation must be the same expressions in the same order as today.
3. SD/transformer.py, TransformerDecoder: store self._refine_reference_points = params.refine_reference_points.
   In forward:
       reference_points = kwargs.pop("reference_points")
       reference_refiner = kwargs.pop("reference_refiner", None)   # Callable[[Tensor (B,L,C), Tensor (B,L,3)], Tensor (B,L,3)] | None
       for i, layer in enumerate(decoder_layers):
           ... existing skip-connection lines unchanged ...
           query, *state = layer(query, *args, reference_points=reference_points, **kwargs, active_token_mask_prev=active_token_mask)
           query = self._norm(query); query_per_layer.append(query)
           if self._refine_reference_points and reference_refiner is not None and i < num_layers - 1:
               reference_points = reference_refiner(query, reference_points).detach()
           ... existing token-halting lines unchanged ...
   The return value stays the same 3-tuple.
4. SD/fusion_head.py, FusionHead.__init__: pass refine_reference_points=params.decoder_params.refine_reference_points to
   PredictionHead. FusionHead.forward: add to the decoder call
       reference_refiner=(lambda q, r: r + self._prediction_head.position_delta(q)) if <flag> else None
   Use a small named method instead of a lambda if tracing / export complains.
5. Config key (off by default):
   task_configs.sparse_detection.head_config.fusion_head_params.decoder_params.refine_reference_points=true
   CHECK FIRST by printing the composed config that this override path exists; do not change any config default.

TESTS TO WRITE FIRST (new file test_reference_refinement.py beside test_transformer.py; reuse its helper get_args for inputs)
T1 off = today: build TransformerDecoder with default params; wrap every layer's forward to record the id() of the
   reference_points tensor it receives; all layers receive the SAME tensor object. state_dict keys of a FusionHead built
   with the flag False and with the flag True are identical (no new weights).
T2 on, stepping: flag True, 4 layers, reference_refiner = lambda q, r: r + 1.0, start reference all zeros.
   Recorded references of layers 0..3 are all-0, all-1, all-2, all-3. The refiner is called exactly 3 times.
T3 detach: refiner returns r + w with w = torch.nn.Parameter(torch.ones(3)). The reference received by layer 1 has
   requires_grad == False.
T4 head: PredictionHead with refine True, 3 layer outputs of shape (2, 5, C), reference zeros (2, 5, 3). Set
   _reg_position weight to 0 and bias to (1, 0, 0) (if _reg_position is a Sequential, set its last Linear).
   Positions are (1,0,0), (2,0,0), (3,0,0). With refine False all three are (1,0,0).
   Gradient: positions[2].sum().backward(); grad of that bias[0] == 2*5 (10.0), not 30.0.
T5 both sides agree: full FusionHead forward in eval mode with the flag True (use the parameter helper of
   test_fusion_head.py); record the reference given to the LAST decoder layer; it equals box_position[-2] of the output
   within 1e-5.
T6 guard: TransformerDecoderParams(refine_reference_points=True, use_unet_skip_connections=True) raises ValueError.

ACCEPTANCE
- Run in the model environment: pytest on test_reference_refinement.py, test_transformer.py, test_fusion_head.py,
  test_fusion_head_radar_queries.py, test_fusion_head_loss.py. All pass; the four existing files pass WITHOUT any edit.
- "Identical when off": with one fixed seed, the FusionHead output tensors of the patched code with the flag False are
  torch.equal to those of the unpatched reference (run both in one script, load the same state_dict). Report the script
  and its output.
- An existing checkpoint loads into the patched model with the flag True with no missing and no unexpected keys.
- ONNX export of the head with the flag True succeeds in the export smoke test that exists for this head (CHECK FIRST
  which one; report its name). Report the node count with flag False and True.
- Report: files changed, test output, the two node counts, anything marked CHECK FIRST and what you found.

DO NOT
- No training, no evaluation on data, no tuning of the +-10 m clip, no change of any default, no recomputing of the
  query position code, no extra sampling points. No edit of an existing test or its limits.
- The reference is read-only: deliver only the change set under integration_package/changesets/reference_refinement/.
- No real data, recording names or places in tests or reports. The 340 TEST sequences are never used for training.

STOP AND ASK WHEN
- a named class, method or field is not found or has another signature; "reference_points" is not a keyword argument
  of the decoder call; the reference is not in metres;
- T1 or the "identical when off" check fails; any test fails twice after one fix attempt;
- a file outside the three SD files, the new test file and the change set folder must be touched;
- the export smoke test fails or the override list of the quantisation config would have to change.
```

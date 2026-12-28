# C7 Radar pooling axis order (unit test)

- Goal: prove or refute by a test that radar-query ROI pooling reads the same map cell as the decoder.
- Files: new test in the workspace, `tests/integration/test_radar_pooling_axis_order.py` (runs in the model environment, imports the reference, changes nothing there).
- Steps: see the prompt.
- Acceptance: the decoder reader returns 1.0; the pooling result is reported as it is (expected today: 0.0).
- Must not: fix the reference (that is R-9 P1). Escalate if the decoder reader does not return 1.0: then the test set-up or the map layout is not understood.

## Result

## Prompt for Copilot (Terra)
```text
ROLE AND GOAL
You write one unit test that checks whether two code paths of the reference read the same cell of a radar feature map.
A static reading says one of them swaps x and y; the option is off today, so only a test can show it.

READ FIRST
- GT_Research_Workspace: AGENTS.md, worklog/HANDOVER_TARGET.md, docs/improvement_plans/configs/1v5r_release/R-9_radar_query_content.md,
  tests/integration/ (CHECK FIRST how existing tests there import the reference and how they are skipped when it is absent).
- Reference (read-only), SD = xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ :
  SD/head.py (class SparseDetectionHead, method _extract_radar_queries), SD/deformable_cross_attention.py
  (class PositionProjector, class DetectionRange is imported there or in SD/fusion_head.py: CHECK FIRST the import path).

FACTS (verify)
- Radar feature maps are [B, C, H, W] with H = vehicle x axis, W = vehicle y axis.
- DetectionRange.as_tuple() returns (x_min, y_min, z_min, x_max, y_max, z_max).
- PositionProjector()(points_xyz, radar_det_range=rng) with points_xyz of shape [B, 1, P, 3] in metres returns a tuple
  with one tensor [B, 1, P, 2] already ordered for torch.nn.functional.grid_sample.
- _extract_radar_queries(self, radar_decoding, radar_features) uses only these attributes of self:
  _num_radar_queries (int), _radar_query_score_threshold (0-d tensor), _radar_query_roi_pooling (bool),
  _roi_min_xy and _roi_max_xy (tensors of 2 values: x, y). radar_decoding needs .center [B, K, 3] and .objectness [B, K, 1].
  It returns an object with .features of shape [B, K, C].

TASK
1. Build the map: m = zeros(1, 1, 50, 20); m[0, 0, 30, 5] = 1.0. Range: x 0..100 m, y -20..20 m, z -5..5 m
   (2 m cells; the hot cell has its centre at x = 61.0 m, y = -9.0 m).
2. Decoder reader: pos = PositionProjector()(tensor([[[[61.0, -9.0, 0.0]]]]), radar_det_range=DetectionRange(...))[0];
   v_dec = grid_sample(m, pos, mode="bilinear", padding_mode="zeros", align_corners=False).flatten()[0]
3. Pooling reader: call the UNBOUND method with a stub self:
       stub = types.SimpleNamespace(_num_radar_queries=1, _radar_query_score_threshold=torch.tensor(0.01),
                                    _radar_query_roi_pooling=True,
                                    _roi_min_xy=torch.tensor([0.0, -20.0]), _roi_max_xy=torch.tensor([100.0, 20.0]))
       dec = types.SimpleNamespace(center=torch.tensor([[[61.0, -9.0, 0.0]]]), objectness=torch.tensor([[[0.9]]]))
       v_pool = SparseDetectionHead._extract_radar_queries(stub, dec, m).features.flatten()[0]
4. Tests:
   test_decoder_reads_hot_cell:        v_dec == 1.0 (tolerance 1e-6)
   test_decoder_other_side_is_empty:   same with y = +9.0 -> 0.0
   test_pooling_reads_hot_cell:        v_pool == 1.0, marked pytest.mark.xfail(strict=True, reason="R-9 axis order")
   test_pooling_today_value:           no assertion on a value; prints v_pool (expected by reading: 0.0)

ACCEPTANCE
- Run pytest on the file in the model environment. Report the four outcomes and the printed v_pool.
- If test_pooling_reads_hot_cell unexpectedly PASSES (strict xfail fails), report that: the static reading was wrong.

DO NOT
- Do not edit the reference, do not fix the method, do not build the full head, no real data.

STOP AND ASK WHEN
- the method uses another attribute of self than the five listed; DetectionRange or PositionProjector cannot be imported;
  test_decoder_reads_hot_cell fails.
```

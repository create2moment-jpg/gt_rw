# R-9 Radar-query content: fix the axis order first, then test content as its own arm

Status and result: [README.md](README.md) of this folder. Class: defect (flag off today) + architecture; S for the fix, M for the arm; certainty: defect high (read, not run), gain low. **New plan of 2026-12-28 (verdict); was step 2 of R-4.** Related: OPP-31.

## Plan
- **Problem and mechanism (code).** `SparseDetectionHead._extract_radar_queries` (`SD/head.py:307-316`) builds the `grid_sample` grid as (x, y). The radar map is [B, C, H, W] with H = x axis and W = y axis (`MM/components/radar/deep_radar_encoder.py:22,171`). `grid_sample` reads the last grid channel pair as (W, H), so it needs (y, x). The decoder does it right: `PositionProjector.forward` stacks `keypoints_yx` (`SD/deformable_cross_attention.py:358`). With `radar_query_roi_pooling=True` the query content would come from a mirrored place.
- **Effect today:** none; `radar_query_roi_pooling = False` (`SD/sparse_detection_parameters.py:214`). **Effect if switched on unfixed:** a content experiment fails for a wrong reason.
- **Two more facts.** The pooling reads the raw radar map (`radar_features`, `SD/head.py:473`), the decoder the embedded one (`self._radar_embedder(...)`, `:482`); the content is projected by its own `nn.Linear(radar_feature_dim=64, C)` (`SD/fusion_head.py:748`). Both readers normalise with the same detection range, so they agree with each other; whether that range equals the map extent in every config is a shared assumption (print both once).
- **Change.** Fix: swap the two grid channels in the pooling, behind no switch (the flag itself is the switch; with the flag off the graph is unchanged). Existing tests check shapes and zero content, not the sampled place (`test_fusion_head_radar_queries.py`).
- **Evidence for the arm.** [read in a paper by the study] mixed query sources with content 54.14/61.33 to 54.88/61.66 ([ConFusion](https://arxiv.org/html/2604.25574v1)); content alone was never isolated. [H] small: the query can sample the same place in layer 1.
- **Effect on GT:** none (radar queries off, `GT/model.py:301`). A lidar heatmap query (G-7) would reuse the fixed function. **Export:** one more bilinear sample of 32 points.
- **Cheapest test that can kill the arm (no training).** How often is a radar-origin query the one that ends as a paired box? Needs query origin per prediction (not saved today). Until then the arm waits for the error table.

## Prediction (write before the test)
Card C7: the decoder reader returns 1.0 at the hot cell, the pooling returns 0.0 today and 1.0 after the fix. For the training arm (later): no change beyond the interval in F1 at 1 m; if there is one, it is in the radar-only sector.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
P1 = the fix. Do card C7 first (it writes the failing test). Review by Claude before merging. The training arm: prompt follows when the error table selects this plan.

```text
ROLE AND GOAL
You fix the axis order of one grid_sample call so that radar-query content is read from the cell where the radar proposal
lies. It matters because the option is off today and would silently read a mirrored place the day someone switches it on.

READ FIRST
- GT_Research_Workspace: AGENTS.md, PROJECT_RULES.md (section 4), docs/improvement_plans/configs/1v5r_release/R-9_radar_query_content.md,
  docs/improvement_plans/cards/C7_radar_pooling_axis_order.md and its result, integration_package/changesets/_template/*.
- Reference (read-only): xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/head.py
  (SparseDetectionHead._extract_radar_queries), .../sparse_detection/deformable_cross_attention.py (PositionProjector.forward),
  xtorch_usecases/src/xtorch_usecases/multimodal/components/radar/deep_radar_encoder.py (docstring: [B,C,H,W], H = x, W = y).

FACTS (verify)
- In _extract_radar_queries: normalized_xy has shape (B, K, 2) with channel 0 = x and channel 1 = y, each in [-1, 1];
  grid = normalized_xy.unsqueeze(2) is given to torch.nn.functional.grid_sample(radar_features, grid, ...).
- grid_sample expects grid[..., 0] to index the LAST map axis (W = y here) and grid[..., 1] the axis before (H = x).
- PositionProjector builds keypoints_yx = stack([xy[..., 1], xy[..., 0]]) for the same kind of map.

TASK (change set integration_package/changesets/radar_pooling_axis/ from _template; decision record needed)
1. In a COPY of head.py, in _extract_radar_queries, replace
       grid = normalized_xy.unsqueeze(2)
   by
       normalized_yx = torch.stack([normalized_xy[..., 1], normalized_xy[..., 0]], dim=-1)   # grid_sample wants (W=y, H=x)
       grid = normalized_yx.unsqueeze(2)                                                      # [B, K, 1, 2]
   Nothing else changes.
2. Move the test of card C7 into the reference test tree beside test_fusion_head_radar_queries.py and remove its
   xfail marker (it must now pass).

TESTS (already written by card C7; expected values after the fix)
- range x 0..100 m, y -20..20 m; map [1, 1, 50, 20], one cell [0, 0, 30, 5] = 1.0; proposal centre (61.0, -9.0, 0.0),
  objectness 0.9: pooled feature == 1.0 (tolerance 1e-6); decoder reader at the same point == 1.0.
- second point (61.0, +9.0, 0.0): both readers return 0.0.

ACCEPTANCE
- pytest on the C7 test and on test_fusion_head_radar_queries.py: all pass, the existing file not edited.
- With radar_query_roi_pooling False (the default) the head output of patched and unpatched code is torch.equal.
- Report: diff of the three lines, test output.

DO NOT
- Do not switch radar_query_roi_pooling on in any config, do not train, do not change which map is pooled.
- Reference read-only: change set only. No real data. TEST sequences never for training.

STOP AND ASK WHEN
- the map layout in the encoder docstring is not H = x, W = y; normalized_xy is not (x, y);
- the C7 test does not fail before the fix or does not pass after it; a second file must be touched.
```

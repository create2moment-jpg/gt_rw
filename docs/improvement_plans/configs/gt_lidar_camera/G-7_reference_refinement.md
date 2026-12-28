# G-7 Reference refinement (code of R-4), then lidar heatmap queries as a separate arm

Status and result: [README.md](README.md) of this folder. Class: architecture; M each; certainty medium-low. **Full replacement of 2026-12-28 (verdict).**

## Plan
- **Problem and mechanism (code).** 896 learned start points with zero content (`SD/fusion_head.py:721,926`, `GT/model.py:222`) plus 256 memory tokens; no query comes from the data; one reference for all four layers (see R-4).
- **Arm 1: refinement.** Exactly the change of R-4, switch `decoder_params.refine_reference_points`. No GT-specific code. It is trained on GT **only if** it showed a gain on 1v5r (training T-C) or the gate below passes.
- **Arm 2: lidar heatmap queries.** A heatmap head on the stride-4 lidar map and a third query group. [read in a paper by the study] heatmap start 60.0 against 46.9 mAP for learned queries ([TransFusion](https://arxiv.org/abs/2203.11496)); that gap comes from a short schedule. [H] with 8 long epochs and memory queries much smaller, mostly new and far objects. Needs a duplicate rule against memory queries. Never in the same run as arm 1.
- **Export.** The GT model must still export to ONNX (`GT/model.py:435-443`): static shapes, top-k of fixed size, no boolean indexing (the radar query code shows the pattern, `SparseDetectionHead._extract_radar_queries`).
- **Effect on 1v5r:** arm 1 is shared. Arm 2 would reuse the query-prepend code of the radar queries (`FusionHead._prepend_dynamic_queries`).
- **Order.** After G-1 and G-2. It moves ahead of G-5 only if G-2 shows that misses, not box errors, dominate.
- **Cheapest test that can kill it (no training).** (a) For manual objects at the first frame of a sequence: distance from the object to the nearest of the 896 start points, for missed and for found objects. If missed objects are not further from a start point than found ones, queries are not the limit. The start points are a parameter of the checkpoint (`_reference_points`, scaled by the detection range): no model run is needed. (b) Card C8 on the GT checkpoint.

## Prediction (write before the test)
Missed objects are further from the nearest start point than found ones only beyond mid range. Arm 1: as in R-4, the gain is in the first frames of a track.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Arm 1: the prompt of R-4 (same change set). Arm 2 waits for: G-2 showing that misses, not box errors, dominate, and check (a) above passing. Prompt follows then.

# G-3 Use the future: offline association, bidirectional pass, smoothing, one size per track

Status and result: [README.md](README.md) of this folder. Class: inference-only; S-M engineering; certainty high for consistency, medium for mAP.

## Plan
- **Mechanism:** the model is causal with one frame of 256 tokens (`GT/:220-221`). Offline, a track seen clearly at t+5 can confirm a weak box at t,
  fill a gap, fix its size and yaw. Published support from memory: Offboard 3D Object Detection (Qi et al., CVPR 2021), DetZero (Ma et al., ICCV 2023),
  CTRL (Fan et al., ICCV 2023). Their gains are on other data; not transferable as numbers.
- **Retrain:** no. Lives in `experiments/` on stored predictions. **1v5r:** not exportable; it is what makes the teacher of topics/gt_to_release.md good.
- **Kill experiment:** on stored GT-model predictions of the manual subset, run forward-only association + RTS smoothing and count: boxes recovered
  in gaps that match a manual label vs boxes added that match nothing. If added-false is at least as large as recovered, stop before the backward pass.
- **Workbench:** a derived run (IF-03 "what if the predictions were different") in its own results folder; the regression check tab lists FIXED / BROKEN.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

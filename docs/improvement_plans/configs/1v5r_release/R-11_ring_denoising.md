# R-11 Denoising negatives in a ring outside the object, scaled with range

Status and result: [README.md](README.md) of this folder. Class: training only; M; certainty medium-low. **New plan of 2026-12-28 (verdict).** Related: OPP-06, OPP-16, F-124, F-23, F-49; training-side follow-up of R-6.

## Plan
- **Problem and mechanism (code).** A denoising query is the label centre plus uniform noise inside the box extent; it becomes background when one axis exceeds `large_displacement_threshold` of the half extent (`QueryDenoising`, `SD/denoising.py:276-306`). So every negative lies inside the object: for a pedestrian a few decimetres from the centre. The model is trained to reject a box that the 1 m ruler would accept, and never sees a negative 1 to 5 m away, where duplicates and near misses live. No scaling with range.
- **Evidence.** [read in a paper by the study] 23.4 to 24.4 mAP, log-range offsets 24.4 against 23.7 ([Far3D](https://arxiv.org/html/2308.09616v2), 150 m data).
- **Change.** Positives inside a small radius, negatives in a ring outside it, both radii growing with range. Off switch in `DenoisingParams`. After F-23 and F-49 (prompts P2 and P1 in G-6), or the effect cannot be separated.
- **Effect on 1v5r and on GT:** same code. **Export:** none (training only).
- **Cheapest test that can kill it (no training).** From the error table: false boxes by distance to the nearest label. No surplus between 1 and 5 m: stop.

## Prediction (write before the test)
Fewer false boxes 1 to 5 m from a label and fewer duplicates; recall unchanged.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: (1) the error table (C4) with the count of false boxes by distance to the nearest label showing a surplus between 1 and 5 m, and (2) the denoising repairs [G-6](../gt_lidar_camera/G-6_repairs_and_ema.md) P1 and P2 being merged. Prompt follows then.

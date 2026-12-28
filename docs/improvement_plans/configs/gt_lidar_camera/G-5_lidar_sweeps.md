# G-5 Multi-sweep lidar, past and future

Status and result: [README.md](README.md) of this folder. Class: architecture / data; M-L; certainty medium-high; depends on G-1.

## Plan
OPP-10 as written. The single largest input-side lever for far and occluded objects, and it needs F-58 settled because it rides on `delta_t`.

## Prediction (write before the test)

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Addition of 2026-12-28 (after the literature study)
- **Limit: 3 to 5 sweeps, past and future, each point with its time offset.** [read in a paper by the study] 74.64 to 76.96 from 1 to 10 frames ([3DAL](https://arxiv.org/abs/2103.05073)); plain stacking peaks at 4 frames and falls after ([MPPNet](https://arxiv.org/abs/2205.05979)). More sweeps smear moving objects.
- **Two things in the same step, or the result is confounded:** the pillar feature that grows with the point count (sum pooling, F-86; `xtorch/src/xtorch/nn/encoders/voxelizers/pointpillars_voxelizer.py:383-386`) and the time channel whose clamp is missing (F-93, `:26-31`).
- **Limits from G-1:** per-point time (fact 4) and ONNX export (fact 5).
- **Cheapest test (no training):** manual objects with fewer than 5 lidar points in one sweep, and how many pass 5 with 3 and with 5 sweeps, by range and speed. Few: stop.
- **Prediction:** the gain is beyond mid range and for slow objects; fast objects do not gain.

## Prompt for Copilot (Terra)
Waits for: facts 1, 4 and 5 of G-1 (NaN in `delta_t`, per-point time, ONNX need) and G-2 showing that misses of objects with few lidar points dominate. Prompt follows then.

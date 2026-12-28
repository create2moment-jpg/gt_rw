# R-12 Camera proposals as queries, placed by radar

Status and result: [README.md](README.md) of this folder. Class: architecture + export; M-L; certainty medium-low. **New plan of 2026-12-28 (verdict).**

## Plan
- **Problem and mechanism (code).** No query comes from the image. A 2D head exists for training only (`SD/head.py:403`, skipped in inference state). Far objects are easy in 2D and hard to reach from 256 fixed points.
- **Evidence.** [read in a paper by the study] 20.3 to 22.4 mAP on 150 m data; 92 more plain queries were 1.5 worse ([Far3D](https://arxiv.org/html/2308.09616v2)).
- **Change.** Keep the 2D head at inference, take a fixed top-K, place each query on the camera ray at the radar peak or at two depths. **Export:** a second head and a second top-k on the device; medium risk; latency budget unknown.
- **Effect on GT:** not planned (lidar proposals are the natural source there, G-7).
- **Cheapest test that can kill it (no training).** Count missed, sensor-supported objects that have a 2D hit of the training-only head but no query start within 4 m. Needs a capture with the 2D head output; a subset is enough. A small share: stop.

## Prediction (write before the test)
The share is larger beyond mid range inside the camera sector than near.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: the error table (C4) selecting this plan (many missed objects that the sensors support), then the count of the cheapest test above. Prompt follows then.

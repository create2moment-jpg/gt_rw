# R-13 Doppler with its line of sight

Status and result: [README.md](README.md) of this folder. Class: radar input, interface change; M + device work; certainty low for a fused model. **New plan of 2026-12-28 (verdict).** Related: OPP-31, W47-R.

## Plan
- **Problem and mechanism (code).** A radar point carries the radial velocity as one number, without the direction it was measured along; the sensor id is loaded but not given to the network (`RadarPypillarsVoxelizer`, feature list in `xtorch_common/.../alliance/definitions.py:62-68`). One cell can mix two radars with different lines of sight.
- **Evidence.** [read in a paper by the study] 39.5 to 43.3 mAP on one radar, radar only ([RadarPillars](https://arxiv.org/html/2408.05020v1)). The same study notes that radar feature gains shrink once a camera is present (38.3 to 39.6, [RadarDistill](https://arxiv.org/html/2403.05061v3)). Ranked 4 by the study; ranked down here.
- **Change.** Two more input channels (radial velocity times cos and sin of the line of sight). The device-side voxeliser must match: an interface change.
- **Effect on GT:** none. **Export:** input layout changes.
- **Cheapest test that can kill it (no training).** From the error table: velocity error of paired moving objects and misses of moving objects in the radar-only sector. Not among the two largest buckets: stop. Offline, no model: fit the velocity of labelled objects from their radar points with and without the direction.

## Prediction (write before the test)
Without the direction the fitted velocity of crossing objects is clearly worse; for objects ahead there is no difference.

## Results
| Date | Config, checkpoint | Score, distance, range | Result with interval | Decision |
|---|---|---|---|---|

## Prompt for Copilot (Terra)
Waits for: (1) the error table (C4): velocity error of moving objects or misses in the radar-only sector among the two largest buckets, and (2) gate R0: the vehicle interface delivers what the input needs (owner question 2). Prompt follows when both hold.

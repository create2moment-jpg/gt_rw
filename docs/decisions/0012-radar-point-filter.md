# 0012: An experimental radar point filter in the capture (mode 3, instance-level wrapper)

- **Status:** Accepted (owner request 2026-12-21: FPs on static roadside clutter; "add the radar point filter ... keeping in mind potential extensions"; also control the scans accumulated).
- **Changes to the reference:** none on disk. One instance attribute (`_create_valid_points_mask`) is set on each radar voxelizer of the built model.

## Context
Sensor Player inspection showed false positives sitting on static, weak, below-ground radar points behind the curb. Whether removing such points removes the FPs (and keeps the TPs) can only be measured by running the model without them. A head-only re-run cannot do it: the saved head inputs already contain the encoded radar.

## Decision
- `--radar-point-filter RULES` (`EVAL_RADAR_FILTER`, GUI field) with a small rule language: conditions `FIELD OP NUMBER` joined by `&`, rules joined by `;`, presets by name. One implementation, `backend/gtdebug_backend/radar_scans/point_filter.py` (stdlib, numpy optional), used by the capture (numpy on the point tensor) and by the Sensor Player's `model_used` column (numpy and pure Python, same results, tested).
- The wrapper calls the model's own mask first and ANDs `~drop` into it, so the model's scan / validity rules and asserts are untouched and "dropped" counts only points the model would have used.
- Point columns come from the model's `RadarPointFeatureIndex`, so a radar feature added to the model is filterable without changing the capture; derived fields are a registry (`DERIVED`). These are the extension points.
- Recorded with counts in `manifest.source.radar_point_filter`; the backend's scan params include the rules in their persistent key (kernel version 3), so cached columns are recomputed.
- Fail loudly (no voxelizer, missing column, filter never called with radar present, `--no-model`). Parallel parts must run the same rules; counts are summed.
- Scans per sensor stay with decision 0008 (`EVAL_RADAR_FRAMES`, 1..12, now a regular field). More than ~12 scans would need the data loader's 0.6 s accumulation window changed (loomy radar processor, and the voxelizer's delta_t normalisation is fitted to that window): out of scope.

## Consequences
- Only radar that goes through `RadarPypillarsVoxelizer` is filtered (the first-frame check counts calls in total, as for decision 0008): a model with another radar path would be filtered partly.
- `scan_age` counts every scan in the cloud, also those the model's own filter drops, so `old_scans` (`scan_age >= 3`) is not "the 3 newest scans the model uses" (use the scans-per-sensor knob for that).
- Runs show it: run selector suffix " · radar filter", an Overview row, a Compare warning when the two runs differ, and a What-if server note.
- One host copy of the point tensor per voxelizer call when the filter is set (no cost when off).
- Not run on the real model yet: the wrapper relies on `PypillarsVoxelizer` calling `self._create_valid_points_mask` (true at the time of writing, not compiled); if the reference changes this, the first-frame check stops the run.

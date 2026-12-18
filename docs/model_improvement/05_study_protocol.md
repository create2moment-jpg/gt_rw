# 05 Study protocol: expectations first, then recompute

Rule: write the expected result **before** running. A result that contradicts the expectation is still a result; record it in `06_ideas_register.md`.

## KPIs per issue (fill the baseline column first)

| Set | KPI | Baseline | Target (proposal) |
|---|---|---|---|
| MI-01 | frame-to-frame yaw change (std) for large vehicles at \|y\| 2-6 m; yaw flips > 30°; predicted paths entering the corridor | measure | −50 % jitter, 0 path intrusions |
| MI-02 | in-corridor false positives (score ≥ 0.35, ≥ 3 frames) per clip | measure | −80 % |
| MI-03 | Pedestrian false positives on vegetation per km; radar-query slots used by static clutter | measure | −50 % |
| MI-04 | \|v\| for GT-static pedestrians; Doppler disagreement; yaw change rate | measure | \|v\| < 0.3 m/s |
| Control | recall in corridor; first-detection range and delay; mAP, mAVE, mAOE per class | measure | no drop > 1-2 %, 0 new AEB-critical misses |

The **control set** holds real AEB targets: stopped vehicles in lane, crossing pedestrians, pedestrians standing in front of hedges, children, cyclists, cut-ins.

## Phase A: collect and tag cases

- Operating point: score ≥ 0.35 and ≥ 3 frames in a row (tracker birth threshold).
- Candidates: unmatched predictions, especially Pedestrian; workbench triggers `unsupported_birth` and `sensor_disagreement` (`../../schemas/README.md` trigger table).
- Tag about 50 by hand: bush / tree trunk / post / grass / hedge / spray / guardrail / **real but unlabelled object**. Use the label-review tool (`../../features/label_quality.md`) so correct detections are not "fixed".

## Phase B: attribution and debug visualisation

- **Debug-only radar fields (tool MI-T-01):** a sidecar in the capture reads the same PCD frame and attaches SNR, the three quality fields, raw `radial_velocity`, the ambiguity interval and the sensor id. Model input is untouched. Built for recordings (`--source scene --radar-debug-fields`, `features/model_capture.md`): the reader's dataset class is subclassed, the raw fields travel beside the model's input and are stored as tensor `s0.radar.debug`.
- **Proof that this changes nothing:** baseline and debug capture on the same sequences give bit-identical predictions (boxes, scores, checksums).
- **Attribution per false positive:**
  - head-only re-runs, **both reported side by side** (W38 B4): `drop_radar` (radar *features* only, the 32 radar query positions are kept) and `radar_off` (radar features **and** the radar queries switched off; approximate, the slots still cross-attend camera features and may enter memory, the reference's dropped-radar path has 256 queries, see `features/head_only_rerun.md`). A box that survives `drop_radar` but not `radar_off` is placed by a radar query and then supported by camera features; one that survives both is camera-driven; one that disappears in `drop_radar` is radar-feature driven;
  - query origin (`slot_type`): radar / learned / memory;
  - camera auxiliary head output.
- **Look at:** points coloured by SNR / quality / Doppler; per-box radar stats; for MI-04 the predicted velocity on the line of sight vs v_r_og.

## Phase C: statistics on about 100 sequences with GT

- **Selection:** stratified, not random: rural and tree-lined roads, highway with guardrails, urban with hedges, rain, night; must contain the control-set objects.
- **Split by sequence:** about 60 for tuning, 40 held out. Thresholds are never chosen and reported on the same sequences.
- **Groups to compare (MI-03):**
  1. vegetation-pedestrian false positives;
  2. real standing pedestrians (the hardest group);
  3. real walking pedestrians;
  4. cyclists;
  5. stationary vehicles (for the vehicle-like clutter).
- **Features per object cluster:** point count; RCS mean and spread; SNR mean / min / max; Doppler spread; angle quality; z spread; scan persistence (share of the 6 scans that contribute); number of radars seeing it; distance to the road edge; over time: heading stability, speed consistency, Doppler-vs-velocity agreement.
- **Readout:** per-feature ROC AUC false positive vs each true group, then a 2-3 feature rule or a small logistic regression; everything split by range bin (SNR falls steeply with range, so any threshold must depend on range) and by day / night.
- **Statistics:** bootstrap confidence intervals **by sequence** (frames of one sequence are not independent). For "no missed targets" use the rule of three: 0 misses out of n means a miss rate below 3/n at 95 % confidence (0 of 300 → below 1 %).
- **Write the expectation first**, e.g. "SNR AUC > 0.8 for vegetation vs standing pedestrians in 20-60 m".

## Phase D: candidate fixes, least invasive first

1. L-POST gates (`03_aeb_information.md`): motion plausibility, Doppler consistency, radar-support veto, yaw smoothing.
2. L-FILT at radar-query placement only: clusters with the vegetation signature do not seed radar queries.
3. L-FILT at the voxelizer input (needs a full rerun with a knob; tool MI-T-04). The recompute path without Loomy (scene source) exists; the knob itself is only designed (off by default, recorded in `source.data.variant`) and must first pass the Loomy-vs-scene parity check.
4. L-ENR + L-DATA: new loomy dataset with the extra fields, hard negatives, retrain.

Inference-only filters (2, 3) are a **directional** test: the model was trained on unfiltered input. Only option 4 gives final numbers.

## Phase E: negative-effect study (before anyone believes the gain)

- **Point level, before a rerun:** share of points inside GT boxes the filter would remove, per class, range bin, static / moving, sensor, weather. Red flags: pedestrians, children, far stationary vehicles, truck sides at grazing angles, rain.
- **Object level, after the rerun, against the same baseline:**
  - recall per class × range × static / moving × FOV sector, each cell within its confidence interval;
  - first-detection range and delay for stopped in-lane vehicles and crossing pedestrians (AEB TTC margin; even 5 m later matters);
  - acceptance delay of the L-POST gates for pedestrians who start walking;
  - mATE / mAVE (removing points can shift centroids), ID switches, track breaks;
  - other false-positive types (guardrail ghosts, gantries) must not get worse.
- **Acceptance, fixed in advance:** the issue KPI meets its target on the held-out set, no recall cell drops beyond its interval, **zero new misses** in the control set.

## Phase F: lock in

The held-out sequences and the control set become a fixed regression suite. Every later change (new dataset, retrain) is reported against the same baseline table.

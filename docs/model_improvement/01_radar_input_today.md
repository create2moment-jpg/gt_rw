# 01 Radar input of the 1v5r model today

Read from the reference (read-only) on 2026-12-18. Config: `S1/` = `MM/configs/model/sparse_detection_temporal_1v5r/model.py`.
Detailed field table: `../sensors/radar.md` §0.1.

## Fields

| Group | Fields | Where |
|---|---|---|
| Loaded and used as features | x, y, z, `radial_velocity_over_ground`, `rcs`, `delta_t` | `XC/datasets/alliance/definitions.py:62` |
| Loaded, used only for filtering / latency | `device_role`, `device_model` | `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py:150-152` |
| Derived per pillar | `x_rel`, `y_rel`, radial distance (from the vehicle origin), `num_points` | voxelizer `DroGridFeatureIndex` :41-58 |
| **In the PCD, not loaded** | raw `radial_velocity`, `signal_to_noise_ratio`, `azimuth_angle_quality`, `elevation_angle_quality`, `radial_distance_and_velocity_quality`, `radial_velocity_range_min/max` (ambiguity interval; Gen7 only) | `../sensors/radar.md` §0.1 |
| **Not in the data at all** | multipath / ghost flag, existence probability, dynamic property, sensor line of sight per point | would have to be computed when building a loomy dataset |

## Pre-processing

- Accumulation: 6 scans per sensor in a 0.6 s window (`XC/.../definitions.py:78-79`); latency cut Gen5 −80 ms, Gen7 −10 ms.
- Ego-motion compensation upstream in the loomy radar processor (odometry, IMU).
- Filters: NaN, latency, `|v_r_og| ≤ 50` m/s, `delta_t` window (the workbench replicates this scan / validity filter per point as `model_used`, with the scan rank as `scan_age`; the used scans are a band set by the latency cut and `k`, see `docs/sensors/radar.md` 3.10; the grid crop and the pillar caps below are not part of it). **No** RCS, SNR, static/dynamic, height or ghost filter.
- Normalisation min-max: RCS [−41, 35.2] dBsm, v_r_og [−50, 50] m/s, `num_points` [0, 70]; z over ±15 m (flagged as a poor fit in the code, voxelizer :126-128).
- Caps: 100,000 points (first N kept), 10 points per pillar, 10,000 pillars.
- Augmentation: fixed radar dropout p = 0.1 (radar only). Noise, RCS-strength and point-dropping augmenters exist in `XC/` but are unused.

## Encoding and fusion

- Pillars 0.5 m → pillar encoder → ResNet + FPN → radar BEV map (`MM/components/radar/deep_radar_encoder.py:108-193`).
- Radar heatmap head → top **32** peaks with score ≥ **0.01**, NMS about 8 m → **positional** radar queries; content is zero, no Doppler (`SD/sparse_detection_parameters.py:211-214`, `radar_query_roi_pooling=False`).
- Deformable cross-attention samples one radar level, one point per query. Camera and radar features are summed: inside the FC1 field (±55.8°) the camera can add but not cancel radar evidence; outside it the evidence is radar only (`../../scenario_study/scenarios/SC-04_clutter_and_ghost_false_positives.md`).

## Temporal and output

- Memory: 1 frame, 192 tokens, constant-velocity propagation with ego pose (`SD/fusion_head.py:1554-1565`). **Yaw is not stored**: it is re-estimated every frame.
- Tracker: birth ≥ 0.35, coast 0.25-0.35, death after > 4 misses (`TC/:421-423`).
- No smoothing of yaw, velocity or size at the output. No NMS; top-256 decoded.
- Heads: yaw as (sin, cos) with L1 loss (weight 0.25 each), velocity (vx, vy) masked by GT `motion_masks` (validity of the label's motion attributes, `SD/gt_builder.py:107-111`).
- Training at 2 Hz, deployment at about 15 Hz (`../../scenario_study/02_operating_conditions.md`).

## What the workbench already has

- `adapters/loomy_direct` export reads **every** PCD radar field (13 Gen5, 15 Gen7), SNR and quality included.
- `backend/gtdebug_backend/radar_scans` (scan age, model scan filter replica) feeds the Sensor Player colour / filter fields, the box scan table, the FP table columns and the radar attribute features `used_share` / `fresh_share` (`features/sensor_player.md`). Only analysis exists: the capture does not record the accumulation `k` (default 6, labelled as assumed; the manifest entry `source.radar_accumulation.voxelizer_frames_per_sensor`, the voxelizer's newest-k scans per sensor, overrides it; the loader may accumulate more scans than that).
- `backend/gtdebug_backend/sensors/stats.py` `box_stats` computes SNR statistics per box when the column exists.
- The model capture (`commands/25_eval_capture.sh`) stores only the loaded fields, so SNR and quality are missing exactly where predictions are. Closing this is tool **MI-T-01** (`06_ideas_register.md`).
- Head-only re-run (`commands/27_head_replay.sh`) can drop radar (`drop_radar`) but cannot change encoders, data or radar pre-processing.

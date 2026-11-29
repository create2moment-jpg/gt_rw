# Sensors knowledge base: classical processing, fusion and tracking for the sparse detector

**Audience:** engineers with classical automotive sensor experience (lidar, radar, camera, fusion, tracking) who want to apply it to the learned sparse 3D detector/tracker (`SD/`) in the reference project:
- **GT model** (offline ground truth, `sparse_detection_temporal_ground_truth*`): cameras + reference lidar, optional radar in `_5v5r1l`.
- **1v5r model** (online, deployed): 1 front camera (FC1) + 5 radars, QNN-quantised.

**What this gives you:** for each sensor phenomenon you already know, (a) how it shows up in the tensors the model *actually* receives, (b) a debugger check or plot that reveals it, and (c) preprocessing, augmentation or model ideas. Classical trackers are compared with the model's MOTR-style query tracking, and concrete hybrid ideas are given.

## Files

| File | Content |
|---|---|
| `lidar.md` | Measurement principle, attributes, artefacts (blooming, multi-echo, weather, ego returns, motion distortion, crosstalk, intensity), classical processing (ground, clustering, L-shape, sweep accumulation). Each item is mapped to the GT lidar path (PointPillars 0.125 m, z ±5 m). |
| `radar.md` | FMCW, resolution, RCS/SNR, CFAR, ghosts (multipath, guardrail, sign bridge), Doppler ambiguity, ego-motion compensation, clutter, elevation, micro-Doppler, interference, quality flags. Each item is mapped to the radar fields actually present in the PCDs and to the 10-feature DRO pillar encoding. |
| `camera.md` | Exposure/HDR, motion blur, rolling shutter, lens, cylindrical projection, calibration and synchronisation, as they affect the camera branch. |
| `fusion_and_tracking.md` | Classical fusion (early/mid/late, track-to-track, covariance intersection, OOSM) and tracking (KF family, IMM, motion models, gating, GNN/JPDA/MHT, RFS/PMBM/GLMB, track scores, existence). Compared with the model's tracking (0.35/0.25, miss tolerance 4, top-K memory), with hybrid ideas. |
| `IDEAS.md` | Ranked list of 32 ideas: problem, classical source, where in the pipeline, GT vs 1v5r applicability, effort, metric, and the workbench statistics/plots needed. **This feeds the planned sensor data explorer** (`../architecture/SENSOR_EXPLORER_DESIGN.md`). |

## How to use

1. **Debugging an FP/FN:** open the sensor file, find the phenomenon ("radar ghost", "blooming"), and run the listed check in the workbench. Each item has the same three parts: *in this model's inputs*, *debugger check*, *ideas*.
2. **Planning an experiment:** go to `IDEAS.md`. It is ranked by expected value per effort, and each idea names the measurement that decides it.
3. **Building the sensor explorer:** the "Workbench statistics" column in `IDEAS.md` and section "Statistics the workbench should support" below form the requirement list.

## Ground truth used for these documents

All code statements were read in the read-only reference project (path aliases below). Statements labelled **(inference)** were not verified directly (for example, behaviour in upstream data conversion that is outside the repository). `project/tmp/` was **not** used as a source.

| Alias | Path in the reference project |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` |
| `XT/` | `xtorch/src/xtorch/` |
| `XC/` | `xtorch_common/src/xtorch_common/` |
| `TD/` | `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy/train/data_lake/` |

## What the model receives: one-page summary

### Lidar (GT)
- **Raw PCD fields** (observed in `TD/*.pcd` headers, e.g. `07450c05...pcd`, `139dfcc0...pcd`): `x y z intensity timestamp`, types `F F F U U`, sizes `4 4 4 4 8`; 350-380k points per frame.
- **Loader** (`XC/datasets/alliance/loader/lidar.py:229-250`): keeps `x, y, z, intensity`; **drops the per-point `timestamp`** and sets `delta_t = NaN` for every point (`:234-235`); filters `|x|, |y| < 300 + 4 m` (`:237-242`); truncates to 460,800 points (`XC/datasets/alliance/definitions.py:32`).
- **Encoder (default GT)**: UNet PointPillars, pillars 0.125 m over x [-96, 192], y [-48, 48], z [-5, 5] m (`MM/configs/geometry.py:124-131`; `MM/components/lidar/definitions.py:61-62`). Per-point features: `xyz, intensity, delta_t` + offset to pillar mean (3) + offset to pillar centre (2) = 10, scaled to [-1, 1]; intensity range [0, 255], delta_t range [-0.1, 0.1] s (`XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:23,31,282-284`). VFE + MAPE (max + attention pooling) (`:309-384`).
- **Intensity** can be zeroed (`zero_out_intensity`, `MM/components/lidar/lidar_encoder.py:137-141`); `True` in the FC1+Innoviz variant (`GT/model.py:822`), reset to `False` by the DLE variant (`GT/model.py:601-606`, finding F-08).
- **Open check (high priority):** the voxeliser treats a point as invalid if *any* channel is NaN (`XT/.../pointpillars_voxelizer.py:131,359`; DLE: `MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:145`). Together with `delta_t = NaN` from the Loomy loader, a static reading suggests that every lidar point could be marked invalid unless something replaces the NaN before the encoder. I did not find such a step in the read path. **Verify with the first explorer check (pillar occupancy > 0)** before trusting any lidar conclusion. See `lidar.md` section 0.

### Radar (1v5r, GT `_5v5r1l`)
- **Raw PCD fields** (observed, e.g. `TD/06fdaffb...pcd`, `TD/16207e1f...pcd`): `x y z radial_velocity_over_ground rcs delta_t device_role device_model radial_velocity signal_to_noise_ratio azimuth_angle_quality elevation_angle_quality radial_distance_and_velocity_quality`, some files also `radial_velocity_range_min radial_velocity_range_max`; 20k-115k points per (accumulated) frame.
- **Loaded** (`XC/datasets/alliance/definitions.py:62-68`): `radial_velocity_over_ground, rcs, delta_t, device_role (sensor id), device_model (generation)`. **Not loaded:** raw `radial_velocity`, `signal_to_noise_ratio`, the three quality fields and the ambiguity range. Truncation at 100,000 points (`:35`; `XC/.../loader/radar.py:154-162`); one observed file has 115,188 points.
- **Voxeliser** (`MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`): keeps the 6 most recent scans per sensor after a per-generation latency cut (Gen5 -80 ms, Gen7 -10 ms), within `delta_t` ∈ [-0.6, 0] s, `|v_r,og| ≤ 50 m/s` (`:206-235`; `XC/.../definitions.py:78-96`). 10 per-point features: `x_rel, y_rel, x, y, z, r, num_points, v_r_over_ground, rcs, delta_t` (`:41-58`), min-max normalised to [0, 1] (`:259-296`); max 10 points per pillar, most recent first (`:158`), max 10,000 pillars.
- **Pillar size:** 0.5 x BEV resolution (`MM/components/radar/deep_radar_encoder.py:138-141`), i.e. 0.5 m for the 1v5r BEV layout at 1.0 m (`R1/:300-305`; `MM/configs/geometry.py:49-56`) (inference: assumes `RadarEncoderParams` goes through `get_deep_radar_net_encoder_config`).
- **Radar queries** (1v5r): top-K centres of a radar BEV heatmap head become extra decoder queries (`SD/head.py:241-305`; `R1/:353`); only positions are used by default (no velocity).
- **Ghost handling:** there is no point-level ghost filter in the read path. `sign_bridge_ghosts_in_training.json` is a **GT-box filter** (labels removed during training, `TC/:321`), not a radar-point filter.

### Tracking
- Constant-velocity propagation of memory reference points (`SD/fusion_head.py:1558-1563`); birth at score ≥ 0.35, miss at < 0.25, coast in [0.25, 0.35), death after more than 4 misses; implicit death when a token falls out of the top-K memory (`../ground_truth/07_inference_and_tracking.md`).

## Statistics the workbench should support (summary)

Detailed per idea in `IDEAS.md`. Minimal set:

1. **Input health:** points loaded vs truncated (lidar 460,800, radar 100,000); NaN fraction per channel; **valid-point fraction after the voxeliser mask**; occupied pillars vs caps (radar 10,000 pillars, 10 points per pillar).
2. **Lidar:** BEV density per range/azimuth bin; points-per-pillar histogram; z histogram with ±5 m cut markers; intensity histogram (raw u32 vs normalised), intensity vs range; ring/elevation structure (if derivable); ego-box point count; timestamp spread per frame (deskew need).
3. **Radar:** per-sensor point count, `delta_t` histogram per sensor (frames kept vs dropped), RCS and SNR histograms, RCS vs range, `v_r,og` histogram and **Doppler-vs-azimuth scatter with the static-world curve**, quality-flag histograms, `radial_velocity_range_min/max` (ambiguity) per sensor, elevation (z) spread vs range.
4. **Per object (GT box / detection):** lidar points in box vs expected, radar points in box, RCS sum, SNR max, **Doppler consistency residual**, number of radar scans (delta_t) contributing, cameras seeing it.
5. **Tracking:** score trajectory per track with 0.25/0.35 bands, miss counter, top-K rank, NIS/innovation of the constant-velocity prediction, ID-switch and fragmentation events, track age at birth/death.
6. **Calibration/sync:** lidar/radar points projected into images; lidar-radar static-point registration residual; per-sensor time offset estimates.

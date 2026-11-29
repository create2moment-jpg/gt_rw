# Sensor data explorer: design (W5)

**Goal:** study the sensor data at every stage it passes through, from what Loomy delivers to what the detection head actually samples. Answer questions such as:
- *Did the model miss this object because the sensors barely saw it?*
- *Is a radar ghost driving this FP?*
- *Which encoder channels are dead?*
- *How does lidar density fall with range in this recording versus the training data?*

This builds on the classical sensor knowledge in `docs/sensors/` (which lists the statistics worth having) and is config-agnostic (decision 0002). Data enters only through Loomy and the config's own data module (decision 0001).

## Stages and what is captured

| Stage | Where in the model (GT example) | What is captured | Size control |
|---|---|---|---|
| S0 Raw inputs | Batch from the Loomy data module (after the config's transforms, before the model) | Lidar points `x,y,z,intensity,(ring/time if present)`; radar points with **all fields as loaded** (e.g. `radial_velocity_over_ground, rcs, snr, delta_t, quality flags`); camera images (downscaled JPEG); ego pose | Points: full in `full` level, otherwise random or stratified subsample (default 20k lidar, all radar) |
| S1 Model-ready inputs | Voxeliser / pillar input (`LidarBevEncoder` input, `RadarBevEncoder` input) | Pillar occupancy map, points per pillar, per-pillar z min/max/mean; radar voxel occupancy | u8/f16 BEV maps at the encoder grid, downsampled for display |
| S2 Encoder outputs | `MultimodalEncoder` outputs per sensor and stride (camera s8/s16, lidar s4/s32, radar s4) | Per-channel statistics `[C, mean, std, min, max, frac_zero]`; channel-L2-norm map; optional PCA-3 colour map; optional raw channels for a selected subset | Stats always (tiny); maps at `full` level |
| S3 Head inputs | After per-sensor embedders (lidar/radar 64→512 before sampling; camera embedder applied after sampling) | Same statistics on the 512-d maps (lidar/radar); calibration embedding per camera (512-d) and its norm | As S2 |
| S4 Sampled evidence | Already captured: per query, layer and feature map sampled vectors (`sensor_norm`, `xattn_w`, `cam_valid`) | (exists) | (exists) |

## Per-object sensor evidence (the key debugging link)

For every GT box and every detection, computed at capture time (or in the backend from S0 points):

| Field | Meaning |
|---|---|
| `lidar_points` | Points inside the (slightly enlarged) box |
| `lidar_points_expected` | Expected count for this class, size and range (from dataset statistics), so the ratio flags under-observed objects |
| `radar_points`, `radar_rcs_sum`, `radar_snr_max` | Radar returns inside the gated box |
| `radar_doppler_consistency` | Agreement between measured radial velocities and the box velocity projected on the line of sight (classical gating) |
| `cams_visible`, `cam_occlusion` | Cameras that see the box centre / corners; label occlusion if present |
| `range`, `azimuth` | For binning |

These feed:
- **FN triage (hypotheses):** "under-observed: 2 lidar points (expected ~40)"; "radar-only evidence"; "outside all camera FoVs".
- **FP triage (hypotheses):** "radar ghost candidate: radar returns without lidar support, inconsistent Doppler"; "lidar blooming candidate: high-intensity cluster near retro-reflector".

As everywhere in the workbench, these are **hypotheses with evidence**, not causes.

## Statistics and plots (workbench "Sensors" tab)

**Per frame**
- BEV point-density heatmap per sensor; points per range bin and per azimuth sector.
- Histograms: lidar intensity, z; radar RCS, SNR, radial velocity, `delta_t`, quality flags.
- Radar Doppler vs azimuth scatter, with the ego-motion curve (static world points lie on it, so deviations are moving objects or ghosts).
- Image thumbnails with lidar/radar points projected (overlay alignment check, V4).

**Per object**
- Evidence card (above) in the FP/FN investigation and the inspector.
- Points-in-box vs range scatter for TP/FN, coloured by class: the detection-vs-observability curve.

**Encoder health**
- Channel statistics table per map (dead or saturated channels, scale per level).
- Channel-norm map overlaid on BEV/image; frame-to-frame stability.

**Run and dataset level**
- Distributions of all of the above across frames, compared between runs or datasets (e.g. GT training data vs a new recording).
- Drift alarms when a statistic moves outside the reference range.

## Schema (planned 1.2, additive)

- **Manifest:** `sensors: [{id, kind: lidar|radar|camera, fields: [names], units, frame}]`, `stages_captured: [S0..S4]`.
- **Tensors:**
  - `s0.<sensor>.points`: f32/f16 `[K, F]`; field order from the manifest.
  - `s1.<sensor>.occupancy`: u8 `[H, W]`.
  - `s2.<map_id>.chstats`: f32 `[C, 5]`.
  - `s3.<map_id>.chstats`: as above.
  - `s2.<map_id>.norm`: u8 `[H, W]`.
- **Frame JSON:** `gt[].evidence`, `detections[].evidence`, `sensor_stats` (small per-frame aggregates for fast run-level plots).
- **Loading:** points are fetched lazily (Range requests); a frame with 20k lidar + 2k radar points in f16 is about 200 KB.

## Implementation plan

1. **Capture S0:** read the batch the model receives (no model change). Record the field names exactly as the loader provides them.
2. **GT-only capture mode** (`--no-model`, decision 0001): S0 + evidence only; works without a checkpoint. **First deliverable.**
3. **Capture S1-S3:** forward hooks on encoder modules; statistics computed on the GPU and moved to the CPU as small arrays.
4. **Backend:** evidence-based hypotheses (`under_observed`, `radar_only`, `radar_ghost_candidate`, `out_of_fov`); sensor-stats endpoints with run-level aggregation.
5. **Frontend:** "Sensors" tab plus evidence cards, all plots computed from the tensors above.
6. **Synthetic generator:** a sensor-points profile so the views can be built and tested before real captures.

**Out of scope for v1:** raw radar spectra (range-Doppler cubes) and raw camera RAW data. The model never sees them, and Loomy does not provide them in these datasets (inference: to be confirmed from the loader).

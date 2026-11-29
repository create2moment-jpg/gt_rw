# Lidar: classical knowledge mapped to the GT model's lidar path

Scope: the reference lidar (`REF_LIDAR`, stream `LIDAR_VELODYNE_EMC`, `XC/datasets/loomy/config/input.py:474-484`) of the GT model, plus the Innoviz front lidar variant (`FRONT_LIDAR`, `:487-497`). Aliases: see `README.md`. **(inference)** = not verified in code.

Each phenomenon in section 3 uses the same three parts:
- **In the inputs:** how it appears in the tensors the model receives.
- **Check:** what a debugger statistic or plot shows.
- **Ideas:** preprocessing, augmentation or model changes.

---

## 0. What the model actually receives (verified path)

```
PCD (x y z intensity:u32 timestamp:u64)                      TD/*.pcd headers
  -> Loomy lidar loader: xyz + intensity, delta_t := NaN     XC/datasets/alliance/loader/lidar.py:229-235
     |x|,|y| < 304 m filter; truncate to 460,800 points      :237-250; XC/datasets/alliance/definitions.py:32
  -> [optional augmenters: none found in GT/base configs]    (inference, see section 5)
  -> LidarBevEncoder: cat(xyz, intensity, delta_t)            MM/components/multimodal_encoder.py:516-522
  -> zero_out_intensity (variant-dependent)                   MM/components/lidar/lidar_encoder.py:137-141
  -> PointPillarsVoxelizer: z in [-5, 5], 0.125 m pillars,    XT/nn/encoders/voxelizers/pointpillars_voxelizer.py
     10 features scaled to [-1, 1], VFE + MAPE pooling        :208-227, 282-284, 309-384
  -> LidarUNet strides 2..32, outputs s4 (0.5 m), s32 (4 m)   MM/components/lidar/lidar_encoder.py:77-86
```

| Item | Value | Source |
|---|---|---|
| Raw fields | `x y z intensity timestamp` (F F F U U; 4 4 4 4 8 bytes) | `TD/07450c05...pcd`, `TD/139dfcc0...pcd`, `TD/15920d64...pcd` headers |
| Points per frame (test data) | 352k, 365k, 379k | same headers (`POINTS`) |
| Max points kept | 460,800 (comment: VLS128 theoretical max) | `XC/datasets/alliance/definitions.py:29-32` |
| Range filter | `|x| < 304` and `|y| < 304` m (square, not radial) | `XC/.../loader/lidar.py:237-242` |
| Volume | x [-96, 192], y [-48, 48], z [-5, 5] m | `MM/configs/geometry.py:124-131`; `MM/components/lidar/definitions.py:61-62` |
| Pillar size | 0.125 m (2304 x 768), one z layer | `XT/.../pointpillars_voxelizer.py:250`; `../ground_truth/05_feature_extraction_and_sampling.md` |
| Per-point features | `x, y, z, intensity, delta_t, dx_mean, dy_mean, dz_mean, dx_centre, dy_centre` | `XT/.../pointpillars_voxelizer.py:282-283` |
| Scaling | xyz by volume extent; intensity [0, 255]; delta_t [-0.1, 0.1] s; all to [-1, 1], not clamped | `:23,31,145-192` |
| Pooling | VFE (amax over points) + MAPE (attention-weighted sum) | `:363-384` |
| Per-pillar point cap | none (dense scatter) for UNet; 10 per pillar, 80,000 pillars, sorted by **intensity** for the DLE variant | `XT/.../pointpillars_voxelizer.py:374-384`; `MM/components/lidar/deep_lidar_encoder.py:187-195`; `MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:33,63` |

### 0.1 Open check: NaN `delta_t` versus the any-NaN validity mask (verify first)

- Loomy path: `features = [intensity, NaN]` for every point (`XC/.../loader/lidar.py:232-235`, comment "Add NaN's as delta_t values").
- UNet voxeliser: `mask_invalid_point = torch.isnan(points).any(dim=-1)` on the concatenated `[x, y, z, intensity, delta_t]` tensor (`XT/.../pointpillars_voxelizer.py:131`, called from `:252-254` with the full point tensor), and again on the point features (`:359-360`).
- DLE voxeliser: `~torch.isnan(points).any(dim=-1)` (`MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:145`).

A static reading says every Loomy lidar point would be invalid, and the lidar map would contain only biases. I found no step that replaces the NaN (searched `XC/` augmenters, `MM/common/data/`, `XT/data/`). Possible explanations: a replacement I did not find, or a data path that does not use this loader. **This must be measured, not assumed:**
- **Check L0 (explorer S1):** fraction of valid points after the voxeliser mask, number of non-empty pillars, and the L2 norm of the lidar s4 map per frame. Expected for a healthy VLS-128 frame: >100k valid points and >50k non-empty pillars at 0.125 m (inference).
- If L0 fails: fill `delta_t` from the PCD `timestamp` (idea L-1 below), which also enables deskewing.

### 0.2 Derived sensor facts (inference)

- 460,800 = 128 channels x 1800 azimuth steps x 2 returns. This matches a VLS-128 at 10 Hz with 0.2° azimuth resolution in **dual-return** mode. The observed 350-380k points (dual return minus no-returns) are consistent with this. Consequence: the cloud probably contains **first and strongest/last echoes without a return-index field** (section 3.2).
- Points per 0.125 m pillar along one ring: azimuth spacing is r·Δφ = r x 3.5 mm/m at 0.2°. So about 3.6 columns per pillar at 10 m, 1 at 36 m, and a pillar is hit by every second to third column at 100 m.
- Ground ring spacing for a sensor at height h ≈ 2 m (assumed roof mount): Δd ≈ r²·Δθ/h. With Δθ ≈ 0.11° (finest VLS-128 spacing near the horizon), that is 0.9 m at 30 m and 2.4 m at 50 m. Ground is therefore striped, not uniformly dense, at range.

---

## 1. Measurement principle (brief)

- **Pulsed time-of-flight** (Velodyne, most mechanical/MEMS lidars): range R = c·Δt/2. The receiver thresholds the return waveform, and peak detection gives one or several echoes. Range noise is typically 2-3 cm (1σ). **Range walk:** strong returns trigger earlier, which biases range by amplitude. This is relevant for retro-reflectors.
- **Scanning:** a mechanical spinning head (VLS-128: 128 lasers at fixed elevations, rotating at 5-20 Hz) or MEMS/flash (Innoviz: MEMS scanning, raster pattern, different timing per point). Each point is measured at its own time, so a "frame" is not a snapshot.
- **Beam divergence:** the footprint grows with range (e.g. ~3 mrad divergence gives a 30 cm footprint at 100 m). Edges produce **mixed pixels**, i.e. points between foreground and background ("edge spray", "comet tails").
- **Intensity / reflectivity:** received power depends on target reflectance, range (~1/R² for extended targets), incidence angle (Lambertian cos θ), atmospheric attenuation, and per-channel gain. Velodyne reports *calibrated reflectivity* 0-255, where 0-100 is diffuse and 101-255 is retro-reflective (Velodyne manual convention; inference for this sensor and its configuration).
- **Wavelength:** 905 nm (Velodyne, Innoviz) or 1550 nm. 905 nm is less affected by water absorption but limited by eye safety. 1550 nm reaches further but suffers more in rain and from wet surfaces.

## 2. Point attributes: available vs used

| Attribute | Classical use | In PCD | Loaded | In model features |
|---|---|---|---|---|
| x, y, z | geometry | yes | yes | yes (+ offsets to pillar mean/centre) |
| intensity / reflectivity | lane markings, signs, plates, material, retro-reflector detection | yes (u32) | yes | yes, scaled /255; zeroed in Innoviz variant |
| timestamp (per point) | deskew, sync, sweep accumulation | yes (u64) | **no** | `delta_t` slot exists but is NaN (section 0.1) |
| ring / laser id | ground segmentation per ring, per-channel intensity calibration, range image | **no** (inference: could be recovered from elevation angle) | no | no |
| return index (first/last/strongest) | rain/fog/vegetation filtering, glass | **no** | no | no |
| azimuth / range | range-image processing | derivable | - | the radial distance r is derived per point |

---

## 3. Artefacts and failure modes

### 3.1 Blooming and retro-reflectors
**Physics.** Retro-reflectors (traffic signs, licence plates, reflective vests, road studs, guardrail reflectors) return so much energy that the receiver saturates. Detectors in neighbouring angles also fire, and pulse stretching smears the echo. The result is a **halo or ghost points around the reflector at about the same range**, sometimes a "ghost wall" spanning several degrees. Saturation also causes **range walk** (biased range) and inflated apparent size (Kashani et al. 2015; Velodyne application notes).

**In the inputs.**
- High-intensity points (near 255) surrounded by low-intensity points at the same range. In BEV this is an arc of pillars at one radius.
- Behind a vehicle with a reflective plate it can widen the rear face by tens of centimetres.
- Overhead signs and gantries above z = 5 m are cut away; low signs remain.
- In the DLE variant, points are sorted by intensity within a pillar (`deep_lidar_encoder.py:194`), so saturated points are always kept first.

**Check.**
- Intensity histogram per frame, with the fraction of points ≥ 250.
- BEV map of max intensity per pillar.
- **"Same-range angular neighbourhood" detector:** for each high-intensity point, count points within ±2° azimuth and ±0.3 m range. A ratio far above the local ring density flags blooming.
- In FP triage: an FP box near a sign or plate with high max intensity (hypothesis "lidar blooming candidate" in `../architecture/SENSOR_EXPLORER_DESIGN.md`).

**Ideas.**
- Preprocessing: tag (not delete) bloom candidates with a binary per-point feature.
- Augmentation: synthesise halos around high-intensity points.
- Model: give the encoder `max_intensity` and `intensity_std` per pillar explicitly. MAPE can learn this, but a clean statistic helps with quantisation (1v5r has no lidar, so this only matters for GT).

### 3.2 Multi-echo (dual return)
**Physics.** A beam that partially hits an edge, vegetation, rain, glass or dust produces several echoes. Dual-return mode reports the strongest and last echoes. When they coincide, the sensor reports one point (or a duplicate, depending on the sensor).

**In the inputs (inference, section 0.2).**
- Up to two points per beam, with no index telling which is which.
- Near-range rain/dust echoes appear together with the true surface behind them.
- Glass: the first echo comes from the window, the last from the interior.
- Vegetation: volumetric clouds of points.
- The 0.125 m pillars with offset-to-mean features see this as a large z/xy spread inside a pillar.

**Check.**
- Duplicate-direction rate: points whose (azimuth, elevation) agree within half a step.
- Range difference of such pairs.
- The ratio of points to 230,400 (single-return maximum) per frame.

**Ideas.**
- If the conversion can expose the return index, load it as a feature (classical: last return through vegetation, first return for obstacles).
- Otherwise, compute "is_secondary_echo" in the loader from direction duplicates (an approximation).
- For GT labels, a cloud of first echoes in rain should not count as object support.

### 3.3 Rain, fog, snow, spray, exhaust
**Physics.**
- **Fog:** backscatter near the sensor produces a dense shell of low-intensity points within a few metres; maximum range and intensity drop (Bijelic et al. 2018).
- **Rain:** sparse random near-range points; wet roads reflect specularly, giving missing ground returns and mirrored points below the road.
- **Snow:** random near-range points, plus clumps of falling and blowing snow (Charron et al. 2018; Hahner et al. 2022).
- **Spray** from leading vehicles' tyres on wet roads: a dense cloud behind and beside wheels, 0.3-2 m high. It can be classified as an obstacle and is a classic highway FP for lidar.
- **Exhaust plumes** in cold weather behave like spray.

**In the inputs.** Extra points within roughly 0-15 m with low intensity. Spray appears behind vehicles, often extending the vehicle's rear (longer boxes) or producing separate FP boxes. Fewer far-range points.

**Check.**
- Per frame: near-range (r < 15 m) point count outside GT boxes, and the fraction of isolated points (radius outlier: fewer than k neighbours within 0.3 m).
- Max range of the 99th-percentile point.
- Mean intensity vs range curve compared with a dry-weather reference. A drift alarm here is a weather proxy.
- Per box: the length error of vehicles in rain strata, and points behind the rear axle outside the box.

**Ideas.**
- Augmentation: physics-based fog simulation (Hahner et al. 2021) and snowfall simulation (Hahner et al. 2022). `XC/datasets/common/augmenter/global_noise_in_air.py` exists, but its core function targets radar points (`:174`, "reduces its RCS"). A lidar version is needed.
- Preprocessing: DROR (dynamic radius outlier removal, Charron et al. 2018) as a **tag feature** rather than deletion. Deletion would remove real sparse far points.
- Model: a per-frame weather/visibility embedding (for example near-range noise density) added to the lidar map as a constant channel, so the model can down-weight lidar in bad weather.

### 3.4 Ego-vehicle returns and mounting structures
**Physics.** Roof-mounted lidars see parts of their own vehicle (roof, mirrors, hood, roof rack, mounting brackets) and the sensor's own housing. These points are static in the vehicle frame and form a fixed pattern.

**In the inputs.** A fixed pattern of pillars around the ego footprint, present in every frame. In this model, ego-box points may also lead to FP detections at range 0-3 m, or bias near-range anchors. No ego filter was found in the loader or voxeliser (inference: none is applied).

**Check.**
- Point count inside the ego bounding box, from vehicle geometry (`XC/datasets/alliance/loader/vehicle_geometry.py` exists).
- Average occupancy over many frames in the vehicle frame. Static hot pillars near the ego vehicle are self-returns.
- FPs within 3 m of the ego box.

**Ideas.** Crop the ego box (± margin) in the loader. It is cheap and deterministic. Keep a statistic so mounting changes are noticed.

### 3.5 Motion distortion, rolling scan and deskewing
**Physics.**
- A spinning lidar at 10 Hz scans for 100 ms per sweep. At 30 m/s ego speed, the sensor moves 3 m during one sweep, so static structure has a **seam** (discontinuity) where the sweep starts and ends.
- Moving objects are captured at a time that depends on their azimuth. Relative to a frame reference time t_ref, an object at azimuth φ is measured at t_ref + Δt(φ), where Δt ∈ [-50, 50] ms or [0, 100] ms depending on convention. Its position is therefore biased by v_rel·Δt: up to 3 m for 30 m/s relative speed.
- An oncoming car (60 m/s relative) seen at the seam can appear doubled or cut.
- **Deskewing:** transform each point with the ego pose at its own timestamp into the frame at t_ref, using odometry/IMU interpolation. This fixes static structure only; moving objects still need their own velocity (classical: track-based compensation).

**In the inputs.**
- The PCD has per-point `timestamp`. Whether the conversion already deskewed the ego motion is **unknown (inference)**.
- The loader drops the timestamp, and the delta_t channel is NaN, so the model cannot learn azimuth-dependent timing.
- The voxeliser comment notes that "the reference lidar timestamp is not always earlier than the reference timestamp ... positive delta_t could be expected" (`XT/.../pointpillars_voxelizer.py:26-31`). Lidar and other sensors are therefore known to be offset in time.

**Check.**
- Per frame: `timestamp.max - timestamp.min` (should be about 100 ms), and the azimuth of the seam (where timestamp wraps).
- Static-structure step at the seam: fit a line to a wall or guardrail on both sides and report the offset. If it is about v_ego x 0.1 s, the data is not deskewed.
- Per box: velocity-dependent centre bias of lidar-only detections vs camera projection, stratified by azimuth (front vs rear vs seam).

**Ideas.**
- **L-1:** fill `delta_t = (timestamp - t_ref)` in the loader. The voxeliser already scales delta_t to [-0.1, 0.1] s.
- Deskew the ego motion in the loader using odometry (static world becomes exact).
- For GT labels (offline): use the track velocity to compensate object points (iterate detection → velocity → per-object deskew → re-fit). This is standard practice in offline auto-labelling (inference for this pipeline).
- Check that camera and lidar label time references agree.

### 3.6 Crosstalk and interference
**Physics.** Pulses from other lidars, or the sensor's own channels (inter-channel crosstalk), are accepted as echoes. They produce isolated spurious points at random ranges, sometimes in rings or sector patterns. Direct sunlight raises the noise floor and causes false near-range points and reduced range when the sensor faces the sun.

**In the inputs.** Isolated single-point pillars, often in free space. With pillars and max-pooling, one spurious point creates a non-empty pillar with zero z-spread.

**Check.**
- Isolated-point fraction (no neighbour within 0.5 m) per azimuth sector and over time. Sector spikes towards the sun or towards other test vehicles are the signature.
- Count of single-point pillars far from any GT box.

**Ideas.**
- Tag isolated points.
- Augmentation: inject random isolated points at low intensity (cheap, robustness).

### 3.7 Ground
**Physics.** Ground returns are the majority of points within about 40 m. Classical pipelines remove the ground first because it confuses clustering. Ground is not planar: slopes, road crown, kerbs, ramps.

**In the inputs.** The z range [-5, 5] m keeps all ground (inference: the vehicle frame origin is near the ground, so ground is at z ≈ 0 m). With a single z layer per pillar, ground and object points in the same pillar are pooled together. Only the offset-to-mean features (dz) separate them, so low objects (kerbs, children, debris, tyres) mix with ground.

**Check.**
- z histogram (global and per range bin).
- Per-pillar `z_min`, `z_max` maps.
- Fitted ground height vs range (slope/crown).
- For FN of small objects: height above local ground of the GT box bottom.

**Ideas.**
- **Height-above-ground feature:** estimate the local ground z_g(x, y) classically (section 4.1) and add `z - z_g` as an extra per-point feature. This is cheap and robust on slopes and ramps, where absolute z is ambiguous.
- Or add ground/non-ground as a binary feature.
- Do not delete the ground: it carries free-space information.

### 3.8 Intensity calibration and its unreliability (`zero_out_intensity`)
**Physics.** Intensity is a product of reflectance, range, incidence angle, per-channel gain, temperature, wetness, dirt, and sensor model/firmware. Per-laser gain differences show up as rings with different intensity (Levinson and Thrun 2010). Different lidar models (Velodyne vs Innoviz) use different scales and semantics. Wet asphalt is darker, and wet lane markings change contrast. Intensity transfers poorly across sensors.

**In the inputs.**
- Scaled with a fixed [0, 255] range (`XT/.../pointpillars_voxelizer.py:23`).
- Values above 255 (the PCD stores u32) would exceed [-1, 1] unclipped.
- The FC1+Innoviz variant zeroes intensity (`GT/model.py:822`), presumably because Innoviz intensity does not match the Velodyne-trained statistics (inference). The DLE variant re-enables it (F-08).
- With `zero_out_intensity=True`, the DLE intensity sort (`deep_lidar_encoder.py:194`) becomes a tie, so the kept 10 points per pillar depend on the stable sort order, i.e. the load order (inference).

**Check.**
- Raw intensity histogram per sensor model and recording (range of values, max > 255?).
- Intensity vs range and vs ring (or elevation bin).
- Intensity on a known material (lane marking vs asphalt contrast) over time, as drift and weather detection.
- Ablation: evaluate the same checkpoint with intensity zeroed at inference. A large drop means the model relies on intensity and is exposed to sensor changes.

**Ideas.**
- Range and incidence normalisation: I' = I·(R/R0)² / cos θ, with θ from local normals. Or per-sensor histogram equalisation / quantile normalisation computed over the recording.
- Intensity dropout augmentation (randomly zero or scale intensity per frame) instead of a fixed switch. The model then works with and without intensity.
- Clamp before scaling.

### 3.9 Sparsity vs range
**Physics.** Points on an object scale approximately with 1/R² (both angular dimensions). A car at 10 m receives thousands of points, at 100 m a few dozen, at 150 m a handful. Small and dark objects fall below detection range earlier.

**In the inputs.**
- At 0.125 m pillars, far objects occupy isolated pillars with 1 point each, so offset features are degenerate.
- The s4 (0.5 m) and s32 (4 m) UNet outputs integrate this, but the first convolutions see a very sparse grid.
- The detection range extends to x = 192 m, where VLS-128 returns on dark cars are very sparse (inference).

**Check.**
- **Points-in-box vs range scatter by class, coloured TP/FN** (the detection-vs-observability curve).
- Pillar occupancy vs range ring.
- Expected points per class and range from dataset statistics, with an "under-observed" flag (see the explorer design).

**Ideas.**
- Range-dependent pillar size (cylindrical or log-range grids). Classical radar/lidar grids often use polar cells.
- Multi-sweep accumulation (section 4.4) for far range in GT.
- Label policy for GT: down-weight or ignore labels with fewer than N points, unless they are camera-confirmed.

### 3.10 Occlusion and shadows
**Physics.** Every object casts a shadow (no returns) behind it. Classical occupancy grids distinguish *free* (ray passed through), *occupied*, and *unknown* (shadowed). An empty pillar can mean "free" or "not observed"; these are not the same.

**In the inputs.** Empty pillars all look the same. Partially occluded objects have points only on the visible faces, which classical L-shape fitting handles explicitly.

**Check.**
- Visibility map by ray-casting from the sensor origin.
- Per GT box: fraction of the box footprint in shadow.
- FN rate vs occlusion fraction.

**Ideas.** Add a **visibility (free/unknown) channel** computed by ray-casting in the loader (Hu et al. 2020 showed gains from this on PointPillars-style detectors). For GT, the visibility channel also helps tell real negatives from unobserved areas when generating labels.

### 3.11 Mounting and calibration drift
**Physics.** Extrinsic errors in yaw, pitch and roll grow linearly with range: 0.2° error gives 0.35 m at 100 m. Thermal and mechanical drift, or a re-mounted sensor after maintenance, cause step changes between recordings.

**In the inputs.** A pitch error appears as a tilted ground (z vs x slope). A yaw error appears as a lateral offset growing with range, and as a lidar-camera misalignment at range.

**Check.**
- Per recording: ground-plane pitch/roll fitted at 5-30 m.
- **Lidar-to-image projection overlay** with an edge-alignment score.
- Lidar vs radar static-point registration (radar static points with `|v_r,og| ≈ 0` against lidar surfaces).
- Drift alarm per recording.

**Ideas.**
- Online extrinsic check (classical targetless lidar-camera calibration, e.g. Levinson and Thrun 2013).
- Augmentation: small random extrinsic perturbations (rotation ±0.2°, translation ±5 cm) per sensor, to make the fusion robust.

### 3.12 Timestamp synchronisation
**Physics.** Each sensor has its own clock and capture timing. Lidar frames are spread over 100 ms, camera exposures last microseconds to milliseconds (with rolling-shutter line delays), and radar scans have their own cycle (~50-60 ms, inference) and latency. Fusing without time alignment produces position offsets of v·Δt.

**In the inputs.** Not represented for lidar (delta_t NaN). The comment at `XT/.../pointpillars_voxelizer.py:26-31` indicates lidar time later than the reference time in the test conversion.

**Check.** Per frame: lidar `timestamp` median vs the frame reference timestamp. Moving-object offsets between lidar-only and camera-only detections, as a function of radial and tangential velocity (the slope gives the effective time offset).

**Ideas.** L-1 (fill delta_t). Compensate the time offset per sensor in the loader using ego motion. For GT labels, define one label timestamp and propagate boxes to it with the track velocity.

---

## 4. Classical processing and how it maps to this model

### 4.1 Ground segmentation
Methods:
- RANSAC plane fit (Fischler and Bolles 1981).
- Piecewise line fitting per angular segment (Himmelsbach et al. 2010).
- Ground plane fitting with seeds (GPF, Zermas et al. 2017).
- Range-image based (Bogoslavskyi and Stachniss 2016).
- Elevation maps with min/max z per cell.

**Mapping:** produce `z_g(x, y)` at 0.5-1 m cells, then add the per-point feature `z - z_g` and the per-pillar `is_ground` ratio. On GPU, the min-z of each pillar followed by a morphological/median filter is a cheap approximation.

### 4.2 Clustering
Methods:
- Euclidean clustering with a k-d tree (PCL, Rusu and Cousins 2011).
- DBSCAN (Ester et al. 1996).
- Connected components in the range image (Bogoslavskyi and Stachniss 2016).

**Mapping:**
- As a **debug/proposal tool**, not a model input: clusters with enough points but no detection are FN candidates, and detections without a supporting cluster are FP candidates.
- For GT: cluster-based query proposals (an extra query set, like the radar queries in 1v5r) could fix the "learned anchors only" recall limit (`../ground_truth/01_architecture_overview.md`, assumption 1).

### 4.3 L-shape and box fitting
Methods:
- Search-based L-shape fitting with an area, closeness or variance criterion (Zhang et al. 2017).
- Minimum-area rectangle.
- Edge/visible-face based fitting with occlusion reasoning.

**Mapping:**
- **Yaw and size sanity check for GT:** fit an L-shape to the in-box points of each prediction and compare yaw/size. Large disagreement with many points is a label-quality or model error flag.
- **Refinement stage (offline only):** refine predicted boxes by L-shape on in-box points (like an ICP-style refinement in offboard pipelines).

### 4.4 Sweep accumulation
**Classical practice:** accumulate N past sweeps after ego-motion compensation, and append Δt per point (nuScenes uses 10 sweeps with a time-lag channel, Caesar et al. 2020; CenterPoint, Yin et al. 2021).

Moving objects leave trails, which the Δt channel lets the network interpret as velocity. **Offline**, future sweeps can be used too (Offboard 3D detection, Qi et al. 2021).

**Mapping:**
- The GT model currently uses one sweep plus query memory (inference from the NaN delta_t). Accumulating ±2-5 sweeps with delta_t for the **GT model** is probably the single largest input-side gain for far and sparse objects, and for velocity.
- 1v5r: not applicable (no lidar). Radar already accumulates 6 scans (`radar.md`).

### 4.5 Outlier filtering and downsampling
- Statistical outlier removal (SOR) and radius outlier removal (ROR); DROR for snow (Charron et al. 2018).
- Voxel-grid downsampling.

**Mapping:** tag features rather than deletion (deletion biases far range). Downsampling is not needed (the UNet has no point cap).

---

## 5. Augmentations available in the library (not configured in GT/1v5r, inference)

The library contains `global_affine_transformation.py`, `global_dropping.py`, `global_jitter.py`, `global_noise_in_air.py`, `global_strength_reduction.py` and `pcd_instance_dropout.py` in `XC/datasets/common/augmenter/`. No use was found in `GT/` or the base sparse-detection temporal config (`MM/configs/model/sparse_detection_temporal/model.py`), and `R1/:444` sets `train_transforms=[]`.

Classical-sensor-motivated candidates:
- intensity dropout (3.8);
- small extrinsic perturbations (3.11);
- fog/snow/spray simulation (3.3);
- isolated-point injection (3.6);
- object point dropout to simulate occlusion (`pcd_instance_dropout.py`, 3.10).

## 6. Debugger checklist (lidar)

| ID | Check | Reveals |
|---|---|---|
| L0 | valid points after voxeliser mask; non-empty pillars; s4 map norm | NaN-delta_t invalidation (0.1) |
| L1 | points loaded vs 460,800 cap; points dropped by the 304 m filter | truncation |
| L2 | BEV density per range/azimuth; occupancy vs range | sparsity, sector failures, sun/crosstalk |
| L3 | z histogram with ±5 m markers; per-pillar z_min/z_max | ground, cut-off objects, pitch error |
| L4 | intensity histogram (raw), vs range, vs elevation bin | calibration, saturation, sensor change |
| L5 | high-intensity same-range halo detector | blooming |
| L6 | near-range isolated/low-intensity points outside boxes | rain, fog, snow, spray |
| L7 | ego-box point count; static hot pillars | self-returns |
| L8 | timestamp spread; seam offset on static structure | deskew need, sync |
| L9 | points-in-box vs range, TP/FN by class | observability limit |
| L10 | lidar-to-camera overlay alignment score; lidar-radar static registration | calibration drift |

## References

- Fischler, M. A., Bolles, R. C. "Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography." Communications of the ACM, 1981.
- Ester, M., Kriegel, H.-P., Sander, J., Xu, X. "A density-based algorithm for discovering clusters in large spatial databases with noise." KDD 1996.
- Himmelsbach, M., v. Hundelshausen, F., Wuensche, H.-J. "Fast segmentation of 3D point clouds for ground vehicles." IEEE Intelligent Vehicles Symposium 2010.
- Levinson, J., Thrun, S. "Unsupervised calibration for multi-beam lasers." International Symposium on Experimental Robotics (ISER) 2010.
- Levinson, J., Thrun, S. "Automatic online calibration of cameras and lasers." Robotics: Science and Systems 2013.
- Rusu, R. B., Cousins, S. "3D is here: Point Cloud Library (PCL)." ICRA 2011.
- Kashani, A. G., Olsen, M. J., Parrish, C. E., Wilson, N. "A review of LIDAR radiometric processing: from ad hoc intensity correction to rigorous radiometric calibration." Sensors, 2015.
- Bogoslavskyi, I., Stachniss, C. "Fast range image-based segmentation of sparse 3D laser scans for online operation." IROS 2016.
- Zermas, D., Izzat, I., Papanikolopoulos, N. "Fast segmentation of 3D point clouds: a paradigm on LiDAR data for autonomous vehicle applications." ICRA 2017.
- Zhang, X., Xu, W., Dong, C., Dolan, J. M. "Efficient L-shape fitting for vehicle detection using laser scanners." IEEE Intelligent Vehicles Symposium 2017.
- Bijelic, M., Gruber, T., Ritter, W. "A benchmark for lidar sensors in fog: Is detection breaking down?" IEEE Intelligent Vehicles Symposium 2018.
- Charron, N., Phillips, S., Waslander, S. L. "De-noising of lidar point clouds corrupted by snowfall." Conference on Computer and Robot Vision (CRV) 2018.
- Lang, A. H., Vora, S., Caesar, H., Zhou, L., Yang, J., Beijbom, O. "PointPillars: Fast encoders for object detection from point clouds." CVPR 2019.
- Caesar, H. et al. "nuScenes: A multimodal dataset for autonomous driving." CVPR 2020.
- Hu, P., Ziglar, J., Held, D., Ramanan, D. "What you see is what you get: Exploiting visibility for 3D object detection." CVPR 2020.
- Hahner, M., Sakaridis, C., Dai, D., Van Gool, L. "Fog simulation on real LiDAR point clouds for 3D object detection in adverse weather." ICCV 2021.
- Hahner, M. et al. "LiDAR snowfall simulation for robust 3D object detection." CVPR 2022.
- Qi, C. R. et al. "Offboard 3D object detection from point cloud sequences." CVPR 2021.
- Yin, T., Zhou, X., Krähenbühl, P. "Center-based 3D object detection and tracking." CVPR 2021.
- Zhou, S. et al. "FastPillars: A deployment-friendly pillar-based 3D detector" (cited in `deep_lidar_encoder.py:128` for the DLE backbone; venue not checked).

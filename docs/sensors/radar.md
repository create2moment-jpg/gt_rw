# Radar: classical knowledge mapped to the 1v5r and GT radar path

Scope: the 5 radars ("5R": front MRR/LRR plus 4 corner radars, Bosch Gen5 or Gen7) used by the **1v5r** online model and the GT `_5v5r1l` variant. Aliases: see `README.md`. **(inference)** = not verified in code.

Each phenomenon in section 3 uses the same three parts:
- **In the inputs:** how it appears in the tensors the model receives.
- **Check:** what a debugger statistic or plot shows.
- **Ideas:** preprocessing, augmentation or model changes.

---

## 0. What the model actually receives (verified path)

```
Accumulated radar PCD (one file per frame, all sensors, several scans)      TD/*.pcd
  -> Loomy radar loader: x,y,z + [v_r_og, rcs, delta_t, device_role,        XC/datasets/alliance/loader/radar.py:126-171
     device_model]; truncate to 100,000 points                              XC/datasets/alliance/definitions.py:35,62-68
  -> FixedRadarDropout(FC1_MRR_CRF_CRR) = keep all 5R (no-op on points)     R1/:907; XC/.../radar_fov_transformation.py:88-89
  -> RadarBevEncoder: cat(xyz, features) per sample                         MM/components/multimodal_encoder.py:273-305
  -> RadarPypillarsVoxelizer valid mask:                                    MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py:161-256
       no NaN; latency cut (Gen5 -0.08 s, Gen7 -0.01 s);
       6 most recent scans per sensor; delta_t in [-0.6, 0];
       |v_r_og| <= 50 m/s
  -> 10 features per point, min-max to [0,1]; 10 pts/pillar                 :41-58, 259-296, 38
     (most recent first), 10,000 pillars
  -> DRO pillar encoder + LH5 ResNet + FPN -> radar BEV maps                MM/components/radar/deep_radar_encoder.py:165-193
  -> (1v5r) radar heatmap head -> top-K radar query positions               SD/head.py:241-305; R1/:353
```

### 0.1 Fields: present vs loaded vs used

| PCD field (observed in headers) | Loaded | Model feature | Notes |
|---|---|---|---|
| `x, y, z` | yes | `x, y, z`, `x_rel, y_rel` (to pillar centre), `r = sqrt(x²+y²)` | vehicle frame; r from the **vehicle origin**, not the sensor |
| `radial_velocity_over_ground` | yes | `v_r_og`, range [-50, 50] m/s | ego-motion compensated Doppler (section 3.6) |
| `rcs` | yes | `rcs`, range [-41, 35.2] dBsm | clipped to range by normalisation |
| `delta_t` | yes | `delta_t`, range [-0.6, 0] s | time of scan relative to the reference; also the sort key |
| `device_role` | yes (sensor id) | **no** (used for filtering only) | excluded by `_slice_feature` (`radar_pypillars_voxelizer.py:150-152`; `XT/nn/encoders/voxelizers/definitions.py:52-57`) |
| `device_model` | yes (generation) | **no** (latency lookup only) | `radar_pypillars_voxelizer.py:177-193` |
| `radial_velocity` (raw, not compensated) | **no** | - | v_r_og - v_r gives the ego Doppler component per point (section 3.6 check) |
| `signal_to_noise_ratio` | **no** | - | reliability of position/RCS |
| `azimuth_angle_quality`, `elevation_angle_quality`, `radial_distance_and_velocity_quality` | **no** | - | 0..255, higher = better on two samples (`../model_improvement/07_radar_field_check.md`); official meaning unknown |
| `radial_velocity_range_min`, `radial_velocity_range_max` (only some files) | **no** | - | probably the unambiguous Doppler interval (inference, section 3.5) |
| - (derived) | - | `num_points` per pillar, range [0, 70] | count of all valid points in the pillar (`pypillars_voxelizer.py:349-362`) |

### 0.2 Other facts that matter for debugging

- **Truncation:** max 100,000 points (`XC/datasets/alliance/definitions.py:35`; `loader/radar.py:154-162`), and the first N points are kept. Observed point counts: 21,639, 30,773 and **115,188** (`TD/16207e1f...pcd`). In that file, 15% of points are dropped. Which ones depends on the PCD point order, which is unknown (inference). If the order is by sensor or by scan, whole sensors or the newest scans could be lost.
- **Latency simulation:** points newer than the generation latency are removed before selecting the 6 most recent scans. For Gen5 that is -80 ms (`XC/.../definitions.py:93-96`; `radar_pypillars_voxelizer.py:211-213`). The radar evidence is therefore always at least 80 ms older than the reference time (Gen5). Moving objects appear displaced by v_obj·|delta_t|.
- **Generation:** only one Bosch generation per cloud is allowed. A Hella LRR variant is treated as Gen7 for latency (`:180-189`).
- **Pillar size:** 0.5 x BEV resolution. For the 1v5r layout (1.0 m) that is **0.5 m pillars**, a 576 x 192 grid (`deep_radar_encoder.py:138-141,155`) (inference: assumes this factory is used for `RadarEncoderParams(DRO_RELEASE)` in `R1/:300-305`). The 1v5r head samples `RADAR_HALF_RES` (`R1/:345`).
- **z normalisation:** uses 3 x the volume (±15 m, `radar_pypillars_voxelizer.py:126-128`, comment "range seems to not fit well for z yet"). Real radar z values occupy a narrow band of [0, 1].
- **Normalisation masking:** a padded point is detected by "all features equal 0" (`:278`). A real point with all 10 features exactly 0 is impossible in practice, so this is fine.
- **Radar dropout:** the training default keeps all 5 radars. Random per-sensor dropout exists (`RandomRadarDropoutConfig`) but is commented out (`R1/:907-911`). When radars are dropped (evaluation variants `R1/:1002-1034`), GT boxes outside the remaining FOVs are masked (`radar_fov_transformation.py:304-314`).
- **Modality dropout:** radar is dropped with p = 0.1 in training, and GT is then filtered to the camera FOV (`R1/:355-357`).
- **Ghost labels:** `gt_filter_path="sign_bridge_ghosts_in_training.json"` (`TC/:321`) removes listed **GT boxes** from training. Inference: auto-labels contained false objects at sign bridges (a classic radar ghost location, section 3.4). The radar points themselves are not filtered.

---

## 1. Measurement principle: FMCW (brief, with numbers)

A chirp sweeps bandwidth B over chirp time T_c. The beat frequency between transmitted and received signal is

$$f_b = \frac{2BR}{cT_c} + \frac{2v_r}{\lambda}$$

A 2D FFT over fast time (within a chirp) and slow time (over N chirps) gives the range-Doppler map. DoA estimation over the virtual array gives angle.

| Quantity | Formula | Typical 77 GHz value (λ ≈ 3.9 mm) |
|---|---|---|
| Range resolution | ΔR = c / 2B | B = 1 GHz → 0.15 m; B = 300 MHz → 0.5 m |
| Velocity resolution | Δv = λ / (2 N T_c) | N T_c = 20 ms → 0.1 m/s |
| Unambiguous velocity | v_max = ±λ / (4 T_c) | T_c = 50 µs → ±19.5 m/s |
| Angle resolution | Δθ ≈ 2 / N_virt (rad, broadside) | 12 virtual channels → ~10°; 192 → ~0.6° |
| Angle accuracy | much better than resolution at high SNR | 0.1-1° |
| Lateral position error | R · σ_θ | 1° at 50 m → 0.87 m |

Consequences for this model:
- Radar is **precise in range and radial velocity** but **coarse in angle**, so lateral position, extent and heading are poor.
- Angle resolution degrades towards the FOV edge (≈ 1/cos θ), which matters for the corner radars.
- Two targets in the same range-Doppler cell with angle separation below resolution merge into one detection, often at an intermediate angle.

Radar equation: $P_r = \dfrac{P_t G^2 \lambda^2 \sigma}{(4\pi)^3 R^4 L}$, so SNR ∝ σ / R⁴. RCS is *estimated* from SNR·R⁴ with a calibration, and its noise grows when SNR is low.

## 2. Detection chain and what the PCD represents

ADC → range FFT → Doppler FFT → **CFAR** (CA-, OS-CFAR, Rohling 1983) → peak selection → DoA estimation → **detections** ("locations") with range, azimuth, (elevation), v_r, RCS, SNR and quality → ego-motion estimation and compensation → (in classical stacks) clustering and tracking.

**The model sees post-CFAR detections**, accumulated over several scans and sensors, in the vehicle frame. It never sees spectra. Everything CFAR suppressed (weak pedestrians next to strong cars, targets in clutter) is lost before the model.

---

## 3. Phenomena and failure modes

### 3.1 RCS
**Physics.**
- RCS fluctuates strongly with aspect angle (Swerling models): a car is ~0-30 dBsm depending on aspect (strong at its corners and rear, weak at oblique angles), a pedestrian about -10 to 0 dBsm, a bicycle about -5 to 5 dBsm.
- Specular flat surfaces (trucks, guardrails, walls) give very large returns at normal incidence.
- RCS is a weak, noisy class cue unless averaged over time and aspect.

**In the inputs.** `rcs` per point, clipped to [-41, 35.2] dBsm and normalised. There is no SNR feature, so the model cannot tell a reliable low RCS from a noisy one.

**Check.**
- RCS histogram per sensor and generation.
- RCS vs range scatter: the lower envelope rises as ~40 log R (detection threshold), and a missing envelope means a calibration issue.
- Per class: RCS sum and max over the points in the box, against range.
- Clipping fraction at both ends.

**Ideas.**
- Per-pillar `rcs_max` and `rcs_sum` (in linear power, not dB) as explicit features.
- Load SNR (R-1).
- Temporal RCS statistics per track for classification (classical: the RCS distribution over aspect).

### 3.2 SNR and detection probability
**Physics.** SNR ∝ σ/R⁴ governs detection probability (P_D) and measurement accuracy. Angle noise σ_θ scales as ~1/sqrt(SNR) (Cramér-Rao). A point at 5 dB SNR has a much larger lateral error than one at 25 dB.

**In the inputs.** Not available (`signal_to_noise_ratio` is in the PCD but not loaded).

**Check.**
- SNR histogram per sensor.
- SNR vs range.
- Lateral residual of radar points against matched GT box surfaces, binned by SNR. This is the empirical angle-noise model.

**Ideas.**
- **R-1:** load `signal_to_noise_ratio` and add it as a feature.
- Or convert it to an expected lateral std σ_lat = R·σ_θ(SNR) and feed that. The network then gets a measurement covariance, exactly what a classical tracker uses for gating.

### 3.3 CFAR effects and masking
**Physics.** CA-CFAR raises the threshold near strong targets, so weak targets next to strong ones (a pedestrian beside a truck, a motorcycle beside a car) are masked. In clutter-rich environments (tunnels, guardrails), the threshold rises and P_D drops.

**In the inputs.** Missing points on weak objects near strong ones. Tunnels show dense static walls.

**Check.**
- FN rate for small classes conditioned on "a strong object (RCS > 20 dBsm) within 3 m of range and 5° of angle".
- Radar points per box vs neighbour strength.

**Ideas.** None on the input side (the information is gone before the model). For training, do not expect radar support for masked objects; consider a label-side "radar-observable" flag for analysing 1v5r.

### 3.4 Ghost targets
| Type | Mechanism | Signature | Where |
|---|---|---|---|
| **Mirror ghost** (guardrail, wall, truck side) | The signal bounces off a flat reflector and back, so the object appears mirrored across the reflector | Position on the far side of the reflector line; Doppler consistent with the mirrored motion; no lidar/camera support; often in a "lane" that does not exist | highway with guardrails, tunnels, noise barriers |
| **Multipath double bounce** | Radar → object → ego bumper → object → radar | About double range, same azimuth, about double v_r | following a vehicle closely, trucks |
| **Ground-bounce / elevation multipath** | Direct and ground-reflected paths interfere | Fading of RCS over range (interference pattern); false elevation | all |
| **Sign bridge / overhead structure** | High-RCS static structure above the road; poor or no elevation resolution projects it onto the road | Static (v_r_og ≈ 0), high RCS, in-lane, at gantries/bridges | highway gantries, bridges, tunnel entrances |
| **Sidelobe / angle ghost** | A strong target leaks into angle sidelobes | Same range and v_r as a strong target, different angle, lower RCS | near trucks |
| **Doppler-alias ghost** | Velocity outside ±v_max wraps (section 3.5) | Wrong v_r, sometimes duplicate detections | fast oncoming traffic |

**In the inputs.**
- Ghost points enter the pillars like real points.
- Mirror ghosts behind a guardrail have plausible `v_r_og`, so the model can produce FP boxes outside the road.
- Sign-bridge returns produce static in-lane evidence, which is the likely cause of the sign-bridge ghost labels that are filtered from training (`TC/:321`, inference).

**Check.**
- **Ghost candidate score per FP:** radar points in the box, lidar/camera support (GT model) or camera-only evidence (1v5r), and the Doppler consistency residual (3.11).
- "Behind the static boundary": fit a line to static high-RCS radar points (guardrail) and flag moving points on the far side.
- Map of static high-RCS points with z unknown, against map gantry positions (if map data exists).
- For sign bridges: FP rate vs distance to the next overhead structure.

**Ideas.**
- **Ghost tag features (R-5):** per point, `behind_static_boundary`, `is_double_range_of(strong target)`, `same_range_doppler_as_strong_target_other_angle`. These are classical geometric tests (Kraus et al. 2020 learn ghost detection from such cues).
- Augmentation: inject synthetic mirror ghosts (mirror real moving points across detected guardrails) with **no GT box**, to teach suppression.
- Keep the sign-bridge GT filter, and add sign-bridge frames as hard negatives in evaluation.

### 3.5 Doppler ambiguity
**Physics.** With chirp repetition T_c, radial velocities outside ±v_max alias (wrap modulo 2 v_max). Modern sensors use staggered chirp sequences or multiple PRFs and resolve the ambiguity with Chinese-remainder-style reasoning (Trunk and Brockett 1993). Wrong resolution produces outliers at ±2 v_max offsets.

**In the inputs.**
- `v_r_og` is assumed already unwrapped.
- Some files contain `radial_velocity_range_min/max`, plausibly the unambiguous interval of that scan (inference).
- The voxeliser drops points with |v_r_og| > 50 m/s (`radar_pypillars_voxelizer.py:222-226`). Oncoming traffic at a combined 2 x 130 km/h = 72 m/s closing speed is relative, but v_r_og is over ground, so 50 m/s still covers normal traffic.

**Check.**
- Histogram of v_r (raw) together with the reported ambiguity interval.
- Within a track, v_r_og jumps of about the interval width.
- Fraction of points removed by the 50 m/s cut.

**Ideas.** Load the ambiguity interval. In track-level consistency (3.11), test the residual modulo the interval, and flag or correct it.

### 3.6 Ego-motion compensation and `radial_velocity_over_ground`
**Physics.** A sensor at mounting position p_s with velocity v_s = v_ego + ω × p_s (in the vehicle frame) measures

$$v_r = (v_{obj} - v_s)\cdot u,\qquad u = \frac{x - p_s}{\|x - p_s\|}$$

The ground-relative Doppler is

$$v_{r,og} = v_r + v_s\cdot u = v_{obj}\cdot u$$

For a stationary world, v_r = -v_s·u traces a cosine over sensor azimuth θ: v_r(θ) = -|v_s| cos(θ - θ_vs). This is the basis of **instantaneous ego-motion estimation** (RANSAC on the static cosine, Kellner et al. 2013). It also yields a per-sensor **mounting yaw** and **time offset** check: a yaw error shifts the cosine, and a time offset shows as a lag correlated with acceleration and yaw rate.

**In the inputs.**
- The model gets `v_r_og` (static ≈ 0) but not the line of sight u.
- u is the direction from the **sensor**, while the model's only geometric reference is the vehicle origin (`r`, `x`, `y`). For corner radars at short range, the angle between the sensor LoS and the origin direction can reach tens of degrees: a point at (4, 3) m seen from a front-corner radar at about (3.7, 0.9) m (inference) is almost lateral from the sensor but about 37° from the origin.
- The sensor id is not a feature, so the network cannot recover u exactly.

**Check (high value, cheap).**
- Per sensor: (v_r_og - v_r) vs sensor azimuth, overlaid with the prediction -(v_ego + ω × p_s)·u from odometry.
- The residual should be about 0 with no structure. A sinusoidal residual means mounting yaw error. A residual correlated with acceleration means a time offset. A residual in v_r_og of static GT-free points means compensation errors.
- Standard plot: **Doppler (v_r) vs azimuth per sensor, coloured by v_r_og, with the static-world curve** (`../architecture/SENSOR_EXPLORER_DESIGN.md`).

**Ideas.**
- **R-2:** add per-point LoS features: `cos/sin of the sensor-relative azimuth` (needs sensor mounting positions from calibration), or a learned sensor-id embedding. Then v_r_og·u has a defined direction, and two radars (or two scans) seeing an object from different angles give the full 2D velocity (Kellner et al. 2014, dual Doppler).
- Use the classical ego-motion residual as a data-quality filter: exclude frames or sensors with a large residual from training and evaluation, or flag them.

### 3.7 Stationary vs moving clutter
**Physics.** Classical ACC/AEB radar trackers separate moving and stationary targets early. Stationary objects (parked cars, barriers) are hard to tell from infrastructure (guardrails, poles, manholes, bridges) by Doppler alone. Moving clutter includes rotating fans, flags and vegetation in wind, and rain (weak, low RCS, random v_r).

**In the inputs.** Most points have v_r_og ≈ 0 (static). The model must recognise parked vehicles among static clutter from geometry, RCS and accumulation.

**Check.**
- Fraction of static points per frame.
- Static-point density map (guardrail lines).
- FP/FN split by "static object" (|v| < 0.5 m/s) vs moving.
- For parked cars: radar points in box vs static clutter density nearby.

**Ideas.**
- Separate channels or pillar statistics for static and moving points (e.g. `num_static`, `num_moving`, mean |v_r_og| of moving points).
- Classical static grid maps (occupancy from static radar points over a longer window) as an extra BEV input, giving the road boundary for ghost suppression.

### 3.8 Elevation ambiguity
**Physics.** Many automotive radars have limited elevation aperture: no elevation measurement (z assumed at mount height or 0) or coarse elevation with large error. Overhead structures and manhole covers or drink cans then cannot be separated by height. The `elevation_angle_quality` field suggests elevation is measured with varying quality (inference).

**In the inputs.**
- `z` is used with a ±15 m normalisation (`radar_pypillars_voxelizer.py:126-128`), so it occupies a narrow band and probably carries little signal.
- Low-quality elevation feeds noise.

**Check.**
- z histogram per sensor and generation (Gen5 vs Gen7).
- z vs range.
- z of points in GT boxes vs the box's z-centre.
- `elevation_angle_quality` histogram.

**Ideas.**
- Normalise z to the true radar z range (for example [-2, 6] m) instead of ±15 m. This is a cheap, likely free improvement for Gen7 (inference).
- Mask or zero z when elevation quality is low, and add the quality as a feature.

### 3.9 Sparsity and noise
**Physics.** A car gives typically 1-10 detections per scan at medium range. Positions scatter over the visible contour (corners, wheel houses). Lateral noise is R·σ_θ.

**In the inputs.**
- After 6 scans and 5 sensors, a car may produce 5-60 points.
- With 0.5 m pillars and max 10 points per pillar, most points survive.
- When more than 10,000 pillars are occupied, pillars whose newest point is older are dropped first (`pypillars_voxelizer.py:121-139`).

**Check.**
- Per frame: occupied pillars vs the 10,000 cap, points dropped by the per-pillar cap of 10, and points per object vs range and class (radar observability curve).

**Ideas.** Raise the caps if they bind (cost: QNN memory). Range-dependent pillar sizes. Use the measurement-noise features from R-1.

### 3.10 Multi-scan accumulation and smearing
**Physics.** Accumulating scans over 0.5 s increases density but smears moving objects. Ego motion is compensated (inference: the upstream accumulation places scans in the reference vehicle frame), object motion is not. A vehicle at 20 m/s produces a 10 m trail of points along its path.

**In the inputs.**
- `delta_t` per point lets the network relate trail position to time.
- The Gen5 latency cut removes the newest ~80 ms, so even the "head" of the trail lags by v·0.08 s (1.6 m at 20 m/s).
- Points are sorted by delta_t within pillars (newest first).
- The number of newest scans per sensor the voxelizer keeps (k, default 6 = training) can be changed for a capture with `--radar-frames-per-sensor` (decision 0008, `features/model_capture.md`); the run records it in `manifest.source.radar_accumulation`. This k is the voxelizer's, not the loader's accumulation (a 0.6 s window can hold about 12 Gen7 scans, only the newest 6 per sensor reach the pillars).

**Scan age vs the latency band (workbench).** The Sensor Player derives, per radar point, `scan_age` (0 = newest scan of its sensor; rank of `delta_t` among that sensor's distinct values, latency ignored) and `model_used` (the point passes the voxelizer's scan / validity filter: the `k` newest scans per sensor that are not newer than the generation latency, inside the window [-0.6, 0] s, |v_r_og| <= 50 m/s). The used set is therefore a band of scan ages, not "the newest k": a Gen7 sensor never uses a scan at `delta_t` = 0 (cut at -10 ms, so its band starts at scan age 1 when the newest scan sits at 0), a Gen5 sensor drops its newest one or two scans (cut at -80 ms: about 1-2 scans at the usual scan spacing) and uses the next `k`. Whether that band is what the model should see is open; the workbench only shows it (`features/sensor_player.md`, "Radar scans"). The grid crop and the per-voxel point caps are not replicated.

**Check.**
- delta_t histogram per sensor: number of distinct scans kept (expected 6), scan period, and missing scans.
- Per moving GT box: point positions vs delta_t projected on the box velocity. The slope should equal the box velocity, which validates both the GT velocity and the radar timing.

**Ideas.**
- **R-3 radial de-smearing:** shift each point by v_r_og·(-delta_t)·u along its LoS. This fixes only the radial component, but costs nothing.
- Better: compute the compensation with tracked velocity (classical track-based compensation) inside the model, by propagating memory queries to each scan time when sampling (a learned analogue).
- Expose `delta_t` explicitly in the radar query proposals.

### 3.11 Doppler consistency (track-to-measurement)
**Classical.** For a track with velocity v and an associated radar point with LoS u, the predicted ground radial velocity is v·u. The residual

$$e = v_{r,og} - v\cdot u$$

with variance $\sigma_{v_r}^2 + u^\top P_v u$ is a powerful gate (Doppler gating). Many ghost and clutter points fail it.

**In the inputs.** Not computed. The model's velocity outputs are not tied to the Doppler measurements by any loss.

**Check.**
- For every detection and GT box: the Doppler consistency residual over in-box radar points (median and fraction outside 3σ).
- For tracks: residual over time.
- A detection with many radar points and a large residual is either a velocity-estimation error (if GT agrees with Doppler) or a ghost/clutter association.

**Ideas.**
- **Auxiliary Doppler-consistency loss:** for predicted boxes, sample radar points inside the box and penalise $\rho(v_{r,og} - \hat v\cdot u)$ with a robust loss. It needs LoS (R-2).
- A **Doppler-gated association** score in the tracker (`fusion_and_tracking.md`).
- An evaluation metric: velocity error against Doppler for objects without GT velocity.

### 3.12 Micro-Doppler
**Physics.** Rotating wheels (top at 2v, bottom at 0), pedestrians' swinging limbs and cyclists' legs spread the Doppler around the bulk velocity. The spread and its periodicity are class and heading cues (Chen 2011).

**In the inputs.** Visible only as the v_r_og spread among points of one object (possibly across pillars). With up to 10 points per 0.5 m pillar and MAPE pooling, the network could learn per-pillar spread.

**Check.** Per GT box: std of v_r_og over in-box points, by class and range. If pedestrians show a significantly larger spread than cars of equal speed, the cue is present in these detections.

**Ideas.** An explicit per-pillar `v_r_og std` feature (cheap). A per-track micro-Doppler statistic in the query (via memory).

### 3.13 Interference
**Physics.** Other radars in the same band raise the noise floor (fewer detections, lower SNR) or create ghost ramps/lines in range (Brooker 2007). Modern sensors detect and mitigate it, sometimes by blanking samples, which reduces sensitivity for that scan.

**In the inputs.** A sudden drop of the point count for one sensor or scan, or an RCS/SNR distribution shift.

**Check.** Point count per sensor per scan over time (a time series with outlier alarms), and the SNR histogram per scan.

**Ideas.** Use the per-sensor RandomRadarDropout augmentation (it exists and is commented out, `R1/:907-911`) plus per-scan dropout, so that degraded scans are not catastrophic. Add a per-sensor health embedding if the sensor reports interference flags (not in these PCDs, inference).

### 3.14 Quality flags
The PCD contains `azimuth_angle_quality`, `elevation_angle_quality` and `radial_distance_and_velocity_quality` (the semantics need checking with the radar team; possibly standard deviation or a quality class). Classical trackers use them as the measurement covariance R in the Kalman update and in gating.

**Check.** Histograms per sensor and generation, and their correlation with the residual against GT boxes.

**Ideas.**
- Load them (R-1) as features, or convert them to σ values and use them for per-point weights in pillar pooling (MAPE attention input).
- They are also useful for a measurement-level likelihood in a hybrid tracker.

### 3.15 Mounting, calibration and synchronisation
**Physics.**
- Mounting yaw errors of 1-2° are common after minor bumps. They cause lateral offsets of R·δ (1.7 m at 100 m for 1°).
- Time offsets between radar and camera cause v·Δt offsets.
- The latency table (Gen5 80 ms, Gen7 10 ms) is a product assumption (`XC/.../definitions.py:90-96`).

**Check.**
- Ego-Doppler residual vs azimuth (3.6) per sensor and recording.
- Radar static points against lidar surfaces (GT model data).
- Radar points vs camera-projected boxes for moving objects (time offset from the velocity slope).

**Ideas.** Per-sensor calibration perturbation augmentation (yaw ±1°, time ±20 ms). An online classical yaw estimate for monitoring.

---

## 4. Classical radar post-processing and mapping

| Step | Classical method | Mapping to this model |
|---|---|---|
| Ego-motion estimation | RANSAC on the static Doppler cosine (Kellner et al. 2013) | Data-quality check (3.6); per-frame static/moving tag (already implicit via v_r_og) |
| Clustering | DBSCAN on (x, y, v_r) with range-dependent ε (Schubert et al. 2015) | Debug tool and **radar cluster proposals** with velocity for query initialisation (R-6) |
| Full velocity per cluster | Least squares on v_r_i = v·u_i over points with different u (Kellner et al. 2014) | Velocity prior for radar queries; Doppler-consistency checks |
| Static grid map | Occupancy grid from static points (Dickmann et al. 2016) | Road boundary, ghost suppression feature |
| Ghost suppression | Geometric mirror tests, multipath models, learned classifiers (Kraus et al. 2020) | Tag features (R-5); FP triage |
| Tracking | EKF/IMM with Doppler in the measurement model; Doppler gating | `fusion_and_tracking.md` |

## 5. Model encoding summary and gaps

| Classical quantity | In the model? | Gap and idea |
|---|---|---|
| position (x, y) | yes | SNR-dependent noise unknown (R-1) |
| z / elevation | yes, poorly scaled | renormalise; mask by quality (3.8) |
| v_r over ground | yes | direction (LoS) missing (R-2) |
| raw v_r | no | ego-Doppler consistency check (3.6) |
| RCS | yes (dB) | add linear-power pillar sum/max (3.1) |
| SNR | no | R-1 |
| quality flags | no | R-1, 3.14 |
| sensor id / mounting | no | R-2 |
| scan time | yes (delta_t) | de-smearing R-3 |
| ambiguity interval | no | 3.5 |
| velocity in radar queries | no (positions only, `SD/head.py:276-305`) | R-6 velocity-aware queries |

## 6. Debugger checklist (radar)

| ID | Check | Reveals |
|---|---|---|
| R0 | points per frame vs 100,000 cap; per-sensor counts before/after truncation | truncation bias |
| R1 | delta_t histogram per sensor; distinct scans kept (expect 6) | latency cut, missing scans |
| R2 | v_r vs azimuth per sensor with static curve; (v_r_og - v_r) residual vs odometry | ego compensation, mounting yaw, time offset |
| R3 | RCS and SNR histograms; RCS vs range envelope | calibration, interference |
| R4 | occupied pillars vs 10,000; points dropped by the 10 per pillar cap | capacity limits |
| R5 | z histogram per generation; elevation quality | elevation usefulness |
| R6 | per box: radar points, RCS sum, SNR max, Doppler residual, scans contributing | observability, ghost/FP triage |
| R7 | moving points behind the static boundary; double-range pairs | ghost candidates |
| R8 | in-box point position vs delta_t slope vs GT velocity | smearing, timing, GT velocity check |
| R9 | v_r_og spread per box by class | micro-Doppler usefulness |
| R10 | per-sensor point-count time series | interference, sensor dropout |

## References

- Rohling, H. "Radar CFAR thresholding in clutter and multiple target situations." IEEE Transactions on Aerospace and Electronic Systems, 1983.
- Trunk, G., Brockett, S. "Range and velocity ambiguity resolution." IEEE National Radar Conference, 1993.
- Skolnik, M. I. "Introduction to Radar Systems." McGraw-Hill, 3rd ed., 2001; and "Radar Handbook." McGraw-Hill, 3rd ed., 2008.
- Richards, M. A. "Fundamentals of Radar Signal Processing." McGraw-Hill, 2005 (2nd ed. 2014).
- Brooker, G. M. "Mutual interference of millimeter-wave radar systems." IEEE Transactions on Electromagnetic Compatibility, 2007.
- Winkler, V. "Range Doppler detection for automotive FMCW radars." European Radar Conference (EuRAD), 2007.
- Chen, V. C. "The Micro-Doppler Effect in Radar." Artech House, 2011.
- Kellner, D., Barjenbruch, M., Klappstein, J., Dickmann, J., Dietmayer, K. "Instantaneous ego-motion estimation using Doppler radar." IEEE ITSC 2013.
- Kellner, D., Barjenbruch, M., Klappstein, J., Dickmann, J., Dietmayer, K. "Instantaneous full-motion estimation of arbitrary objects using dual Doppler radar." IEEE Intelligent Vehicles Symposium 2014.
- Schubert, E., Meinl, F., Kunert, M., Menzel, W. "Clustering of high resolution automotive radar detections and subsequent feature extraction for classification of road users." International Radar Symposium (IRS) 2015.
- Dickmann, J. et al. "Automotive radar the key technology for autonomous driving: From detection and ranging to environmental understanding." IEEE Radar Conference 2016.
- Patole, S. M., Torlak, M., Wang, D., Ali, M. "Automotive radars: A review of signal processing techniques." IEEE Signal Processing Magazine, 2017.
- Scheiner, N. et al. "Seeing around street corners: Non-line-of-sight detection and tracking in-the-wild using Doppler radar." CVPR 2020 (multipath as signal).
- Kraus, F., Scheiner, N., Ritter, W., Dietmayer, K. "Using machine learning to detect ghost images in automotive radar." IEEE ITSC 2020.
- Yang, B., Guo, R., Liang, M., Casas, S., Urtasun, R. "RadarNet: Exploiting radar for robust perception of dynamic objects." ECCV 2020 (velocity-aware radar-lidar fusion, uses radial velocity for late association).
- Nabati, R., Qi, H. "CenterFusion: Center-based radar and camera fusion for 3D object detection." WACV 2021.
- Long, Y. et al. "Full-velocity radar returns by radar-camera fusion." ICCV 2021.
- Jiang, X. et al. "Far3D: Expanding the horizon for surround-view 3D object detection." AAAI 2024 (2D-proposal-based dynamic queries; the code comment calls the radar queries "Far3D-style").

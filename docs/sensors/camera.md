# Camera: effects relevant to the camera branch

Shorter than `lidar.md` and `radar.md`: the camera path is image-based, and most classical camera effects reach the model through image quality and projection geometry. Aliases: see `README.md`. **(inference)** = not verified.

## 0. What the model uses

| Item | GT | 1v5r | Source |
|---|---|---|---|
| Cameras | 4 x TV (surround, fisheye images in a deformed-cylinder model) + FC1 | FC1 only (trifocal views: wide and far crop as reference views) | `../ground_truth/01_architecture_overview.md`; `R1/:342-358` |
| Backbone stride | TV s16, FC1 s8 | FC1 views | `../ground_truth/05_feature_extraction_and_sampling.md` §1 |
| Projection in head | `CylindricalCameraModel` for all cameras (TV encoder model is deformed cylinder, F-11) | cylindrical | `SD/head.py:214,374-382`; `XT/camera_models/deformed_cylinder.py:219-260` |
| Validity | only z_c > 0.5 m; out-of-image points are handled by clamping plus zero padding; out-of-view samples leak `ReLU6(calib_embed)` (F-10) | same | `../ground_truth/05_feature_extraction_and_sampling.md` §5.1, §7.1 |
| Calibration | per-camera calib embedding added after sampling | same | `SD/head.py:773-792` |
| FC1 FOV (cylinder) | - | ±55.8°; metrics split "fc1" vs "radar-only" | `R1/:369-375` |

Sampling: one 3-D point per query and layer, bilinear sample per camera map (`../ground_truth/05_feature_extraction_and_sampling.md` §6). Every camera effect below therefore matters in two ways:
1. **Feature quality** at the sampled pixel.
2. **Geometric correctness** of the projection: whether the pixel sampled for a 3-D point really shows that point.

## 1. Effects, symptoms, checks, ideas

### 1.1 Exposure, HDR and tone mapping
**Physics.** Automotive HDR sensors combine several exposures, or use split pixels/LOFIC, to cover about 120-140 dB. Tone mapping compresses this to 8 bit. Typical failure scenes:
- tunnel entry/exit (under/over-exposure for some frames while auto-exposure adapts);
- low sun and oncoming headlights (blooming, flare);
- night (noise and motion blur from long exposure);
- **LED flicker:** PWM-driven LEDs in brake lights, traffic signs and lights appear on/off between frames when the exposure is shorter than the PWM period. This matters for the vehicle-light outputs (brake/indicator states) of the GT model.

**Check.**
- Per frame: mean luminance, fraction of saturated and black pixels, per camera.
- Plot these vs time to find auto-exposure transients.
- Stratify FN rate and light-state errors by them.
- For lights: on/off flips of predicted brake state vs the GT state at high frame-to-frame luminance variance of the light region.

**Ideas.**
- Photometric augmentation that imitates tone-mapping curves and exposure transients, not just brightness/contrast jitter.
- For the light-state heads: temporal aggregation (memory already provides it) and flicker-aware labels (a light is on if it is on in any of the last N frames).

### 1.2 Motion blur
**Physics.** Blur length in pixels = image-plane velocity x exposure time. It is large for nearby lateral motion at night (e.g. 20 ms exposure with a pedestrian crossing at 5 m).

**Check.** A blur metric (variance of the Laplacian) per detection crop vs FN rate, night vs day.

**Ideas.** A motion-blur augmentation conditioned on per-object image-plane velocity (from GT velocity and calibration).

### 1.3 Rolling shutter
**Physics.**
- Rows are exposed sequentially. Readout of one frame takes ~10-30 ms (inference for these sensors).
- A point imaged in row v is captured at t_0 + v·t_row. Under ego yaw rate ω, a vertical structure is skewed. A fast-moving object is displaced by v_obj·(v·t_row) relative to the frame timestamp.
- The camera model in the head assumes a global shutter (no time-of-row term, inference from `DCA:268-295`).

**Check.**
- For lidar/radar points projected into the image of a moving or yawing ego (GT data): the residual of projected edges vs image row. A row-proportional horizontal residual during yaw is the rolling-shutter signature (Meingast et al. 2005).
- In 1v5r: a residual between radar positions and camera-projected boxes vs row.

**Ideas.**
- Add a time-of-row correction to the projection: x(t_row) = x - v_rel·(t_row - t_ref), with v_rel from the query velocity. This is a learned-model analogue of classical rolling-shutter compensation, and cheap because the velocity is already predicted.
- Or use per-row time as a positional feature.

### 1.4 Lens model, distortion, cylindrical projection
**Physics.**
- TV cameras are fisheye (>180° FOV possible). FC1 is wide-angle.
- The model uses cylindrical projection: u = u_0 + f_u·atan(x/z), v = v_0 + f_v·y/sqrt(x²+z²). For TV, the encoder uses a deformed cylinder (cylinder within ±α_cut elevation, spherical beyond) while the head projects with the plain cylinder (F-11), so near and tall objects are sampled at wrong rows.
- Points beyond ±90° azimuth from the optical axis are unsampleable (z_c > 0.5 rule, `../ground_truth/05_feature_extraction_and_sampling.md` §5.1).

**Check.**
- Project a 3-D grid with both models and measure the pixel error map. Map it to feature cells (divide by stride).
- Overlay lidar points on TV images near the vehicle (GT data): misalignment in the upper/lower image is the F-11 signature.

**Ideas.**
- Implement the deformed-cylinder projection in the head (classical: use the same camera model end-to-end).
- Visibility masking (F-10) using the real image bounds.

### 1.5 Calibration (intrinsics, extrinsics) and drift
**Physics.**
- Extrinsic errors in yaw/pitch/roll produce range-independent angular errors. In 3-D, that is a lateral error growing with range: 0.1° gives 17 cm at 100 m, about 1 FC1 feature cell at far range for a long focal length (inference).
- Windshield refraction (FC1 behind the windshield) adds a distortion that the calibration must include.
- Thermal drift and vibration change the extrinsics slowly.

**Check.**
- Lidar-to-camera edge alignment score per recording (GT data).
- Radar-to-camera alignment of moving objects (1v5r).
- Horizon/vanishing-point estimates vs calibrated pitch over time (classical online pitch estimation).
- Calib-embedding norm per camera (the model uses calibration as an embedding, `SD/head.py:773-792`).

**Ideas.**
- Small extrinsic perturbation augmentation (±0.1-0.3°) with consistent projection, so the model learns robustness.
- Pass the calibration as geometry, not only as an embedding.
- An online calibration monitor in the workbench.

### 1.6 Synchronisation
**Physics.**
- Camera frame time (mid-exposure or start-of-readout, depending on convention), lidar sweep time (100 ms spread) and radar scan time (≥ 80 ms latency for Gen5, see `radar.md` §0.2) differ.
- A 50 ms offset at 30 m/s relative speed gives a 1.5 m discrepancy between camera evidence and range-sensor evidence for the same object. The fused sum (one 3-D point sampled in all sensors) then samples the camera and the BEV map at inconsistent locations for moving objects.

**Check.**
- For moving objects: the offset between camera-only and lidar/radar-only position estimates along the velocity direction, as a function of speed. The slope estimates the effective time offset per sensor pair.
- Per frame: timestamp differences between sensors, if exposed in the batch (open question).

**Ideas.**
- Per-sensor time-offset compensation in the sampling step: shift the 3-D sampling point by v_query·Δt_sensor before projecting into sensor s. This is the learned analogue of classical OOSM/time alignment (`fusion_and_tracking.md` §1.4).
- Δt_sensor can be a fixed per-sensor table (from the data), or delta_t-derived for radar.

### 1.7 Soiling, blockage, weather
**Physics.** Dirt, water drops, ice and condensation blur or block regions. Glare from wet roads.

**Check.** A blockage loader exists (`XC/datasets/alliance/loader/blockage.py`). Stratify FN by blockage label or by a per-region sharpness metric.

**Ideas.**
- Per-camera reliability input (classical sensor health signal) to gate camera features.
- Augmentation with synthetic blockage masks (drops, mud).

## 2. Debugger checklist (camera)

| ID | Check | Reveals |
|---|---|---|
| C1 | luminance, saturation, black fraction per camera over time | exposure transients, night, glare |
| C2 | blur metric per detection crop | motion blur |
| C3 | lidar/radar overlay residual vs image row (during yaw) | rolling shutter |
| C4 | projection error map cylinder vs deformed cylinder | F-11 lens-model mismatch |
| C5 | edge alignment score per recording | calibration drift |
| C6 | camera-vs-range-sensor position offset vs speed | time offset |
| C7 | out-of-view leak share (F-10) per query | invalid-projection handling |
| C8 | blockage labels / sharpness per region | soiling |

## References

- Debevec, P. E., Malik, J. "Recovering high dynamic range radiance maps from photographs." SIGGRAPH 1997.
- Zhang, Z. "A flexible new technique for camera calibration." IEEE TPAMI, 2000.
- Hartley, R., Zisserman, A. "Multiple View Geometry in Computer Vision." Cambridge University Press, 2nd ed., 2003.
- Meingast, M., Geyer, C., Sastry, S. "Geometric models of rolling-shutter cameras." OMNIVIS workshop, 2005.
- Scaramuzza, D., Martinelli, A., Siegwart, R. "A toolbox for easily calibrating omnidirectional cameras." IROS 2006.
- Kannala, J., Brandt, S. S. "A generic camera model and calibration method for conventional, wide-angle, and fish-eye lenses." IEEE TPAMI, 2006.

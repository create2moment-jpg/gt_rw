# Ranked ideas: classical sensor knowledge → model, pipeline and debugger

Ranking = expected value / effort, with "verify-first" items placed on top because they can invalidate other conclusions. All impact statements are **hypotheses** until measured. Applicability: **GT** = offline ground-truth model (cameras + reference lidar); **1v5r** = online model (FC1 + 5 radars, QNN). Effort: **S** ≤ 1 week, **M** 1-4 weeks, **L** > 1 month (rough, includes one retraining where needed).

Cross-references: L-x / 3.x in `lidar.md`, R-x / 3.x in `radar.md`, H-x in `fusion_and_tracking.md`, F-xx in `../ground_truth/11_findings.md`.

## Summary table

| Rank | ID | Idea | GT | 1v5r | Effort |
|---|---|---|---|---|---|
| 1 | I-01 | Verify lidar NaN-`delta_t` invalidation; fill `delta_t` from PCD timestamp | ●● | - | S |
| 2 | I-02 | Fix radar truncation at 100k points (stratify or raise the cap) | ● (5v5r1l) | ●● | S |
| 3 | I-03 | Ego-Doppler consistency audit (mounting yaw, time offset, compensation) | ● | ●● | S |
| 4 | I-04 | CTRA memory propagation using the predicted acceleration and yaw rate | ●● | ●● | S |
| 5 | I-05 | Duplicate gating between learned and memory queries before birth | ●● | ●● | S |
| 6 | I-06 | Memory eviction policy: protect active tracks, larger K offline | ●● | ● | S |
| 7 | I-07 | Radar z renormalisation and elevation-quality masking | ● | ●● | S |
| 8 | I-08 | Load SNR and quality flags as radar features (measurement noise) | ● | ●● | M |
| 9 | I-09 | Sensor-relative line-of-sight features / sensor-id embedding | ● | ●● | M |
| 10 | I-10 | Multi-sweep lidar accumulation with past and future sweeps (offline) | ●● | - | M |
| 11 | I-11 | Existence probability with P_D-aware misses instead of 0.35/0.25/4 | ●● | ●● | M |
| 12 | I-12 | Offline RTS smoothing with rigid size per track for GT labels | ●● | - | M |
| 13 | I-13 | Velocity-aware radar queries | - | ●● | M |
| 14 | I-14 | Doppler-consistency confidence and auxiliary loss | ● | ●● | M |
| 15 | I-15 | Time-aligned sampling per sensor and radar scan (OOSM analogue) | ● | ●● | M |
| 16 | I-16 | Per-sensor and per-scan radar dropout augmentation (enable existing) | ● | ●● | S |
| 17 | I-17 | Radial de-smearing of accumulated radar points | ● | ●● | S |
| 18 | I-18 | Explicit radar pillar statistics (linear RCS sum/max, v_r std, static/moving counts) | ● | ●● | S-M |
| 19 | I-19 | Intensity normalisation and intensity-dropout augmentation | ●● | - | S |
| 20 | I-20 | Ego-vehicle point crop | ●● | - | S |
| 21 | I-21 | Observability-aware labels and evaluation strata | ●● | ●● | S |
| 22 | I-22 | P_D/visibility-aware fusion weights (mask invalid samples, F-10) | ●● | ●● | M |
| 23 | I-23 | Height-above-ground feature | ●● | - | M |
| 24 | I-24 | Lidar ego-motion deskew with per-point timestamps | ●● | - | M |
| 25 | I-25 | Ghost tag features and synthetic mirror-ghost augmentation | ● | ●● | M-L |
| 26 | I-26 | Position-covariance head and NIS-calibrated uncertainty | ●● | ● | M-L |
| 27 | I-27 | Calibration and time-offset perturbation augmentation | ● | ●● | S-M |
| 28 | I-28 | Visibility (free/unknown) channel by ray casting | ●● | - | M-L |
| 29 | I-29 | Lidar weather simulation augmentation (fog, snow, spray) | ●● | - | M |
| 30 | I-30 | L-shape / cluster sanity checks and refinement for GT boxes | ●● | - | M |
| 31 | I-31 | Rolling-shutter time-of-row correction in camera projection | ● | ● | M |
| 32 | I-32 | Cluster-based query proposals for lidar (GT) | ●● | - | M |

●● strong fit, ● possible, - not applicable.

---

## Details

### I-01 Verify lidar NaN-`delta_t` invalidation; fill `delta_t` from the PCD timestamp
- **Problem:**
  - The Loomy loader sets `delta_t = NaN` (`XC/datasets/alliance/loader/lidar.py:234-235`), and both lidar voxelisers mark any point with a NaN channel invalid (`XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:131,359`; `MM/components/lidar/nn/voxelizers/lidar_pypillars_voxelizer.py:145`).
  - The static reading says the lidar branch may receive no valid points. A NaN-replacement step may exist that I did not find.
  - Separately, the per-point `timestamp` in the PCD is discarded.
- **Classical source:** sensor-data validation before any processing; per-point timing for deskewing (`lidar.md` §3.5).
- **Where:** loader (`lidar.py:229-235`) and voxeliser mask.
- **GT / 1v5r:** GT (all lidar variants). 1v5r has no lidar.
- **Effort:** S (measurement 1 day; fix 1-2 days; retraining if lidar was indeed dead).
- **Measure:**
  - Valid-point fraction and non-empty pillars after the mask, and the s4 map norm on real batches.
  - Then mAP of the lidar-only variant with `delta_t := timestamp - t_ref` (or 0) vs current.
- **Workbench:** S0 per-channel NaN fraction; S1 valid-point count and pillar occupancy; S2 lidar map channel stats (dead map alarm).

### I-02 Radar truncation at 100,000 points
- **Problem:** the loader keeps the first 100,000 points (`XC/.../loader/radar.py:154-162`), and one test file has 115,188. Which points are lost depends on the PCD order (unknown). Whole sensors or the newest scans could be dropped systematically.
- **Classical source:** real-time budget management. Classical trackers drop the oldest or lowest-SNR detections first, never arbitrary ones.
- **Where:** loader. Optionally move truncation after the voxeliser's temporal filter (6 scans per sensor), which removes most of the excess anyway.
- **GT / 1v5r:** 1v5r strongly; GT `_5v5r1l`.
- **Effort:** S.
- **Measure:** distribution of the raw point count per frame; the fraction of frames above 100k; per-sensor and per-scan counts before and after truncation; mAP in dense scenes before and after.
- **Workbench:** R0 (points vs cap, per sensor, per delta_t), a time series per recording.

### I-03 Ego-Doppler consistency audit
- **Problem:** errors in ego-motion compensation, mounting yaw or sensor time offset corrupt `v_r_og` and positions silently.
- **Classical source:** instantaneous ego-motion estimation from the static Doppler cosine (Kellner et al. 2013); sensor alignment monitoring.
- **Where:** analysis only, using the raw `radial_velocity` (in the PCD, not loaded) and odometry. Optionally a data-quality filter.
- **GT / 1v5r:** 1v5r strongly; GT `_5v5r1l`.
- **Effort:** S.
- **Measure:** per sensor and recording, the residual (v_r_og - v_r) - (v_s·u) vs azimuth. Fit yaw offset and time offset, and flag recordings with yaw > 0.5° or offset > 10 ms. Compare model metrics on flagged vs clean recordings.
- **Workbench:** R2 Doppler-vs-azimuth scatter with the static curve per sensor; residual histograms; per-recording alignment table.

### I-04 CTRA memory propagation
- **Problem:** memory reference points use constant velocity (`SD/fusion_head.py:1558-1563`) although the head predicts acceleration and yaw rate. Turning and braking objects drift from their anchors, which risks ID switches and reacquisition by learned queries.
- **Classical source:** CTRV/CTRA motion models (Schubert et al. 2008).
- **Where:** `TemporalPrediction` in the fusion head (memory propagation).
- **GT / 1v5r:** both (ONNX/QNN: only sin/cos and multiplications).
- **Effort:** S (inference-only test first, then fine-tune).
- **Measure:** propagated-anchor-to-GT distance at t+1, by |ω| and |a| bins; ID switches and fragmentation in turns and at intersections; HOTA AssA.
- **Workbench:** per-track propagation residual plot; ω/a strata in the tracking tab.

### I-05 Duplicate gating before birth
- **Problem:** a learned query and a memory query can both score ≥ 0.35 on one object. The learned copy is born with a new ID, and both persist (D-2 in `../ground_truth/07_inference_and_tracking.md`).
- **Classical source:** track-to-detection gating; a new track is initiated only from unassociated measurements.
- **Where:** `TrackIdManager` birth step (post-processing, no retraining needed).
- **GT / 1v5r:** both.
- **Effort:** S.
- **Measure:** duplicate rate (two active IDs whose boxes overlap with BEV IoU > 0.3 on one GT), IDF1, FP rate.
- **Workbench:** duplicate-ID event list and overlay.

### I-06 Memory eviction policy
- **Problem:** active tracks die implicitly when they drop out of the top-K (F-32). Classical trackers never delete confirmed tracks because of capacity rank.
- **Classical source:** track management (Blackman and Popoli 1999).
- **Where:** memory manager top-K selection (`SD/memory_manager.py:462-478`); `prioritise_tracks` flag (False).
- **GT / 1v5r:** GT strongly (no latency budget, so K can grow); 1v5r via prioritisation only.
- **Effort:** S.
- **Measure:** eviction rate of active tracks per frame vs scene density; ID switches in traffic jams; HOTA.
- **Workbench:** per-track top-K rank time series; death-reason histogram (miss / eviction).

### I-07 Radar z renormalisation and elevation quality
- **Problem:** radar z is normalised with ±15 m (3 x the volume, `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py:126-128`), so it occupies a narrow band. Low-quality elevation adds noise. Overhead structures project into lanes.
- **Classical source:** elevation measurement quality handling; overhead-structure classification.
- **Where:** voxeliser normalisation; optional mask using `elevation_angle_quality` (needs I-08 loading).
- **GT / 1v5r:** 1v5r; GT `_5v5r1l`.
- **Effort:** S (QNN normalisation constants change; retraining).
- **Measure:** z histograms per generation; ablation of z (zeroed) vs current vs renormalised; FP rate under sign bridges and bridges.
- **Workbench:** R5 z histogram per generation, z vs range, z of in-box points vs box z.

### I-08 SNR and quality flags as radar features
- **Problem:** the model cannot tell reliable from noisy detections. `signal_to_noise_ratio` and three quality fields exist in the PCD but are not loaded (`XC/datasets/alliance/definitions.py:62-68`).
- **Classical source:** the measurement covariance R in the Kalman update; SNR-dependent angle accuracy (Cramér-Rao).
- **Where:** `RADAR_FEATURES_TO_LOAD`, `RadarPointFeatureIndex`, `DroGridFeatureIndex`, normalisation statistics, and the QNN input layout (must match the product repo, `definitions.py:81-82` comment).
- **GT / 1v5r:** 1v5r strongly (if the product radar interface provides SNR); GT `_5v5r1l`.
- **Effort:** M (cross-repo contract).
- **Measure:** mAP and lateral error in far range and at the FOV edge; calibration of the localisation error vs SNR.
- **Workbench:** R3 SNR histograms; lateral residual vs SNR (an empirical noise model); quality-flag histograms.

### I-09 Line-of-sight features / sensor-id embedding
- **Problem:** `v_r_og` is the velocity along the **sensor** line of sight, but the model only knows positions relative to the vehicle origin and has no sensor id (`_slice_feature` excludes it). Near the corner radars the two directions differ by tens of degrees, so velocity direction is ambiguous.
- **Classical source:** Doppler measurement model h(x) = v·u(x, p_s); dual-Doppler full-velocity estimation (Kellner et al. 2014).
- **Where:** voxeliser features (add cos/sin of the sensor-relative azimuth, or the LoS unit vector) or a sensor-id embedding; requires the sensor mounting positions.
- **GT / 1v5r:** 1v5r; GT `_5v5r1l`.
- **Effort:** M.
- **Measure:** velocity error (magnitude and heading) for crossing traffic and near range; Doppler-consistency residual (I-14).
- **Workbench:** per-point LoS overlay; velocity error vs angle between LoS and object velocity.

### I-10 Multi-sweep lidar accumulation (offline)
- **Problem:** the GT lidar path uses a single sweep (inference from the NaN `delta_t`). Far and sparse objects have few points, and velocity must come from memory alone.
- **Classical source:** ego-compensated scan accumulation; nuScenes multi-sweep with time lag (Caesar et al. 2020); offboard detection with past **and future** frames (Qi et al. 2021).
- **Where:** loader (needs ego poses per sweep) plus `delta_t` (I-01); the point cap of 460,800 must grow.
- **GT / 1v5r:** GT only.
- **Effort:** M.
- **Measure:** AP by range bin (> 80 m), velocity error, small-object recall; compute cost.
- **Workbench:** L2 density vs range for N = 1, 3, 5 sweeps; points-in-box vs range curves.

### I-11 Existence probability with P_D-aware misses
- **Problem:** the hard thresholds (birth 0.35, miss < 0.25, death after 4 misses, unlimited coasting in [0.25, 0.35)) ignore whether a sensor could see the object. Occlusion or FOV-exit misses count the same as absence, and ghost continuations can coast forever.
- **Classical source:** IPDA/JIPDA existence (Mušicki et al. 1994); Bernoulli existence in PMBM (García-Fernández et al. 2018); SPRT track scores (Blackman and Popoli 1999).
- **Where:** `TrackIdManager` (post-processing first; later learned P_D).
- **GT / 1v5r:** both.
- **Effort:** M.
- **Measure:** HOTA, AssA, fragmentation, ghost-track lifetime (FP-2), FN-5.
- **Workbench:** per-track score and existence traces; misses tagged in/out of coverage; P_D map per frame.

### I-12 Offline RTS smoothing with rigid size (GT labels)
- **Problem:** GT labels come from a forward-only tracker. Boxes jitter, sizes vary within a track, and velocities lag.
- **Classical source:** RTS / fixed-interval smoothing (Rauch et al. 1965); rigid-body size constraint; offboard track refinement (Qi et al. 2021).
- **Where:** post-processing of the GT model's output tracks (class-specific CTRV/CTRA UKF-RTS), optionally with predicted uncertainty (I-26).
- **GT / 1v5r:** GT only.
- **Effort:** M.
- **Measure:** centre/yaw/size error vs manual labels (`evil` `alliance_manual_labels`); size std within a track; velocity and acceleration error.
- **Workbench:** per-track raw vs smoothed trajectory overlay; size-consistency histogram.

### I-13 Velocity-aware radar queries
- **Problem:** radar query proposals carry only positions (`SD/head.py:276-305`). The query starts without the velocity evidence that radar measures directly.
- **Classical source:** measurement-driven track initialisation with Doppler (classical radar trackers initialise velocity from v_r and refine it).
- **Where:** `_extract_radar_queries` (add pooled `v_r_og`, LoS and delta_t statistics to the content or positional embedding); `radar_query_roi_pooling` already exists.
- **GT / 1v5r:** 1v5r.
- **Effort:** M.
- **Measure:** velocity error at first detection (track age 0-2 frames); time to stable velocity; radar-only FOV metrics (`R1/:372-375`).
- **Workbench:** velocity error vs track age; radar query position/velocity overlay.

### I-14 Doppler-consistency confidence and auxiliary loss
- **Problem:** the predicted velocities are not tied to the Doppler measurements. Radar ghosts with inconsistent Doppler are not penalised explicitly.
- **Classical source:** Doppler gating; measurement likelihood in association (`radar.md` §3.11).
- **Where:** training loss (robust residual over in-box radar points) and/or a post-hoc confidence factor; needs LoS (I-09).
- **GT / 1v5r:** 1v5r; GT `_5v5r1l`.
- **Effort:** M.
- **Measure:** FP rate in the radar-only FOV; velocity error; ghost-candidate FP count.
- **Workbench:** per-detection Doppler residual; residual-vs-score scatter (TP vs FP).

### I-15 Time-aligned sampling (OOSM analogue)
- **Problem:** one 3-D point is sampled in all sensors, but radar evidence is 80-600 ms old (Gen5), lidar spans 100 ms, and cameras have their own timing. Fast objects are sampled where their old evidence is not.
- **Classical source:** predict-to-measurement-time; OOSM retrodiction (Bar-Shalom 2002).
- **Where:** sampling in deformable cross-attention: x_s = x - v_query·Δt_s.
- **GT / 1v5r:** 1v5r strongly (radar latency); GT moderate.
- **Effort:** M.
- **Measure:** centre and velocity error vs speed; gains on oncoming and crossing traffic.
- **Workbench:** R8 in-box point position vs delta_t slope; camera vs range-sensor offset vs speed (C6).

### I-16 Per-sensor and per-scan radar dropout augmentation
- **Problem:** with all 5 radars always present in training (`R1/:907`), a sensor outage or interference scan in the field is out of distribution. The degraded-variant evaluations (`R1/:1002-1034`) show the dependency.
- **Classical source:** graceful degradation and sensor-health management in fusion.
- **Where:** `RandomRadarDropoutConfig` already exists (`XC/datasets/common/augmenter/radar_fov_transformation.py:346-375`, commented out in `R1/:911`); add per-scan dropout via delta_t.
- **GT / 1v5r:** 1v5r.
- **Effort:** S.
- **Measure:** mAP on the dropout variants; the full-5R mAP must not drop.
- **Workbench:** R10 per-sensor count time series; metrics per active-sensor set.

### I-17 Radial de-smearing of accumulated radar points
- **Problem:** 6 scans over ~0.5 s smear moving objects (10 m at 20 m/s).
- **Classical source:** motion compensation of measurements to a common time.
- **Where:** voxeliser pre-step: x' = x + v_r_og·(-delta_t)·u (radial component only); needs LoS (I-09) or an approximation with the origin direction.
- **GT / 1v5r:** 1v5r; GT `_5v5r1l`.
- **Effort:** S (feature, QNN pre-processing).
- **Measure:** in-box point spread along the velocity for moving GT; AP for moving objects.
- **Workbench:** R8 point position vs delta_t per box, before and after.

### I-18 Explicit radar pillar statistics
- **Problem:** the MAPE pooling must learn RCS power sums, Doppler spread (micro-Doppler) and static/moving split from 10 normalised points, which is hard under quantisation.
- **Classical source:** cluster features for radar classification (Schubert et al. 2015); micro-Doppler (Chen 2011).
- **Where:** voxeliser global pillar features (like `num_points`, `pypillars_voxelizer.py:349-362`).
- **GT / 1v5r:** 1v5r.
- **Effort:** S-M.
- **Measure:** classification accuracy (pedestrian, cyclist), parked-car recall, ablations.
- **Workbench:** R9 v_r spread per box by class; RCS sum vs range per class.

### I-19 Intensity normalisation and intensity dropout
- **Problem:** raw intensity depends on sensor model, range, incidence and weather. The fix today is a binary switch (`zero_out_intensity`, `GT/model.py:822`), reverted in the DLE variant (F-08).
- **Classical source:** radiometric calibration (Kashani et al. 2015); per-channel calibration (Levinson and Thrun 2010).
- **Where:** loader or encoder: range/incidence correction or per-recording quantile normalisation; augmentation that zeroes or scales intensity with probability p.
- **GT / 1v5r:** GT.
- **Effort:** S.
- **Measure:** mAP with intensity on vs zeroed at inference (dependency test); cross-sensor transfer (Velodyne → Innoviz).
- **Workbench:** L4 intensity histograms (raw), intensity vs range per sensor and recording.

### I-20 Ego-vehicle point crop
- **Problem:** self-returns and mounting structures form a fixed pattern near the ego box, which may cause near-range FPs.
- **Classical source:** standard ego-mask in every lidar pipeline.
- **Where:** loader (vehicle geometry exists in `XC/datasets/alliance/loader/vehicle_geometry.py`).
- **GT / 1v5r:** GT.
- **Effort:** S.
- **Measure:** ego-box point count; FPs within 3 m of the ego.
- **Workbench:** L7 average occupancy in the vehicle frame (static hot pillars).

### I-21 Observability-aware labels and evaluation strata
- **Problem:** labels and metrics treat every object as observable. GT auto-labels may contain objects with 0-2 lidar points; 1v5r is evaluated on objects that radar never saw (CFAR masking, FOV).
- **Classical source:** P_D modelling; "detectable target" definitions in tracker evaluation.
- **Where:** label pipeline (flags) and evil strata (no model change).
- **GT / 1v5r:** both.
- **Effort:** S.
- **Measure:** metrics per observability stratum; the FN share that is "under-observed".
- **Workbench:** per-object evidence card (lidar/radar points, cameras); points-in-box vs range TP/FN scatter.

### I-22 P_D/visibility-aware fusion weights
- **Problem:** the fixed-sum fusion adds every map's sample, including out-of-view camera samples that leak `ReLU6(calib_embed)` (F-10). Sensor reliability is not represented.
- **Classical source:** P_D-weighted measurement fusion (Munz et al. 2010); reliability weighting / covariance intersection (Julier and Uhlmann 1997).
- **Where:** deformable cross-attention: mask invalid samples after embedding; optionally `compute_weights=True` with visibility inputs (fix F-16 first).
- **GT / 1v5r:** both.
- **Effort:** M.
- **Measure:** FP/FN near FOV borders, under camera or radar dropout.
- **Workbench:** C7 leak share per query; per-sensor sample norms (S4).

### I-23 Height-above-ground feature
- **Problem:** with one z layer per pillar, ground and low objects mix. Absolute z is ambiguous on slopes and ramps.
- **Classical source:** ground segmentation (Himmelsbach et al. 2010; Zermas et al. 2017).
- **Where:** loader or voxeliser (per-pillar min-z → smoothed ground → `z - z_g` per point).
- **GT / 1v5r:** GT.
- **Effort:** M.
- **Measure:** recall for low objects (children, kerb-side debris, motorbikes lying down) and on slopes; z-centre error.
- **Workbench:** L3 z histograms and z_min/z_max maps; ground-fit residual.

### I-24 Lidar ego-motion deskew
- **Problem:** static structure has a seam and moving objects have azimuth-dependent time offsets if the data is not deskewed (unknown whether the conversion does it).
- **Classical source:** per-point pose interpolation (standard in lidar odometry and mapping).
- **Where:** loader (needs the per-point timestamp and odometry).
- **GT / 1v5r:** GT.
- **Effort:** M.
- **Measure:** seam offset on static structure; centre bias of moving objects vs azimuth.
- **Workbench:** L8 timestamp spread and seam azimuth; seam-step statistic.

### I-25 Ghost tag features and synthetic mirror ghosts
- **Problem:** multipath, mirror (guardrail) and sign-bridge ghosts enter the radar map as real points. Today the only handling is the removal of sign-bridge ghost **labels** from training (`TC/:321`).
- **Classical source:** geometric ghost tests, multipath models, learned ghost detection (Kraus et al. 2020).
- **Where:** voxeliser features (`behind_static_boundary`, `double_range_of_strong_target`); augmentation that mirrors moving points across detected guardrails without labels.
- **GT / 1v5r:** 1v5r.
- **Effort:** M-L.
- **Measure:** FP rate on highways with guardrails, in tunnels and under gantries; radar-only FOV precision.
- **Workbench:** R7 ghost-candidate overlay; FP triage "radar ghost candidate".

### I-26 Position-covariance head and NIS calibration
- **Problem:** there is no uncertainty for gating, smoothing (I-12) or downstream fusion; memory propagation does not widen with coasting.
- **Classical source:** Kalman covariance propagation; NIS/NEES consistency tests (Bar-Shalom et al. 2001); aleatoric uncertainty (Kendall and Gal 2017).
- **Where:** prediction head (log-variance outputs, NLL loss); memory propagation P = FPFᵀ + Q (H-2).
- **GT / 1v5r:** GT strongly (labels with confidence); 1v5r for downstream fusion.
- **Effort:** M-L.
- **Measure:** calibration (the fraction of GT inside the k-σ ellipse vs expected), NIS histogram, reacquisition rate.
- **Workbench:** NIS histogram, reliability diagram, uncertainty vs range and observability.

### I-27 Calibration and time-offset perturbation augmentation
- **Problem:** real extrinsic and time errors (yaw 0.2-1°, 10-50 ms) are absent from the training distribution.
- **Classical source:** sensor alignment tolerance analysis; robust fusion.
- **Where:** augmentation (consistent across points, boxes and camera projections). `global_affine_transformation.py` exists but is not configured.
- **GT / 1v5r:** both.
- **Effort:** S-M.
- **Measure:** metric drop under synthetic misalignment, before and after training with augmentation.
- **Workbench:** L10/C5 alignment scores per recording, used as strata.

### I-28 Visibility (free/unknown) channel
- **Problem:** an empty pillar can mean free space or occluded space, and the model cannot tell which.
- **Classical source:** occupancy grids with ray casting; visibility for 3D detection (Hu et al. 2020).
- **Where:** loader (ray casting from the sensor origin into the BEV grid) plus an extra input channel.
- **GT / 1v5r:** GT (lidar); a radar version is weak (inference).
- **Effort:** M-L.
- **Measure:** FN vs occlusion fraction; FP in occluded regions.
- **Workbench:** visibility map overlay; per-box shadow fraction.

### I-29 Lidar weather simulation augmentation
- **Problem:** rain, fog, snow and spray cause near-range clutter and range loss. Training data may under-represent them.
- **Classical source:** physical fog/snow models (Hahner et al. 2021, 2022); DROR (Charron et al. 2018).
- **Where:** augmentation; the existing `global_noise_in_air.py` is radar-oriented.
- **GT / 1v5r:** GT.
- **Effort:** M.
- **Measure:** metrics on weather-tagged subsets; FPs from spray behind vehicles.
- **Workbench:** L6 near-range noise statistic per frame, used as a weather proxy and stratum.

### I-30 L-shape / cluster sanity checks and refinement for GT boxes
- **Problem:** GT boxes can have wrong yaw or size when observation is partial, and there is no geometric consistency check.
- **Classical source:** L-shape fitting (Zhang et al. 2017); Euclidean clustering.
- **Where:** post-processing and label QA (the GT pipeline).
- **GT / 1v5r:** GT.
- **Effort:** M.
- **Measure:** yaw/size disagreement rate between model boxes and L-shape fits on well-observed objects; correlation with manual-label error.
- **Workbench:** per-box in-box point overlay with the L-shape fit; disagreement histogram.

### I-31 Rolling-shutter time-of-row correction
- **Problem:** the camera projection assumes a global shutter. Under yaw or fast relative motion, rows are captured at different times.
- **Classical source:** rolling-shutter camera models (Meingast et al. 2005).
- **Where:** camera projection in cross-attention: x - v_rel·(t_row - t_ref).
- **GT / 1v5r:** both (FC1 and TV).
- **Effort:** M.
- **Measure:** projection residual vs row during yaw; near-range lateral error of fast objects.
- **Workbench:** C3 overlay residual vs image row.

### I-32 Cluster-based query proposals for lidar (GT)
- **Problem:** GT recall relies on learned anchors plus a ±10 m residual. There are no data-dependent proposals for lidar (1v5r has radar queries).
- **Classical source:** segmentation and clustering as object hypotheses (Bogoslavskyi and Stachniss 2016).
- **Where:** pre-model clustering (or a lidar heatmap head as in 1v5r radar queries) → prepended dynamic queries (`_prepend_dynamic_queries` exists in the fusion head).
- **GT / 1v5r:** GT.
- **Effort:** M.
- **Measure:** recall of new objects in the first frame; far-range recall; anchor coverage (H-14 in `../ground_truth/05_feature_extraction_and_sampling.md`).
- **Workbench:** cluster overlay; "cluster without detection" FN candidates.

---

## Statistics and plots the sensor data explorer must support (consolidated)

| Group | Statistic / plot | Used by |
|---|---|---|
| Input health | per-channel NaN fraction; valid points after the voxeliser mask; non-empty pillars; caps (lidar 460,800 points; radar 100,000 points, 10,000 pillars, 10 per pillar) | I-01, I-02, I-18 |
| Lidar geometry | BEV density per range/azimuth; occupancy vs range; z histogram with ±5 m markers; per-pillar z_min/z_max; ground-fit residual | I-10, I-23, I-28 |
| Lidar radiometry | raw intensity histogram per sensor and recording; intensity vs range and elevation; saturation fraction; bloom detector | I-19 |
| Lidar timing | timestamp spread per frame; seam azimuth and seam step | I-01, I-24 |
| Lidar noise | near-range isolated / low-intensity point count; ego-box points | I-20, I-29 |
| Radar per sensor | point count per scan (time series); delta_t histogram (scans kept); RCS, SNR, quality histograms; z per generation | I-02, I-07, I-08, I-16 |
| Radar Doppler | v_r vs azimuth with the static-world curve; (v_r_og - v_r) residual vs odometry; ambiguity interval; v_r spread per box | I-03, I-09, I-18 |
| Radar ghosts | moving points behind the static boundary; double-range pairs; static high-RCS in-lane points | I-25 |
| Per object | lidar points in box vs expected; radar points, RCS sum, SNR max, scans contributing; Doppler residual; cameras visible; shadow fraction | I-14, I-21, I-28 |
| Tracking | score trace with 0.25/0.35 bands; misses; top-K rank; death reason; propagation residual by ω/a; duplicate-ID events; existence/NIS when available | I-04, I-05, I-06, I-11, I-26 |
| Calibration/sync | lidar/radar overlay on images; edge alignment score; lidar-radar static registration; camera vs range-sensor offset vs speed; residual vs image row | I-15, I-27, I-31 |
| Run/dataset level | distributions of all of the above, compared between datasets and recordings, with drift alarms | all |

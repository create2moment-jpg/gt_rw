# SC-01: Fast ego rotation (high yaw rate: U-turns, roundabouts, tight junction turns, parking manoeuvres)

**Levels:** L2 (urban AEB at junctions, Euro NCAP turn-across-path), L2+ (urban assist), L4/L5 (the main exposure: robotaxi in dense urban ODD with roundabouts, U-turns and parking); L3 motorway barely (yaw rates there are < 5 °/s) · **Capabilities:** CAP-12, CAP-14, CAP-15, CAP-19, CAP-29, CAP-30, CAP-37 · **Setups:** GT, 1v5r

Owner's questions, answered in short in section 8:
1. Is our temporal model good enough under fast ego rotation?
2. Is it sensor dependent?
3. How can we improve it?
4. Does adding yaw/orientation to the ego-motion compensation help?

Path aliases as in `docs/ground_truth/09_code_navigation.md`, plus:
- `XC/` = `xtorch_common/src/xtorch_common/`
- `ROP/` = `XC/datasets/alliance/relative_odometry_processor.py`
- `ODL/` = `XC/datasets/alliance/loader/odometry.py`
- `GAT/` = `XC/datasets/common/augmenter/global_affine_transformation.py`
- `RT/` = `MM/configs/model/release_temporal/model.py`, `R1/` = `MM/configs/model/release_temporal_1v5r/model.py`
- `RPV/` = `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`
- `PPV/` = `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py`

Evidence labels: **(code)** read at the cited line; **(derivation)** arithmetic; **(hypothesis)** needs measurement; **(assumption)** a number not in the repository.

---

## 1. Scenario and requirements

**What happens.** The ego vehicle turns fast. Everything around it sweeps through the sensor frame at an angular rate ω (ego yaw rate) even if it stands still. A static object at range r moves tangentially in the ego frame at r·ω.

**Typical yaw rates (derivation, ω = v / R = a_lat / v):**

| Manoeuvre | Ego speed | Radius | Yaw rate |
|---|---|---|---|
| Motorway curve | 30 m/s | 500-1000 m | 2-3.5 °/s |
| Fast motorway ramp | 20 m/s | 150 m | 7.6 °/s |
| Urban 90° turn (comfort, a_lat ≈ 3 m/s²) | 6-8 m/s | 12-20 m | 22-38 °/s |
| Roundabout | 8 m/s | 15 m | 31 °/s |
| U-turn / three-point turn | 3-5 m/s | 5-6 m | 30-57 °/s |
| Parking, evasive swerve | low speed / transient | - | up to 60-90 °/s |

Comfortable driving keeps a_lat ≤ 3 m/s², so ω > 30 °/s only occurs below about 6 m/s (22 km/h) (derivation: ω = a_lat/v = 3/5.7 = 0.52 rad/s = 30 °/s). High yaw rate therefore comes with **low ego speed, urban scenes, near objects and VRUs**. Objects at 50 m still matter (oncoming traffic in a roundabout exit, a pedestrian crossing at the far end of a junction); objects at 100 m matter less.

**Expectations per level** (KPIs from `../01_levels_and_capabilities.md` §3):
- **Yaw** (CAP-14): L2 ±5-10°, L3/L4 ±2-3°, GT ±1-2°.
- **Position** (CAP-12): L4 ±0.1-0.2 m near field (< 30 m).
- **Velocity** (CAP-15): L4 ±0.2 m/s.
- **ID persistence** (CAP-19): no ID switch while the scene rotates through the frame.
- **Δt independence** (CAP-29): the same behaviour at 15 Hz online and at the training rate.
- **Motion compensation** (CAP-30): lidar sweep, rolling shutter and sensor sync must not produce rotation-dependent offsets.

The key requirement: **detection and tracking quality must not degrade with |ω|**. A good acceptance test: per-|ω| bin, yaw and centre error stay within 1.5x of straight driving (section 7).

---

## 2. Physics and sensors

### 2.1 The size of the effect: what a wrong rotation would cost

If the ego rotation between two frames were ignored, a target at range r would appear displaced by the chord 2r·sin(ωΔt/2) (derivation):

| ω | Δt | Δψ = ωΔt | r = 50 m | r = 100 m |
|---|---|---|---|---|
| 30 °/s | 0.067 s (15 Hz online) | 2.0° | 1.75 m | 3.49 m |
| 60 °/s | 0.067 s | 4.0° | 3.49 m | 6.98 m |
| 30 °/s | 0.5 s (~2 Hz training, owner) | 15° | 13.1 m | 26.1 m |
| 60 °/s | 0.5 s | 30° | 25.9 m | 51.8 m |

For comparison:
- A memory query can move its box at most ±10 m per axis from its reference (`SD/fusion_head.py:1468`).
- The Hungarian memory bias of 1.25 cost units equals 2.5 m of x/y error (`SD/fusion_head_loss.py:366-388`, `docs/ground_truth/04_query_lifecycle.md` §7.1). A propagated reference that is wrong by more than about 2.5 m makes a learned query the cheaper match, so the track's ID is lost (inference).

A wrong velocity rotation (velocity not rotated) would cost |v|·Δt·2 sin(Δψ/2): 0.07 m for 15 m/s at 15 Hz and 60 °/s, but 3.9 m for 15 m/s at 0.5 s and 60 °/s (derivation).

**The code does not make these errors** (section 3). What remains are second-order errors, which are sensor-, timing- and representation-dependent (2.2-2.6).

### 2.2 Odometry and timing
- A time offset δ between the pose and the sensor data turns into a tangential error r·ω·δ. At 60 °/s (1.047 rad/s), δ = 5 ms gives 0.26 m at 50 m and 0.52 m at 100 m; δ = 20 ms gives 1.05 m and 2.09 m (derivation).
- A relative heading error ε of the odometry gives r·ε: 0.1° → 0.09 m at 50 m, 0.17 m at 100 m (derivation).
- Odometry-based relative poses are usually very accurate over 0.07-0.5 s (IMU-aided; assumption). Timing is the main risk.

### 2.3 Lidar (GT only): rolling scan
- A spinning lidar at 10 Hz scans for 100 ms (`docs/sensors/lidar.md` §3.5). During one sweep the ego rotates by ω·T_sweep: 3° at 30 °/s, 6° at 60 °/s.
- **Without deskewing**, static points carry an azimuth-dependent rotation error of up to ±ωT/2 relative to a mid-sweep reference. At 60 °/s that is ±3°: ±2.6 m at 50 m and ±5.2 m at 100 m. There is also a 6° overlap or gap at the seam (derivation).
- It is **unknown** whether the conversion deskews ego motion (`docs/sensors/lidar.md` §3.5). The PCD carries a per-point `timestamp` (u64), but the loader drops it and writes `delta_t = NaN` (`XC/datasets/alliance/loader/lidar.py:234-235`, F-58).
- Rotation makes the sweep-time skew **range-proportional**, unlike translation (v_ego·T = 0.6 m at 6 m/s, range-independent). Rotation is therefore the dominant lidar motion distortion in this scenario (derivation).

### 2.4 Camera: rolling shutter and motion blur
- Rolling-shutter readout of 10-30 ms is typical (inference, `docs/sensors/camera.md` §1.3). With 20 ms (assumption), the image is skewed by ω·t_ro = 1.2° from top to bottom row at 60 °/s.
- An object whose rows are read ±10 ms from the frame timestamp is displaced by ±0.6° in bearing: ±0.52 m at 50 m (derivation).
- **Motion blur** from ego rotation is bearing-rate × exposure: 0.6° for a 10 ms exposure at 60 °/s. Assuming about 17 px/° for FC1 (≈1900 px over 111.6°, assumption), that is ≈ 10 px, i.e. more than one stride-8 feature cell. Night exposures (20+ ms) double this.
- The head assumes a global shutter and projects with the frame's static extrinsics (`docs/sensors/camera.md` §1.3, inference from `SD/deformable_cross_attention.py:268-295`).

### 2.5 Radar (1v5r): ego-motion compensation and accumulation
- `radial_velocity_over_ground` removes the sensor's own velocity v_s = v_ego + ω × p_s from the Doppler (`docs/sensors/radar.md` §3.6).
  - At 60 °/s, a corner radar with a lever arm of 2-4 m (assumption) has a rotation-induced velocity of 2.1-4.2 m/s.
  - If the upstream compensation omitted the ω × p_s term, static clutter would show 2-4 m/s of false Doppler only while turning (hypothesis; check R2 in `docs/sensors/radar.md`).
- The radar cloud aggregates **6 scans over ≤ 0.6 s** (`RPV/:206-235`), "aggregated from ego motion compensated individual point clouds" (code comment, `GAT/:194`).
  - Over that window the ego rotates by up to 36° at 60 °/s.
  - The static world stays consistent if each scan's pose is right. An old scan with a 1° heading error is displaced by 1.7 m at 100 m (derivation).
  - Moving objects leave curved trails. The comment at `GAT/:194-202` notes this.
- **Latency cut:** Gen5 radar evidence is at least 80 ms old (`docs/sensors/radar.md` §0.2). This is ego-compensated (hypothesis), so ego rotation adds no error here beyond pose accuracy.

### 2.6 Field of view and range
- **1v5r:** FC1 covers ±55.8° (`R1/:369-375`). At 60 °/s an object crosses the whole FC1 FOV in under 2 s, and objects at the FOV border enter and leave within a few frames. Outside FC1 only radar sees them, with coarse angle (radar resolution, `docs/sensors/radar.md` §1).
- **Both:** the detection volume is asymmetric (x ∈ [-96, 192] m, y ∈ ±48 m, `MM/configs/geometry.py:124-131`). Under rotation, far-forward objects move out of the lateral bounds. Memory queries are normalised without clamping (F-14, `SD/fusion_head.py:1322`).

### 2.7 Data distribution
- **Not measured.** Odometry provides the ego yaw rate per frame (`ego_angular_rates`, `ODL/:200-224`), so the histogram is cheap to compute (section 7).
- **Hypothesis:** |ω| > 30 °/s in about 0.5-3% of frames of a mixed urban/highway fleet, near 0 on motorway-heavy data. Frames above 45 °/s are probably < 0.5%.
- With 95% auto-labels from a GT model (`docs/design_study/1v5r/README.md` §3.3), label quality in exactly these frames is itself uncertain.

---

## 3. How the current models handle it (code-grounded)

Both setups share the same head, memory and motion compensation code (`SD/fusion_head.py`, `SD/memory_manager.py`). The difference is the sensors.

### 3.1 Odometry input (both)
- **Relative pose (code):** `relative_ego_poses = solve(curr_ego_poses, prev_ego_poses) = inv(T_curr)·T_prev`, a full 4x4 SE(3) transform including yaw, pitch and roll (`ROP/:121-130`).
- **Absolute poses (code):** built from the Loomy odometry sample's quaternion and translation (`ODL/:192-198`).
- **Δt (code):** the difference of the two **odometry sample timestamps**, in seconds (`ROP/:131-136`).
- **Reset (code):** on a new sequence the previous pose is overwritten by the current one, so the first frame has identity and Δt = 0 (`ROP/:59-87,104-107`).
- **Pose sync, legacy path (code):** the legacy `OdometrySynchronizationTransform` picks "the closest odometry data. No interpolation is done" (`XC/datasets/alliance/odometry_transformation.py:70-71`). It is not referenced by the usecase configs (grep).
- **Pose sync, Loomy path (inference):** each frame gets one odometry sample (`ODL/:181-224`). How Loomy aligns it to the camera, lidar and label time is not visible in this repository.
- **Unused signals (code):** `ego_velocities` and `ego_angular_rates` are loaded (`ODL/:200-224`), but nothing in the sparse-detection head uses them. `rel_odometry` is consumed only by `TemporalPrediction` (`SD/head.py:737`; `SD/fusion_head.py:1314`; grep).

### 3.2 Memory propagation: geometrically complete for position and velocity (both)
`TemporalPrediction.forward` (`SD/fusion_head.py:1525-1587`):
- `curr_T_last = relative_ego_poses[:, :3, :]` (3x4 = [R | t]) (`:1555`).
- Points: `p_ego = R p + t`, except points exactly at the origin (fresh slots) (`:1561,1575-1587`).
- Velocity: `v_cur = R[:, 0:2] · v` (`:1562`). This is the in-plane yaw rotation (plus pitch/roll terms) of the stored over-ground velocity. Memory stores "absolute velocity in current coordinate system" (`SD/memory_manager.py:446`).
- Prediction: `p_pred = p_ego + v_cur·Δt` (`:1563`).

**Consequences:**
- The full rotation, including yaw, is applied to reference points and velocities. The large errors of section 2.1 do not occur, provided pose and Δt are right (derivation from the code).
- Rotation is handled **outside** the network, by exact geometry. It does not depend on the training rate: at 0.5 s and 60 °/s the 30° rotation is applied exactly.

**F-47 (3x2 block) in this scenario.**
- `R[:, 0:2] · (v_x, v_y)` is exactly R · (v_x, v_y, 0): the rotation of a velocity that is horizontal in the old frame. The z component `R_20 v_x + R_21 v_y` is the geometrically correct consequence of a pitch/roll change, not a leak (derivation).
- Under pure yaw, R_20 = R_21 = 0, so **F-47 has no effect on SC-01**.
- With a combined pitch change Δθ, the z shift is v·Δt·sin Δθ: 30 m/s, 15 Hz, 0.2° → 7 mm; 2 Hz, 1° → 0.26 m (derivation).
- See candidate SC01-C1.

### 3.3 What is *not* rotated: the latent content, yaw, and anything time-related (both)
- **Memory content** is the raw last-layer embedding of frame t-1 (`SD/fusion_head.py:1324`), with no transformation by pose, Δt or velocity (DC-Q-07, CF-5).
  - Whatever the embedding encodes about orientation and velocity direction is expressed **relative to the ego frame of t-1**.
  - Under ego yaw Δψ, the target's yaw in the new frame is ψ − Δψ, but the content still encodes ψ (inference).
- **Memory state fields** are `token_embedding`, `reference_points`, `velocities`, `track_indices`, `num_misses`, `max_track_id` (`SD/memory_manager.py:63-83`).
  - There is **no yaw (or size) field**, so there is no explicit yaw to correct.
  - Yaw is re-predicted every layer from the content: `_reg_orientation(reg_features)` → (sin, cos) (`SD/fusion_head.py:1464-1474`).
- **Positional embedding** of a memory query is `MLP(norm(p_pred))` only (`SD/fusion_head.py:1322-1323`). Position is correct, but orientation, velocity and Δt are not encoded (DC-Q-02 in `docs/design_study/queries_temporal/README.md`).
- **The decoder receives no ego-motion signal at all:**
  - no R or ω;
  - no Δt except through the moved position.

  To output the new yaw ψ − Δψ, the network must infer Δψ from the sensor evidence it samples in frame t. It cannot read it from an input (inference from `SD/fusion_head.py:1314-1324` and the grep in 3.1).
- **Stale yaw prior**, i.e. how far the content yaw is off (derivation):
  - 15 Hz online: Δψ = 2° at 30 °/s, 4° at 60 °/s. That is similar to the L3/L4 yaw budget (±2-3°).
  - ~2 Hz training (owner): Δψ = 15-30°. The decoder must learn to correct or ignore memory yaw in turning frames.
  - Because the rotation is not observable from the inputs, the cheapest solution for the network is to **trust sensor evidence over memory for yaw**. That reduces the temporal benefit for yaw in all frames (hypothesis).
- **Train/inference rate mismatch:**
  - In training, a memory token's content was produced 0.5 s earlier. In 15 Hz inference it was produced 0.067 s earlier.
  - Any implicit "how stale is my content" prior learned at 2 Hz is wrong online (hypothesis).
  - This is the general CAP-29 issue (`../02_operating_conditions.md`). Ego rotation makes it angle-dependent.

### 3.4 Sensor paths

**GT (5 cameras + reference lidar, offline):**
- **Lidar:** single sweep, no deskewing in the loader, per-point time discarded (`XC/datasets/alliance/loader/lidar.py:229-235`). The voxeliser expects `delta_t` within ±0.1 s (`PPV/:26-31`; F-93) but receives NaN. If F-58 holds, every lidar point is invalid and lidar contributes nothing, in every scenario.
- **Cameras:**
  - 4 TV + FC1, projected with static extrinsics at one reference time.
  - No per-camera exposure-time correction.
  - No rolling-shutter model (inference).
  - Cross-attention samples **one 3-D point** in all maps and sums the features (F-12). Any time offset between sensors becomes a rotation-dependent misalignment of r·ω·δ between the camera and lidar features of the same query (derivation).
- **No offline-specific handling:** the offline model runs causally like the online one. No future frames, no smoothing, no multi-sweep (`docs/design_study/encoders/README.md` DC-E-09; DC-Q-04).

**1v5r (1 FC1 camera + 5 radars, online):**
- Same propagation code. `TR = 192` memory tokens (`R1/:359`).
- **Radar:** ego-compensated `v_r_og` and multi-scan accumulation done upstream (`GAT/:173-202`). Point positions are expressed relative to the vehicle origin. The model gets no line-of-sight or sensor id (`docs/sensors/radar.md` §3.6).
- **Camera:** FC1 only. Objects that rotate out of ±55.8° (`R1/:369-375`) keep only radar evidence, which is poor in angle and yaw. Their memory content (with stale yaw) is not corrected (hypothesis).
- **Online rate:** 15 Hz (owner), so the per-frame Δψ is small (≤ 4°). The 2 Hz training mismatch (3.3) applies fully.

### 3.5 Augmentation
- `GlobalAffineTransformation` can rotate a whole frame (yaw range ±0.1 rad, `GAT/:66,485-486`), but it is **disabled** in the temporal configs (`train_transforms=[]  # [GlobalAffineTransformationConfig(...)]`, `RT/:556,1538`; `R1/:444`).
- Even if enabled, it samples **per frame** (`ParameterMode.SAMPLE_PER_FRAME`, `GAT/:118`) and does not list ODOM or REL_ODOM among its supported inputs (`GAT/:121-139`).
- In temporal training it would rotate sensors and boxes by a random yaw per frame while the relative odometry stays unchanged. Memory propagation would then disagree with the sensor frame by up to 0.2 rad (11.5°) (derivation). See candidate SC01-C2.
- There is no sequence-consistent "synthetic yaw-rate" augmentation.

---

## 4. Expected behaviour today (hypotheses)

| Symptom | Mechanism | GT | 1v5r | Severity per level | Confidence |
|---|---|---|---|---|---|
| **Large position jumps of tracks** | Avoided: full SE(3) propagation (3.2) | not expected | not expected | - | high (code) |
| Small tangential offset of propagated tracks, range-proportional | pose/sensor time offset δ: r·ω·δ (2.2) | 0.3-1 m at 50 m for δ = 5-20 ms, 60 °/s | same, plus radar latency handling | L4 near field: relevant if δ ≥ 10 ms | medium (δ unknown) |
| Yaw error of tracked objects grows with \|ω\| | content not rotated (3.3); 2-4° stale prior per frame at 15 Hz; 15-30° in training | small if lidar/cameras give strong evidence | larger outside FC1 FOV (radar-only) | L3/L4 yaw ±2-3° at risk | medium |
| Velocity direction error | the velocity head re-predicts from content in the old frame; stored velocity is rotated, the latent is not | small | larger outside FC1 | L4 ±0.2 m/s at risk | medium-low |
| ID switches / duplicates in turns | propagation error or yaw mismatch > ~2.5 m cost equivalent, so the learned query wins Hungarian; memory-vs-new duplicate suppression weakens | rare (exact propagation) | more likely at FOV borders and for radar-only tracks | CAP-19 | low-medium |
| Lidar-based localisation bias, azimuth-dependent | no deskew: ±ωT/2 rotation error per sweep (2.3) | ±1.3-2.6 m at 50 m (30-60 °/s) if the data is not deskewed upstream; **moot if F-58 empties lidar** | n/a | GT labels (CAP-35) | unknown (deskew status unknown) |
| Camera feature misalignment and blur | rolling shutter ±0.6°, blur ~10 px at 60 °/s (2.4) | moderate (5 cameras overlap) | **strong**: only one camera | near-field VRU recall at night | medium |
| Static clutter appears moving | radar ω × p_s compensation error (2.5) | n/a (no radar) | FP moving objects during turns (if the upstream compensation is wrong) | CAP-27, CAP-32 | low (needs R2 check) |
| Loss of objects rotating out of range | asymmetric range, unclamped normalisation (F-14) | edge effect | edge effect | minor | medium |
| Under-trained regime | few high-yaw frames (2.7) | applies | applies | all | medium |

**Overall (hypothesis):**
- **GT:** rotation is handled geometrically; the residual risk is in the sensors (lidar deskew, timing) and in yaw consistency. Severity is low to medium, but GT tolerances are tight (yaw ±1-2°).
- **1v5r:** higher risk, because the camera FOV is narrow, radar angle is coarse and the stale-yaw content gets no strong correction. Medium for L2+/L4 urban. Motorway L3 is barely affected.

---

## 5. Observing it in the workbench

- **Propagated positions:** the TRACE pair `memory_ref_points3d_before/after_motion_compensation` (`SD/fusion_head.py:1305-1319`, tag `tracking`), captured with `--attention trace` (`+no_tags,tracking,attention`, F-52). Plot after-compensation minus the matched GT centre at t, against |ω|.
- **Tracking tab:** births, deaths, evictions and ID switches on a timeline. Overlay the ego yaw rate (needs odometry in the bundle, decision 0001).
- **Learned vs Tracked tab:** yaw error of memory slots `[896,1152)` (1v5r: `[N_learned, N_learned+192)`) vs learned slots, stratified by |ω|. This directly tests the stale-content hypothesis (3.3).
- **Compare tab:** run A vs run B (for example MLN or explicit-yaw memory) on the same turning sequences.
- **Missing:**
  - a per-frame ego-motion card (ω, v, Δt, pose timestamp vs sensor timestamps);
  - lidar per-point time and the seam azimuth (sensor explorer S0, needs `delta_t` / `timestamp`; `docs/architecture/SENSOR_EXPLORER_DESIGN.md`);
  - radar Doppler-vs-azimuth with the static curve per sensor (R2).
- **Proposed hypothesis badge:** `ego-rotation` (|ω| > 20 °/s in the frame, or in the last 0.5 s) on FP/FN evidence cards.

---

## 6. Improvements

| # | Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|---|
| 1 | **Measure first:** yaw-rate histogram, and metrics per \|ω\| bin (0-5, 5-15, 15-30, > 30 °/s) | yes | yes | S (analysis only; `ego_angular_rates` is loaded, `ODL/:200-224`) | Tells whether SC-01 is a real problem or a tail case | section 7 |
| 2 | **Explicit rotation-aware memory state:** store yaw (sin, cos) and size next to velocity; rotate yaw by Δψ = atan2(R_10, R_00) in `TemporalPrediction`; feed a box-aware memory embedding φ([p̂, log size, sin/cos ψ', v']) | yes | yes (a few ops, 16-bit island) | M | Gives the decoder the correct yaw prior in the current frame; fewer yaw errors and ID switches in turns | DC-Q-02 #4, DC-Q-06 |
| 3 | **Motion-aware LayerNorm (MLN) on memory content**, conditioned on [R (or sin/cos Δψ), t, v', Δt] (StreamPETR, Wang et al., ICCV 2023) | yes | yes (small Linear layers on 192 tokens; must be quantised) | M | Content "knows" the rotation and the elapsed time; fixes stale yaw/velocity features and the 2 Hz vs 15 Hz staleness | DC-Q-07, CF-5 |
| 4 | **Ego-motion conditioning token:** add an embedding of (ω, v_ego, Δt) to memory queries (and optionally learned queries) | yes | yes (cheap) | S | The network can learn rotation-dependent corrections (blur, rolling shutter, latency) | `ODL/:200-224` |
| 5 | **This is the direct answer to "add yaw to ego-motion compensation":** it is already done for positions and velocities (3.2). The remaining gap is items 2-4 (latent state and yaw), plus **pose timing**: interpolate the pose to each sensor's timestamp rather than one sample per frame | verify | verify | S (check), M (fix) | Removes r·ω·δ errors (0.3-1 m at 50 m for δ = 5-20 ms) | 3.1 |
| 6 | **Lidar deskew:** fill `delta_t` from the PCD `timestamp` (fixes F-58), and transform each point with the pose interpolated at its own time | **yes, high priority** | n/a | M (loader) | Removes ±ωT/2 rotation skew (±2.6 m at 50 m, 60 °/s) and the seam gap/overlap | F-58, F-93, `docs/sensors/lidar.md` L-1 |
| 7 | **Multi-sweep lidar (past + future), ego-compensated** with per-point time | yes | n/a | L | Denser evidence; in turns, more aspect angles of the same object, so yaw improves | DC-E-09 #1 |
| 8 | **Offline bidirectional / smoothed tracking** (RTS on centre and yaw with CTRV; per-track size consensus; forward + time-reversed pass) | yes | n/a | M | Yaw stability during turns; exploits future frames that see the object after the rotation | DC-Q-04 P1-4A/B, SC-03 |
| 9 | **Rolling-shutter-aware projection:** time-of-row offset using ego ω (and target velocity) when projecting the sampling point | yes | yes (one extra rotation per sample; QNN cost to check) | M | Lower feature misalignment in turns and for near crossing objects | `docs/sensors/camera.md` §1.3 |
| 10 | **Sequence-consistent synthetic yaw augmentation:** add a per-frame yaw increment δψ_k to sensors and boxes **and** compose it into REL_ODOM; vary the temporal stride (skip frames) to enlarge Δψ | yes | yes | M | Teaches rotation robustness without new data. It does not simulate sensor-internal skew (lidar sweep, rolling shutter), so keep the magnitudes moderate | SC01-C2 |
| 11 | **Oversample high-\|ω\| sequences** (sampling weight from the odometry yaw rate) | yes | yes | S | Fixes the under-represented tail | 2.7 |
| 12 | **Train at the deployment rate** (or with mixed strides) | for consistency | **yes** | M (data) | Removes the 2 Hz vs 15 Hz staleness mismatch, including the rotation-dependent part | `../02_operating_conditions.md` |
| 13 | Clamp memory-query normalisation, or mask objects that leave the range | yes | yes | S | Avoids out-of-distribution positional inputs at range borders | F-14 |

**Offline vs online:**
- **GT (unconstrained):** items 6, 7 and 8 give the largest gains: correct lidar geometry, more evidence, non-causal smoothing. Items 2-3 make the causal pass better as a starting point.
- **1v5r (compute-bound):** items 2, 3, 4 and 12 are cheap and address the actual gap. Item 9 is optional after measuring the camera residual. Items 6-8 do not apply.

---

## 7. Experiments

**Data selection.**
- **Filter:** compute |ω| per frame from `ego_angular_rates` (z component) or from yaw differences of consecutive poses.
- **Turning sequences:** select sequences with a 1-s window where |ω| > 20 °/s. Tag them by manoeuvre (roundabout, U-turn, 90° turn) using the integrated heading change over the window: 90°, 180°, or > 270° for roundabouts.
- **Control set:** straight driving at matched ego speed (≤ 8 m/s), to separate rotation effects from low-speed effects.

**Metrics, per |ω| bin and range bin (0-30, 30-60, > 60 m):**
- Centre error and yaw error (mAOE-style) of TPs, split into **tracked** (memory-slot) and **new** (learned-slot) detections.
- Propagation error: ‖p_pred − matched GT centre at t‖ from the TRACE pair (5).
- Velocity error (vector and angle).
- IDSW per track-minute, fragmentation, and track evictions (F-32 path).
- FP rate near the ego (radar clutter during turns, 1v5r).

**Ablations (in an experiment variant, never in the reference):**
1. **Sensitivity probe:** replace R by I in `TemporalPrediction` (keep t) at evaluation only. This quantifies what rotation compensation is worth and validates the table in 2.1.
2. **Timing probe:** add an artificial pose time offset δ ∈ {5, 10, 20} ms by interpolating the pose. Measure the slope of tangential error vs r·ω. This bounds the real δ.
3. Explicit-yaw memory (6.2) and MLN (6.3) vs baseline; with and without ego-motion conditioning (6.4).
4. GT: lidar deskew on/off (after F-58 is fixed), single vs multi-sweep.
5. 1v5r: evaluate at 15 Hz and at the training rate, with every second frame dropped (Δt doubling).

**Acceptance criteria (proposal):**
- Yaw error of tracked objects in the > 30 °/s bin ≤ 1.5x the straight-driving value.
- No more than 2x the IDSW rate of straight driving.
- Propagation error ≤ 0.5 m at 50 m in the 30-60 °/s bin.
- GT: lidar static-structure residual at the seam < 0.1 m after deskewing.

---

## Candidate findings

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| F-47 (rejected as bug) (SC01-C1) | DOC (re-assess F-47) | `R[:, 0:2]·(v_x, v_y)` is the exact rotation of the horizontal 3-D velocity (v_x, v_y, 0) into the new frame. The z component is geometrically correct under pitch/roll change, not a leak. Under pure yaw it is exactly 0. Suggest re-labelling F-47 from "z drift" to "assumes v_z = 0 in the previous frame (correct for planar motion)"; impact negligible (≤ 7 mm/frame at 15 Hz) | `SD/fusion_head.py:1555,1562-1563` | Derivation from code |
| F-155 (SC01-C2) | ARCH (latent) | `GlobalAffineTransformation` samples per frame (`GAT/:118`), supports no ODOM/REL_ODOM input (`GAT/:121-139`), and rotates sensors and boxes by up to ±0.1 rad (`GAT/:66`). If enabled in temporal training (today commented out, `RT/:556,1538`, `R1/:444`), memory propagation would disagree with the sensor frame by up to 11.5° per frame pair | code as cited | Confirmed by reading; inactive today |
| F-100 (SC01-C3) | ARCH | The decoder gets no ego-motion information (no R, ω or Δt) apart from the propagated position. `ego_angular_rates` and `ego_velocities` are loaded but unused by the sparse-detection head. Memory content and yaw are therefore not rotation-aware (extends CF-5) | `ODL/:200-224`; `SD/head.py:737`; `SD/fusion_head.py:1314,1322-1324`; `SD/memory_manager.py:63-83` | Confirmed by reading |
| F-104 (SC01-C4) | DATA (to verify) | Δt and the relative pose come from **odometry sample timestamps**, one sample per frame (`ROP/:121-136`, `ODL/:181-224`), not from the camera, lidar or radar times. Any pose-to-sensor offset δ turns into a tangential error r·ω·δ (1 m at 50 m for δ = 20 ms at 60 °/s). The legacy sync uses nearest-neighbour, no interpolation (`XC/datasets/alliance/odometry_transformation.py:70-71`) | code as cited | Hypothesis (magnitude depends on Loomy sync) |

---

## 8. Short answers to the owner's questions

1. **Is the temporal model good enough?**
   - *Geometry: yes.* Positions and velocities of memory queries are propagated with the full SE(3) relative pose, including yaw (`ROP/:129`, `SD/fusion_head.py:1561-1563`). Ignoring rotation would cost 3.5-7 m at 50-100 m per 15 Hz frame at 60 °/s, and 26-52 m at 0.5 s. That error does not occur.
   - *Representation: not fully.* The memory content (which drives yaw and velocity prediction) is not rotated and does not know ω or Δt. The yaw prior is stale by ωΔt: 2-4° at 15 Hz, 15-30° at the ~2 Hz training rate.
   - This is a hypothesis to measure, not a confirmed defect: the decoder may correct it from sensor evidence.
2. **Is it sensor dependent?**
   - The propagation is not. The residual errors are:
     - **Lidar:** sweep skew of ±ωT/2 (±2.6 m at 50 m, 60 °/s) if the data is not deskewed upstream. Per-point time is discarded (F-58).
     - **Camera:** rolling shutter and blur (~0.6°).
     - **Radar:** accumulation over 0.6 s and ω × p_s compensation upstream.
     - **Timing:** pose-to-sensor offsets.
   - 1v5r is more exposed (one camera, coarse radar angle) than GT.
3. **How to improve?**
   - **Measure first:** yaw-rate histogram, metrics per |ω| bin.
   - **Both setups:** explicit yaw in the memory state, rotated by Δψ; MLN conditioned on pose and Δt; an ego-motion (ω, v, Δt) embedding; sequence-consistent yaw augmentation; oversampling of turning sequences; training at the deployment rate.
   - **GT only:** per-point lidar deskew (with the F-58 fix), multi-sweep lidar, offline smoothing.
4. **Does adding yaw to the ego-motion compensation help?**
   - Not for positions and velocities: yaw is already in it.
   - What helps is extending the compensation to the **latent state** (explicit yaw/velocity state and MLN), to **intra-frame sensor timing** (deskew, rolling shutter, pose interpolation), and to **conditioning** on ω and Δt.

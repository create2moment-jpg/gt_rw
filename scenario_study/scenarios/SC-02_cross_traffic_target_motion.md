# SC-02: Cross traffic and high relative speed (target motion within and between sensor measurements)

**Levels:**
- L2: Euro NCAP AEB junction/crossing scenarios (car-to-car crossing, turn-across-path, crossing cyclists and pedestrians).
- L2+/L3: motorway overtaking and approaching traffic at high closing speed; the L3 lane change needs rear and side objects at up to 100-150 m.
- L4/L5: urban intersections with crossing traffic at 50-70 km/h.

**Capabilities:** CAP-06, CAP-12, CAP-13, CAP-15, CAP-19, CAP-21, CAP-30, CAP-35 · **Setups:** GT, 1v5r

Path aliases as in `docs/ground_truth/09_code_navigation.md` and `SC-01_fast_ego_rotation.md` (`XC/`, `RPV/`, `PPV/`, `GAT/`, `R1/`). Evidence labels: **(code)**, **(derivation)**, **(hypothesis)**, **(assumption)**.

---

## 1. Scenario and requirements

**Situations:**
- **(a) Crossing traffic at an intersection:** a target moving perpendicular to the ego's line of sight at 10-20 m/s (36-72 km/h), at 20-80 m.
- **(b) Motorway with high relative speed:** an overtaking vehicle from behind at +10 to +30 m/s relative; a vehicle in the adjacent lane passing broadside; oncoming traffic on rural roads at a closing speed of 2 x 25 m/s = 50 m/s.
- **(c) Fast targets in absolute terms:** unrestricted motorways with targets at 200-250 km/h (55-70 m/s over ground).

**Expectations** (`../01_levels_and_capabilities.md` §3):
- **Lateral velocity of crossing traffic** (CAP-15): L4 ±0.2 m/s; L2+ lateral ±0.3-0.5 m/s for cut-in.
- **Position** (CAP-12): lateral ±0.2-0.3 m at ≤ 100 m.
- **Size** (CAP-13): length must not stretch with speed; GT ±0.05-0.1 m, constant per track.
- **Birth latency** (CAP-21): ≤ 200-300 ms for crossing objects entering the path.
- **ID persistence** (CAP-19): no ID switch for fast objects (the per-frame displacement is large).
- **Sync and motion compensation** (CAP-30): the sensors' different measurement times must be compensated for target motion, not only ego motion.
- **GT labels** (CAP-35): box position, length and velocity must not carry a speed- or azimuth-dependent bias.

---

## 2. Physics and sensors

### 2.1 Lidar: a frame is not a snapshot

A spinning 10 Hz lidar measures an object at azimuth φ at time t_ref + Δt(φ), with Δt over a 100 ms window. The convention can be [-50, 50] or [0, 100] ms (`docs/sensors/lidar.md` §3.5). Ego motion can be compensated with odometry; whether the upstream conversion does it is unknown (`docs/sensors/lidar.md` §3.5). **Target motion cannot be compensated without the target's velocity.**

Three effects of different size (derivation, scan rate ω_s = 2π·10 = 62.8 rad/s):

| Effect | Formula | Example values |
|---|---|---|
| **Position bias vs the frame time** | v_rel·Δt(φ), with \|Δt\| ≤ 50 ms (mid-sweep reference) or ≤ 100 ms | 30 m/s: ±1.5 m (or 0-3 m); oncoming 50 m/s closing: ±2.5 m (or 0-5 m) |
| **Seam split/doubling** | an object straddling the start/end azimuth is measured twice, 100 ms apart | 30 m/s: 3 m offset between the two halves (doubled or truncated box) |
| **Intra-object stretch** (the usual meaning of "smear") | scan time across the object Δφ_obj/ω_s, giving length change ≈ L·v_t/(ω_s r) | car broadside at 20 m: Δφ ≈ 12.8°, scanned in 3.6 ms, 0.11 m at 30 m/s (2.4%); at 5 m: 9.5% → 0.43 m on 4.5 m |

**Consequences:**
- For a single sweep, the **dominant error is a rigid position bias of up to v·T_sweep/2** (±1.5 m at 30 m/s). The sign and size depend on azimuth, through the scan phase. The object is not stretched much, except near the ego and at the seam.
- The stretch lengthens or shortens the object depending on whether it moves with or against the scan direction (derivation).
- **Multi-sweep accumulation** without target compensation (not used today, DC-E-09) produces real smear: v·(sweep span), i.e. 15 m at 30 m/s over 0.5 s.
- **Per-point time:** the PCD contains a per-point `timestamp` (u64). The loader drops it and fills `delta_t = NaN` (`XC/datasets/alliance/loader/lidar.py:234-235`, F-58). The voxeliser expects `delta_t ∈ [-0.1, 0.1] s` (`PPV/:26-31`). Its comment says lidar time "is not always earlier than the reference timestamp", i.e. the lidar and reference clocks are known to differ (`docs/sensors/lidar.md` §3.5).

### 2.2 Radar: Doppler sees only the radial component

- **Measurement:** `v_r_og = v_obj · u`, where u is the line of sight (LoS) from the sensor (`docs/sensors/radar.md` §3.6). Cross traffic at broadside has v ⟂ u, so v_r_og ≈ 0. **This is the classic radar weakness.**
- **Example (derivation):** a car crossing at 15 m/s, 50 m ahead and 5 m left of the LoS. The angle between v and u is 84°, so v_r_og = 15·cos 84° = 1.6 m/s. 89% of the speed is invisible in Doppler, and the object looks almost static.
- **Lateral velocity from angle:** azimuth noise σ_θ ≈ 0.5-1° (assumption, typical corner/front radar) gives a lateral σ of 0.44-0.87 m at 50 m per detection. Over the 6-scan window (≤ 0.6 s, `RPV/:206-235`) the crossing car moves 7.5-9 m, so the trail is visible. Its direction gives lateral velocity only through the `delta_t` feature and learned trail reading (`docs/sensors/radar.md` §3.10).
- **Two radars:** two LoS vectors at different angles give the full 2-D velocity (Kellner et al., IEEE IV 2014).
  - The angle difference is ≈ b/r for baseline b. With b = 1.5 m (assumption) at r = 50 m it is 0.03 rad, so the Doppler difference is 15·0.03 = 0.45 m/s, close to Doppler noise (~0.1 m/s, assumption).
  - At 15 m the Doppler difference is 1.5 m/s (derivation).
  - So multi-radar full velocity works in the near field, not at 50 m.
- **Latency:** radar evidence is ≥ 80 ms old for Gen5 (`docs/sensors/radar.md` §0.2; `RPV/:206-235`). A crossing car at 15 m/s is displaced by ≥ 1.2 m, and an overtaking car at +30 m/s relative by ≥ 2.4 m (derivation). Ego motion is compensated upstream (`GAT/:194`); target motion is not.
- **Velocity cap:** points with |v_r_og| > 50 m/s are dropped (`RPV/:222-225`). Over-ground radial speeds above 180 km/h (unrestricted motorway, targets moving along the LoS) lose all their radar points (candidate SC02-C1; `docs/sensors/radar.md` §3.5 judges this sufficient for normal traffic).
- **Strong case:** oncoming and overtaking traffic along the LoS. Doppler measures the radial speed precisely, the best possible case for radar.

### 2.3 Camera
- **Bearing rate:** cross traffic produces a strong bearing rate, which is good for lateral velocity, but monocular depth is weak.
- **Rolling shutter:** with a 10-30 ms readout (inference, `docs/sensors/camera.md` §1.3), an object read ±10 ms from the frame time is displaced by v·10 ms (0.3 m at 30 m/s), and vertical edges are skewed.
- **Motion blur:** bearing rate × exposure. A cyclist crossing at 5 m/s at 5 m with a 20 ms exposure moves 0.1 m (1.1° in bearing).
- **Sensor time offsets:** cameras (several, each with its own exposure time) and the lidar azimuth time Δt(φ) differ. For a target at 30 m/s, a 30 ms camera-lidar offset is 0.9 m (derivation). The cross-attention samples **one 3-D point per query** in all maps and **sums** the features (F-12), so the lidar and camera evidence of a fast object are fused at slightly different positions (inference).

### 2.4 Between frames (memory)

The propagation `p_pred = R p + t + R[:, :2] v Δt` (`SD/fusion_head.py:1561-1563`) only works if the predicted velocity is right. Inter-frame displacement of a 30 m/s target (derivation):
- 15 Hz: 2.0 m.
- 0.5 s (~2 Hz training): **15 m**, above the ±10 m reach (`SD/fusion_head.py:1468`).

A **newly born track** with a poor velocity estimate (for example v ≈ 0 from a single noisy frame, or Doppler-blind cross traffic) is propagated to the wrong place. Beyond about 2.5 m of error the learned query becomes the cheaper Hungarian match (`SD/fusion_head_loss.py:366-388`), so the memory query loses the object and its ID (inference).

---

## 3. How the current models handle it (code-grounded)

### GT (5 cameras + reference lidar, offline)
- **Lidar:**
  - single sweep (DC-E-09);
  - no per-point time: `delta_t = NaN` (`XC/datasets/alliance/loader/lidar.py:234-235`);
  - no deskew and no target-motion compensation in the loader (`docs/sensors/lidar.md` §0, §3.5).
  - If F-58 holds, every lidar point is invalid and lidar contributes nothing. Then the rest of this section only applies after the fix.
- **No azimuth-time signal:** the network cannot know Δt(φ). It could in principle learn an azimuth-dependent correction v·Δt(φ) if the scan phase is fixed relative to the vehicle, since then Δt is a deterministic function of azimuth. That requires a correct velocity in the same forward pass (hypothesis).
- **Cameras:** global-shutter projection at one reference time; no per-camera timestamps in the projection (inference, `docs/sensors/camera.md` §1.3).
- **Velocity:**
  - Velocity, acceleration and yaw rate are regressed per layer from the token (`SD/fusion_head.py:1410-1411,1464-1474`).
  - There is no explicit temporal differencing. Velocity comes from content (memory) and single-frame evidence, which for single-sweep lidar has no motion cue (DC-E-09).
  - The motion loss is L1 on (v, a, ω) for matched and DN queries. Negative DN queries also get the motion loss (F-49).
- **Labels:**
  - 95% auto-labels from a GT model, 5% manual (`docs/design_study/1v5r/README.md` §3.3).
  - If manual labels were drawn on lidar points (assumption), they inherit the scan-time bias of 2.1. The auto-labelling model learns to reproduce it.
  - The bias is systematic per azimuth sector and speed, so it does not average out (hypothesis).
- **Offline potential unused:** no future sweeps, no smoothing, no per-object deskew (CAP-39).

### 1v5r (1 FC1 camera + 5 radars, online)
- **Radar points** carry `v_r_og`, `rcs` and `delta_t` (`docs/sensors/radar.md` §0.1). No LoS or sensor id is given (`RPV/:150-152`), so the network cannot decompose `v_r_og` into a velocity vector exactly (R-2 in `docs/sensors/radar.md`).
- **Multi-scan accumulation** (6 scans per sensor, ≤ 0.6 s) gives trails whose direction encodes motion. `delta_t` is a feature, so the trail can be read (hypothesis on how well).
- **Radar queries:** 32 radar proposals from the auxiliary head (`docs/ground_truth/04_query_lifecycle.md` §3). Cross traffic with v_r_og ≈ 0 looks like static clutter, so proposals may rank it lower (hypothesis).
- **Camera:** FC1 ±55.8° (`R1/:369-375`). Crossing traffic is in view mostly in front. Side and rear fast traffic (overtaking) relies on radar only, which works well because it moves along the LoS.
- **Memory:** 192 tokens (`R1/:359`); CV propagation at 15 Hz online (2 m per frame at 30 m/s), but 15 m at 2 Hz training (2.4).

---

## 4. Expected behaviour today (hypotheses)

| Symptom | Mechanism | GT | 1v5r | Severity | Confidence |
|---|---|---|---|---|---|
| Azimuth-dependent centre bias of fast objects | lidar scan time, no per-point time (2.1) | ±1.5 m at 30 m/s (mid-sweep convention); labels inherit it | n/a | GT labels (CAP-35): large vs ±0.1 m tolerance | medium (scan convention unknown) |
| Split or doubled boxes at the seam | object straddles sweep start/end | 3 m offset at 30 m/s; length errors or duplicates | n/a | GT, rare (seam sector only) | medium |
| Length error of near crossing objects | intra-object stretch (2.1) | up to ~0.4 m at 5 m | n/a | GT size (CAP-13) | medium |
| Lateral velocity error / lag for cross traffic | radar Doppler blind at broadside; camera depth weak | small after F-58 fix (lidar geometry over frames) | **large**: lateral velocity from trail and bearing only; first frames worst | L4 crossing traffic ±0.2 m/s at risk | medium-high |
| Late birth / misclassification of crossing cars as static | v_r_og ≈ 0 like clutter | n/a | yes | CAP-21, Euro NCAP crossing | medium |
| ID switches on fast tracks | velocity error × Δt > ~2.5 m flips Hungarian preference; 0.5 s training Δt makes this frequent in training | moderate | moderate-high | CAP-19 | medium |
| Radar-camera misregistration of fast objects | ≥ 80 ms radar latency + camera exposure time | n/a | 1.2-2.4 m at 15-30 m/s | FPs or doubled detections | medium |
| No radar for > 180 km/h radial targets | `\|v_r_og\| > 50 m/s` cut | n/a (no radar in default GT) | rare FN / late detection of very fast approaching vehicles | L3 unrestricted motorway | high mechanism, low exposure |

---

## 5. Observing it in the workbench

- **Detections tab:** for fast GT objects (|v| > 10 m/s), plot the centre error vector in the object frame against azimuth and speed. Expected signature of the lidar time bias: error ∥ velocity, magnitude ∝ |v|, and sign flipping across the seam azimuth.
- **Tracking tab:** per-track velocity vs GT, birth latency for crossing traffic, ID switches for |v| > 20 m/s.
- **FP / FN Investigation:** a "fast-object" hypothesis badge (|v_GT| > 15 m/s or |v·u|/|v| < 0.3).
- **Sensors tab:**
  - **Planned:** lidar `timestamp`/`delta_t` histogram and seam azimuth (S0; requires loading the PCD `timestamp`).
  - **Radar:** R8, in-box point position vs `delta_t` slope vs GT velocity (`docs/sensors/radar.md` §5). The ideal test for both radar timing and the GT velocity.
- **Missing:** per-sensor timestamps per frame in the bundle (camera exposure mid-times, lidar sweep start/end, radar scan times), needed to quantify the cross-sensor offsets.

---

## 6. Improvements

| # | Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|---|
| 1 | **Per-point lidar time:** fill `delta_t` from the PCD `timestamp` relative to t_ref (fixes F-58; widen normalisation, F-93) | **yes, P0** | n/a | S | Lidar valid at all; the network can learn time-aware positions | F-58, F-93 |
| 2 | **Ego deskew** of each point with the pose interpolated at its own time | yes | n/a | M | Static world exact; isolates target motion | SC-01 #6 |
| 3 | **Target-motion compensation (iterative, offline):** detect → track → velocity → move each in-box point by v·(t_ref − t_point) → refit the box → re-estimate velocity (2-3 iterations) | **yes** | n/a | M (post-processing on captured outputs + points) | Removes the ±v·T/2 bias and seam doubling; GT position error at 30 m/s from ~1.5 m to ~0.1 m (if velocity is good to 1 m/s: 1 m/s × 50 ms = 5 cm) | `docs/sensors/lidar.md` §3.5 |
| 4 | **Multi-sweep alignment with target motion** (past + future sweeps, object-centric: 3DAL, Qi et al., CVPR 2021; CTRL, Fan et al., ICCV 2023; DetZero, Ma et al., ICCV 2023) | yes | n/a | L | Dense object point sets; exact length; velocity from multi-sweep registration | DC-E-09 |
| 5 | **Velocity-aware box fitting / rigid-body track refinement offline:** one size per track, centre trajectory smoothed with CV/CTRV, velocity from the smoothed trajectory | yes | n/a | M | GT velocity ±0.05-0.1 m/s (CAP-15 GT column); constant length (CAP-37) | DC-Q-04 P1-4A, SC-03 |
| 6 | **Radar LoS and sensor identity as features** (sin/cos of sensor-relative azimuth or sensor-id embedding) | (5v5r1l variant) | **yes** | S-M | The network can decompose Doppler; multi-radar full velocity in the near field | R-2 in `docs/sensors/radar.md` |
| 7 | **Radar tangential velocity from multi-frame/multi-radar:** classical least squares v_r,i = v·u_i over a cluster (Kellner et al., IEEE IV 2014) as a proposal velocity prior; Doppler-consistency loss | - | yes | M | Better lateral velocity for crossing traffic, earlier birth | `docs/sensors/radar.md` §3.11 |
| 8 | **Radar de-smearing:** radial shift R-3 (free); or propagate memory queries to each scan's time when sampling radar | - | yes | S / M | Sharper radar evidence for fast objects; latency compensation | `docs/sensors/radar.md` §3.10 |
| 9 | **Rolling-shutter and exposure-time-aware projection** using the query's velocity | yes | yes | M | Lower camera misalignment for fast near objects | `docs/sensors/camera.md` §1.3 |
| 10 | **Camera cues for cross traffic:** optical-flow or temporal feature differencing at the sampled pixel (two-frame sampling) | yes | yes (cost: a second feature map in memory) | M-L | Lateral velocity from bearing rate in the first frames | - |
| 11 | **Better first-frame velocity for new tracks** (radar Doppler + trail at the proposal; learned two-frame velocity) | - | yes | M | Fewer ID switches of fast tracks after birth | `docs/design_study/1v5r/README.md` (Doppler-aware query motion init) |
| 12 | **Raise or remove the 50 m/s radar cut** (or set it from the sensor's ambiguity interval) | (5v5r1l) | yes | S | Radar points of > 180 km/h targets kept | SC02-C1 |
| 13 | **Train at the deployment rate** | - | yes | M | Removes the 15 m/frame regime of 2 Hz training for fast targets | `../02_operating_conditions.md` |

**Offline vs online:**
- **GT:** items 1-5 turn a lidar with unknown timing into a time-consistent label source. Item 3 is the standard offline auto-labelling step and is cheap once item 1 exists.
- **1v5r:** items 6-8 and 11 address the Doppler blindness and the latency within the radar budget. Items 9-10 cost camera compute and should be evaluated after measurement.

---

## 7. Experiments

**Data selection:**
- From GT tracks (manual labels preferred), select objects with |v| > 10 m/s.
- Classify each object per frame by aspect, using the LoS from the ego origin (or from each radar): **crossing** (|v·u|/|v| < 0.3), **oblique**, **radial** (> 0.9).
- Highway sequences: ego speed > 20 m/s and an object with |v_rel| > 10 m/s.
- Seam cases: object azimuth within ±10° of the seam (needs the lidar `timestamp`).

**Metrics, per aspect class × speed bin (0-10, 10-20, 20-30, > 30 m/s) × range bin:**
- Centre error decomposed along and across the velocity direction (the lidar time bias shows up along the velocity).
- Length error.
- Velocity error (vector, lateral component separately).
- Birth latency.
- IDSW.

**Ablations:**
1. GT: `delta_t` filled vs NaN (after the F-58 check). Then target-motion-compensated refit (6.3) vs raw on manual labels.
2. Label audit: compare the centres of manual and auto labels against a time-consistent reference. Use camera-projected box centres at the camera exposure time, or a motion-compensated refit. Report the bias vs v·Δt(φ).
3. 1v5r: LoS features (6.6) on/off; Doppler-consistency loss; radar R8 slope validation.
4. Frame-rate probe: evaluate fast tracks at 15 Hz vs every second or fourth frame (Δt 0.13 / 0.27 s) to find where CV propagation breaks.

**Acceptance (proposal):**
- GT centre bias along the velocity < 0.1 m at 30 m/s; length error independent of speed (slope < 1%/10 m/s).
- 1v5r lateral velocity error for crossing traffic at < 50 m: ≤ 0.5 m/s after 300 ms of visibility.

---

## Candidate findings

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| F-156 (SC02-C1) | CFG (minor) | The radar voxeliser drops points with \|v_r_og\| > 50 m/s (`RPV/:222-225`). Targets moving faster than 180 km/h over ground along the LoS (unrestricted motorways) lose all radar points; an approaching car at 250 km/h is radar-invisible to 1v5r. The threshold is a plausibility filter, not sensor-derived; use the reported ambiguity interval (`radial_velocity_range_min/max`, not loaded, F-60) instead | `RPV/:222-225`; `docs/sensors/radar.md` §3.5 | Confirmed mechanism; exposure small |
| F-157 (SC02-C2) | DATA (to verify) | Lidar per-point time is discarded (`XC/datasets/alliance/loader/lidar.py:234-235`). GT labels of fast objects may therefore carry an azimuth-dependent along-velocity bias of up to ±v·T_sweep/2 (±1.5 m at 30 m/s), which the auto-labelling loop reproduces. Related to F-58 (validity) but distinct: even with `delta_t = 0.0` the bias remains | `docs/sensors/lidar.md` §3.5 | Hypothesis; label audit 7.2 |
| F-158 (SC02-C3) | ARCH | Radar evidence is ≥ 80 ms older than the reference (Gen5 latency cut, `RPV/:206-235`), and no component moves it to the reference time using target velocity. Fast objects get radar features 1.2-2.4 m behind their true position (15-30 m/s) | `RPV/:206-235`; `docs/sensors/radar.md` §0.2 | Confirmed mechanism; effect to measure (R8) |

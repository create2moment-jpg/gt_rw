# SC-03: Target turning and accelerating (intersections, cut-ins, braking lead vehicle, stop-and-go)

**Levels:**
- L2: Euro NCAP CCRb (braking lead car), turn-across-path, AEB junction.
- L2+: cut-in prediction (yaw rate, lateral velocity).
- L3: motorway cut-ins and braking in jams (R157 includes cut-in/cut-out test cases).
- L4/L5: urban turning traffic, U-turning vehicles, cyclists swerving.

**Capabilities:** CAP-14, CAP-15, CAP-16, CAP-17, CAP-19, CAP-20, CAP-37, CAP-39 · **Setups:** GT, 1v5r

Path aliases as in `docs/ground_truth/09_code_navigation.md` and `SC-01_fast_ego_rotation.md`. Evidence labels: **(code)**, **(derivation)**, **(hypothesis)**, **(assumption)**.

---

## 1. Scenario and requirements

The target changes its own velocity vector: it turns (yaw rate ω_t), brakes or accelerates (a), or does both (cut-in = lateral acceleration plus yaw). Typical values (assumption, from vehicle dynamics):

| Manoeuvre | Speed | Acceleration / yaw rate |
|---|---|---|
| Urban right/left turn | 5-10 m/s | ω_t 20-40 °/s |
| Roundabout | 6-10 m/s | ω_t ≈ 30 °/s |
| Cut-in on motorway | 20-30 m/s | lateral 1-2 m/s², ω_t 2-5 °/s, lateral speed 0.5-1.5 m/s reached in ~1 s |
| Lead vehicle braking | - | comfort -3 m/s², emergency -8 to -10 m/s² (Euro NCAP CCRb uses -2 and -6 m/s²) |
| Stop-and-go acceleration | - | +2 to +3 m/s² |
| Cyclist swerve, pedestrian start | - | ω_t up to 90 °/s; a ≈ 2-3 m/s² |

**Expectations** (`../01_levels_and_capabilities.md` §3.2-3.3):
- **Acceleration and yaw rate** (CAP-16):
  - L2: lead-vehicle acceleration ±0.5-1 m/s².
  - L3: braking detected within ~200-300 ms.
  - L4: ±0.3 m/s², yaw rate ±2-3 °/s.
  - GT: ±0.1-0.2 m/s², ±1 °/s.
- **Yaw** (CAP-14): ±2-3° during the turn.
- **Velocity** (CAP-15): no lag. A model that lags 0.3 s during -8 m/s² braking has a 2.4 m/s velocity error.
- **ID persistence** (CAP-19) through the manoeuvre; **coasting** (CAP-20) through occlusion while turning.
- **Uncertainty** (CAP-17) that grows during manoeuvres.
- **GT** (CAP-37/39): smooth, physically plausible trajectories using future frames.

---

## 2. Physics and sensors

**Constant-velocity (CV) prediction error over Δt (derivation):**

| Case | Formula | Δt = 0.067 s (15 Hz) | Δt = 0.5 s (~2 Hz training) | 1 s coasting |
|---|---|---|---|---|
| Braking -3 m/s² | ½aΔt² | 7 mm | 0.38 m | 1.5 m |
| Braking -8 m/s² | ½aΔt² | 18 mm | 1.0 m | 4.0 m |
| Turn, v = 10 m/s, ω_t = 0.5 rad/s (29 °/s) | ≈ ½vω_tΔt² (lateral) | 11 mm | 0.63 m | 2.5 m |
| Turn, v = 8 m/s, ω_t = 1 rad/s (57 °/s) | ≈ ½vω_tΔt² | 18 mm | 1.0 m | 4.0 m (exact arc: 3.9 m) |
| Cut-in, a_lat = 1.5 m/s² | ½a_latΔt² | 3 mm | 0.19 m | 0.75 m |
| Yaw change of the target | ω_tΔt | 1.9° (at 29 °/s) | 14.3° | 29° |

**What this means:**
- **Per frame at 15 Hz**, CV is accurate to centimetres. The ±10 m reach (`SD/fusion_head.py:1468`) absorbs everything.
- At the **~2 Hz training rate**, the errors reach 0.4-1 m. That is below the 2.5 m memory-bias equivalent (`SD/fusion_head_loss.py:366-388`) but not negligible.
- During **coasting** (occlusion, low scores for up to 5 frames before death, `docs/ground_truth/04_query_lifecycle.md` §6), or with **dropped frames**, errors grow quadratically.
- **The bigger issue is velocity and yaw lag, not position.** The model's velocity and yaw estimates must change by aΔt and ω_tΔt every frame. If they come mostly from memory content (temporal smoothing), they lag. If they come from single-frame evidence, they are noisy.

**Sensors:**
- **Radar:** Doppler measures braking of a lead vehicle directly and early (radial). For turning targets, the radial component changes with aspect, so turning is seen as a Doppler change plus a trail curvature over the 6-scan window (`docs/sensors/radar.md` §3.10). The trail is curved, while `GAT/:194-202` notes that rotation augmentation produces straight trails.
- **Camera:** yaw from appearance (wheels, body orientation) is a strong single-frame cue at close range. Brake lights are an early braking cue (vehicle-light outputs, CAP-18).
- **Lidar (GT):** good single-frame yaw from the box shape once the object shows two faces. Yaw ambiguity (180°) for slow or stationary turning objects.

---

## 3. How the current models handle it (code-grounded)

Both setups share the code. GT uses 256 memory tokens; 1v5r uses 192 (`R1/:359`).

### 3.1 Propagation: constant velocity only
- `p_pred = R p + t + R[:, 0:2] v Δt` (`SD/fusion_head.py:1561-1563`, DC-Q-06).
- Memory stores the centre, the over-ground velocity and the content only (`SD/memory_manager.py:63-83`). There is no acceleration, yaw rate or yaw.
- **Predicted acceleration and yaw rate exist and are trained, but are unused in propagation:**
  - prediction: `_reg_acceleration` (2) and `_reg_yaw_rate` (1) per layer (`SD/fusion_head.py:1410-1411,1473-1474`);
  - output: in the inference decoding (`docs/ground_truth/04_query_lifecycle.md` §11);
  - consumer: none in `TemporalPrediction`.

  This is **CF-5** (`docs/design_study/queries_temporal/README.md`) and H-1 (CTRA) in `docs/sensors/fusion_and_tracking.md`.
- No uncertainty is propagated. The reference is a point estimate, and the positional embedding encodes position only (`SD/fusion_head.py:1322-1323`).
- **Velocity stored in memory** is the new last-layer prediction of each frame (`SD/memory_manager.py:476,489-492`). During coasting the token keeps being re-predicted from content without evidence. Whether that velocity stays constant, decays or drifts is learned behaviour (hypothesis; DC-Q-06 #3).

### 3.2 Yaw and motion through the latent content
- Yaw, velocity, acceleration and yaw rate are re-regressed every layer from the token (`SD/fusion_head.py:1464-1474`).
- Memory content is the raw previous embedding (`SD/fusion_head.py:1324`). It is not conditioned on Δt, so the model cannot know how much the target should have turned since the last frame. That matters because the training Δt (~0.5 s) differs from inference (0.067 s): `../02_operating_conditions.md`; MLN in DC-Q-07.
- The motion loss supervises v, a and ω with L1 on matched queries (and also on negative DN queries, F-49, which adds wrong motion supervision on ~66% of DN queries; F-30).
- **Motion label source:** auto-labels come from the GT model. Whether acceleration and yaw-rate labels come from smoothed trajectories or from the model's per-frame regression is not visible in this repository (hypothesis). Label quality for CAP-16 is therefore unknown.

### 3.3 Tracking logic
- Identity is carried by token persistence plus TrackIdManager thresholds 0.35/0.25, death after 5 low frames (`docs/ground_truth/04_query_lifecycle.md` §6).
- **There is no motion gating.** A memory query propagated to the wrong place still competes with the learned queries through self-attention and Hungarian matching. If the error exceeds ~2.5 m, a learned query takes the object and a new ID is born (inference).

### GT (offline)
Runs the same causal pass. No future frames, no smoothing, no trajectory-level motion model (DC-Q-04). The offline advantage (CAP-39) is unused for motion.

### 1v5r (online)
Same CV propagation at 15 Hz. Two consequences of the narrow FOV:
- Turning targets leaving FC1 (±55.8°, `R1/:369-375`) lose the camera's yaw cue and rely on radar.
- Cut-ins from the side start in radar-only coverage (FC1 sees them late), so the yaw rate and lateral velocity at cut-in onset depend on radar trails (hypothesis).

---

## 4. Expected behaviour today (hypotheses)

| Symptom | Mechanism | GT | 1v5r | Severity | Confidence |
|---|---|---|---|---|---|
| Position error of tracks during turns/braking | CV propagation (2) | cm at 15 Hz; 0.4-1 m per step in 2 Hz training | same | low online, moderate in training | high (derivation) |
| Velocity lag during braking | velocity re-predicted from content without Δt conditioning; smoothing behaviour learned at 0.5 s | moderate | moderate (radar Doppler helps for lead vehicles) | L3 braking detection within 200-300 ms at risk | medium |
| Yaw lag / jitter during turns | stale content yaw (ω_tΔt), single-frame evidence noise | small with lidar | larger outside FC1 | L4 yaw ±2-3° at risk | medium |
| Yaw-rate and acceleration outputs noisy / biased | single-frame regression, uncertain label source, F-49 | unknown | unknown | CAP-16 at risk for L2+ cut-in prediction | low-medium (not measured) |
| ID switch on sharp manoeuvres after coasting | CV error grows quadratically during occlusion (2.5-4 m after 1 s) | moderate | moderate | CAP-19/20 | medium |
| Velocity direction inconsistent with yaw | no kinematic coupling (vehicles: velocity ∥ heading, except side-slip) | possible | possible | minor | low |

---

## 5. Observing it in the workbench

- **Tracking tab:** per-track history of centre, yaw, velocity, acceleration and yaw rate (decoded outputs include motion, `docs/ground_truth/04_query_lifecycle.md` §11). Overlay GT. Look at lag during manoeuvres, and at ID switches tied to the manoeuvre phase.
- **TRACE** `memory_ref_points3d_after_motion_compensation` (`SD/fusion_head.py:1305-1319`): the propagation error vs GT at t, stratified by GT |a| and |ω_t|.
- **Learned vs Tracked tab:** yaw and velocity error of memory vs learned slots during manoeuvres.
- **Missing:**
  - derived GT kinematics (a, ω_t from smoothed GT tracks) as filters;
  - a "manoeuvre" hypothesis badge (|a_GT| > 2 m/s² or |ω_t| > 10 °/s).
  - Stored memory velocities are not captured by hooks (state dump `save_temporal_data`, `MM/modules/training.py:667-691`, DC-Q-06).

---

## 6. Improvements

| # | Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|---|
| 1 | **CTRA propagation with the existing heads:** p += (v/ω)[sin(ψ+ωΔt) − sin ψ, cos ψ − cos(ψ+ωΔt)] + ½aΔt²·(direction), ψ from the velocity direction; clip a and ω; fall back to CV for small ω | yes | yes (sin/cos, a few 16-bit ops) | S | Lower propagation error in turns and braking, mostly relevant at low rate, coasting and dropped frames | CF-5, H-1, DC-Q-06 #2 |
| 2 | **Store a, ω_t, yaw in memory**, and propagate yaw by ω_tΔt (plus ego Δψ, SC-01) into a box-aware memory embedding | yes | yes | M | The decoder gets a predicted state, not a stale one | SC-01 #2, DC-Q-02 #4 |
| 3 | **MLN on memory content** conditioned on Δt and predicted motion | yes | yes | M | Content aware of elapsed time; less velocity/yaw lag | DC-Q-07 |
| 4 | **Coasting-aware propagation:** propagate with the last evidence-backed velocity when the score is low | yes | yes | S | Stable coasting through occlusion | DC-Q-06 #3 |
| 5 | **IMM-style motion modes:** predict mode probabilities (stationary, CV, turning, stop-and-go) and propagate a mixture, or several reference points per track | yes | (cost: extra memory tokens) | M-L | Handles mode switches (start/stop, turn onset) | H-11 in `docs/sensors/fusion_and_tracking.md` |
| 6 | **Uncertainty propagation:** predict a per-track covariance and grow it with Δt and manoeuvre probability; use it in matching cost or attention | yes | yes | L | Calibrated CAP-17; adaptive gating | H-2 in `docs/sensors/fusion_and_tracking.md` |
| 7 | **Offline smoothing (GT):** per-track EKF/UKF-RTS with CTRV/CTRA, class-specific process noise, rigid size; derive v, a, ω_t labels from the smoothed trajectory | **yes, high value** | n/a | M (post-processing on captures) | GT motion labels to CAP-16 GT tolerance (±0.1-0.2 m/s², ±1 °/s); smooth yaw through turns | DC-Q-04 P1-4A, `docs/sensors/fusion_and_tracking.md` (post-hoc RTS) |
| 8 | **Bidirectional inference + track fusion (GT)** | yes | n/a | M | Manoeuvre onsets seen from both sides; less lag | DC-Q-04 P1-4B |
| 9 | **Kinematic consistency loss:** velocity direction vs yaw for vehicles (soft, allowing side-slip at low speed); temporal-consistency loss between v(t−1)+aΔt and v(t) on tracked queries | yes | yes | M | Coherent motion outputs | - |
| 10 | **Fix F-49** (no motion loss on negative DN queries) | yes | yes | S | Cleaner motion supervision | F-49 |
| 11 | **Brake-light / indicator cues → motion priors** (camera) | yes | yes | M | Earlier braking and cut-in detection | CAP-18 |
| 12 | **Oversample manoeuvre segments** (from GT kinematics) | yes | yes | S | Fixes the tail of the distribution | - |

**Offline vs online:**
- **GT:** item 7 (and 8) gives the largest gain, because the label quality of v, a and ω_t is the question for CAP-16. Items 1-3 improve the causal pass that seeds the smoother.
- **1v5r:** items 1, 3, 4 and 10 are nearly free. Item 2 is cheap. Item 5 costs memory capacity (192 tokens, F-32/CF-2 pressure).

---

## 7. Experiments

**Data selection:**
- Compute GT kinematics per track by finite differences of smoothed GT centres (manual labels first).
- Select segments with |a| > 2 m/s² (braking, acceleration) or |ω_t| > 10 °/s (turning).
- Cut-ins: lateral offset to the ego lane decreasing by > 1 m within 2 s while entering the ego lane (needs a lane estimate, or the ego path from odometry).
- Euro NCAP-like reconstructions where available (CCRb, turn-across-path).

**Metrics, per manoeuvre class and speed bin:**
- Propagation error (TRACE vs GT at t).
- Velocity, acceleration and yaw-rate error.
- **Lag:** the cross-correlation peak between predicted and GT a(t) and ω(t).
- Yaw error.
- IDSW during and after the manoeuvre.
- Time to detect braking: the first frame with predicted a < -2 m/s² after GT onset.

**Ablations:**
1. CV vs CTRA propagation (6.1) at 15 Hz, at the training rate, and with every 2nd/4th frame dropped.
2. Coasting: artificially mask the sensor evidence for 0.3-1 s on turning tracks (camera/lidar dropout in a region) and measure re-association.
3. GT offline RTS smoothing (6.7) vs raw against manual labels: yaw std along the track, a/ω_t error.
4. F-49 fix on/off: motion error of matched queries.

**Acceptance (proposal):**
- 1v5r braking detection ≤ 300 ms after onset for -6 m/s².
- Yaw-rate error ≤ 3 °/s on turning vehicles within 50 m.
- GT smoothed a/ω_t within ±0.2 m/s² / ±1 °/s of manual-label-derived kinematics.

---

## Candidate findings

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| F-77 (SC03-C1) | ARCH | Acceleration and yaw rate are regressed, supervised and exported, but propagation is CV only. Memory stores no yaw, acceleration or yaw rate, so the trained motion heads have no effect on tracking (confirms CF-5 from the tracking side) | `SD/fusion_head.py:1410-1411,1473-1474,1561-1563`; `SD/memory_manager.py:63-83` | Confirmed by reading |
| no F-id: open question (SC03-C2) | DATA (to verify) | The source and quality of acceleration and yaw-rate labels (smoothed trajectory vs per-frame model output in auto-labels) is not documented in this repository. CAP-16 evaluation is only meaningful once it is known | `docs/design_study/1v5r/README.md` §3.3 (95% auto-labels) | Open question |

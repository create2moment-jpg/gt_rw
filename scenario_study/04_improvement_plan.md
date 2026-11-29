# 04 Improvement plan: closing the scenario gaps

Part of the scenario study (`README.md`). Ranked actions to close the gaps in `03_expectation_matrix.md`, split by setup:
- **GT offline:** no compute or sensor-set limits. Future frames, multi-sweep, ensembles, foundation encoders, offline tracking and smoothing, and label cleaning are all allowed.
- **1v5r online:** compute, QNN, latency and sensor-set limits. Rate robustness, radar hygiene, validity masks, distillation from GT and cheap temporal conditioning.

Status: plan, written 2026-11-29. **Every expected effect is a hypothesis.** No experiment has been run, and the roadmap blockers B1 (real capture) and B2 (GT checkpoint) still apply (`../docs/design_study/SUMMARY.md`). The reference project is read-only: every change below is a proposal for an experiment variant, never an edit of the reference.

## Identifiers

- **OPP-01..34** are reused from `../docs/design_study/SUMMARY.md` §2, with the same numbering and meaning.
- **F-xx** (findings), **DC-xx** (design decisions) and **SCxx-Cy / OC-Cy / DD0x-Cy** (candidate findings) link to their sources.
- **SCN-xx** are new, **scenario-specific items not covered by an OPP**:

| ID | Item | Scenarios | Source items |
|---|---|---|---|
| SCN-01 | Ego-rotation and manoeuvre strata: \|ω\| histogram, metrics per \|ω\| / \|a\| bin, rotation-off probe (R = I at eval), pose-timing probe (δ = 5/10/20 ms) | SC-01, SC-03 | SC-01 §6 #1, §7 |
| SCN-02 | Box-aware memory state: store yaw (sin, cos) and size; rotate yaw by ego Δψ and target ω_tΔt in `TemporalPrediction`; embed [p̂, log size, ψ', v'] | SC-01, SC-03, SC-13 | SC-01 #2, SC-03 #2, SC13-C2, DC-Q-02 |
| SCN-03 | Time alignment: pose interpolated to each sensor timestamp; radar sampling shifted by query velocity × per-scan age (latency compensation) | SC-01, SC-02, SC-07 | SC01-C4, SC02-C3, I-15, H-3 |
| SCN-04 | Offline target-motion compensation: detect → track → velocity → move in-box lidar points by v·(t_ref − t_point) → refit (2-3 iterations); audit the along-velocity label bias | SC-02 | SC-02 #3, SC02-C2 |
| SCN-05 | Scenario-stratified sampling and augmentation: working sample weights (F-71 hook is a no-op today) for turning, manoeuvre, dense, adverse and end-of-jam sequences; sequence-consistent yaw/stride augmentation composed into REL_ODOM | SC-01, SC-03, SC-05, SC-06, SC-09 | SC-01 #10-11, SC01-C2, SC-03 #12, F-71 |
| SCN-06 | Radar query hygiene: heatmap threshold 0.01 → 0.05-0.1; ROI-pooled content (implemented, off); separate static/moving budgets with Doppler attributes; class-aware NMS radius (8 m → 2-4 m for VRU/jam, larger for trucks); K 32 → 64 | SC-04, SC-05, SC-09, SC-11, SC-12, SC-13 | SC04-C3, SC05-C3, SC09-C3, SC11-C4, SC13-C4, DC-Q-03 |
| SCN-07 | QNN precision of the radar Doppler channel: 16-bit override or companded normalisation around \|v\| < 3 m/s | SC-05 | SC05-C1 |
| SCN-08 | Scenario KPI suite: static/moving and ego-corridor strata; condition strata (fix `weather_dry`, add HeavySnow, fog, spray, dusk/dawn; strata in the GT config); range bins to the 192 m edge plus relative thresholds; z-error KPI and BEV vs 3D matching; size-aware matching for long vehicles; \|ω\| bins; FP/h and crit-zone recall | all, esp. SC-05, SC-06, SC-12, SC-13, SC-14 | SC05-C2, SC06-C1/C2, SC12-C1, SC13-C1, SC14-C4 |
| SCN-09 | Coverage and sensor-health output: per-sector "observed/unknown" flag from active sensors and FOV tables; radar per-sensor point count and ego-Doppler residual; camera blockage score as gate input | SC-07, SC-06 | SC07-C3, SC06-C4 |
| SCN-10 | Label-cap fix: `MAX_BOX_COUNT` 250 → ≥ 1000 (or overflow → ignore regions), keep ignore boxes when the cap is hit, log overflow | SC-09, SC-11 | SC09-C1/C2, SC11-C1 |
| SCN-11 | Zone/importance-aware selection into memory and decode: priority = score × w(ego path, adjacent lanes, near field, VRU) | SC-09 | SC09-C5, CAP-33 |
| SCN-12 | Offline capacity: overlapping range tiles or multi-pass inference with full capacity per tile, merged; larger K/M | SC-09, SC-11 | SC-09 §6 |
| SCN-13 | Seconds-based track management: `time_since_confirm += Δt`; class-specific death time (e.g. 1.0-1.5 s vehicles, 0.5-0.7 s VRU); time-bounded coast band; birth by M-of-N or ≥ 100 ms window; ID resurrection of dead/evicted IDs within a gate for T_r s; Δt-aware score EMA before thresholding | SC-08, SC-10, SC-04, `02` | `02` R9, S2, S3; OC-C4; SC08-C1; SC10-C2 |
| SCN-14 | Full-rate data and deployment-rate evaluation: ingest at `target_frame_interval` 1-2, run on every frame, loss on labelled frames only (needs F-23); evaluate each checkpoint at 15 / 7.5 / 2 Hz and with drops; diagnostic S1 (interleaved 2 Hz memory streams) | `02`, SC-01, SC-02, SC-08 | `02` R1, §5, E1, E2; OC-C3 |
| SCN-15 | Rate-robust training extras: cross-rate consistency loss (R6), correlated-clutter hard negatives in memory (R7), per-rate calibration and thresholds (R8), QNN recalibration on mature 15 Hz memory (R10) | `02`, SC-04 | `02` R6-R8, R10; OC-C8, OC-C9 |
| SCN-16 | Range extension: GT BEV forward 250-300 m, rear 150 m (coarser far grid); boxes straddling the BEV edge → ignore instead of dropped | SC-12, SC-13 | SC12-C2/C3 |
| SCN-17 | z handling: widen points and head z range (e.g. [-10, 15] m) with head bounds decoupled from the hard-coded `TC/:376-383`; pitch (or ground normal) in the GT box format; consistent grade/pitch augmentation | SC-14, SC-12 | SC14-C1/C2 |
| SCN-18 | Large and articulated vehicles: an absolute-length term next to log-size L1; documented tractor/trailer convention and per-class size limits in the loader; articulated representation (research) | SC-13 | SC13-C1, SC13-C3 |
| SCN-19 | Ego-footprint lidar crop plus ego ignore region in loss and metrics | SC-10 | SC10-C1, I-20 |
| SCN-20 | Occlusion-aware supervision: occlusion attribute per GT box (lidar ray casting); fully occluded boxes supervise position but down-weight classification | SC-08 | SC08-C3 |
| SCN-21 | GT subclasses and class conventions (bicycle/motorbike, rider/unridden, Animal/WheelChair identities aligned with evil) so GT can teach 1v5r subclasses | SC-11, SC-13 | SC11-C2/C3 |
| SCN-22 | Generic obstacle output: class-agnostic obstacle class or BEV occupancy, labelled from lidar offline first, distilled later | SC-05, SC-04 | CAP-03 |
| SCN-23 | Bidirectional GT inference: forward + time-reversed pass (reversed poses, positive Δt) and track fusion; bidirectional confirmation (supported in ≥ k of n frames, past and future) | SC-03, SC-04, SC-05, SC-08, SC-12 | P1-4B, DC-Q-04, `02` §6.4 |

---

## 1. Phases

| Phase | Content | Exit criterion |
|---|---|---|
| **0: runtime checks** | No training. Confirms or kills the assumptions under `03` §6 | Every check in §2 has a recorded result. `03` and this plan are re-ranked if one is unexpected |
| **1: quick wins** | Config, post-processing, small code fixes and one correctness retrain per setup. Plus the measurement suite that later phases need | KPI suite (SCN-08) and deployment-rate evaluation (SCN-14) produce numbers; known bugs are fixed in experiment variants |
| **2: core** | One ablation each, in order; retrains | Scenario acceptance criteria (from the SC files) met at L2/L2+ for both setups |
| **3: research** | Larger bets with uncertain pay-off | Decided per item after phase 2 data |

---

## 2. Phase 0: runtime checks (both setups)

| # | Check | Settles | How | Matrix cells affected (`03`) |
|---|---|---|---|---|
| 0.1 | **F-58** lidar `delta_t` value | Whether GT lidar contributes at all, and whether its `delta_t` feature is garbage | `python -B -m gtdebug_capture.check_lidar_nan --data_root <copy> --frames 5` | all lidar-carried GT cells |
| 0.2 | **F-94** camera init (GT and 1v5r) | Whether the camera branches trained from a checkpoint with the right activation | `weight_init_*` in the job environment or composed config | GT far range, VRU, overpass, night |
| 0.3 | **Frame-rate histogram** (DD06-C1, `02` E0) and the **deployed rate** | Training Δt (≈ 0.467 s expected), hidden-gap share, sequence-runner Δt (≈ 0.067 s expected) | `relative_ego_pose_timestamps_s` over ~200 batches per pipeline step | all temporal cells |
| 0.4 | **250-box label cap frequency** (SC09-C1) | Whether dense-scene training teaches suppression | count raw annotations with > 250 in-range boxes | SC-09, SC-11, CAP-36 |
| 0.5 | F-32 eviction share; F-01 / F-61 top-k saturation | OPP-04, OPP-27 priority | captured dense sequences: terminations with misses ≤ 4; frames where the 256th score > 0.3; decoded-not-in-memory count (1v5r) | T group |
| 0.6 | Ghost list: eval-split coverage (SC04-C1); `boxes_removed` counter vs expected (SC04-C2) | Whether gantry FP/FN numbers are scored correctly | log counter per epoch; intersect split hashes | SC-04, SC-05 |
| 0.7 | evil subset frame counts (SC06-C1) | Validity of dry-vs-rain comparisons | one evil run | SC-06 |
| 0.8 | Yaw-rate histogram from `ego_angular_rates` (SCN-01 part); radar static-Doppler residual vs azimuth during turns (`radar.md` R2) | Whether SC-01 is a tail case; whether upstream ω × p_s compensation is right | odometry only; radar statistics | SC-01 |
| 0.9 | Lidar deskew status upstream (dataset build code or a static-structure seam residual) | Scope of OPP-10 / SCN-04 | data build code; seam azimuth check | SC-01, SC-02 |
| 0.10 | QNN radar input precision in the exported graph (SC05-C1); F-75 override matching; HTP profile | SCN-07; latency budget for OPP-30 / OPP-14 | convert step with key validation; QNN profile | 1v5r S, M |
| 0.11 | Radar frames > 100k points (F-59); SNR/quality in the product interface (F-60); Gen7 IDs (F-69) | OPP-31 scope | raw counts; interface spec; `data_formats` | 1v5r R |

---

## 3. GT offline: ranked plan

Ranked by expected GT label value per unit effort, after the Phase 0 checks. "Effort": S ≤ 1 week, M 1-4 weeks, L > 1 month (SUMMARY convention).

| Rank | ID | Item (GT form) | Phase | Scenarios | Capabilities | Links | Effort | Expected effect (hypothesis) |
|---|---|---|---|---|---|---|---|---|
| 1 | **OPP-01** (extended) | Fill lidar `delta_t` explicitly. Prefer the PCD per-point `timestamp` relative to t_ref (not 0, and not the unsafe cast); widen the UNet normalisation (F-93) | 1 | SC-01, SC-02, all | CAP-30, CAP-12 | F-58, F-93, I-01, SC02-C2 | S (+ retrain) | Removes the undefined-cast risk; enables deskew and target-motion compensation |
| 2 | **OPP-02** | Camera init audit and fix (if 0.2 shows `None` or ReLU6) | 1 | SC-11, SC-12, SC-14, SC-06 | CAP-04, CAP-05 | F-94, DC-E-04 | S | Fair camera branch; baseline for OPP-12 |
| 3 | **SCN-10** | Label cap 250 → ≥ 1000; overflow → ignore; keep ignore boxes | 1 | SC-09, SC-11 | CAP-23, CAP-36 | SC09-C1/C2, SC11-C1 | S (+ retrain) | Stops training the model to suppress real objects in dense scenes |
| 4 | **OPP-03 + SCN-08** | Measurement correctness (one matching distance F-54, GT filter fixes F-25/F-26, per-detection TP/FP F-55) and the scenario KPI suite | 1 | all | CAP-32..35, CAP-38 | F-25, F-26, F-54, F-55, SC05-C2, SC06-C2, SC12-C1, SC13-C1, SC14-C4 | S-M | Every later item becomes measurable per scenario; GT quality reported per condition and range |
| 5 | **OPP-05** | Offline association and track refinement. Contents: Hungarian with token-ID prior; long coasting; RTS smoother (CTRV/CTRA); rigid size per track; duplicate filter; gap interpolation with flags; **densify labels to 10-15 Hz**; v, a and ω_t labels from the smoothed trajectory | 1 | SC-01, SC-03, SC-08, SC-13, SC-02 | CAP-14..16, CAP-19, CAP-20, CAP-29, CAP-37, CAP-39 | P1-4A, DC-Q-04, DC-Q-09, I-12, SC03-C2 | M | Yaw and size consistency, ID ≈ 0 IDSW over occlusions, GT at the online label rate. No retraining |
| 6 | **OPP-04** | Larger memory for GT (TR 256 → 384/512) with decode K = TR; `prioritise_tracks` only as a measured arm (F-66) | 1 | SC-09, SC-08 | CAP-19, CAP-23 | F-32, F-01, F-66, C-1, C-12 | S-M | No implicit track death; higher ceiling in jams |
| 7 | **OPP-20** | Lidar-support acceptance for static auto-labels (shell points ≥ N by class/range, or confirmation by two cameras or frames); ghosts as **ignore** unless lidar-certain | 1 | SC-04, SC-05, SC-14 | CAP-09, CAP-27, CAP-32 GT margin | SC04-C4, DC-T-15, DC-T-01 | S-M | Removes the root cause of the ghost list instead of listing instances; avoids "static = background" |
| 8 | **OPP-19 + SCN-16 (edge part)** | Ignore tolerance `max(1 m, 0.03 r)`; boxes straddling the BEV edge → ignore | 1 | SC-12, SC-13, SC-04 | CAP-05, CAP-27 | F-85, SC12-C2 | S | Far-range FPs penalised again; no false negatives at the edges |
| 9 | **OPP-06 + OPP-07** | Correctness bundle retrain (F-49, F-23, F-21, F-24, F-02; LR schedule, no-decay groups) | 1 | SC-03, all | CAP-15, CAP-16, CAP-31 | P0-1, P0-4, P0-7, P0-8 | S | Cleaner motion supervision; a fair baseline for phase 2 |
| 10 | **OPP-10** | Multi-sweep lidar, past + future, with ego deskew per point | 2 | SC-01, SC-02, SC-05, SC-11, SC-12, SC-13 | CAP-05, CAP-08, CAP-15, CAP-30, CAP-39 | DC-E-09, I-10, I-24 | M | Largest expected gain in far and occluded recall and velocity; removes rotation skew (±2.6 m at 50 m, 60 °/s) |
| 11 | **SCN-04** | Iterative target-motion-compensated refit; label audit vs v·Δt(φ) | 2 | SC-02 | CAP-12, CAP-13, CAP-35 | SC02-C2 | M (post-processing) | Along-velocity bias from ~1.5 m to ~0.1 m at 30 m/s; no seam doubling |
| 12 | **SCN-23** | Bidirectional pass + track fusion; bidirectional confirmation | 2 | SC-03, SC-04, SC-05, SC-08, SC-12 | CAP-09, CAP-21, CAP-27, CAP-39 | P1-4B | M | Static ghosts vanish under the bridge while real stopped cars persist; births at the first observable frame; manoeuvre onsets from both sides |
| 13 | **OPP-08** | Validity mask after the embedder (camera out of image) | 2 | SC-10, SC-04, SC-07 | CAP-07, CAP-27 | F-10, DC-F-02, P0-3 | S + retrain | Fewer FOV-border FPs/FNs; "cannot see" ≠ "sees nothing" |
| 14 | **OPP-09** | Iterative reference refinement; revisit ±10 m clip | 2 | SC-11, SC-13, SC-12 | CAP-12, CAP-13 | F-13, P1-2 | S-M | Lower centre error, sub-cell VRU accuracy |
| 15 | **OPP-11** | Lidar BEV heatmap queries | 2 | SC-11, SC-12, SC-09 | CAP-04, CAP-05, CAP-23 | P1-1, DC-Q-01/03 | M | One query per object in crowds and at range |
| 16 | **OPP-14** | Multi-point keypoint sampling with learned weights (after F-16, F-79) | 2 | SC-13, SC-10, SC-11, SC-06 | CAP-10, CAP-13, CAP-14, CAP-24 | F-12, F-16, F-79, DC-F-05/06 | M | Truck extent and yaw from both ends; sensor reliability weighting |
| 17 | **OPP-18 + SCN-02** | CTRA propagation with the existing a/ω heads; MLN on memory conditioned on Δψ, t, v′, Δt; explicit yaw/size state | 2 | SC-01, SC-03, SC-13 | CAP-14, CAP-16, CAP-19 | F-77, F-46, F-14, DC-Q-02/06/07, SC01-C3, SC03-C1 | S-M | Better causal pass that seeds OPP-05; correct yaw prior in turns |
| 18 | **SCN-16 (range part)** | BEV forward 250-300 m, rear 150 m | 2 | SC-12 | CAP-05, CAP-06 | SC12-C3 | M | GT ≥ 1.2× the L3 online range |
| 19 | **SCN-17** | z range [-10, 15] m with decoupled head bounds; ground normal/pitch per box | 2 | SC-14, SC-12 | CAP-11, CAP-35 | SC14-C1/C2 | S-M | Overpass and far-grade objects kept; correct ramp boxes |
| 20 | **SCN-12** | Tiling or multi-pass inference for capacity | 2 | SC-09, SC-11 | CAP-23, CAP-36 | - | M | Effectively uncapped labelling |
| 21 | **OPP-21** | TTA and checkpoint/model ensembles, merged with OPP-05 | 2 | SC-04, SC-12, SC-11 | CAP-31, CAP-36, CAP-17 | P2-8 | S-M | Higher recall at fixed precision; ensemble disagreement as per-label uncertainty (CAP-17, CAP-38) |
| 22 | **OPP-13** | Enable camera focal heads | 2 | SC-12, SC-11 | CAP-05 | DC-T-11 | S | Dense 2D gradient for the camera at range |
| 23 | **SCN-18** | Absolute-length loss term; tractor/trailer convention and size limits | 2 | SC-13 | CAP-10, CAP-13 | SC13-C1/C3, DD08-C5 | S | Penalises metre-level length errors on 12-18 m vehicles |
| 24 | **SCN-19, SCN-20, SCN-21** | Ego crop; occlusion-aware supervision; subclasses and class conventions | 2 | SC-10, SC-08, SC-11 | CAP-07, CAP-20, CAP-02 | SC10-C1, SC08-C3, SC11-C2/C3 | S each | Cleaner near field; coasting without hallucination; teacher for 1v5r subclasses |
| 25 | **OPP-15, OPP-16** | Quality-aware (varifocal) classification; contrastive DN | 2 | SC-04, SC-06 | CAP-31 | DC-T-06, DC-T-09 | S-M | Calibrated scores for label acceptance |
| 26 | **SCN-05** | Scenario-stratified oversampling (fix the F-71 hook); sequence-consistent yaw augmentation | 2 | SC-01, SC-03, SC-06, SC-09 | CAP-24, CAP-14 | F-71, SC01-C2 | S-M | More signal in tail scenarios |
| R1 | **OPP-12** | Foundation camera backbone (after OPP-02) | 3 | SC-12, SC-11, SC-06, SC-14 | CAP-04, CAP-05, CAP-24 | DC-E-01..04 | L | Far and night camera evidence; teacher features for OPP-29 |
| R2 | **OPP-25** | Height-aware / multi-z lidar backbone; height-above-ground feature | 3 | SC-14, SC-11, SC-04 | CAP-11, CAP-04 | DC-E-06, I-23, SC14-C3 | L | Bridge/ceiling points separated from objects below; low VRUs |
| R3 | **SCN-22** | Generic obstacle class or occupancy from lidar | 3 | SC-05 | CAP-03 | - | L | Makes CAP-03 trainable and measurable for online models |
| R4 | **OPP-26** | Covariance head with NIS calibration; P_D-aware existence | 3 | SC-03, SC-08 | CAP-17, CAP-31 | P2-2, I-11 | M-L | Per-label uncertainty for training weights and evaluation |
| R5 | **OPP-32** | `_5v5r1l` offline radar window (latency 0, symmetric, radar head on) as a weather-robust cross-check and as a teacher for 1v5r | 3 | SC-06, SC-02, SC-04 | CAP-24, CAP-27 | F-92, DC-E-12/13 | S-M | Fog/night fallback; radar-domain teacher |
| R6 | OPP-22, OPP-23, OPP-24 | Identity-aware assignment; temporal depth (torch-only `memory_num_frames > 1`); one-to-many matching | 3 | SC-08, SC-09 | CAP-19, CAP-23 | P1-5, DC-T-14, DC-T-03 | M each | Secondary once OPP-05 exists (C-7: post-processing first) |

---

## 4. 1v5r online: ranked plan

Ranked by expected value for the deployed function per unit effort, under the QNN/latency budget. "Runtime cost" is stated where it is not zero.

| Rank | ID | Item (1v5r form) | Phase | Scenarios | Capabilities | Links | Effort · runtime cost | Expected effect (hypothesis) |
|---|---|---|---|---|---|---|---|---|
| 1 | **SCN-13** | Tracker in seconds, time-bounded coast, M-of-N / time-window birth, ID resurrection, Δt-aware score EMA (post-processing, ships first) | 1 | SC-08, SC-10, SC-04, `02` | CAP-20..22, CAP-29, CAP-32 | `02` R9, S2, S3; OC-C4; SC08-C1; SC10-C2 | S · negligible | Rate-free ID behaviour; kills coast-band ghosts; fewer one-frame FP births at 15 Hz |
| 2 | **OPP-27** | Output and eval consistency: decode K = 192 (or M = 256), one K everywhere, `MRR_FRONT`, `RadarDropoutInfo` on the QNN path, one FOV constant | 1 | SC-09, SC-10, SC-07 | CAP-19, CAP-23 | F-61, F-67, F-68, F-69, F-73, DC-R-04 | S · none | No one-frame IDs; comparable torch/QNN KPIs |
| 3 | **SCN-14** | Deployment-rate evaluation (FP/h, ECE, IDSW/h, birth latency per rate) and full-rate data ingest; S1 interleaved-stream diagnostic | 1 | `02`, SC-01, SC-02, SC-08 | CAP-29, CAP-31, CAP-32 | `02` R1, §5, E1/E2; OC-C3; F-23 | M · none | Measures the largest unknown; prerequisite for rank 9 |
| 4 | **OPP-28** | Radar-dropout bundle: F-56, F-62 (mask), F-64 (ignore, not delete), F-65 (align with sequences), F-57; input-level outage (remove points before the voxeliser) | 1 | SC-07, SC-08, SC-04 | CAP-25, CAP-31 | F-56, F-57, F-62, F-64, F-65, SC07-C2, DC-R-06 | S · none | Trained degraded mode = real outage; side/rear tracks coast instead of dying |
| 5 | **OPP-08** | Validity mask after the embedder: camera out of FOV, radar dropped or out of range | 1 | SC-04, SC-07, SC-10, SC-05 | CAP-07, CAP-27 | F-10, F-63, DC-R-05, DC-R-08 | S + retrain · one Mul per layer | Removes the constant on 248.4° of azimuth; camera "no car" becomes evidence |
| 6 | **OPP-31 (hygiene)** | Radar truncation (F-59), z normalisation (F-97), 50 m/s cut replaced by the ambiguity interval (SC02-C1) | 1 | SC-14, SC-04, SC-02, SC-12 | CAP-11, CAP-27 | F-59, F-97, SC02-C1 | S · buffer contract check | Fewer gantry phantoms; no silent truncation; fast targets kept |
| 7 | **SCN-06 (config part)** | Radar query threshold 0.05-0.1; NMS radius per class; K 32 → 64 if the HTP profile allows | 1 | SC-04, SC-05, SC-09, SC-11, SC-13 | CAP-21, CAP-23, CAP-27 | SC04-C3, SC09-C3, SC11-C4, SC13-C4 | S · K 64 adds 32 tokens | Fewer clutter-seeded queries; proposals scale with density |
| 8 | **SCN-07** | 16-bit or companded Doppler channel in QNN (if 0.10 confirms 8 bit) | 1 | SC-05 | CAP-09 | SC05-C1 | S · small | Creeping traffic separable from static clutter on target |
| 9 | **OPP-33 (rate part)** | Multi-rate / random-stride training on full-rate data (strides 1, 2, 3, 7); temporal augmentation (drops, jitter, repeated frames, latency offsets) | 2 | `02`, SC-01, SC-02, SC-08 | CAP-29, CAP-21, CAP-31 | `02` R1, R2, R4; OPP-33 | S-M · none | **Main remedy for the 15 Hz confident-FP risk**; robust to dropped frames |
| 10 | **OPP-18 + SCN-02** | Δt- and age-conditioned memory (MLN on [Δψ, t, v′, Δt], track age and time since confirmation in seconds); CTRA; explicit yaw state | 2 | `02`, SC-01, SC-03, SC-08 | CAP-14, CAP-16, CAP-20, CAP-29 | `02` R3; F-77, F-46; DC-Q-07; SC01-C3 | S-M · a few Linear ops on 192 tokens, 16-bit Δt island | The network can tell 0.067 s from 0.5 s and 1 from 15 coasting frames; correct yaw prior in turns |
| 11 | **SCN-15** | Cross-rate consistency loss; correlated-clutter hard negatives; per-rate calibration; QNN recalibration on mature 15 Hz memory | 2 | `02`, SC-04 | CAP-29, CAP-31, CAP-27 | `02` R6-R8, R10; OC-C8/C9 | M · none | Directly penalises rate-dependent confidence (OC-FP1/6) |
| 12 | **OPP-14 (1v5r form)** | Learned per-sensor gating (`compute_weights=True`, `avoid_softmax=True`, init bias to match the fixed sum), P = 2 if budget allows | 2 | SC-04, SC-05, SC-06, SC-13 | CAP-27, CAP-09, CAP-24 | F-12, F-16, F-79, DC-F-06, C-4 | S-M · QNN check | The camera can down-weight a radar ghost inside FC1 and vice versa |
| 13 | **OPP-15 + OPP-16** | Varifocal classification; contrastive DN | 2 | SC-04, SC-06 | CAP-31 | DC-T-06, DC-T-09 | S-M · none | Calibrated existence for the function's thresholds |
| 14 | **OPP-31 (enrichment)** | LoS / sensor-id features; SNR and quality flags; static/moving pillar statistics; elevation quality | 2 | SC-02, SC-04, SC-05, SC-14, SC-11 | CAP-15, CAP-27, CAP-11 | F-60, I-07..I-09, I-18, DC-E-11 | S-M · QNN buffer contract | Doppler decomposition; separation of static infrastructure from stopped cars; sidelobe ghosts separable |
| 15 | **SCN-06 (model part)** | ROI-pooled radar query content; separate static/moving budgets with Doppler attributes; Doppler-aware query velocity init | 2 | SC-02, SC-05, SC-12 | CAP-09, CAP-15, CAP-21 | SC05-C3, DC-R-01 opt. 3 | M · small | Moving objects never starved by static clutter; earlier, correct first-frame velocity |
| 16 | **OPP-33 (robustness part)** | FC1 degradation and blockage training (blur, dark, glare, freeze); per-radar dropout (`RandomRadarDropoutConfig`, after F-69); calibration and time-offset perturbation; enable existing photometric augmentation | 2 | SC-06, SC-07 | CAP-24, CAP-25 | SC06-C3, SC07-C1, I-16, I-27 | S-M · none | Removes the untrained blocked-camera state; robustness to mounting errors |
| 17 | **SCN-09** | Coverage/health output (per-sector observed/unknown; radar health; camera blockage as gate) | 2 | SC-07, SC-06 | CAP-25, CAP-34 | SC07-C3 | S-M · small | The planner can treat silent sectors as unknown; a basis for ODD-exit logic |
| 18 | **OPP-30** | FC1 stride 16, paid for with FFN 2048 → 1024 | 2 | SC-11, SC-12, SC-05 | CAP-04, CAP-05 | DC-E-02, F-81 | S-M · neutral by design | VRU and far-vehicle evidence 2× denser |
| 19 | **OPP-17** | Duplicate gating at birth; ID handover from eviction; learned empty-slot state | 2 | SC-10, SC-13, SC-09 | CAP-19, CAP-21 | DC-Q-09/12, F-29 | S · negligible | Fewer duplicate IDs along trucks and next to tracked objects |
| 20 | **SCN-11** | Zone-aware selection into memory/decode | 2 | SC-09 | CAP-23, CAP-33 | SC09-C5 | S · negligible | Under overload, ego-path and adjacent-lane objects stay |
| 21 | **SCN-03** | Time-aligned radar sampling (latency compensation with query velocity) | 2 | SC-02, SC-07 | CAP-30 | SC02-C3, I-15 | M · small | Removes 1.2-2.4 m radar-camera offsets for fast objects |
| 22 | **OPP-09** | Iterative reference refinement | 2 | SC-11, SC-12 | CAP-12 | F-13 | S-M · small | Lower centre error |
| 23 | **OPP-23** (1v5r form) | Longer sequences at 15 Hz (2-4 s) with k-frame TBPTT | 2 | `02`, SC-08 | CAP-19, CAP-29 | `02` R5, F-28, DC-T-14 | M · none | Trains recurrence at deployment depth (OC-FP2) |
| R1 | **OPP-29** | Distillation from GT: boxes and scores at 10-15 Hz from OPP-05, camera feature KD, lidar-to-radar BEV KD | 3 | all | all D, S | DC-R §5.2 O1/O6, DC-E-14 | M-L · none | Each GT gain pays twice; the largest runtime-free lever |
| R2 | **OPP-26** | Existence probability with P_D-aware misses; covariance head | 3 | SC-05, SC-08, SC-07 | CAP-17, CAP-31 | I-11, H-4 | M-L · small | Stopped cars at range not killed and reborn; calibrated output for fusion |
| R3 | Doppler-consistency loss, ghost tag features, synthetic mirror ghosts | (tracked in SUMMARY §2.1) | 3 | SC-04, SC-14 | CAP-27 | I-14, I-25 | M · small | Suppresses multipath ghosts with inconsistent Doppler |
| R4 | **SCN-22** (distilled) | Generic obstacle output distilled from GT | 3 | SC-05 | CAP-03 | - | L | Debris in lane, if the sensor can see it at all |
| R5 | Sensor-set extension | Side/rear cameras or a near-range sensor (a hardware decision, outside the model) | 3 | SC-10, SC-11, SC-04, SC-06 | CAP-07, CAP-04 | SC-10 §6 | n/a | The only way to close the sensor-limited cells (§5) |

---

## 5. Targets per level and setup

What is needed for a **credible** claim (one that an evidence-based safety case could defend, ISO 21448 / ISO 34502 style), and what cannot be reached.

| Level | GT (label source for that level) | 1v5r (deployed perception) |
|---|---|---|
| **L2** | Phase 0 clean, plus phase 1: OPP-01, SCN-10, OPP-03/SCN-08, OPP-05, OPP-20, OPP-19, the correctness bundle. Evidence: label acceptance vs manual labels per range and class; crit-zone recall ≥ 0.995; GT FP per track below the online budget; per-condition QA | Phase 1 plus OPP-33 (rate), OPP-18, SCN-15, OPP-14. Evidence: FP/h of confident in-path tracks **at 15 Hz** (SCN-14); first-detection range of stopped cars (SC-05); crossing-traffic birth latency (SC-02); ECE per condition |
| **L2+** | As L2, plus OPP-10, SCN-04 (fast-object bias), SCN-23, labels densified to 10-15 Hz (OPP-05) so that lateral velocity and IDs can be validated at the online rate; rear range 96 m is acceptable only for a supervised lane-change ODD with ≤ ~100 m rear need | As L2, plus OPP-28, OPP-08, SCN-09 (coverage flag) and per-sector KPIs. **Lane-change logic must treat radar-only side/rear objects as presence + radial speed with coarse lateral position** (lateral ~1 m at 50 m). That is credible only with the driver as fallback |
| **L3** | Everything above, plus SCN-16 (≥ 250-300 m forward, ≥ 150 m rear), SCN-17 (z range), SCN-22 (generic obstacles), audited tolerances per range bin incl. 150-250 m, OPP-21 uncertainty, CAP-38 provenance. **Reachable offline** (no sensor limit), but L effort | **Not credible with this sensor set.** The system must monitor the environment (OEDR), but on 248.4° of azimuth there is one modality with no cross-check. Lane assignment at 150 m needs σ_θ ≲ 0.1°. There is no image-based classification, lights or elevation outside FC1. Model work (SCN-09 self-monitoring, OPP-26 calibrated existence) is necessary but not sufficient. A narrow own-lane traffic-jam ODD still needs cut-in detection from the side, which is radar-only |
| **L4 / L5** | Open-set, crowds uncapped (SCN-10/12), near field (SCN-19), fine classes (SCN-21), research items R1-R4 | **Impossible** without additional sensors (side/rear camera or lidar, near-range sensing) |

---

## 6. The owner's three concerns

### 6.1 Fast ego rotation (SC-01)

**Answer.**
- **Geometry is correct in both setups.** Memory positions and velocities are propagated with the full SE(3) relative pose, including yaw (`SD/fusion_head.py:1555-1563`; SC-01 §3.2). Ignoring rotation would cost 3.5-7 m per 15 Hz frame at 50-100 m and 60 °/s. That error does not occur, so "adding yaw to ego-motion compensation" is already done for positions and velocities.
- **What remains:**
  - **Representation.** The memory content is not rotated, and the decoder never sees ω, Δψ or Δt (SC01-C3). The yaw prior is therefore stale by ωΔt: 2-4° at 15 Hz, 15-30° at the ~2 Hz training rate.
  - **Sensor timing.** Three sources: lidar sweep skew, which is unknown upstream (±2.6 m at 50 m and 60 °/s, if not deskewed); rolling shutter (~0.6°); and pose-to-sensor time offsets (r·ω·δ, SC01-C4).
  - **Sensor coverage (1v5r).** Objects rotating out of FC1 keep only coarse radar yaw.
- **Exposure.** Mostly urban L2/L4 at < 6 m/s. Motorway L3 is barely affected.

**Plan.**
1. **Phase 0:** yaw-rate histogram and radar static-Doppler residual in turns (check 0.8); deskew status (check 0.9).
2. **Phase 1:** SCN-01 metrics per |ω| bin, the rotation-off probe and the timing probe. These tell whether SC-01 matters at all.
3. **Phase 2, both setups:** OPP-18 (MLN conditioned on Δψ and Δt, ego-motion token), SCN-02 (explicit yaw state rotated by Δψ), SCN-05 (sequence-consistent yaw augmentation and oversampling of turns).
4. **Phase 2, GT:** OPP-01 per-point time, then OPP-10 deskew and multi-sweep, then OPP-05 smoothing of yaw through turns.
5. **Phase 2, 1v5r:** OPP-33 rate training (removes the 15-30° training staleness); SCN-03 pose interpolation if the timing probe shows δ ≥ 10 ms.
6. **Acceptance (SC-01 §7):**
   - yaw error of tracked objects at > 30 °/s ≤ 1.5× straight driving;
   - IDSW ≤ 2×;
   - propagation error ≤ 0.5 m at 50 m in the 30-60 °/s bin.

### 6.2 Highway cross traffic and target motion compensation (SC-02)

**Answer.**
- **Lidar (GT).** A single sweep is not a snapshot. With no per-point time (dropped by the loader) the dominant error is a **rigid along-velocity position bias of up to ±v·T_sweep/2**: ±1.5 m at 30 m/s, ±2.5 m for oncoming 50 m/s. Its sign depends on azimuth. Objects at the seam are doubled or truncated. Intra-object stretch is small, except in the near field.
  - The labels inherit this bias, and the autolabel loop reproduces it (SC02-C2).
  - This holds whatever F-58 turns out to be: even with `delta_t = 0` the bias remains.
  - Ego deskew alone cannot remove it. It needs the target's velocity.
- **Radar (1v5r).** Doppler is precise along the line of sight, so overtaking and oncoming traffic is radar's best case. Broadside crossing traffic is Doppler-blind (89% of the speed is invisible at 84°) and looks like static clutter.
  - Radar evidence is ≥ 80 ms old with no target-motion compensation, i.e. 1.2-2.4 m behind the object at 15-30 m/s (SC02-C3).
  - Points with |v_r| > 50 m/s are dropped (SC02-C1).
- **Memory.** At the 2 Hz training spacing a 30 m/s target moves 15 m per step, more than the ±10 m residual reach. At 15 Hz it moves 2 m, which is fine, but the model was trained in the other regime.

**Plan.**
1. **Phase 0:** deskew status (check 0.9).
2. **Phase 1:** OPP-01 extended (fill `delta_t` from the PCD timestamp). SCN-08 metrics split by aspect class (crossing / oblique / radial) × speed bin, with the centre error decomposed along and across the velocity.
3. **Phase 2, GT:**
   - OPP-10, ego deskew plus past/future multi-sweep;
   - SCN-04, iterative target-motion-compensated refit (≈ 5 cm residual if the velocity is good to 1 m/s);
   - OPP-05, velocity labels from smoothed trajectories (±0.05-0.1 m/s).
4. **Phase 1-2, 1v5r:**
   - OPP-31 (raise the 50 m/s cut; LoS/sensor-id features so that Doppler can be decomposed);
   - SCN-06 (Doppler-aware query velocity init, so crossing cars are not seeded as static);
   - SCN-03 (time-aligned radar sampling with the query velocity);
   - OPP-33 rate training.
5. **Phase 3:** OPP-29, distilling GT velocity at 10-15 Hz.
6. **Acceptance (SC-02 §7):**
   - GT along-velocity bias < 0.1 m at 30 m/s;
   - GT length error independent of speed;
   - 1v5r crossing-traffic lateral velocity error ≤ 0.5 m/s after 300 ms of visibility.

### 6.3 2 Hz training vs 15 Hz inference: confident FPs (`02`)

**Answer.**
- **The owner's statement is consistent with the code, but the rate is a dataset property.** Frames are thinned at ingest by `target_frame_interval`. DD06-C1 gives ≈ 0.467 s. `subsampling_factor = 3` is sequence-level and not a frame stride (the `01` CAP-29 row has been corrected). The deployment rate is not in the repository.
- **Geometry is rate-correct; everything learned is not:**
  - Δt is not a network input (OC-C1);
  - the tracker counts frames, so death comes after 0.33 s at 15 Hz vs 2.33 s at 2.14 Hz (OC-C4);
  - training covers at most 9 recurrent steps, so every track older than 0.6 s at 15 Hz is out of distribution (OC-C7);
  - consecutive 15 Hz frames share 83-89% of their radar points, against the 4-17% the model learned at 2 Hz, so correlated evidence is **over-counted** (OC-C8).
- **Main FP risk:** confident FPs from self-confirming persistent clutter (OC-FP1), memory tokens that converge to confident fixed points (OC-FP2), and 7.5× more spurious births per hour (OC-FP5). Ghosts without persistent support die *faster* per second.
- **No configured KPI is measured at the deployment rate** (OC-C3), so the net effect is unknown.

**Plan.**
1. **Phase 0:** Δt histogram for train, eval, QNN calibration and the sequence runner (check 0.3).
2. **Phase 1:**
   - **SCN-14:** run the same checkpoint at 15 / 7.5 / 2 Hz and with drops; report FP/h, ECE, score-vs-age of FP tracks and IDSW/h. The S1 interleaved 2 Hz streams diagnostic separates memory dynamics from input correlation (E2). The E3 radar-window probe tests over-counting.
   - **SCN-13:** seconds-based tracker, M-of-N birth and a Δt-aware score EMA. These are post-processing stopgaps that can ship before any retrain.
3. **Phase 2:**
   - OPP-33 multi-rate / random-stride training on full-rate data, with the loss only on labelled frames (needs the F-23 fix);
   - OPP-18 Δt- and age-conditioned MLN;
   - SCN-15 (cross-rate consistency loss, correlated-clutter hard negatives, per-rate calibration and thresholds, QNN recalibration on mature 15 Hz memory);
   - OPP-23, 2-4 s sequences at 15 Hz.
4. **GT side:** produce 10-15 Hz labels (OPP-05 densification, or GT multi-rate training) so the online KPIs can be validated at the online rate (CAP-29 GT column).
5. **Do not** lower the deployed rate to 2 Hz: it would violate birth-latency and latency targets (CAP-21, CAP-28) and lose the 7.5-56× smaller propagation error at 15 Hz.
6. **Acceptance (`02` §5), at 15 Hz vs 2 Hz:**
   - FP/h ≤ 1.2×;
   - ECE ≤ 1.2×;
   - IDSW/h not worse per track-hour;
   - birth latency ≤ 300 ms in the critical zone;
   - no keyframe recall regression.

---

## 7. Dependencies (short)

- **Measurement first:** SCN-08 and SCN-14 are prerequisites for judging every phase 2 item. OPP-03 is a prerequisite for OPP-05 (SUMMARY).
- **GT before distillation:** OPP-29 needs OPP-05 (10-15 Hz labels) and at least OPP-01/02/10; a radar-capable teacher (OPP-32) helps.
- **Rate work chain:** SCN-14 (full-rate data, F-23 fix) → OPP-33 → OPP-18 and SCN-15. SCN-13 is independent and ships first.
- **Sampling chain:** OPP-08 → OPP-09 → OPP-14 (after F-16, F-79), as in the SUMMARY fix order.
- **Capacity chain:** SCN-10 and OPP-27 first; OPP-04 / SCN-11 after the 0.5 saturation numbers.

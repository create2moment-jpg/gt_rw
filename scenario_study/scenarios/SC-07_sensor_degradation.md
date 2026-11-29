# SC-07: Sensor degradation and failure (blocked camera, missing radar, lidar dropout, miscalibration, timestamp skew)

**Levels:** L2 (on sensor failure the function may switch off, but must not produce confident FPs before it does), L3 (ALKS must detect sensor faults, keep a minimal risk capability and issue a take-over request with sufficient lead time, UNECE R157), L4/L5 (fail-operational: degraded but safe perception until a minimal risk condition is reached) · **Capabilities:** CAP-xx for graceful degradation, sensor-health awareness, coverage reporting ("unknown" vs "free"), calibration robustness (IDs in `../01_levels_and_capabilities.md`) · **Setups:** GT, 1v5r

Aliases: `MM/`, `SD/`, `TC/`, `GT/`, `R1/`, `S1/` (= `V5/`), `RT/`, `RFT/`, `ADEF/`, `XC/`, `XT/`, `DCA` as in `../../docs/ground_truth/11_findings.md`; `RPV/` = `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`. Static reading; **effects are hypotheses**. Design reasoning for modality dropout is in `../../docs/design_study/fusion_decoder/README.md` DC-F-17 and `../../docs/design_study/1v5r/README.md` DC-R-06/07; this file evaluates it against real failure modes and confident FPs.

---

## 1. Scenario and requirements

| Failure | Real-world cause | What the sensor delivers |
|---|---|---|
| Blocked / degraded camera | mud, snow, ice, condensation, wiper streaks, sun glare, stone-chip, lens flare | **real images** with blurred, dark, saturated or frozen regions; occasionally frozen frames |
| Camera frame drop / freeze | bus/ISP fault | repeated or missing frames |
| Missing radar (one or all) | hardware fault, CAN/Ethernet loss, radome snow/ice, interference blanking | empty or sparse point cloud for that sensor; stale scans |
| Degraded radar | interference, misalignment after a bump, detuned radome | fewer points, higher noise, angular bias |
| Lidar dropout (GT) | data gaps, sensor restart, window dirt/water | missing or sparse sweeps, sectors missing |
| Miscalibration | mounting drift, sensor replaced, thermal drift, wrong calibration file in the data | correct-looking data at wrong positions; camera-lidar/radar misalignment of R·δ (0.2° → 0.35 m at 100 m, `../../docs/sensors/lidar.md` §3.11; radar 1° → 1.7 m at 100 m, `radar.md` §3.15) |
| Timestamp skew | sensor clock offsets, wrong latency assumption | v·Δt offsets between sensors (50 ms at 30 m/s → 1.5 m, `camera.md` §1.6) |

**Graceful-degradation expectations per level** (proposal for this study):

| Level | On a single-sensor degradation the perception must … | KPI |
|---|---|---|
| L2 | not create confident FPs from the broken sensor (no phantom braking from a frozen or blocked image or a misaligned radar); recall loss acceptable if the function reports unavailability | confident-FP rate under failure ≤ nominal; time to detect the fault |
| L3 | keep detecting in-lane objects at reduced range for the take-over period (≥ 10 s in R157 context), report reduced coverage per sector, and not hallucinate objects in the unobserved sector | in-lane recall at 0-80 m under each single failure; per-sector coverage flag correctness; FP rate in sectors that lost their sensor |
| L4/L5 | remain fail-operational with redundant sensing; sensor-health estimate available to the planner | per-failure KPIs within a defined margin; self-assessed vs measured degradation |

Frameworks: ISO 26262:2018 (random hardware faults, safe states), ISO 21448:2022 SOTIF (performance limitations, e.g. blockage, misalignment), UNECE R157 (system failure handling, take-over), SAE J3016 (2021) fallback definitions.

**FP view.** The dangerous outcome is not the missing object but (a) confident FPs created by a broken sensor's garbage features and (b) "no object" outputs in a sector the model cannot see, which a planner reads as "free". Both need explicit handling.

## 2. Physics and sensors

- **Blocked camera:** the backbone sees a real but corrupted image. A partial blockage leaves part of the FOV valid; a full blockage gives low-texture dark/bright features, **not zeros**. Frozen frames give confident but stale evidence; for moving objects the stale camera evidence sits v·Δt behind the true position.
- **Missing radar:** the PCD lacks points of that sensor; the voxeliser keeps the other sensors (`RPV/:194-235`). With all radars missing, the pillar grid is empty and the radar encoder outputs its bias-driven response (inference: ResNet + FPN with BN on an all-zero pillar map gives a spatially near-constant non-zero map), **not zeros**.
- **Lidar dropout:** empty or sector-missing sweeps; the UNet lidar map shows its bias response in empty regions.
- **Miscalibration:** for cameras the head projects each query's 3-D point with the provided intrinsics/extrinsics (`DCA:268-292`) and also feeds them into the calibration embedding (`SD/head.py:384-391`: intrinsics/1000 and flattened extrinsics, 14 values, → `_cam_calib_embedder`). A wrong calibration therefore samples the wrong pixel *and* shifts the embedding. For radar and lidar the BEV transform is in the vehicle frame with no per-sensor geometry in the head; mounting errors simply move the points.
- **Timestamp skew:** radar latency is a fixed per-generation table (Gen5 -80 ms, Gen7 -10 ms, `ADEF/:90-96`; `RPV/:177-193,211-213`); lidar per-point time is not used (`delta_t = NaN`, F-58); camera timing is not modelled (global shutter, single timestamp, `camera.md` §1.3, §1.6).

## 3. How the current models handle it (code-grounded)

### Modality dropout as implemented (both setups)

| Item | Code | Consequence |
|---|---|---|
| Every 11 calls, draw u_b ~ U(0,1); drop sample b iff u_b ≥ 1 − p and u_b ≠ min(u); one modality per batch | `SD/head.py:927-945`; `TC/:443-445` (p 0.1, steady 11) | about 10% of samples, never the whole batch; B = 1 never drops (**F-57**); the pattern is tied to step count, not sequence boundaries (CF-6) |
| Dropped features are zeroed **after the backbone, before the head embedders** | camera `SD/head.py:392`; radar `:440-441`; lidar `:516-519` | dropped camera → `ReLU6(calib_embed)` per camera (F-10); dropped lidar/radar → constant BN-bias map after the embedder (DC-F-02) |
| Camera modality = **all cameras at once** (one flag per sample) | `SD/head.py:392` | per-camera blockage (the realistic failure) is never trained in GT |
| Inference-time permanent drop flags | `SD/head.py:972-976`; `SD/sparse_detection_parameters.py:138-140` | an evaluation instrument (zero features), not a failure model |

### GT (5 cameras + reference lidar, offline)

- **Droppable:** any active modality, i.e. camera (all 5) or lidar (`TC/:443-445`). GT is **not filtered** when lidar is dropped, so the model is asked to find lidar-only objects (far, occluded) from cameras alone (DC-R-06 verdict for GT). This trains camera-only "guessing" at long range: a confident-FP and mislocalisation pressure in exactly the frames where lidar evidence would be needed (hypothesis).
- **Real lidar gaps:** offline, a missing sweep could be bridged with past and future sweeps (multi-sweep accumulation, I-10), but GT uses one sweep and `memory_num_frames = 1` (F-20).
- **F-58 is itself a sensor-failure scenario:** if every Loomy lidar point is invalidated, the GT model runs permanently in "lidar dropped" mode while the dropout schedule still "drops lidar" for 10% of samples, which then changes nothing (inference). The lidar branch then outputs its bias map everywhere.
- **Calibration:** no extrinsic/time perturbation augmentation (`../../docs/sensors/IDEAS.md` I-27, not configured); TV cameras are projected as plain cylinders although encoded as deformed cylinders (F-11), a systematic "miscalibration by model".

### 1v5r (1 camera + 5 radars, online)

- **Only radar is droppable** (`droppable_modality_indices=(1,)`, `R1/:356`; `S1/:380-384`). The single FC1 camera is **never** dropped or degraded in training.
- On radar dropout the fusion GT is restricted to camera-visible boxes (`SD/head.py:557-566,795-826`), **deleting** (not ignoring) everything outside the FC1 FOV for 11 steps while the memory still carries those tracks (**F-64**). Radar-only tracks become hard negatives: the model learns to kill side/rear tracks the moment radar disappears.
- The radar-head skip guard `radar_dropout.all()` (`SD/head.py:446`) can never fire for B ≥ 2 (**F-56**): dropped samples generate radar queries from zeroed features, and the radar auxiliary loss trains on zeroed features against full BEV GT (**F-62**).
- **Per-sensor radar outage is never trained:** `RandomRadarDropoutConfig` is commented out ("to be activated in testing"), the `probabilities` dict is unused (`R1/:897-915`); the loader always applies `FixedRadarDropoutConfig(FC1_MRR_CRF_CRR)` (all 5R). Subsets are only evaluated (`R1/:964-1034`), and one subset list is wrong: `fc1_mrr_crr` omits `MRR_FRONT` (**F-69**, CF-R-1). Under subsets, GT is masked by FOV in the loader while QNN predictions are not FOV-filtered (CF-R-3), so QNN gets extra FPs in unsensed sectors in the KPI.
- **No sensor-health input:** the voxeliser only warns about unexpected sensor IDs (`RPV/:197-204`); a sensor that silently delivers nothing is indistinguishable from an empty scene. The comment "fall back to 0 for empty and all-NaN clouds" does not match the code, which falls to generation 7 (latency -10 ms) when no valid point exists (`RPV/:182-189`; harmless, minor).
- **Camera FOV and leak:** outside ±55.8° the camera term is already the constant `ReLU6(e_FC1)` (F-10). A fully *dropped* camera therefore looks to the head like "every query is out of FOV", a state the model sees on 248° of azimuth in every frame. A *blocked* camera (real dark/blurred features) is a state it has never seen.

## 4. Expected behaviour today (hypotheses)

| ID | Symptom | Setup | Mechanism | Severity per level | Confidence |
|---|---|---|---|---|---|
| H7-1 | **Blocked FC1 → confident FPs or score collapse inside the FOV** (unpredictable direction) | 1v5r | camera never dropped/degraded in training; blocked features are out of distribution; fixed sum cannot down-weight them | L2 high, L3 high | Medium (no training on this state at all) |
| H7-2 | Fully zeroed camera (e.g. `drop_camera_in_inference`) degrades more gracefully than a blocked camera | 1v5r | zero camera ≈ out-of-FOV state seen on 248° of azimuth | informative for design | Medium |
| H7-3 | **Real total radar outage ≠ trained dropout**: the empty-cloud encoder response (bias map) differs from the trained zeroed map; radar queries from an empty heatmap fall to the origin or to bias peaks | 1v5r | dropout zeroes backbone output (`SD/head.py:440-441`), a real outage passes an empty pillar grid through the encoder | L2 medium, L3 high | Medium (mechanism by reading; encoder bias response not measured) |
| H7-4 | Single corner radar missing → side/rear tracks die immediately, sector reported as empty (no "unknown") | 1v5r | F-64 teaches killing out-of-FOV tracks on radar loss; no per-sensor dropout in training; no coverage output | L3 **high** (lane change into an unseen vehicle) | Medium |
| H7-5 | Radar-dropout training artefacts shift classification calibration | 1v5r | F-56 (queries from zeroed features), F-62 (aux loss on zeroed features) | all levels | Medium (mechanism confirmed) |
| H7-6 | GT lidar dropout trains confident camera-only far-range boxes | GT | no GT filtering on lidar dropout | L4 (label quality) medium | Low-medium |
| H7-7 | One TV camera blocked in GT → FPs/FNs in that sector; never trained (cameras drop together) | GT | per-camera dropout absent | label quality medium | Low-medium |
| H7-8 | Radar mounting yaw error 1-2° → lateral offset 1.7-3.5 m at 100 m, creating "adjacent lane" FPs and in-lane FNs at range; camera-radar disagreement inside the FOV summed rather than arbitrated | 1v5r | no calibration perturbation; fixed sum; no LoS features | L2 medium (ACC target selection), L3 high | Medium (physics certain, model response unmeasured) |
| H7-9 | Timestamp skew between FC1 and radar (or wrong latency table) → doubled or elongated boxes for crossing traffic | 1v5r | no time alignment per sensor in sampling (I-15) | L3 medium | Low-medium |
| H7-10 | Frozen camera frame + live radar → stale camera evidence keeps a moved object's ghost alive at its old position via memory (FP-2) | both | no freeze detection; constant-velocity memory | L3 medium | Low |

## 5. Observing it in the workbench

- **Run comparison (tab 9):** the main instrument. Capture the same frames with and without an inference-time drop (`drop_camera_in_inference`, `drop_radar_in_inference`, `drop_lidar_in_inference`, `SD/head.py:972-976`) and compare which detections appear/disappear and which become FPs.
- **FP/FN Investigation (tab 3):** the "Sensor contributions" card shows norm shares and per-camera validity; a dropped modality should show the constant leak/bias norm. `fov_border` hypothesis.
- **Tracking analysis (tab 8):** track deaths around an induced outage (H7-4).
- **Missing:**
  - Synthetic degradations at capture time that match real failures: per-camera blur/darkening masks, per-radar removal at point level (before the encoder, unlike the drop flags), calibration offsets. The capture adapter would need a "perturb inputs" hook (not present; inference from `../../features/` docs).
  - Sensor-explorer health statistics: per-radar point-count time series (`radar.md` R10), ego-Doppler residual vs azimuth (R2, mounting yaw and time offset), lidar-to-image edge alignment (`camera.md` C5), camera-vs-range-sensor offset vs speed (C6) (`../../docs/architecture/SENSOR_EXPLORER_DESIGN.md`).
  - 1v5r capture (radar-query slots, sector metrics).

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Fix the dropout bugs | F-57 (B = 1) | F-56 per-sample radar-query masking, F-62 mask aux loss, F-64 ignore instead of delete | S | degraded-mode training matches inference; better calibration | DC-F-17, DC-R-06, DC-T-01 |
| **Failure-realistic dropout** | per-camera dropout; lidar sector dropout | per-radar dropout (enable `RandomRadarDropoutConfig`, fix the variant list F-69); per-scan dropout | S | trains the failures that happen | I-16, DC-R-07 |
| **Drop at the input, not only at features** | lidar: drop points so the encoder produces its real empty response | radar: remove points before the voxeliser for dropped samples (or use the loader transform); keep the feature-level drop as a second mode | S-M | trained degraded state = real outage state (H7-3) | SC07-C2 |
| **Camera degradation training for 1v5r** | - | blur/darken/occlude FC1 (synthetic blockage masks, glare), plus whole-camera drop with GT filtered to radar FOVs | M | removes the untrained blocked-camera state (H7-1) | `camera.md` §1.7; SC07-C1 |
| GT filtering to remaining coverage | lidar dropped → camera visibility; camera dropped → lidar range | camera dropped → radar FOV union | S | no hallucination pressure in degraded modes | DC-R-06 |
| Explicit "missing" representation | validity mask after embedding + learned "absent" token per sensor | same; QNN-cheap multiply | S-M | "cannot see" ≠ "sees nothing" for the head | F-10, DC-F-02 |
| **Sensor-health inputs and learned weighting** | per-camera blockage/quality score (the repo's `blockage_loomy` task output) as gate | radar per-sensor point-count and ego-Doppler residual as health; camera blockage score; ReLU6 gating | M | broken sensors down-weighted instead of summed | F-12, DC-F-06, I-22 |
| **Coverage output** | per-sector observability map for labels (I-21, I-28) | per-sector "observed/unknown" flag next to boxes, derived from active sensors and their FOVs (`RFT/:91-131` tables exist) | S-M | planner can treat silent sectors as unknown (H7-4) | I-21, I-28 |
| Calibration and time robustness | extrinsic perturbation ±0.2°/±5 cm, time ±20 ms per sensor; offline calibration QA per recording (lidar-camera edges, radar-lidar static registration) | radar yaw ±1°, time ±20 ms; online ego-Doppler monitor for mounting yaw and time offset | S-M | robustness + detection of bad calibration in data | I-03, I-27 |
| Time-aligned sampling | per-sensor Δt shift of sampling points with query velocity | same (radar per-scan `delta_t`, Gen5 80 ms) | M | fewer skew-induced duplicates | I-15, H-3 |
| Fault-aware tracking | offline smoothing bridges sensor gaps | existence with sensor-dependent P_D: when a sector loses its sensor, freeze/coast tracks with growing uncertainty instead of killing them | M | graceful degradation of tracks | I-11, H-4 |
| Fix eval comparability | - | pass `RadarDropoutInfo` to the QNN metric path (CF-R-3); test each variant/generation (CF-R-1) | S | trustworthy per-variant KPIs | DC-R-07 |

## 7. Experiments

**Data selection.** Any validation set; failures are injected. In addition: recordings with real blockage labels (the blockage loader exists, `XC/datasets/alliance/loader/blockage.py:63-100`), recordings with per-sensor radar point-count dropouts (find via the R10 time series), recordings with large ego-Doppler residuals (mounting errors).

**Injection matrix.**

| Failure | Injection | Level |
|---|---|---|
| Camera full drop | `drop_camera_in_inference` | features |
| Camera blockage | image masks (mud/blur/dark), 25/50/100% of FC1 or one TV camera | input |
| Camera freeze | repeat frame t−k for k = 1..10 | input |
| Radar full outage | (a) `drop_radar_in_inference`; (b) remove all radar points before the voxeliser | features vs input (H7-3) |
| Single radar outage | the five eval variants `R1/:997-1034` (after fixing F-69) | input |
| Lidar outage (GT) | `drop_lidar_in_inference`; sector removal of points | features / input |
| Miscalibration | camera yaw/pitch ±0.1/0.3/1°; radar yaw ±1/2° | input |
| Time skew | radar latency table ±20/50 ms; camera timestamp ±33 ms | input |

**Metrics.** Confident-FP rate (score ≥ 0.35 and ≥ fixed nominal F1 threshold) overall and **per sector that lost its sensor**; in-lane recall 0-80 m; track deaths within 1 s after onset; score calibration under failure; time until KPIs recover after the fault clears.

**Acceptance (proposal).** For every single-sensor failure: confident-FP rate ≤ nominal (no increase), in-lane recall 0-80 m ≥ 0.9 for 1v5r with radar intact, and no output in a fully unobserved sector without a coverage flag; feature-level and input-level outage results within 10% of each other (otherwise the trained degraded mode does not represent the real one).

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-163 (SC07-C1) | ARCH | 1v5r never trains any camera degradation: camera index 0 is not droppable, no image augmentation is configured, and no blockage input exists. A blocked or frozen FC1 is an untrained state whose effect on confident FPs inside the FOV is unknown, while the single camera is the only non-radar evidence. | `R1/:356`; `S1/:380-384`; `R1/:443-444`; SC06-C3 | Confirmed (by reading); effect unmeasured |
| F-114 (SC07-C2) | ARCH | Modality dropout zeroes **encoder outputs** (`torch.where(dropout, 0, features)`) for camera, radar and lidar, while a real outage passes an empty point cloud or a corrupted image through the encoder, producing a bias-driven, non-zero map. The degraded mode trained (and probed with `drop_*_in_inference`) is not the degraded mode met on the road. | `SD/head.py:392,440-441,516-519,972-976` | Confirmed mechanism; size of the encoder bias response not measured |
| F-164 (SC07-C3) | ARCH | Neither setup emits a coverage or sensor-health signal: missing sensors are only visible as missing points (the voxeliser warns only about unexpected IDs), and after F-64 training the model reports "no object" in sectors whose sensor is gone. Downstream cannot distinguish "free" from "unobserved". | `RPV/:194-204`; `SD/head.py:795-826`; F-64 | Confirmed (by reading) |
| F-91 (SC07-C4) | DOC (minor) | Voxeliser comment "fall back to 0 for empty and all-NaN clouds" contradicts the code, which selects generation 7 (latency -10 ms) when no valid point exists (and for mixed generations). | `RPV/:182-189` | Confirmed; no runtime effect for an empty cloud |

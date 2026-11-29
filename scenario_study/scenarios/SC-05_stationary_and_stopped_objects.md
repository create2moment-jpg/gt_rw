# SC-05: Stationary and stopped objects (end of jam, broken-down vehicle, parked cars, static clutter vs real obstacles)

**Levels:** L2 (ACC/AEB must react to a stopped vehicle in lane without phantom braking at bridges: the classic radar dilemma), L3 (ALKS at up to 130 km/h must handle end-of-jam and a broken-down vehicle in lane, UNECE R157), L4/L5 (urban parked rows, double-parked vehicles, construction objects; no driver to resolve ambiguity) · **Capabilities:** CAP-xx for stationary-object detection, existence calibration, long-range in-lane detection, velocity accuracy near zero (IDs in `../01_levels_and_capabilities.md`) · **Setups:** GT, 1v5r

Aliases: `MM/`, `SD/`, `TC/`, `GT/`, `R1/`, `S1/` (= `V5/`), `XC/`, `ADEF/`, `QD/`, `DCA` as in `../../docs/ground_truth/11_findings.md`; `RPV/` = `MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py`; `AF/` = `SD/autolabel_filter/`; `EV/` = `evil/src/evil/config/configs/prototypes/dynamic_objects/`. Static reading only; **effects are hypotheses**. Close relative of SC-04 (static ghosts), SC-12 (long range) and SC-03 (decelerating to stop, constant-velocity limits).

---

## 1. Scenario and requirements

| Sub-scenario | Physics in one line | FP risk | FN risk |
|---|---|---|---|
| End of jam on highway (ego 100-130 km/h, queue stopped or crawling 0-2 m/s) | targets are static over ground, exactly like infrastructure | phantom queue under a gantry | late detection of the real queue at 100-200 m |
| Broken-down vehicle / accident in lane, possibly with hazard lights, at night | static, partly occluded by the lead vehicle that swerves away ("cut-out") | - | **highest severity FN for L2/L3** |
| Parked cars along urban roads, double parking | static, dense, partly occluded | duplicates, fragments | missed door-opening / pulling-out |
| Static infrastructure: sign bridges, overpasses, manholes, crash barriers, crash attenuators, traffic cones, construction trailers | static, high RCS (radar) | **confident static FP** (SC-04 ghost list) | cones/attenuators missed if not in label set |
| Vehicle that stops/starts (traffic light queue) | velocity transitions through 0 | ID switches when the motion model breaks | track death while stopped if evidence fades |

**Level expectations** (working proposals, not from a standard):

| Level | Expectation | KPI |
|---|---|---|
| L2 | Stopped car in ego lane detected with confidence ≥ birth threshold at ≥ the AEB/ACC braking distance (e.g. ≥ 80 m at 100 km/h for comfortable ACC deceleration of 2-3 m/s² incl. reaction; derived), with no confirmed phantom stopped objects under bridges | in-lane stationary recall at 60/100/150 m; confident stationary FP per 1000 km |
| L3 | R157 ALKS: stopped vehicle and end-of-jam at the permitted speed; lane-change decisions require static objects in adjacent lanes | stationary recall ≥ 0.99 at ≤ 120 m in ego and adjacent lanes (assumption); FP-track-seconds per hour |
| L4/L5 | All static road users and obstacles of the ODD, including unknown objects | per-class stationary recall/precision; velocity error |v̂| for static objects < 0.3 m/s (to avoid predicted "pull-out") |

Frameworks: SAE J3016 (2021); ISO 21448:2022 SOTIF (stationary-target dilemma is a known performance limitation of radar-based functions); UNECE R157 (ALKS) and R152 (AEBS), Euro NCAP AEB Car-to-Car Rear Stationary (CCRs) test protocol as the reference test case for stopped vehicles.

## 2. Physics and sensors

**Radar (1v5r).** `v_r_og` is ego-compensated, so a stopped car and a bridge both have `v_r_og ≈ 0` (`../../docs/sensors/radar.md` §3.6-3.7). Classical ACC radars therefore separate *moving* from *stationary* early and treat stationary targets conservatively (often ignoring stationary targets never observed moving), which trades FPs for FNs at end-of-jam. Separation cues that remain:
- **Elevation**: overhead structures vs road-level objects. Our input `z` is normalised over ±15 m (`RPV/:126-128`), so it occupies a narrow band of [0, 1]; elevation quality is not loaded (F-60).
- **Geometry and extent**: a car is a compact 2-10-point cluster per scan with corners/wheel houses; a guardrail is a line, a bridge a lateral line spanning lanes. Lateral error R·σ_θ ≈ 0.87 m at 50 m per degree (`radar.md` §1) makes "in lane" vs "on the shoulder" uncertain beyond ~100 m.
- **RCS**: car 0-30 dBsm by aspect, gantries/guardrails very large at normal incidence (`radar.md` §3.1). RCS is loaded (`ADEF/:62-67`), SNR is not.
- **Multipath fading** over range on real road-level targets (ground bounce) vs constant returns from overhead structures: needs temporal RCS statistics per track (not modelled).
- **Ego-motion compensation errors** during yaw/acceleration put residual Doppler on static points (link SC-01), so "static" is fuzzy exactly when the ego turns into a stopped queue.

**Camera (both).** Strongest cue for "is this a vehicle": a stopped car has a vehicle appearance (rear lights, plates, hazard lights at night), a bridge does not. At 150 m a car spans only a few FC1 feature cells at stride 32 (1v5r samples the FC1 map at stride 32 relative to the far crop, `../../docs/design_study/1v5r/README.md` §3.1), so confirmation at end-of-jam range is weak. Depth from mono at that range is poor; camera confirms class, radar confirms range.

**Lidar (GT).** Stationary objects are easy for lidar geometrically (static points, multi-sweep accumulation works perfectly for static targets; I-10). Infrastructure is separable by height (bridges above z = 5 m are cut, `MM/configs/geometry.py:124-131`). Limits: sparsity at > 120 m (`../../docs/sensors/lidar.md` §3.9) and the F-58 caveat (lidar may contribute nothing today).

## 3. How the current models handle it (code-grounded)

### GT (5 cameras + reference lidar, offline)

- **Inputs:** no radar in the default config; lidar PointPillars at 0.125 m, z ±5 m; 5 cameras. No explicit static/moving notion in inputs.
- **Labels:** stationary objects are ordinary GT boxes; velocity, acceleration and yaw rate are zeroed where `box_motion_mask` is false (`SD/gt_builder.py:107-111`), in place (F-26).
- **Static ghosts in labels:** the training ghost filter (`TC/:321`; `SD/gt_filter.py:180-252`) removes 2,354 sequences' worth of autolabelled **static** boxes (PassengerCar 1,333 and Truck 334 of 1,860 track entries; median lidar shell point count 2.6; centre entries at median 87 m, in-corridor median y ≈ 0 m; see SC-04 §3). The offline labeller therefore has produced confident *stopped-vehicle* FPs at overhead structures, and these were deleted (to background) rather than diagnosed.
- **Temporal memory:** propagation is constant velocity (`SD/fusion_head.py:1558-1563`); for a static object v ≈ 0, so the memory query stays put. That is good for a real stopped car (stable track) and bad for a static ghost (equally stable track; FP-2 in `../../docs/ground_truth/07_inference_and_tracking.md`).
- **Offline advantage not used:** GT sees only the previous frame (`memory_num_frames=1`, F-20) although offline it could use future frames, where a static ghost typically disappears when the ego passes under the bridge and a real car does not.

### 1v5r (1 camera + 5 radars, online)

- **Radar features:** 10 per point, including `v_r_og` (range [-50, 50] m/s) min-max normalised to [0, 1] (`RPV/:41-58,259-296`); static points therefore cluster at 0.5. No static/moving split statistics (I-18).
- **Radar heatmap → radar queries:** the auxiliary head is trained on all BEV GT boxes including stationary ones (`SD/task.py:657-663`); its top-32 peaks (threshold 0.01, NMS 8 m) become positional queries (`SD/head.py:241-307`). Static clutter and stopped vehicles compete for the same 32 slots; queries carry no velocity (`radar.md` §5), so no "this peak is static" prior reaches the decoder.
- **Camera arbitration only inside ±55.8°** (`R1/:369-375`), via a fixed sum (F-12). Outside the FOV a stopped car on the hard shoulder behind the ego (relevant for lane change at L3) has radar evidence plus the F-10 constant only.
- **QNN:** radar quantisation overrides are empty (`QD/:172-185`), so radar input features take the default precision (inference: 8-bit). At 8 bit, `v_r_og` normalised over 100 m/s has a step of ≈ 0.39 m/s (derived). Creeping end-of-jam traffic (0.2-0.5 m/s) and static clutter become nearly indistinguishable in the quantised graph, while the torch model sees full precision (candidate SC05-C1).
- **Tracker:** birth 0.35, coast [0.25, 0.35), death > 4 misses (`TC/:421-423`). If 1v5r runs at ~15 Hz while trained at ~2 Hz (`../02_operating_conditions.md`, to verify), a stopped car whose score fluctuates (low SNR at range) can die after 0.33 s of low scores and be reborn with a new ID.

**GT vs 1v5r in one table.**

| Aspect | GT | 1v5r |
|---|---|---|
| Static cue for "real object" | lidar shape + camera appearance | radar extent/RCS + camera appearance in FOV only |
| Static cue for "infrastructure" | lidar height (overhead cut at 5 m), no lidar points on road | radar elevation (poorly encoded), camera in FOV |
| Typical failure | static FP with weak lidar support (ghost list evidence); FN at > 120 m | static FP from radar peaks (gantries, guardrail ends); FN if training pushed static radar-only peaks down |
| Temporal | previous frame only; future unused | previous frame only; 15 Hz vs 2 Hz death timing |

## 4. Expected behaviour today (hypotheses)

| ID | Symptom | Setup | Mechanism | Severity | Confidence |
|---|---|---|---|---|---|
| H5-1 | Confident phantom stopped car/truck in ego corridor at 50-170 m under gantries | GT (and as label noise into 1v5r) | weak lidar support + camera/fixed-sum; evidenced by the ghost list | L2 high (ACC), L3 high | Medium-high |
| H5-2 | Phantom stopped car at overhead structures and at guardrail ends | 1v5r | static radar peak → radar query → sum with weak or absent camera counter-evidence | L2 high, L3 high | Medium |
| H5-3 | **Late detection of a real stopped queue** (score below birth threshold until < 80-100 m) | 1v5r | the ghost-label cleanup and static clutter teach the classifier that static radar-only peaks at range are background; camera evidence is a few cells at stride 32 | L2/L3 **critical** (CCRs-type crash) | Low-medium (no measurement; this is the opposite side of H5-2 and the operating point decides which dominates) |
| H5-4 | Stopped vehicle in radar-only sector (behind/side) scored low or unstable | 1v5r | no camera, F-10 constant, radar sparsity at aspect angles | L3 medium (lane change) | Medium |
| H5-5 | Non-zero predicted velocity for parked cars (phantom "pulling out") | both | velocity head without explicit static prior; radar smearing/latency of accumulated points (Gen5 80 ms) | L4 medium (planner yields unnecessarily) | Low |
| H5-6 | QNN-only degradation in creeping traffic | 1v5r | 8-bit `v_r_og` step ≈ 0.39 m/s (inference) | L3 medium | Low (precision unverified) |
| H5-7 | ID switch at stop/start | both | constant-velocity propagation vs acceleration; eviction (F-32, F-61) in dense queues | L3 medium | Medium (mechanism confirmed) |

## 5. Observing it in the workbench

- **Detection explorer (tab 2)** and **FP/FN Investigation (tab 3)**: there is no "static" filter; use the GT velocity field to split (|v| < 0.5 m/s). Hypotheses `background`, `temporal_carryover` (static ghost tracks), `fov_border`.
- **Tracking analysis (tab 8)**: track lifetime and death reason for static objects; FN-then-reborn patterns at stop/start.
- **Sampling Microscope**: sensor norm share for static FPs (camera vs lidar contribution).
- **Missing:** per-object radar evidence (`radar_points`, `radar_rcs_sum`, Doppler residual) and lidar points vs expected (sensor data explorer W5, `../../docs/architecture/SENSOR_EXPLORER_DESIGN.md`); a 1v5r capture with radar-query slots; a "distance to next overhead structure" stratum (needs map data, not found in the reference; inference).

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Verify F-58 | lidar may be absent; static-object geometry is lidar's strongest contribution | - | S | removes the weak-lidar-support static FP mode at its root | F-58, I-01 |
| **Use the future (offline only)** | bidirectional temporal context; a static object must persist when the ego passes; RTS smoothing with rigid size; multi-sweep static accumulation | - | M | static ghosts vanish under the bridge, real stopped cars persist: clean static labels | P1-4, I-10, I-12 |
| Lidar-support rule for static labels | accept static autolabels only with lidar points ≥ class/range-dependent N, or camera confirmation in ≥ 2 frames; else ignore/review | (labels feed 1v5r training) | S | removes the ghost list's root cause instead of listing instances | SC04-C4 |
| **Camera confirmation for static radar evidence** | - | learned per-query gating (`compute_weights`, `avoid_softmax`) so a camera "no vehicle" can down-weight a static radar peak inside FOV; F-10 mask so "camera sees no car" is distinguishable from "camera cannot see" | S-M | fewer H5-2 without losing H5-3 recall | F-10, F-12, DC-F-06 |
| Static/moving radar pillar statistics | `_5v5r1l` | `num_static`, `num_moving`, mean |v_r_og| of moving points, linear RCS sum/max per pillar | S-M | static infrastructure vs stopped car via extent/RCS patterns | I-18, `radar.md` §3.7 |
| Elevation done right | `_5v5r1l` | renormalise z to [-2, 6] m; load elevation quality and mask low-quality z | S | overhead structures separable (Gen7 especially) | I-07, F-60 |
| Static radar occupancy grid (road boundary, gantry positions) as input | optional | extra BEV input if budget allows | M | context: "this static line is a bridge" | `radar.md` §4 |
| Velocity-aware radar queries | - | attach `v_r_og` statistics to radar proposals; separate static and moving proposal budgets (e.g. 16 + 16) | M | moving objects never starved by static clutter; static queries judged with static prior | I-13, SC04-C3 |
| QNN precision for `v_r_og` | - | 16-bit override for the radar Doppler channel, or nonlinear (companded) normalisation emphasising |v| < 3 m/s | S | restores creeping-traffic separation in QNN | SC05-C1 |
| Existence with P_D-aware misses | offline smoothing anyway | existence probability (H-4) so a stopped car at range with fluctuating score is not killed and reborn | M | fewer H5-3/H5-7 | I-11, H-4 |
| Hard negatives with care | ghost labels as negatives only when lidar-certain; otherwise ignore | same | S | avoids teaching "static radar-only = background", which drives H5-3 | DC-T-01 |
| Evaluation strata | static vs moving split in evil; in-lane corridor KPI | same + sector split | S | makes the FP/FN trade-off visible | SC05-C2 |

## 7. Experiments

**Data selection.**
- Static GT objects: boxes with |v_GT| < 0.5 m/s, split in-corridor (|y| < 2 m) vs off-corridor, range bins 0-40-80-120-160-200 m.
- End-of-jam: sequences where the ego decelerates from > 20 m/s to < 5 m/s with a static in-lane GT ahead at the start (derivable from ego pose and GT; no ready filter in the reference).
- Ghost-list sequences (`AF/sign_bridge_ghosts_in_training.json`, 2,354) as the static-FP stress set; road_type highway/highway_ramp for gantries.

**Metrics.** In-lane stationary recall and first-detection range (range at which a stationary in-lane GT is first matched with score ≥ 0.35); confident static FP rate per 1000 km; velocity error on static objects; ID switches at stop/start.

**Ablations.**
- B1 (GT): F-58 fix on/off on ghost sequences and on end-of-jam sequences.
- B2 (GT): ghost labels as negative vs ignore; measure both H5-1 FP and static recall at 100-170 m.
- B3 (1v5r): camera validity mask + learned gating; per sector.
- B4 (1v5r): `drop_radar_in_inference` / camera-only vs full, on end-of-jam: if first-detection range barely changes with radar, radar static evidence is being discounted (supports H5-3).
- B5 (1v5r): torch vs QNN on creeping traffic (|v| 0.1-1 m/s): tests SC05-C1.

**Acceptance (proposal).** First-detection range for stopped in-lane PassengerCar ≥ 100 m (1v5r) / ≥ 150 m (GT) in day/dry at ≥ 0.95 recall; confident static FP rate on ghost sequences reduced by ≥ 50%; no regression in moving-object recall.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-75 (SC05-C1) | QNN (to check) | Radar quantisation overrides are all commented out (`QUANT_OVERRIDES_RADAR` empty), and `v_r_og` is min-max normalised over [-50, 50] m/s to [0, 1]. If the radar pillar input runs at 8 bit, the Doppler step is ≈ 0.39 m/s, so creeping traffic and static clutter collapse into the same few codes in the deployed graph while torch evaluation sees full precision. | `QD/:172-185`; `RPV/:41-58,259-296`; `../../docs/sensors/radar.md` §0.1 | Hypothesis (input precision of the radar voxel tensor in the exported graph not verified) |
| F-161 (SC05-C2) | EVAL | Neither evil DYO config stratifies by object motion state (static vs moving) or ego corridor, so the stationary FP/FN trade-off (phantom braking vs late end-of-jam detection) is invisible in KPIs; `false_positives_analysis` sorts by FP count only. | `EV/offline_ground_truth.yml:98-118,217-225`; `EV/offline_multimodal.yml` subsets (time of day, road type, country, weather only) | Confirmed (by reading) |
| F-159 (SC05-C3) | ARCH | Radar proposals carry position only; static clutter and moving objects share one top-32 budget with no velocity attribute, so a dense static scene (parked rows, guardrails) can starve moving-object proposals and vice versa. | `SD/head.py:276-304`; `SD/fusion_head.py:781-791` | Hypothesis (needs 1v5r capture) |

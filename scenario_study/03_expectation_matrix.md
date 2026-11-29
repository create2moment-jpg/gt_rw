# 03 Expectation matrix: level × capability group × setup

Part of the scenario study (`README.md`). This file condenses `01_levels_and_capabilities.md` (CAP-01..39, KPIs per level, first mapping), `02_operating_conditions.md` (2 Hz training vs 15 Hz inference) and the scenario files `scenarios/SC-01..SC-14` into one view: for every automation level and capability group, **what each setup is expected to deliver today**, what limits it, which scenarios drive the verdict, and how sure we are. The ranked remedies are in `04_improvement_plan.md`.

Status: synthesis, written 2026-11-29. **Nothing was measured.** Every cell is a hypothesis from static reading of the reference code and the workspace documents. "Meets" means "no mechanism found that prevents it", not "verified".

## How to read the matrix

**Two setups, two different questions.**
- **GT (offline, 5 cameras + reference lidar).** The cell answers: *are GT labels good enough to train and validate an online model at this level?* The bar is the online KPI plus the margin in the column "Required of GT labels" (`01` §3: GT error ≤ 1/3-1/5 of the online tolerance, recall above the online target, FPs well below the online budget, checked per track).
- **1v5r (online, 1 FC1 camera + 5 radars, QNN).** The cell answers: *does the deployed model meet the typical KPIs of this level?* (`01` §3).

**Status.**

| Code | Meaning |
|---|---|
| **M** Meets | No blocking mechanism found; KPI plausible. Still needs measurement |
| **P** Partially | Meets in part of the ODD, sector or class set; known mechanisms break the rest |
| **G** Gap | A known mechanism or the sensor set prevents the KPI today |
| **U** Unknown | No basis to judge: the KPI was never measured and the mechanisms point both ways |

**Limiting factor.** `SEN` sensor coverage or physics (cannot be fixed without new sensors), `MOD` model design or config, `TRN` training procedure (rates, dropout, augmentation, losses), `DAT` data and labels, `EVL` evaluation (the KPI is not measured or is measured wrongly).

**Confidence.** H / M / L: our confidence that the status is right. **[meas]** marks the measurement that would settle it (experiment IDs from the scenario files and `02` §8).

**Standing assumptions.**
- **F-58 is assumed benign** (lidar points are valid; the NaN `delta_t` is most likely cast to an integer, typically 0, `../docs/ground_truth/11_findings.md` F-58 counter-evidence). If the runtime check says otherwise, the GT columns change (section 6).
- **F-94 is open**: the GT camera branch may have trained from scratch. Camera-carried GT cells (far range, VRU, overpasses, night) lean towards Unknown until it is checked.
- **Rates:** GT and 1v5r training spacing ≈ 0.467 s (2.14 Hz, DD06-C1, strong static evidence); 1v5r deployment ≈ 15 Hz (owner statement). Both unconfirmed at runtime.

---

## 1. Overview

One cell per capability group, level and setup. Detail and reasons in section 2.

| Group | L2 GT | L2 1v5r | L2+ GT | L2+ 1v5r | L3 GT | L3 1v5r | L4 GT | L4 1v5r | L5 GT | L5 1v5r |
|---|---|---|---|---|---|---|---|---|---|---|
| **D** Detection (CAP-01..11) | P | P | P | P | G | G (SEN) | G | G (SEN) | G | G (SEN) |
| **S** State estimation (CAP-12..18) | P | P | P | P / G | G | G (SEN) | G | G (SEN) | G | G |
| **T** Tracking (CAP-19..23) | P | P (risk) | P | G | G | G | G | G | G | G |
| **R** Robustness (CAP-24..27) | P | P | P | P / G | G | G | G | G (SEN) | G | G |
| **M** Temporal (CAP-28..30) | P | U | G | U / G | G | G | G | G | G | G |
| **F** Safety (CAP-31..34) | U | U | U | U | G | G | G | G | G | G |
| **G** Offline GT (CAP-35..39) | P | n/a | P | n/a | G | n/a | G | n/a | G | n/a |

**Reading in one paragraph (inference).**
- **GT** is a plausible label source for **L2 and most of L2+**, provided the pending checks come back clean. It is **not yet credible for L3**, for three reasons:
  - range (192 m forward, 96 m rear vs the 200-250 m / 100-150 m plus 1.2× margin that L3 needs);
  - no use of its offline freedom (CAP-39);
  - no quantified label tolerances, label rate or per-condition QA.
- **1v5r** fits **L2** inside the FC1 sector. It is **partially** fit for L2+, where the 248.4° radar-only sector carries lane-change objects with coarse lateral accuracy and no counter-evidence. It is **not** fit for L3 or above with this sensor set.
- The **2 Hz vs 15 Hz** mismatch is the largest **unknown** for every 1v5r temporal and FP-related cell.

---

## 2. Matrix per capability group

Columns: status and limiting factor per setup; driving scenarios; confidence and the measurement that settles it; the GT margin from `01` §3.

### 2.1 D: Detection (CAP-01..11)

| Level | GT status · limit | 1v5r status · limit | Driving scenarios | Confidence · [meas] | Required of GT labels (margin) |
|---|---|---|---|---|---|
| **L2** | **P** · DAT, MOD. Core classes and 360° coverage are present. Four known holes: (1) evidenced static-ghost FP mode at gantries/bridges in the autolabels (2,354 sequences, median lidar shell points 2.6, SC-04 §3); (2) training labels capped at 250 per frame, surplus trained as background (SC09-C1); (3) boxes straddling the BEV edge dropped (SC12-C2); (4) lidar near-field blind zone ~4.3 m (SC10-C4) | **P** · SEN, MOD. FC1 + front radar fit classic L2. Weak points: stationary-vehicle dilemma (H5-2 phantom vs H5-3 late end-of-jam), Doppler-blind crossing traffic (late birth, SC-02), radar ghosts with no camera veto (fixed sum, F-12), VRU at night in FOV | SC-04, SC-05, SC-02, SC-11, SC-12 | M · [meas] confident in-lane FP rate on ghost-list sequences; first-detection range of stopped cars (SC-05 §7); frames with > 250 labelled boxes | crit-zone recall ≥ 0.995 audited; forward range ≥ 1.2× online (≥ 180-240 m for ACC at 150-200 m; GT has 192 m); GT FPs in the ego corridor well below the online budget |
| **L2+** | **P** · DAT, MOD. 360° from 4 TV + FC1 + lidar. Rear 96 m < 1.2 × 100 m; cut-in and overtaking objects truncated at TV borders (F-10, F-11) | **P** · SEN. Rear/side approaching vehicles are seen by corner radars with good radial velocity, but class, extent and lateral position are radar-only on 248.4°; side VRUs very weak; rear range 96 m | SC-10, SC-12, SC-11, SC-13 | M · [meas] recall per sector (`fc1` vs `radar-only`, `R1/:369-375`) and per range bin | rear range ≥ 120 m; 360° complete with ignore regions for unobservable areas |
| **L3** | **G** · MOD (config), DAT. 192 m / 96 m below 240-300 m / 120-180 m with margin (SC12-C3); no generic-obstacle class (CAP-03, required in lane); objects above z = 5 m have no lidar (SC14-C1); sparse single-sweep lidar at 150-192 m | **G** · **SEN** (no second modality on 248.4°), MOD. No generic obstacles; stationary objects at ≥ 200 m from radar + stride-32 camera (sub-cell); gantry phantoms (radar z normalised over ±15 m, F-97) | SC-12, SC-05, SC-14, SC-04, SC-13 | H (range, label set by construction); M for the rest | generic "obstacle" boxes or occupancy; z range covering bridges and grades; completeness ≥ 99.5% in crit zones and adjacent lanes up to the ODD range |
| **L4** | **G** · MOD, DAT. No open-set or fine classes (parents only, `GT/model.py:300`), 250-label cap and 256 decode in crowds/parking lots, near-field blind zone, no ego crop (SC10-C1) | **G** · **SEN**. No side/rear camera, VRU radar-only outside ±55.8°, near field 0-2 m radar-only | SC-09, SC-11, SC-10, SC-13 | H | all classes incl. unknown obstacles, one box per person in crowds, uncapped, near field complete |
| **L5** | **G** · open-ended | **G** · SEN | all | H | open taxonomy |

### 2.2 S: State estimation (CAP-12..18)

| Level | GT status · limit | 1v5r status · limit | Driving scenarios | Confidence · [meas] | Required of GT labels (margin) |
|---|---|---|---|---|---|
| **L2** | **P** · MOD, DAT. Lidar position near/mid range is likely good. Velocity is regressed per frame, with no temporal differencing and no smoothing. Size is regressed per frame (SC13-C2). Large vehicles are ~1.1 m too long (prior-owner note, not verified) | **P** · SEN. Longitudinal position and radial velocity are strong (radar). Lateral position is good inside FC1 only. Velocity at 15 Hz has not been measured (`02` §2.3: underestimate or 2.4× noisier) | SC-02, SC-03, SC-13 | M · [meas] velocity error at 15 Hz split radial/tangential, radar-supported vs camera-only (`02` E5) | position ±0.15-0.2 m, velocity ±0.2 m/s (`01` CAP-35, L2 consumer) |
| **L2+** | **P** · DAT. Fast objects carry a lidar scan-time bias of up to ±v·T/2 along the velocity: ±1.5 m at 30 m/s (SC02-C2), which is 10× the tolerance. Yaw may flip by 180° and is stale during ego turns (FM-T10) | **P / G** · SEN. Cut-ins start in the radar-only sector. Tangential velocity is Doppler-blind (89% invisible for a broadside crossing car, SC-02 §2.2). Lateral error is 0.87 m at 50 m per degree of radar angle error | SC-02, SC-10, SC-01 | M · [meas] along-velocity centre bias vs speed and azimuth (SC-02 §7) | ±0.1-0.15 m; no speed- or azimuth-dependent bias |
| **L3** | **G** · MOD, DAT. CAP-35 asks for ±0.05-0.1 m near, ≤ 0.5% R far, yaw ±1-2°, constant size per track. None of this is quantified or enforced. No covariance output (CAP-17 is expected at L3). Acceleration/yaw-rate label provenance is unknown (SC03-C2) | **G** · **SEN**. Lane assignment at 150 m needs σ_θ ≲ 0.1°; radar gives 0.35-3.5 m at 200 m. No covariance. Subclass logits outside FC1 are a prior | SC-12, SC-03, SC-13, SC-14 | H | ±0.05-0.1 m near; velocity ±0.05-0.1 m/s from smoothed trajectories; acceleration ±0.1-0.2 m/s², yaw rate ±1 °/s |
| **L4** | **G** · MOD. No uncertainty output; boxes have yaw only (no pitch on ramps, no articulation); attributes limited to 9 light probabilities | **G** · SEN, MOD | SC-13, SC-14, SC-01 | H | ±0.05 m near, ±1°, per-label uncertainty |
| **L5** | **G** | **G** | all | H | as L4 |

### 2.3 T: Tracking (CAP-19..23)

| Level | GT status · limit | 1v5r status · limit | Driving scenarios | Confidence · [meas] | Required of GT labels (margin) |
|---|---|---|---|---|---|
| **L2** | **P** · MOD. Causal single pass, death after 2.33 s at 2.14 Hz, enough for ACC targets. Two holes: eviction from the top-256 kills active tracks in dense scenes (F-32), and the one-frame-memory, no-offline-association design is not used to its potential | **P** (risk) · TRN, MOD. At 15 Hz, death comes after **0.33 s** (OC-C4). Births need only one frame ≥ 0.35 (SC10-C2). Up to 64 one-frame IDs per frame (F-61). The ACC target may still be stable because lead vehicles score high | SC-08, SC-09, SC-10 | M · [meas] IDSW/h and fragmentation at 15 Hz vs 2 Hz (`02` §5) | ID stable for ACC targets |
| **L2+** | **P** · MOD. ID switches on reacquisition after coasting (~2.5 m ownership radius, DD08-C3) | **G** · TRN, MOD. Occlusions > 0.33 s fragment tracks. ID switches at the FC1 border transition (SC-10). F-64 trains side/rear tracks to die when radar drops | SC-08, SC-10, SC-07 | M · [meas] ID kept per occlusion-gap bucket (SC-08 §7) | ~0 IDSW on confirmed tracks over all highway objects |
| **L3** | **G** · MOD, DAT. The ~0 IDSW target needs offline association (OPP-05). Capacity: decode 256 vs ~330 objects in a 2 x 4 lane jam (SC-09 §1). Label cap 250 (SC09-C1) | **G** · MOD. Memory of 192 < 200-330 objects in a jam. Coasting 2-3 s needed vs 0.33 s. No ID resurrection (SC08-C1) | SC-09, SC-08, SC-03 | H (capacity by construction) | gaps interpolated and flagged; one ID per physical object per sequence |
| **L4** | **G** · MOD. Crowds and parking lots need 275-1000 objects | **G** · MOD, SEN | SC-09, SC-11 | H | uncapped; class stable along tracks |
| **L5** | **G** | **G** | all | H | as L4 |

### 2.4 R: Robustness (CAP-24..27)

| Level | GT status · limit | 1v5r status · limit | Driving scenarios | Confidence · [meas] | Required of GT labels (margin) |
|---|---|---|---|---|---|
| **L2** | **P** · DAT, EVL. Lidar is robust at night. Spray, blooming and static-ghost modes are known (SC-04, SC-06). GT quality has never been reported per condition: `offline_ground_truth.yml` has no condition strata (SC06-C2) | **P** · TRN, MOD. Radar is weather-robust. FC1 degrades at night and in glare, and its degradation is never trained (SC07-C1, SC06-C3). The aggregation is a fixed sum, so the camera cannot veto radar ghosts | SC-04, SC-06, SC-07 | M · [meas] confident-FP rate per condition at a fixed dry-day threshold (SC-06 §7) | GT quality measured per condition; ghosts absent (lidar independent of radar multipath) |
| **L2+** | **P** · as L2 | **P / G** · SEN, MOD. In the radar-only sector a ghost has no possible counter-evidence (H4-3). Mirror ghosts behind guardrails can block lane changes | SC-04, SC-07, SC-14 | M · [meas] FP rate `radar-only` vs `fc1` sector at equal range | as L2 |
| **L3** | **G** · MOD, DAT. Degraded input frames are not flagged (CAP-25), there is no OOD signal (CAP-26), and lidar-dropout training pushes camera-only guessing (H7-6) | **G** · MOD, SEN. Self-diagnosis is required for a ≥ 10 s take-over (R157), but there is no health or coverage output (SC07-C3). The radar-dropout path is broken (F-56, F-62, F-64, F-65). A real outage is not equal to the trained outage (SC07-C2). Per-sector redundancy is missing | SC-07, SC-06, SC-04 | M · [meas] injection matrix SC-07 §7 | degraded frames flagged or excluded; per-condition audit |
| **L4** | **G** · MOD | **G** · SEN, MOD | SC-06, SC-07 | H | OOD regions marked for review |
| **L5** | **G** | **G** | all | H | - |

### 2.5 M: Temporal (CAP-28..30)

| Level | GT status · limit | 1v5r status · limit | Driving scenarios | Confidence · [meas] | Required of GT labels (margin) |
|---|---|---|---|---|---|
| **L2** | **P** · DAT, MOD. Ego motion is propagated with the full SE(3) pose, which is correct (SC-01 §3.2). The loader drops the lidar per-point time, so there is no deskew and no target-motion compensation (SC-02). Labels are at ~2.14 Hz while the online model runs at ~15 Hz | **U** · TRN, EVL. No latency budget is written down (DC-R-09). Δt is not a network input (OC-C1). The tracker counts frames (OC-C4). No KPI is measured at the deployment rate (OC-C3) | SC-01, SC-02, `02` | L · [meas] `02` E0 (Δt histogram), E1 (FP/h at 15/7.5/2 Hz) | label rate ≥ online rate, or interpolable to every online frame; exact timestamps |
| **L2+** | **G** · DAT. A 2.14 Hz GT cannot validate 15 Hz velocity, ID or birth-latency KPIs without offline interpolation (CAP-29 GT column) | **U / G** · TRN. Untrained recurrence depth: a track older than 0.6 s is already past the 9 steps seen in training (OC-C7). The correlated evidence is over-counted (OC-C8) | `02`, SC-08, SC-02 | M (mechanism), L (size) · [meas] `02` E1, E2 | as L2 |
| **L3** | **G** · DAT, MOD. Per-point deskew ≤ 1 ms is required; the time is discarded today | **G** · TRN, MOD. Frame drops and jitter are untrained; Δt is never sanity-checked (OC-C5); odometry Δt vs image time (OC-C6); radar evidence ≥ 80 ms old with no target-motion compensation (SC02-C3) | SC-02, SC-01, SC-07 | M | deskew per point (ego + target), time alignment ≤ 1 ms |
| **L4** | **G** | **G** | as L3 | H | as L3 |
| **L5** | **G** | **G** | as L3 | H | as L3 |

### 2.6 F: Safety (CAP-31..34)

| Level | GT status · limit | 1v5r status · limit | Driving scenarios | Confidence · [meas] | Required of GT labels (margin) |
|---|---|---|---|---|---|
| **L2** | **U** · EVL. Calibration has never been measured. There is no FP/h or per-track FP KPI, and no criticality zones (CAP-33). The ghost list shows a confident static-FP mode existed in the autolabels | **U** · EVL, TRN. FP/h has never been measured, and every OC-FP mechanism scales with rate (×7.5 events per hour, `02` §2.7). Sector metrics exist (`R1/:369-375`) | SC-04, SC-05, `02` | L · [meas] FP/h of confident tracks in the ego corridor at 15 Hz; ECE per rate | GT FP rate well below the online target, per track; confidence-filtered labels at precision ≥ 98-99% |
| **L2+** | **U** · EVL | **U** · EVL | SC-04, SC-10 | L | as L2 + adjacent lanes |
| **L3** | **G** · EVL. No audited crit-zone recall, no per-scenario reproducible evidence (CAP-34, CAP-38) | **G** · MOD, EVL. No calibrated existence, no self-monitoring, no DSSAD-type evidence path | all | M | crit-zone recall ≥ 0.995-0.999 audited per zone; versioned per-scenario KPIs |
| **L4** | **G** | **G** | all | H | as L3, 360° |
| **L5** | **G** | **G** | all | H | as L4 |

### 2.7 G: Offline GT (CAP-35..39), GT only

1v5r is the **consumer**. It inherits every gap in this group as label noise: the 250-box cap, ghost labels, the 2.14 Hz label rate and the along-velocity bias.

| Level of the online consumer | GT status · limit | Driving scenarios | Confidence · [meas] | Target for GT |
|---|---|---|---|---|
| **L2** | **P** · EVL, DAT. Tolerances are not quantified (CAP-35). Detection metric, tracking metric and evil use different matching distances (F-54). Auto-labels are filtered only by a static ghost list that is applied at eval too (F-26, SC04-C1) | SC-04, SC-12 | M · [meas] label acceptance vs `alliance_manual_labels` per range bin and class | position ±0.15-0.2 m; completeness ≥ 98-99% in crit zones |
| **L2+** | **P** · as L2; per-frame sizes and yaw (no size locking, CAP-37) | SC-13, SC-01 | M · [meas] size std per track, yaw-flip count | ±0.1-0.15 m; ≥ 99% complete |
| **L3** | **G** · MOD. CAP-39 is unused: causal pass, one memory frame (F-20), single sweep, no future frames, no smoothing. This is the largest unused offline advantage. No per-label provenance or confidence (CAP-38) | SC-03, SC-05, SC-08, SC-12 | H (by construction) | ±0.05-0.1 m near, ≤ 0.5% R far, yaw ±1-2°; non-causal refinement expected (Offboard 3D, CVPR 2021; DetZero, ICCV 2023) |
| **L4** | **G** | SC-09, SC-11 | H | ±0.05 m near; 99.5-99.9% complete over 360° |
| **L5** | **G** | all | H | as L4 |

---

## 3. Capability-level highlights

Where a group verdict hides a clear individual result (inference).

| Capability | GT | 1v5r | Why |
|---|---|---|---|
| CAP-01 core classes, CAP-12 near/mid position | **M** (L2/L2+) | **M** inside FC1 (L2) | lidar geometry (GT); radar range + camera bearing inside ±55.8° (1v5r) |
| CAP-15 radial velocity | P (per-frame, no differencing) | **M** (L2) | radar Doppler is rate-independent and precise for lead and approaching vehicles (SC-02 §2.2) |
| CAP-06 rear approaching vehicle presence | P (96 m) | **P**: presence and radial speed good, lateral/class poor | corner radars along the line of sight are radar's best case (SC-02 §2.2) |
| Ego-rotation geometry (CAP-30 part) | **M** | **M** | full SE(3) relative pose applied to positions and velocities (`SD/fusion_head.py:1555-1563`; SC-01 §3.2) |
| CAP-03 generic obstacles | **G** (MOD) | **G** (MOD + SEN) | label set has 4 parents only; radar sees metal debris poorly, mono camera has no depth for unknown shapes |
| CAP-17 covariance, CAP-26 OOD, CAP-34 self-monitoring | **G** (MOD) | **G** (MOD) | no output exists in `SD/fusion_head.py:465-486` |
| CAP-05 / CAP-06 for L3 | **G** (config) | **G** (config + SEN) | BEV x ∈ [-96, 192] m, shared by both setups, so GT is not ≥ 1.2× any online range (SC12-C3) |
| CAP-23 capacity | P (256) | G (192, F-61) | SC-09 capacity table |
| CAP-29 rate independence | P | **U (largest unknown)** | `02` §2-3 |

**Physically impossible with the 1v5r sensor set** (no model change can fix these; inference):
- **Redundant two-modality coverage** outside ±55.8°. The 248.4° radar-only sector has a single modality, so there is no cross-check against ghosts.
- **Image-based classification** and **lights** (CAP-18) on that sector.
- **Lateral accuracy for lane assignment beyond ~100-120 m.** Radar gives R·σ_θ ≈ 0.87 m at 50 m and 3.5 m at 200 m for 1°.
- **VRU detection side and rear** at L4 levels (low RCS).
- **Near field 0-2 m** without a camera.
- **Elevation separation** of overhead structures outside FC1.

These rule out a credible **L3** claim (the system monitors the environment, R157 lateral detection across adjacent lanes) and anything **L4/L5**. They are compatible with **L2** and with a supervised **L2+** whose lane-change logic tolerates radar-only side/rear objects.

---

## 4. False-positive-critical capabilities (owner priority)

The owner's concern is **confident** FPs: score ≥ 0.35 (track birth, `TC/:421`) or above evil's F1-optimal threshold. These drive phantom braking (L2), take-overs and blocked lane changes (L3), and harsh braking (L4).

| Capability | FP mechanism (code / data) | GT status | 1v5r status | Driving scenarios | Evidence strength | Measurement needed | Top fix (`04`) |
|---|---|---|---|---|---|---|---|
| **CAP-27** clutter and ghosts | GT: static PassengerCar/Truck ghosts at gantries in the autolabels, with nearly no lidar support; spray and blooming. 1v5r: radar heatmap peak → radar query → fixed sum; no camera veto in FC1; no counter-evidence outside it (H4-2, H4-3); no SNR or LoS (F-60) | **P** (evidenced mode) | **P** front / **G** radar-only sector | SC-04, SC-14, SC-06 | **data** (ghost list, 2,354 sequences) for GT; mechanism for 1v5r | confident in-lane FP rate on ghost-list sequences; FP by sector; FP vs number of valid cameras | OPP-20, OPP-08, OPP-14, SCN-06, OPP-31 |
| **CAP-09** stationary objects | `v_r_og ≈ 0` for both a stopped car and a bridge; the static ghost cleanup may teach "static radar-only peak = background" (H5-3); 8-bit Doppler (SC05-C1) | **P** | **P** (L2) / **G** (L3) | SC-05, SC-04 | mechanism; trade-off unmeasured | in-lane stationary recall and first-detection range vs confident static FP rate | OPP-20 (ignore, not negative), SCN-23, OPP-14, SCN-06, SCN-07 |
| **CAP-11** overhead structures | GT: bridge undersides at 4.5-5 m are pooled with objects in one z layer (SC14-C3). 1v5r: radar z normalised over ±15 m (F-97), elevation quality not loaded | **P** | **G** | SC-14, SC-04 | mechanism | FP/km under gantries and bridges | OPP-31 (z), SCN-17, OPP-25 |
| **CAP-21** birth confirmation | one frame ≥ 0.35 creates a track (SC10-C2); births per hour scale with rate (OC-FP5) | P | **G** at 15 Hz | SC-10, SC-04, `02` | certain in count, size unknown | spurious births/h at 15 Hz | SCN-13 (M-of-N / time window) |
| **CAP-20 / CAP-22** coasting ghosts, deletion | coast band [0.25, 0.35) unbounded in time; content re-confirms itself (OC-FP2); runaway coasting drift ×7.5 per second (OC-FP3); the tracker never kills a box ≥ 0.35 | P | **G** | SC-08, SC-04, `02` | mechanism | FP-track lifetime p95; score-vs-age of FP tracks | SCN-13, OPP-18 (age, Δt input), OPP-26 |
| **CAP-29** rate independence | correlated evidence over-counted: radar overlap 83-89% at 15 Hz vs 4-17% at 2 Hz (OC-FP1); recurrence depth beyond training (OC-FP2); calibration shift (OC-FP6) | P | **U (high risk)** | `02`, SC-04, SC-08 | derivation | `02` E1 (FP/h per rate), E2 (interleaved 2 Hz streams), E3 (radar window) | SCN-14, OPP-33, OPP-18, SCN-15 |
| **CAP-31** calibrated confidence | focal sigmoid score never calibrated; F-10/F-63 constant embeddings; F-56/F-62 dropout artefacts; thresholds fitted at 2 Hz | U | U | SC-06, SC-07, `02` | none measured | ECE per class, range, condition, rate | OPP-15, SCN-15 (per-rate calibration) |
| **CAP-32** FP/h | no FP/h KPI anywhere; per-frame metrics at 2 Hz cannot capture per-hour rates | U | U | all | none | FP/h of confident tracks in the ego corridor | SCN-08, SCN-14 |
| **CAP-07** FOV-border FPs | out-of-view camera adds `ReLU6(calib_embed)` (F-10): in 1v5r on 248.4° of azimuth, "cannot see" is confounded with "sees nothing" | P | **G** | SC-10, SC-04, SC-07 | mechanism confirmed | FP rate vs number of cameras seeing the box | OPP-08 |
| **CAP-25** degraded-sensor FPs | blocked FC1 is untrained (H7-1); real radar outage ≠ trained zeroed features (SC07-C2); frozen frame plus memory keeps ghosts alive (H7-10) | P | **G** | SC-07, SC-06 | mechanism | injection matrix (SC-07 §7) | OPP-28, OPP-33, SCN-09 |
| **CAP-30** sync / latency | radar ≥ 80 ms old, not target-compensated: 1.2-2.4 m offset at 15-30 m/s, giving doubled or elongated boxes (SC02-C3) | n/a (no radar) | **P** | SC-02, SC-07 | mechanism | radar R8 slope; duplicate rate vs speed | SCN-03 |
| GT → online label FPs | every GT FP in the corridor becomes a training positive and a false "online FN" in validation (`01` CAP-32 GT column); the ghost filter is label-side only and covers listed sequences only (SC04-C1) | **P** | inherits | SC-04, SC-05 | data | ghost-list coverage of eval splits; GT FP per track | OPP-20, OPP-03, OPP-05 |

---

## 5. Per-scenario summary

Status is the scenario's overall verdict at the **most demanding level it matters for** (stated per row). Top risk and top fix per setup.

| SC | Levels driven | GT status | 1v5r status | Top risk | Top fix |
|---|---|---|---|---|---|
| **SC-01** fast ego rotation | L2 urban, L4 | **P**: geometry exact; lidar deskew unknown; stale yaw content | **P**: radar-only yaw outside FC1; stale-yaw prior at 2 Hz training | GT: label yaw/position bias up to ±2.6 m at 50 m (60 °/s) if lidar not deskewed upstream. 1v5r: yaw/ID errors in turns | Measure first (SCN-01). GT: OPP-10 deskew, OPP-05 smoothing. 1v5r: OPP-18 MLN with Δψ/Δt, SCN-02 explicit yaw |
| **SC-02** cross traffic, high relative speed | L2 crossing, L3 lane change, L4 | **P / G** (L3): ±1.5 m along-velocity bias at 30 m/s in labels; seam doubling | **P**: radial strong; broadside Doppler-blind; ≥ 80 ms radar lag | GT: biased labels reproduced by autolabel loop (SC02-C2). 1v5r: late birth and lateral velocity of crossing cars | GT: OPP-01 (per-point time) + SCN-04 (target-motion refit). 1v5r: OPP-31 LoS/sensor-id, SCN-03 time-aligned radar, SCN-06 Doppler-aware queries |
| **SC-03** target turning/accelerating | L2 CCRb, L2+ cut-in, L4 | **P**: CV propagation; acceleration/yaw-rate labels of unknown provenance | **P** | ID switch after coasting through a manoeuvre (2.5-4 m after 1 s); CAP-16 not measurable | GT: OPP-05 RTS-derived kinematics. Both: OPP-18 CTRA, OPP-06 (F-49) |
| **SC-04** clutter and ghosts | L2 phantom braking, L3 | **P**: confident static ghost mode evidenced in autolabels | **P** front / **G** radar-only sector | Confident in-lane static FP at gantries (both); radar-only ghosts without counter-evidence | GT: OPP-20 lidar-support acceptance, SCN-23 bidirectional confirmation. 1v5r: OPP-08, OPP-14 gating, SCN-06, SCN-13 |
| **SC-05** stationary/stopped objects | L2 CCRs, L3 end of jam | **P** | **P** (L2) / **G** (L3) | Phantom stopped car vs late detection of a real queue (H5-3, CCRs-type crash) | GT: future context (OPP-05, SCN-23), OPP-20 as ignore. 1v5r: OPP-14 camera gating, SCN-06 static/moving split, SCN-07 |
| **SC-06** adverse conditions | L3 ODD exit, L4 | **U**: never reported per condition | **P / U**: radar robust, FC1 untrained for degradation | Adverse-weather autolabel noise; scores stay high as evidence degrades; dry baseline subset probably empty (SC06-C1) | SCN-08 strata; OPP-33 augmentation; OPP-14 per-sensor reliability |
| **SC-07** sensor degradation | L3 take-over, L4 | **P** | **G** (L3) | Blocked FC1 untrained; radar loss kills side/rear tracks; no "unknown" sector signal | OPP-28 (incl. input-level dropout), OPP-33 camera degradation, SCN-09 coverage/health output |
| **SC-08** occlusion/reappearance | L2+, L3, L4 | **P**: 2.33 s death, no re-ID | **G** at 15 Hz: 0.33 s death | Fragmentation and coasting ghosts | SCN-13 tracker in seconds, OPP-04; GT OPP-05 |
| **SC-09** dense traffic capacity | L3 jam, L4 | **P / G**: decode 256, label cap 250 | **G**: memory 192, F-61 | Arbitrary objects dropped (incl. ego lane); training suppresses real objects | SCN-10 label cap, OPP-27, OPP-04, SCN-11 zone priority; GT SCN-12 tiling |
| **SC-10** near field and cut-ins | L2/L3 cut-in, L4 | **P**: lidar blind ~4.3 m, no ego crop, F-11 | **P / G**: radar-only near field, ID switch at FC1 border | Late or missed cut-in birth; border FPs | OPP-08, SCN-13 (confirmation), OPP-27; GT SCN-19 |
| **SC-11** VRUs | L2 AEB-VRU, L4 | **P**: small objects, 250 cap in crowds | **P** in FC1 / **G** outside | Side/rear VRU missed; night recall | SCN-10, OPP-11, OPP-08; 1v5r OPP-30 (stride 16); sensor limit outside FC1 |
| **SC-12** long range | L3 (200-250 m) | **G** (L3): 192 / 96 m | **G** (L3): lane assignment > 120 m, stride 32 | No GT and no detections beyond 192 m; metric bins hide the edge (SC12-C1) | GT: SCN-16 range extension, OPP-10 multi-sweep, OPP-19. 1v5r: OPP-30, SCN-06 far-range queries |
| **SC-13** large/articulated vehicles | L3 gap estimation, L4 | **P**: length grows with object length; size jitter; +1.1 m prior note | **P**: duplicates along trucks in radar-only sector | Length errors fail the 0.5 m centre match; tractor/trailer convention unknown | GT: OPP-05 rigid size per track, OPP-14 multi-point, SCN-18. 1v5r: SCN-06 NMS per class |
| **SC-14** elevation | L2/L3 bridges, L4 garages | **P**: z window ±5 m, overpasses camera-only | **G** at gantries/bridges | Phantom objects under gantries (1v5r); far objects on grades cut (GT) | GT: SCN-17 z range, OPP-25. 1v5r: OPP-31 (z, elevation quality), OPP-14 |

---

## 6. Conclusions blocked by pending runtime checks

Each check takes minutes to hours on the model machine and needs no retraining. Until they are done, the cells below are provisional.

| Check | State today | If the result is unexpected | Blocked cells and scenarios | How |
|---|---|---|---|---|
| **F-58** lidar `delta_t` NaN | **Likely benign**: NaN cast into an unsigned-integer intensity array becomes a platform-dependent integer, typically 0, so real points stay valid (`11_findings.md` F-58 counter-evidence). Residual risks: a non-zero cast value gives a garbage feature; float-intensity datasets get real NaN | **CONFIRMED** → the GT lidar input is empty, and GT is camera-only: D/S/R GT cells drop to G where lidar carries them (far range, stationary, near field, z). **ANOMALOUS** (finite garbage) → lidar features corrupted; F-93 normalisation matters | GT columns of §2.1, §2.2, §2.4; SC-04 H4-1 attribution (low lidar support could be F-58 instead of physics); SC-05, SC-10, SC-12, SC-13, SC-14 | `python -B -m gtdebug_capture.check_lidar_nan --data_root <copy> --frames 5` (exit code and value distribution) |
| **F-94** camera init | Open: init is `None` unless an AzureML env var is set; TV init is ReLU6 vs ReLU in GT | Cameras trained from scratch → far-range (> 120 m), VRU, overpass, night and reflection cells of GT are weaker than assumed, and OPP-12's baseline is unfair | GT §2.1 (L2+/L3 far), SC-11, SC-12, SC-14, SC-06, SC-04 (camera counter-evidence) | print `weight_init_*` in the job environment or the composed config |
| **Frame-rate histogram** (E0, DD06-C1) | Training Δt ≈ 0.467 s from static evidence; 1v5r deployment 15 Hz from the owner; a legacy dataset name says 0.25 Hz | Δt ≈ 4 s → the temporal model is nearly useless in training. Deployment ≠ 15 Hz → the OC-FP magnitudes change. Frequent hidden gaps → Δt doubling (OC-C5) | **all of §2.5 (M)**, 1v5r §2.3 (T), §4 rows CAP-21/22/29/31; SC-01 stale-yaw numbers, SC-02 15 m/step, SC-03, SC-08 death times | histogram of `relative_ego_pose_timestamps_s` over ~200 batches for train, eval, QNN calibration and the sequence runner (`02` §1.4) |
| **250-box label cap frequency** (SC09-C1) | Mechanism confirmed in code; frequency unknown | Frequent → dense-scene recall is suppressed by training, not only by capacity; CAP-36 completeness for L3/L4 is lower | §2.1 L3/L4, §2.3 L3/L4, §2.7; SC-09, SC-11 | count frames with > 250 labelled in-range boxes in the raw annotations |

**Secondary checks** (each settles one row):
- **F-32 eviction share** and **F-01 top-256 saturation**: the capacity side of T, SC-09.
- **Ghost-list coverage of eval splits** (SC04-C1) and the `gt_filter` `boxes_removed` counter (SC04-C2): whether GT FP numbers on gantries are even scored correctly.
- **evil subset frame counts** (SC06-C1): whether any dry-vs-rain number is valid.
- **QNN precision of the radar voxel input** (SC05-C1).
- **Radar static-Doppler residual during turns** (SC-01 §2.5, R2).
- **Whether the lidar is deskewed upstream** (SC-01 §2.3, SC-02 §2.1).
- **The 1v5r camera init.**

None of these changes the **sensor-limited** verdicts (L3+ for 1v5r). They change the GT columns and the size of the 1v5r FP risk.

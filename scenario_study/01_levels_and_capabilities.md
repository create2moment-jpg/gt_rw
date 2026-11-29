# 01 Automation levels and the capability catalogue (CAP-xx)

Part of the scenario study (`README.md`). This file defines the vocabulary that the scenario files (`scenarios/SC-xx_*.md`), the expectation matrix (`03_expectation_matrix.md`) and the improvement plan (`04_improvement_plan.md`) refer to:

1. **Section 1:** SAE J3016 levels L2 to L5 and the ODD concept. For each level: what object detection and tracking must deliver, who the fallback is, and the typical ODDs and standards.
2. **Section 2:** the capability catalogue **CAP-01 to CAP-39** of a state-of-the-art detection and tracking stack, in 7 groups.
3. **Section 3:** expectations per level as **typical KPI targets**, plus a column "required of GT labels".
4. **Section 4:** a first qualitative mapping of every capability to our two setups (GT offline, 1v5r online), with code references.

Status: analysis only, written 2026-11-29. Code facts come from read-only static reading of the reference project and from the existing docs (`../docs/ground_truth/`, `../docs/design_study/1v5r/README.md`, `../docs/sensors/`). Nothing was executed or measured.

> **Evidence levels used below**
> - **(code)**: verified in the reference code; a `path:line` is given.
> - **(doc)**: taken from an existing workspace document, linked.
> - **(typical)**: a typical industry or literature target. **It is not our requirement**, and it is not a regulatory value unless a regulation is named. Numbers are orders of magnitude for orientation. Real programme requirements come from the hazard analysis (ISO 26262 HARA), SOTIF analysis (ISO 21448) and the function specification.
> - **(inference)**: reasoning that the code or a standard does not state directly.

## Path aliases

Same aliases as `../docs/ground_truth/09_code_navigation.md` and `../docs/design_study/1v5r/README.md`.

| Alias | Path in the reference project |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `V5/` | `MM/configs/model/sparse_detection_temporal_1v5r/` (`S1/` in the design study = `V5/model.py`) |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `RFT/` | `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py` |
| `XT/` | `xtorch/src/xtorch/` |
| `XC/` | `xtorch_common/src/xtorch_common/` |

---

## 1. Automation levels and ODD

### 1.1 Reference documents

| Document | Version / year | Relevance for perception |
|---|---|---|
| SAE J3016, *Taxonomy and Definitions for Terms Related to Driving Automation Systems for On-Road Motor Vehicles* | J3016_202104 (April 2021; jointly with ISO/SAE PAS 22736:2021) | Defines levels 0-5, DDT, OEDR (object and event detection and response), DDT fallback, ODD, minimal risk condition (MRC) |
| ISO 26262, *Road vehicles: Functional safety* | 2nd edition, 2018 | ASIL decomposition, hardware/software fault handling. It covers faults, not the performance limits of perception |
| ISO 21448, *Road vehicles: Safety of the intended functionality* (SOTIF) | 2022 (ISO/PAS 21448:2019 before) | Performance insufficiencies and triggering conditions (weather, clutter, unusual objects). Known/unknown, safe/unsafe scenario areas. This is the main frame for this study |
| ISO/PAS 8800, *Road vehicles: Safety and artificial intelligence* | 2024 | Data, training and validation requirements for ML components, including dataset (label) quality |
| ISO 34502, *Scenario-based safety evaluation framework for ADS* | 2022 | Scenario-based testing, critical scenario derivation |
| ISO 34503, *ODD taxonomy* / BSI PAS 1883 | 2023 / 2020 | Hierarchical ODD description (scenery, environment, dynamic elements) |
| UL 4600, *Standard for Evaluation of Autonomous Products* | 3rd edition, 2023 | Safety case for driverless operation, including perception and ML |
| UN Regulation No. 79 (steering, ACSF categories) | 2018 onward | L2 lane keeping and lane change assistance |
| UN Regulation No. 152 (AEBS for M1/N1) | 2020 onward | Car-to-car and car-to-pedestrian AEB, plus cyclist in later amendments |
| UN Regulation No. 171 (DCAS, Driver Control Assistance Systems) | 2024 (amendments 2025 for system-initiated manoeuvres) | L2 assistance with driver monitoring; legal basis for L2+ in UNECE markets (inference: hands-off is subject to amendments and regional approval) |
| UN Regulation No. 157 (ALKS) | 2021 (original series: ≤ 60 km/h, own lane); 01 series 2022, in force 2023 (≤ 130 km/h, lane change) | First L3 type approval. Specifies OEDR duties, minimum detection range, MRM, DSSAD |
| Euro NCAP Assessment Protocols: AEB Car-to-Car, AEB VRU (pedestrian, cyclist, PTW), LSS (lane support), SAS (speed assist); Assisted Driving grading | 2023 versions; restructured 2026 protocols (inference on exact naming) | De-facto L2 KPIs: scenarios CCRs/CCRm/CCRb (rear), CCFtap (turn across path), CCCscp (crossing), CPFA/CPNA/CPLA/CPRA/CPTA (pedestrian), CBNA/CBFA/CBLA/CBDA (cyclist), CMRs/CMRb (motorcycle), ELK road edge/oncoming/overtaking |
| Regulation (EU) 2022/1426 (ADS of fully automated vehicles, small series) | 2022 | L4 type approval in the EU for defined use cases (hub-to-hub, valet, shuttles) |

### 1.2 ODD

The **operational design domain** is the set of conditions under which a feature is designed to work (J3016 §3.21). It includes road types, speed range, geography, weather and illumination, traffic participants and infrastructure. For perception, the ODD fixes four things:
- the **object classes** that must be detected, including whether unknown obstacles must be handled;
- the **range and field of view** needed, from speed and manoeuvres (stopping distance, lane change);
- the **environmental triggering conditions** that SOTIF must cover (rain, night, tunnels);
- the **exit conditions**: what perception must detect about itself to leave the ODD safely (sensor blockage, degradation, out-of-ODD weather).

A smaller ODD lets the perception requirements shrink. L5 has no ODD limit, which is why its requirements are open-ended.

### 1.3 Levels and what perception must deliver

| Level | Typical features and ODD | Who monitors / who is the fallback | What detection + tracking must deliver | Typical perception sensor set (typical) |
|---|---|---|---|---|
| **L2** (hands-on ADAS) | ACC, LKA/LCA, AEB (Euro NCAP), BSD, RCTA, TJA. All roads within limits; driver supervises at all times | **Driver** monitors the environment and is the immediate fallback. The system may fail silently, but it must not intervene wrongly | Mainly the front object list (ACC target selection, AEB). Lead vehicle and cut-in, VRUs in the ego path, corner/rear objects for BSD/RCTA. **Main driver of the requirements: low false positives** (phantom braking is the top field complaint) and high recall only in AEB-critical zones | 1 front camera + 1 front radar (classic), up to 1V5R (front camera + front radar + 4 corner radars) |
| **L2+** (hands-off highway, "supervised" automated driving) | Motorway pilot with hands-off (driver monitoring, eyes on road), automated lane change, navigation-on-autopilot. ODD: mapped highways, some urban "point-to-point" in newer systems | **Driver** remains the fallback and must take over at any time. Response time is relaxed only because of DMS | 360° object list for lane change (rear approaching vehicles at high relative speed), continuous lateral tracking for lane assignment, stable IDs, velocity and heading for prediction. Higher availability than L2 | 1-3 front cameras + surround cameras + 5 radars; sometimes a front lidar |
| **L3** (conditional automation; highway chauffeur, traffic-jam pilot per **UNECE R157 ALKS**) | Motorway with physical separation, no pedestrians/cyclists expected (R157), ≤ 60 km/h (original) up to 130 km/h with lane change (01 series). Daylight/weather limits per manufacturer | **System** monitors the environment (performs the complete OEDR) while engaged. The driver is the **fallback-ready user**: transition demand with ≥ 10 s lead time; the system must run an MRM if the driver does not respond. It must handle imminent collisions itself | Complete OEDR inside the ODD: all relevant objects in the lane and the adjacent lanes, forward and rear, **including stationary objects, debris and vehicles with unusual shapes**. **Self-diagnosis** (sensor degradation, ODD exit) is needed to issue the transition demand in time. R157 sets a minimum forward detection range (≥ 46 m in the original text) and requires lateral detection across the adjacent lanes. At 130 km/h the range must cover stopping/lane-change distances (inference: ≥ 150-250 m forward, ≥ 100 m rearward). Event data via DSSAD | Redundant: front lidar + cameras + radars, redundant compute and power |
| **L4** (high automation: robotaxi, hub-to-hub truck, automated valet parking, shuttles) | Geofenced ODD: urban (robotaxi), motorway hub-to-hub (truck), parking garage (AVP, ≤ 10 km/h, ISO 23374), shuttles on fixed routes | **System** is the fallback, with no driver needed; it reaches an MRC itself. Remote assistance is possible but is not a real-time fallback | Full 360° OEDR with **no human backup**: all classes including unknown obstacles, animals, debris, emergency vehicles; rich attributes (lights, gestures, door opening); occlusion reasoning; calibrated uncertainty for planning; graceful degradation to MRC; very low FN rate in critical zones *and* low FP rate (stops and harsh braking count against availability and safety). Truck: ≥ 250-1000 m forward range at 80-90 km/h with 40 t (typical) | Multiple lidars + 10+ cameras + radars (robotaxi); long-range lidar/camera (truck) |
| **L5** (full automation) | Any road, any condition a human could drive in | **System** everywhere | All L4 capabilities **without ODD restrictions**: open-world (open-set) detection, all weather/illumination, any road geometry, unknown regions. No production system; requirements are open-ended | Not defined |

Notes:
- J3016 levels describe the **feature's role split**, not sensor quality. The same sensor set can host L2 and L3 features with different ODDs. Perception requirements step up at **L3**, where the system becomes the monitor and an unseen object is no longer covered by the driver.
- L2 is legally "driver assistance". Its perception KPIs are de facto set by consumer tests (Euro NCAP) and regulations (R152 AEBS, R79, R171). L3/L4 are set by type approval (R157, EU 2022/1426) and the safety case (ISO 26262 + ISO 21448 + UL 4600 / ISO/TS 5083 (2025, safety for ADS, inference on status)).
- For **offline GT**, the level matters through the **online consumer**: GT labels must be good enough to train and to *validate* the most demanding level the online model is meant to support (see column "required of GT" in section 3).

### 1.4 Typical ODD parameters that size perception (typical)

| ODD | Ego speed | Relevant relative speed | Forward range driver (typical) | Rear/side range driver (typical) | Classes |
|---|---|---|---|---|---|
| L2 AEB / ACC urban+rural | 0-130 km/h (ACC up to 180-210) | up to ~80 km/h (Euro NCAP CCRs up to 80 km/h AEB, 130 km/h FCW) | 150-200 m vehicles (ACC); 60-80 m pedestrians/cyclists (AEB VRU) | 70-80 m (BSD/LCA, R79 category C), 30-50 m cross traffic (RCTA) | car, truck, PTW, cyclist, pedestrian |
| L2+ / L3 highway (R157 01 series) | ≤ 130 km/h | approaching from behind +60-100 km/h, stationary end of jam ahead (Δv 130 km/h) | **≥ 200-250 m** for stationary objects in lane at 130 km/h (stopping 4 m/s² from 36 m/s ≈ 160 m plus latency; derivation) | **≥ 100-150 m** rearward for lane change (vehicle at 200 km/h vs 130 km/h closes 19 m/s) | vehicles of all kinds, motorcycles, stationary obstacles and debris; VRU rare but possible (R157 requires handling of pedestrians as an exception, inference) |
| L3 traffic-jam pilot (R157 original) | ≤ 60 km/h | low | ≥ 46 m (R157 minimum), typical 100 m | adjacent lanes, cut-ins | as above |
| L4 urban robotaxi | ≤ 50-70 km/h | crossing traffic up to 70 km/h | 100-150 m, 360° | 360°, 80-100 m | all classes, VRU groups, animals, unknown obstacles, emergency vehicles |
| L4 hub-to-hub truck | 80-90 km/h, 40 t | stationary end of jam | 300-500 m+ (long stopping distance) | 150 m rear for lane change | vehicles, debris, VRU on hard shoulder |
| L4 valet parking (AVP, ISO 23374) | ≤ 10-20 km/h | low | 20-50 m | 360°, near field 0-10 m | pedestrians incl. children, low obstacles, kerbs, pillars |

---

## 2. Capability catalogue (overview)

39 capabilities in 7 groups. Each capability is referenced from the scenario files. The KPI tables in section 3 and the setup mapping in section 4 follow the same IDs.

| Group | IDs | Capabilities |
|---|---|---|
| **D: Detection** | CAP-01 to CAP-11 | Core classes, fine-grained classes, unknown/generic obstacles, VRUs, forward long range, rear/side range, 360° coverage and near field, small/truncated/occluded objects, static vs dynamic, large/articulated vehicles, 3D/elevation |
| **S: State estimation** | CAP-12 to CAP-18 | Position, size, yaw, velocity, acceleration and yaw rate, uncertainty/covariance, semantic attributes (lights) |
| **T: Tracking** | CAP-19 to CAP-23 | ID persistence, occlusion handling, birth latency and confirmation, deletion, multi-object capacity |
| **R: Robustness** | CAP-24 to CAP-27 | Weather/illumination, sensor degradation and graceful fallback, out-of-distribution, clutter/ghost rejection |
| **M: Temporal** | CAP-28 to CAP-30 | Latency, frame-rate / Δt independence, time synchronisation and motion compensation |
| **F: Safety** | CAP-31 to CAP-34 | Calibrated confidence, FP rate per hour, FN criticality zones, perception self-monitoring and safety-case evidence |
| **G: Offline GT** | CAP-35 to CAP-39 | Label accuracy tolerances, completeness, temporal consistency along tracks, auditability, non-causal (offline) refinement |

### 2.1 Definitions

| ID | Capability | Definition (what "has the capability" means) |
|---|---|---|
| CAP-01 | Core object classes | Detects and classifies passenger cars, large vehicles (truck, bus), ridable vehicles (bicycle, motorcycle) and pedestrians |
| CAP-02 | Fine-grained / special classes | Subclasses (bus vs truck vs trailer, bicycle vs motorbike), special vehicles (emergency, construction, agricultural), animals, wheelchairs/strollers, children |
| CAP-03 | Unknown / generic obstacles | Detects objects that are in no class (lost cargo, debris, tyres, fallen trees, overturned vehicles) as generic 3D obstacles ("open-set" or class-agnostic). Includes the ability to say "something is there" without a class |
| CAP-04 | VRU detection | Pedestrians and cyclists/PTW, including crowds, partially visible people, people next to/behind vehicles, unusual poses |
| CAP-05 | Forward long-range detection | Detection and stable classification at the range the ODD needs (section 1.4) for the ego lane and the adjacent lanes |
| CAP-06 | Rear and side range | Detection of vehicles approaching from behind and from the side (lane change, overtaking, BSD/RCTA) |
| CAP-07 | 360° coverage and near field | No blind sectors around the vehicle; objects at 0-5 m distance (truncated by image borders, under the sensor's minimum range, adjacent to the ego body) |
| CAP-08 | Small, truncated and occluded objects | Detection under partial visibility (occlusion ≥ 50%), truncation at the FoV border, small objects (children, debris ≥ 15-20 cm high on motorways) |
| CAP-09 | Static vs dynamic, stopped objects | Correct motion state (moving, stopped, parked, static); detection of stationary objects in the path without confusing them with static infrastructure |
| CAP-10 | Large and articulated vehicles | Full extent of trucks, buses and trailers (often > 15 m), articulation (tractor + trailer as one or two objects), no split or duplicate boxes |
| CAP-11 | 3D and elevation | Correct z, objects on ramps, bridges, hills; no FPs from overhead structures (bridges, signs) |
| CAP-12 | Position accuracy | Centre (or closest point) accuracy, longitudinal and lateral, as a function of range |
| CAP-13 | Size / extent | Length, width, height accuracy; stable size over the track |
| CAP-14 | Heading (yaw) | Orientation accuracy, including the 180° ambiguity |
| CAP-15 | Velocity | Over-ground velocity vector accuracy (longitudinal and lateral), including for crossing traffic |
| CAP-16 | Acceleration and yaw rate | Longitudinal acceleration (braking lead vehicle) and yaw rate (turning, cut-in) |
| CAP-17 | Uncertainty / covariance | Per-object covariance (position, velocity, yaw) or per-attribute variance that is **calibrated** (NEES/NIS consistent) for downstream fusion and planning |
| CAP-18 | Semantic attributes | Vehicle lights (brake, turn indicator, hazard), emergency lights, door open, pedestrian intent cues |
| CAP-19 | ID persistence | Same ID for the same physical object across its visible life: low ID switches (IDSW), low fragmentation |
| CAP-20 | Occlusion handling | Track coasting through short occlusions, re-association after re-appearance, no ghost tracks during coasting |
| CAP-21 | Birth latency and confirmation | Time from first visibility to a confirmed track; confirmation logic that suppresses one-frame FPs |
| CAP-22 | Track deletion | Timely deletion when an object leaves or was an FP; no lingering tracks |
| CAP-23 | Multi-object capacity | Number of objects handled at the same time (dense jams, parking lots, crowds) without dropping tracks |
| CAP-24 | Weather and illumination | Rain, fog, snow, spray, night, glare, low sun, tunnels, within the ODD's limits |
| CAP-25 | Sensor degradation and graceful fallback | Detects its own degradation (blockage, misalignment, sensor dropout), keeps working with the remaining sensors and reports reduced capability |
| CAP-26 | Out-of-distribution (OOD) awareness | Detects inputs or scenes unlike the training data (novel objects, geography, sensor artefacts) and flags them (epistemic uncertainty) |
| CAP-27 | Clutter and ghost rejection | Suppression of radar multipath/guardrail/bridge ghosts, lidar spray/exhaust/blooming, camera reflections and posters |
| CAP-28 | Latency | Time from sensor measurement to the object list at the consumer, including tracking |
| CAP-29 | Frame-rate / Δt independence | Same accuracy and track behaviour at different input rates, jitter and dropped frames; training rate ≠ inference rate does not break the temporal model |
| CAP-30 | Time sync and motion compensation | Correct handling of sensor timestamps, ego motion within a frame (rolling shutter, lidar sweep), target motion between sensors |
| CAP-31 | Calibrated confidence | Existence probability that matches the empirical precision (low ECE), consistent across classes, ranges and sensors |
| CAP-32 | False-positive rate per hour | Rate of relevant phantom objects (in or near the ego path, with relevant size) per hour of driving |
| CAP-33 | False-negative criticality zones | Recall stated per zone: ego path within TTC/stopping distance, adjacent lanes, far field, outside the drivable area |
| CAP-34 | Self-monitoring and safety evidence | Runtime plausibility checks, ODD-exit detection, logged evidence (DSSAD, KPIs per scenario) for the safety case |
| CAP-35 | Label accuracy tolerances (GT) | Offline labels have quantified errors in position, size, yaw, velocity that are clearly below the online tolerance |
| CAP-36 | Completeness (GT) | All relevant objects in the labelled range are present, with visibility/occlusion attributes and ignore regions where labelling is impossible |
| CAP-37 | Temporal consistency (GT) | Constant size per rigid object, smooth physically plausible trajectories, consistent IDs over the whole sequence, consistent classes |
| CAP-38 | Auditability (GT) | Provenance (model version, inputs, thresholds, manual edits), per-label confidence/uncertainty, reproducibility, sampling-based QA reports |
| CAP-39 | Non-causal offline refinement (GT) | Use of future frames, multiple passes, bidirectional tracking, multi-sweep aggregation and test-time compute, which online systems cannot use |

---

## 3. Expectations per level (typical KPI targets)

> **All numbers in this section are typical industry or literature targets for orientation (typical).** They are *not* our requirements and not regulatory values unless a regulation is named. They vary strongly between programmes, sensor sets and how the metric is defined (per frame vs per track, centre vs closest point, with or without ignore regions).
>
> **Column "Required of GT labels".** GT must be clearly better than what the online model is tested against. A metrology rule of thumb is a test uncertainty ratio (TUR) of ≥ 4:1, i.e. the reference error is ≤ 1/4 of the tolerance being verified (ANSI/NCSL Z540.3 uses 4:1). For perception KPIs, about **3:1 to 5:1** is used here: GT error ≤ 1/3 to 1/5 of the strictest online tolerance, GT recall clearly above the online recall target, and GT FPs well below the online FP budget. Where an online metric is per track (e.g. FP/h), GT must be checked **per track and per sequence**, not only per frame. This is a margin rule (inference); it is not a standard.

Notation: R = range, r = recall, p = precision, FP/h = false positives per hour of driving, IDSW = identity switches, "crit. zone" = ego corridor within stopping distance / TTC ≤ 3-4 s.

### 3.1 Detection (CAP-01 to CAP-11)

| ID | L2 (hands-on) | L2+ (hands-off highway) | L3 (R157 highway) | L4 (robotaxi / hub-to-hub / AVP) | L5 | Required of GT labels |
|---|---|---|---|---|---|---|
| CAP-01 Core classes | car/truck/PTW/ped/cyclist; class accuracy ≥ 95% in crit. zone; AP (nuScenes-style) car ≥ 0.6 | per-class AP car ≥ 0.7, truck ≥ 0.5 within 100 m | class confusion only between similar classes; car/truck r ≥ 0.99 in crit. zone (per track) | all classes ≥ 0.99 track recall in crit. zone; class accuracy ≥ 98% | as L4, everywhere | class error ≤ 1% on confirmed tracks (manual audit), consistent along tracks; parent-class GT must cover all classes the online model outputs |
| CAP-02 Fine-grained / special | optional (Euro NCAP uses car, PTW, cyclist, pedestrian, incl. child dummy) | truck vs car for following-distance logic; motorcycle explicit | emergency vehicles (rescue lane); motorcycles lane splitting | emergency vehicles, school buses, construction, animals, wheelchairs, strollers | open taxonomy | ≥ the online taxonomy; rare classes labelled manually or verified; subclass precision ≥ 95% |
| CAP-03 Unknown / generic obstacles | not required (AEB on vehicles/VRU only) | desirable (debris) | **required** in the ego lane: stationary objects of vehicle-relevant size (R157 lists obstacles in the lane; inference: debris ≥ ~20 cm) at ≥ stopping distance | required: class-agnostic obstacles ≥ 10-20 cm height, 360° | open-set | GT must contain generic "obstacle" boxes or occupancy, otherwise online open-set capability cannot be trained or measured |
| CAP-04 VRU | Euro NCAP AEB VRU: ped/cyclist in path up to ~60 km/h ego (CPNA/CPFA/CBNA…), detection ≥ 40-60 m; r ≥ 0.95 in crit. zone | as L2 | VRUs not expected on motorways (R157); must still be detected (e.g. people leaving a broken-down car) | r ≥ 0.99-0.999 track recall within 30-50 m; crowds, children, partial visibility; 360° | as L4 | position error ≤ 0.1 m near field; complete in crowds (each person); occlusion attribute |
| CAP-05 Forward long range | vehicles 150-200 m (ACC), VRU 60-80 m | vehicles 200 m | vehicles and stationary objects ≥ 200-250 m at 130 km/h (R157 minimum ≥ 46 m, original series) | robotaxi 100-150 m; truck 300-500 m+ | as L4, any speed | GT range ≥ online range + margin (≥ 1.2×) with the same per-class completeness; far-range GT accuracy validated (e.g. against manual labels at 150-250 m) |
| CAP-06 Rear / side range | BSD/LCA 70-80 m (R79 cat. C), RCTA 30-50 m | rear 100 m for automated lane change | rear 100-150 m (01-series lane change); adjacent lanes both sides | 360° 80-100 m; truck rear 150 m | 360° | GT rear range ≥ online rear range + margin |
| CAP-07 360° and near field | front ±50-60° (camera), corner radars for BSD/RCTA | full 360° | full 360° with redundancy (two sensor types per sector, inference) | full 360°, near field 0-5 m without gaps (AVP, pedestrians next to car doors) | as L4 | GT covers 360° and the near field incl. truncated objects; gaps must be marked as ignore regions |
| CAP-08 Small / truncated / occluded | partially occluded ped stepping out (Euro NCAP CPNC "obstructed child") | occluded cut-ins | occluded vehicles in adjacent lanes; debris under a lead vehicle | ≥ 50% occluded objects, truncated at FoV borders, children between parked cars | as L4 | label occluded objects that are inferable from other frames (offline advantage, CAP-39) and tag occlusion level |
| CAP-09 Static vs dynamic | stationary lead vehicle (CCRs) without phantom braking on static infrastructure | stopped end of jam at 130 km/h | **required**: stationary vehicle/obstacle in lane at full ODD speed | parked vs waiting vs moving (planning) | as L4 | motion state from full-sequence trajectory (velocity ≤ 0.2 m/s error), not from a single frame |
| CAP-10 Large / articulated | trucks detected as one object, length error ≤ 20% | correct length for lane change gaps | full extent incl. trailer, no splits | articulated buses, trailers, car carriers | as L4 | extent error ≤ 0.2-0.3 m even for 18 m trucks; tractor/trailer convention consistent |
| CAP-11 3D / elevation | no FPs from overhead signs/bridges (classic radar issue) | ramps, slopes | z correct on ramps/bridges; no bridge FPs | multi-level roads, garages | any | z error ≤ 0.1-0.2 m; GT range in z covers the ODD (bridges, ramps) |

### 3.2 State estimation (CAP-12 to CAP-18)

| ID | L2 | L2+ | L3 | L4 | L5 | Required of GT labels |
|---|---|---|---|---|---|---|
| CAP-12 Position | long. ±(0.5 m + 2-5% R); lat. ±0.3 m in ego/adjacent lane at ≤ 80 m | lat. ±0.2-0.3 m to 100 m (lane assignment) | long. ±(0.3 m + 1-2% R); lat. ±0.2 m to 150 m | ±0.1-0.2 m near (< 30 m), ±0.3-0.5 m at 100 m | as L4 | ≤ 1/3-1/5 of online: ~±0.05-0.1 m near, ≤ 0.5% R far (lidar-based GT); validated against manual labels per range bin |
| CAP-13 Size | length ±20%, width ±0.2 m | width ±0.15 m | width ±0.1-0.15 m | ±0.1 m (each dimension) | as L4 | ±0.05-0.1 m, **constant per rigid track** (CAP-37) |
| CAP-14 Yaw | ±5-10° for moving vehicles | ±3-5° (cut-in detection) | ±2-3° | ±2-3°, incl. slow/stationary objects (no 180° flips) | as L4 | ±1-2°, no 180° flips along a track |
| CAP-15 Velocity | long. ±0.5-1 m/s (ACC/AEB); lateral optional | lateral ±0.3-0.5 m/s (cut-in) | ±0.2-0.3 m/s long., ±0.2 m/s lat. | ±0.2 m/s; crossing traffic lateral velocity | as L4 | ±0.05-0.1 m/s from smoothed full trajectories (CAP-39) |
| CAP-16 Accel. and yaw rate | long. accel of lead vehicle ±0.5-1 m/s² (ACC comfort) | yaw rate for cut-in prediction | lead-vehicle braking detected within ~200-300 ms | ±0.3 m/s², yaw rate ±2-3 °/s (intersections) | as L4 | from smoothed trajectories, ±0.1-0.2 m/s², ±1 °/s |
| CAP-17 Uncertainty | not required (often internal in classic radar trackers) | useful for fusion | **expected**: covariance for fusion/planning, consistent (NEES within χ² bounds) | required: calibrated position/velocity covariance and existence probability | required | per-label uncertainty desirable (from multi-pass or ensemble disagreement) to weight training and evaluation |
| CAP-18 Attributes | brake light optional | turn indicator for cut-in prediction | brake/indicator/hazard; emergency lights | full set incl. emergency lights, door open, gestures (police) | as L4 | attributes labelled with temporal context (blink cycle ≈ 1-2 Hz needs ≥ 5 Hz frames); accuracy ≥ 95% |

### 3.3 Tracking (CAP-19 to CAP-23)

| ID | L2 | L2+ | L3 | L4 | L5 | Required of GT labels |
|---|---|---|---|---|---|---|
| CAP-19 ID persistence | ACC target stable (no target loss > 100-200 ms); MOTA/HOTA not usually specified | IDSW ≤ 1 per 100 track-minutes (typical internal target, inference) | stable IDs for all objects in adjacent lanes; HOTA ≥ 0.6-0.7 on highway benchmarks | IDSW ≪ 1 per object lifetime; AMOTA ≥ 0.7 (nuScenes SOTA ~0.7-0.8 lidar/fusion) | as L4 | **~0 IDSW** on confirmed tracks (audited); one ID per physical object over the whole sequence |
| CAP-20 Occlusion handling | coast lead vehicle 0.5-1 s | coast 1-2 s (truck occluding car) | coast 2-3 s with growing uncertainty; re-association | coast 2-5 s; re-identification after long occlusion; reasoning about occluded space | as L4 | fill occlusion gaps with interpolated states (offline, flagged as interpolated) |
| CAP-21 Birth latency | AEB: confirmed within 100-300 ms of visibility; Euro NCAP needs early enough detection for full avoidance at ≤ 40-50 km/h | cut-in confirmed ≤ 300 ms | ≤ 200-300 ms in crit. zone | ≤ 100-200 ms near field (pedestrian stepping out) | as L4 | GT birth at the first frame with sufficient evidence (backwards extension with future frames) |
| CAP-22 Deletion | ≤ 0.5-1 s lingering after FP/leave | as L2 | ≤ 0.5 s for objects leaving; FP tracks deleted before they cause interventions | as L3 | as L4 | GT end at last evidence; no lingering boxes |
| CAP-23 Capacity | 32-64 objects (classic object lists) | 64-100 | 100+ | 200-300+ (urban, parking lots, crowds) | as L4 | ≥ all objects in range (hundreds in parking lots); GT cap must not truncate |

### 3.4 Robustness (CAP-24 to CAP-27)

| ID | L2 | L2+ | L3 | L4 | L5 | Required of GT labels |
|---|---|---|---|---|---|---|
| CAP-24 Weather / night | Euro NCAP AEB VRU includes night tests (street lighting); degraded performance acceptable if signalled | rain/night on highway; reduce availability when degraded | defined ODD weather limits; within ODD, KPIs as in good weather; outside: detect and hand over | full performance within ODD (e.g. moderate rain, night); otherwise MRC | all conditions a human handles | GT quality must be **measured** per condition; GT may fall back to lidar-dominant labelling at night, but needs separate audit in rain/spray/fog |
| CAP-25 Sensor degradation and fallback | detect blockage and deactivate feature with warning | as L2 | detect degradation in time for a ≥ 10 s transition demand; continue safely in the meantime (R157) | degrade to reduced ODD / MRC with remaining sensors; ISO 26262 fail-operational for perception chain | as L4 | GT pipeline must flag frames with degraded inputs (so they are excluded or labelled separately), not silently produce worse labels |
| CAP-26 OOD awareness | not required | desirable | required implicitly by SOTIF (unknown unsafe scenarios): runtime monitor or ODD check | required: OOD detection for perception (epistemic uncertainty) and logging for data engine | required | GT should mark low-confidence/novel regions for manual review (active learning) |
| CAP-27 Clutter / ghosts | no phantom braking from bridges, manhole covers, guardrails; FP/h see CAP-32 | as L2 at higher speeds | as L2+, plus tunnels and construction zones | as L3, urban clutter (vegetation, steam, reflections) | as L4 | GT must not contain sensor ghosts; label sources (lidar) must be independent of the online sensor's ghost mechanism (radar multipath) |

### 3.5 Temporal (CAP-28 to CAP-30)

| ID | L2 | L2+ | L3 | L4 | L5 | Required of GT labels |
|---|---|---|---|---|---|---|
| CAP-28 Latency | perception 50-150 ms end-to-end; cycle 15-30 Hz camera, 15-20 Hz radar | ≤ 100 ms | ≤ 100 ms with bounded jitter | ≤ 50-100 ms (urban near field) | as L4 | not applicable (offline); GT timestamps must be exact to evaluate latency of the online model |
| CAP-29 Frame-rate / Δt independence | stable at 15-20 Hz and on dropped frames | as L2 | must tolerate frame drops/jitter (no ID loss for 1-2 dropped frames) | as L3 | as L4 | GT must exist at (or be interpolable to) every online frame time; label rate ≥ online rate for velocity/ID evaluation |
| CAP-30 Sync and motion compensation | sensor time offsets ≤ 5-10 ms | as L2 | ≤ 1-5 ms; rolling shutter and lidar sweep compensated | as L3 | as L4 | per-point lidar deskew (ego + target motion), time alignment ≤ 1 ms in the GT pipeline |

### 3.6 Safety (CAP-31 to CAP-34)

| ID | L2 | L2+ | L3 | L4 | L5 | Required of GT labels |
|---|---|---|---|---|---|---|
| CAP-31 Calibrated confidence | score thresholds tuned per function | ECE ≤ 0.05-0.1 | ECE ≤ 0.05; existence probability usable in fusion | calibrated per class, range and condition | as L4 | GT confidence used to filter labels must be calibrated against manual labels (precision ≥ 98-99% at the chosen threshold) |
| CAP-32 FP rate per hour | **phantom-braking-relevant FPs: order of < 1 per 10^4-10^5 km** (≈ 1 per 100-1000 h; typical programme targets; AEB false activation is a key Euro NCAP/R152 concern) | as L2, also unwanted lane-change aborts | relevant FPs in path ≪ 1 per 1000 h; harsh braking events justified by real objects | ≪ 1 per 1000-10000 h for harsh-braking-relevant FPs (availability and rear-end risk) | as L4 | GT FP rate well below the online target in the same zones; every GT FP in the ego corridor is a potential false "online FN" in validation |
| CAP-33 FN criticality zones | crit. zone recall ≥ 0.95-0.99 per track (Euro NCAP scenarios); out of zone relaxed | crit. zone + adjacent lanes ≥ 0.99 | crit. zone miss rate in the order of 10^-5-10^-7 per hour for safety-relevant misses (derived from ASIL-like budgets; typical) | as L3, 360°; the system is the only fallback | as L4 | GT recall ≥ 0.995-0.999 in crit. zones (audited per zone); missing GT is the worst error because it hides online FNs |
| CAP-34 Self-monitoring and evidence | sensor blockage detection; DTCs | DMS + perception health | ODD-exit detection, DSSAD (R157), KPI evidence per scenario (ISO 34502) | full safety case (UL 4600 / ISO/TS 5083), runtime monitors | as L4 | GT is the evidence source: per-scenario metrics, versioned, reproducible (CAP-38) |

### 3.7 Offline-GT-specific (CAP-35 to CAP-39)

These capabilities only apply to the GT pipeline. The level columns state what the **online** level implies for GT quality.

| ID | For L2 consumers | For L2+ | For L3 | For L4 | For L5 | Target for GT itself |
|---|---|---|---|---|---|---|
| CAP-35 Label accuracy tolerances | position ±0.15-0.2 m, velocity ±0.2 m/s | ±0.1-0.15 m | ±0.05-0.1 m near, ≤ 0.5% R far; yaw ±1-2° | ±0.05 m near; ±1° | as L4 | quantified per range bin and class against manual labels (`alliance_manual_labels`), with confidence intervals |
| CAP-36 Completeness | ≥ 98-99% of relevant objects in crit. zones | ≥ 99% | ≥ 99.5% in crit. zones and adjacent lanes to the ODD range | ≥ 99.5-99.9% 360° | as L4 | completeness and ignore-region policy measured; visibility attribute per box |
| CAP-37 Temporal consistency | ID stable for ACC targets | all highway objects | constant size, smooth trajectories, no 180° yaw flips | as L3, plus class stability | as L4 | metrics: size variance per track, jerk, yaw-flip count, ID-switch count, class-switch count |
| CAP-38 Auditability | dataset version per KPI | as L2 | traceable labels for type-approval evidence (R157 test reports), ISO/PAS 8800 dataset quality | full provenance for the safety case (UL 4600) | as L4 | model/checkpoint/config hash per label, manual-edit flags, QA sampling statistics, reproducible reruns |
| CAP-39 Non-causal refinement | optional | useful | expected (best practice: offboard refinement, e.g. Qi et al., *Offboard 3D Object Detection from Point Cloud Sequences*, CVPR 2021; DetZero, ICCV 2023) | expected | expected | future frames, two-pass/bidirectional tracking, multi-sweep aggregation, trajectory smoothing, test-time augmentation/ensembles |

---

## 4. First qualitative mapping to our two setups

Legend: **S** = supported, **P** = partially supported, **N** = not supported. "by sensor" = limited by the sensor set, "by model" = limited by the model/config/code (fixable without new sensors). This is a static, first assessment: **no capability was measured**. `03_expectation_matrix.md` refines it per level, with confidence.

Setup facts used throughout:
- **GT:** 4 TV surround cameras (stride 16) + FC1 (stride 8) + REF_LIDAR, no radar in the default variant (`GT/definitions.py:56-62`; `../docs/ground_truth/01_architecture_overview.md`). Range x ∈ [−96, 192] m, y ∈ [−48, 48] m, z ∈ [−5, 5] m (`MM/configs/geometry.py:124-131`). 896 learned queries + 256 memory tokens, top-256 decode (`GT/model.py:187-232`; `TC/:454`). Parent classes only (`predict_subclasses=False`, `GT/model.py:300`). Trained on 5% manual / 95% auto labels (`GT/model.py:353-360`). Inference is a single causal pass with one frame of memory (F-20). **Critical open check F-58:** Loomy lidar `delta_t` is all NaN and could invalidate every lidar point (`../docs/ground_truth/11_findings.md`). Every lidar-based "S" below assumes F-58 is not real or is fixed.
- **1v5r:** FC1 only, metric FoV ±55.8° (`V5/model.py:397-403`; loader GT mask ±60°, `RFT/:129-131`, CF-R-9). No rear or side camera. 5 radars (front MRR/LRR + 4 corners, inferred from `RFT/:91-106`), one radar BEV map at 1 m (`RADAR_HALF_RES`). Same x/y/z extent as GT (`../docs/design_study/1v5r/README.md` §3.1). C = 256, 256 learned + 32 radar queries + 192 memory tokens, top-256 decode (F-61). 11 class outputs = 4 parents + 7 subclasses (`TC/:73,372`; `MM/common/data/dyo_label_utils.py:23-42`). The "radar-only" sector is 248.4° of 360°.
- **Both:** same head `SD/`. Outputs: centre, size, quaternion, objectness, class, 9 light probabilities, 2D velocity, 2D acceleration, yaw rate, track ID (`SD/fusion_head.py:465-486`). **No uncertainty/covariance output** (no variance term in `SD/fusion_head.py`; output list in `../docs/ground_truth/03_module_reference.md`). **No unknown/generic-obstacle class**: the label set has `Label` (background) + PassengerCar, LargeVehicle, RidableVehicle, Pedestrian (`MM/common/data/dyo_label_utils.py:18-31`; label definition `boxes_generic_extended_vru_veh_only_5class`, `XC/datasets/combined/definitions.py:16,23-27`). Tracking: birth ≥ 0.35, miss < 0.25, death on the 5th miss (`TC/:421-423`; `XT/nn/heads/object_detection/track_id_manager.py:76-96`). Constant-velocity propagation (`SD/fusion_head.py:1558-1563`). No numeric latency budget in the code (DC-R-09).

### 4.1 Detection

| ID | GT (5 cam + ref lidar, offline) | Reason (GT) | 1v5r (1 cam + 5 radar, online) | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-01 | **S** | 4 parent classes cover car, large vehicle, ridable, pedestrian | **S** | Same parents + subclasses | `dyo_label_utils.py:26-31`; `GT/model.py:300` |
| CAP-02 | **P** (by model) | Parent classes only. No emergency vehicles, animals, trailers as a class | **P** (by model) | Bus/truck/train, bicycle/motorbike subclasses (2 placeholders); no emergency/animal | `dyo_label_utils.py:33-42`; `TC/:73,372` |
| CAP-03 | **N** (by model) | No generic-obstacle class or occupancy output in the SD head. The lidar could support it | **N** (by model and sensor) | No class; radar sees metal debris poorly, mono camera has no depth for unknown shapes | label set above; SC-05 |
| CAP-04 | **P** | Pedestrian and ridable classes exist; small objects limited by one sampling point per query and no refinement (F-12, F-13) | **P** (by sensor) | VRUs have weak radar returns; outside ±55.8° only radar sees them, so side/rear VRU detection is weak | F-12, F-13; SC-11 |
| CAP-05 | **P** | 192 m forward is enough for L2/L2+; below the 200-250 m typical for L3 at 130 km/h and far below truck L4. Lidar point density at 150-192 m is low | **P** (by sensor/model) | Same 192 m extent; mono camera depth at long range is poor, front radar gives range; metric bins to 192 m | `MM/configs/geometry.py:124-131`; `TC/:90-100`; SC-12 |
| CAP-06 | **P** | 96 m rearward, ±48 m lateral: below the 100-150 m typical for L3 lane change at 130 km/h | **P** (by sensor) | No rear camera: rear/side detection is radar-only (corner radars), poor lateral accuracy, no classification cue from images | `geometry.py:124-131`; `RFT/:91-106`; DC-R-05 |
| CAP-07 | **S** / **P** | 4 TV surround + FC1 + lidar give 360°. Near field limited by TV cylindrical model mismatch (F-11) and lidar near-range self-occlusion (inference) | **P** (by sensor) | Camera covers only ±55.8°; 248.4° radar-only; corner radar FoV union covers 360° (Gen5/Gen7 tables), but radar near field (< 1-2 m) and truncated objects are weak | `V5/model.py:397-403`; `RFT/:91-106`; F-10, F-11; SC-10 |
| CAP-08 | **P** | Offline potential (future frames) unused; causal single pass | **P** (by sensor) | One viewpoint; occluded objects behind trucks only via radar multipath (inference) | F-20; SC-08 |
| CAP-09 | **P** | Velocity output exists; stationary detection is lidar-driven. No explicit motion-state attribute (inference) | **P** | Radar velocity over ground helps moving objects; stationary objects are hard to separate from static radar clutter | `XC/.../alliance/definitions.py:62-68`; SC-05 |
| CAP-10 | **P** (by model) | Single sampling point per query and ±10 m residual limit extent for long trucks; no reference refinement | **P** (by model and sensor) | Same head; plus radar extent is poor and trucks often exceed the camera FoV | F-12, F-13; `SD/fusion_head.py:1365-1485`; SC-13 |
| CAP-11 | **P** | z ∈ [−5, 5] m; pillars ignore z structure beyond the pillar features | **P** (by sensor) | Radar elevation is weak (z normalised to ±15 m in voxeliser); bridge/sign ghosts possible | `geometry.py:124-131`; `../docs/sensors/README.md`; SC-14 |

### 4.2 State estimation

| ID | GT | Reason (GT) | 1v5r | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-12 | **S** / **P** | Lidar at 0.125 m pillars gives accurate position (if F-58 is not real); far range limited by density | **P** (by sensor) | Camera lateral good inside FoV, depth from radar; outside FoV radar-only, lateral accuracy coarse (angle resolution) | `../docs/sensors/radar.md`; F-58 |
| CAP-13 | **P** | Size from lidar; long objects limited (CAP-10); no size consistency over a track enforced | **P** | Camera size inside FoV; radar gives no reliable extent | F-12 |
| CAP-14 | **P** | sin/cos yaw output; 180° flips not prevented explicitly (inference) | **P** | Radar-only sector: heading from motion only | `SD/fusion_head.py:1465-1474` |
| CAP-15 | **P** | Velocity regressed per frame from lidar + memory; lidar is not target-motion compensated (per-point timestamp dropped by loader) | **P** / **S** (radial) | Radar Doppler gives good radial velocity; lateral (tangential) velocity weak, especially for crossing traffic | `XC/datasets/alliance/loader/lidar.py:229-250`; SC-02 |
| CAP-16 | **P** | Acceleration and yaw-rate outputs exist; constant-velocity propagation in memory | **P** | Same outputs; same constant-velocity propagation | `SD/fusion_head.py:1558-1563`; SC-03 |
| CAP-17 | **N** (by model) | No covariance/variance output (only per-task uncertainty weighting in training) | **N** (by model) | Same | `SD/fusion_head.py:465-486`; `../docs/ground_truth/06_training_and_losses.md` |
| CAP-18 | **P** | 9 light probabilities (3 groups × 3, softmax); no emergency lights or other attributes | **P** (by sensor) | Same outputs, but lights are only observable inside the camera FoV (front-facing views of vehicles ahead show rear lights) | `../docs/ground_truth/03_module_reference.md` (lights [B,N,9]) |

### 4.3 Tracking

| ID | GT | Reason (GT) | 1v5r | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-19 | **P** | MOTR-style ID through memory; tracks evicted when they fall out of the top-256 (F-32); causal, no offline ID repair | **P** (by model) | Same, plus decode 256 vs memory 192: IDs born on ranks 193-256 are never propagated (F-61) | F-32, F-61; SC-08 |
| CAP-20 | **P** | Coasting through score hysteresis [0.25, 0.35) and 4 misses; constant-velocity prediction; no interpolation | **P** | Same; out-of-FoV queries get a constant camera embedding (F-10, DC-R-05) | `TC/:421-423`; `track_id_manager.py:76-96`; F-10 |
| CAP-21 | **P** | Birth at score ≥ 0.35 in one frame: fast but no multi-frame confirmation; no backwards extension | **P** | Same rule; radar queries can seed births outside the camera FoV | `TC/:421`; `SD/head.py:241-305` |
| CAP-22 | **S** / **P** | Death on 5th miss (~2.5 s at 2 Hz, ~0.33 s at 15 Hz; derivation) plus implicit death on eviction | **P** | Deletion time depends on frame rate (train ~2 Hz vs run ~15 Hz, owner statement) | `track_id_manager.py:96`; `02_operating_conditions.md` |
| CAP-23 | **P** (by model) | 256 memory tokens / top-256 decode; dense parking lots can exceed it | **P** (by model) | 192 memory tokens, 256 decode, torch saver caps at 100 (F-67) | F-01, F-32, F-61, F-67; SC-09 |

### 4.4 Robustness

| ID | GT | Reason (GT) | 1v5r | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-24 | **P** | Lidar robust at night, degraded in rain/spray/fog; cameras help in daylight. No weather-specific handling | **P** | Radar robust in weather/night; single camera degrades at night/glare; fused by plain sum, no reliability weighting | F-12; SC-06 |
| CAP-25 | **P** (by model) | Modality dropout p = 0.1 in training for any modality; no runtime degradation detection or output flag | **P** (by model) | Radar-only dropout with GT filtered to camera FoV; radar subsets only evaluated, never trained; no health output | `SD/head.py:892-946`; DC-R-06, DC-R-07; F-56, F-62..F-65; SC-07 |
| CAP-26 | **N** (by model) | No OOD/epistemic output. AL entropy (sum hard entropy) is an aleatoric proxy only | **N** (by model) | Same | `SD/head.py:343-347` |
| CAP-27 | **P** | Lidar-based; no explicit spray/exhaust handling; radar ghosts irrelevant in default variant | **P** (by model and sensor) | No point-level radar ghost filter; only a GT-box filter for sign-bridge ghosts in training; SNR/quality flags not loaded | `TC/:321`; F-60; SC-04 |

### 4.5 Temporal

| ID | GT | Reason (GT) | 1v5r | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-28 | n/a | Offline | **P** (unknown) | No latency budget or FPS target in the code; QNN profiling exists but results were not inspected | DC-R-09; `R1/:627-637` |
| CAP-29 | **P** | Memory propagation uses Δt with constant velocity; training on one frame per step, sequences of 10 | **P** (risk) | Trained at ~2 Hz, run at ~15 Hz (owner statement, to be verified): miss counter, coasting and velocity priors are rate-dependent. The ~2 Hz spacing is a **dataset** property (FC1 stream thinned at ingest by `target_frame_interval`); `subsampling_factor=3` keeps every 3rd 10-frame **sequence** and is not a frame stride (correction per `02_operating_conditions.md` §1) | `RT/:983-1005`; `02_operating_conditions.md` §1 |
| CAP-30 | **P** (by model) | Lidar per-point timestamp dropped by the loader (no deskew, no target-motion compensation) | **P** | Radar keeps 6 scans per sensor with `delta_t` as a feature, latency cut per generation; camera/radar sync not verified here | `XC/datasets/alliance/loader/lidar.py:229-250`; `../docs/sensors/README.md`; F-92 |

### 4.6 Safety

| ID | GT | Reason (GT) | 1v5r | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-31 | **P** (unknown) | Objectness = sigmoid(max logit) of a focal-loss classifier; calibration never measured | **P** (unknown) | Same; F-10/F-63 constant embeddings may bias scores outside the FoV | `SD/fusion_head.py:178`; F-10, F-63 |
| CAP-32 | **P** (unknown) | No FP/h metric; evil gives FP analysis per frame | **P** (unknown) | No FP/h metric; per-sector metrics (`fc1`, `radar-only`) exist | `../docs/ground_truth/12_evaluation_and_visualization_infra.md`; DC-R-11 |
| CAP-33 | **P** | Metrics per range bin (5 m) but no ego-corridor/TTC zones | **P** | Sector metrics but no criticality zones | `TC/:90-100`; `V5/model.py:400-403` |
| CAP-34 | **N** | No runtime monitor (not needed offline), but no per-scenario KPI evidence either | **N** (by model) | No self-monitoring output; evidence via eval configs only | DC-R-09, DC-R-11 |

### 4.7 Offline GT

| ID | GT | Reason (GT) | 1v5r | Reason (1v5r) | Refs |
|---|---|---|---|---|---|
| CAP-35 | **P** (unknown) | Evaluated against `alliance_manual_labels`; no tolerance targets; matchers use different distances (F-54) | n/a | Consumer: trains on GT/auto labels | F-54; `../docs/ground_truth/12_evaluation_and_visualization_infra.md` |
| CAP-36 | **P** | Top-256 decode limits completeness in dense scenes; ignore regions exist in evaluation | n/a | Consumer: inherits GT gaps as missing supervision | F-01, F-32 |
| CAP-37 | **P** (by model) | Per-frame outputs; no size locking or smoothing along tracks | n/a | Consumer | - |
| CAP-38 | **P** | Configs and checkpoints are versioned in the training system (inference); no per-label provenance or confidence report | n/a | Consumer | F-53, F-55 |
| CAP-39 | **N** (by model) | The GT model runs causally like an online model: no future frames, no bidirectional tracking, no multi-pass refinement. This is the largest unused offline advantage. (Radar latency rule also applies to `_5v5r1l`, F-92) | n/a | Not transferable to online, except as training-time distillation (design study O1, O5) | F-20, F-92; `../docs/design_study/1v5r/README.md` O1, O5 |

### 4.8 Summary of the first mapping (inference)

- **Common model gaps (fixable in `SD/`):** no generic-obstacle class (CAP-03), no uncertainty output (CAP-17), no OOD signal (CAP-26), no self-monitoring (CAP-34), memory/decode capacity (CAP-19, CAP-23), constant-velocity propagation (CAP-16, CAP-20).
- **GT gaps that matter most for its role:** CAP-39 (no non-causal refinement), CAP-35/CAP-37 (no quantified tolerances or track consistency), range below L3 highway needs (CAP-05 192 m, CAP-06 96 m), and the open F-58 lidar check that every lidar-based conclusion depends on.
- **1v5r gaps set by the sensor set:** single front camera (CAP-06, CAP-07, CAP-18 outside ±55.8°), radar-only lateral accuracy and VRU sensitivity outside the camera FoV (CAP-04, CAP-12, CAP-15), elevation and stationary clutter (CAP-09, CAP-11, CAP-27). This sensor set fits L2/L2+ ODDs well. For L3 it would need redundancy that it does not have (inference).
- **Rate and latency (CAP-28, CAP-29):** unverified for 1v5r; see `02_operating_conditions.md`.

## Candidate findings

None new. The mapping relies on existing findings (F-01, F-10, F-11, F-12, F-13, F-20, F-32, F-54, F-58, F-60, F-61, F-63, F-67, F-92; DC-R-05/06/07/09/11).

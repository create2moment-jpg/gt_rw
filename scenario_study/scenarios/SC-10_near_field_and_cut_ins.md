# SC-10: Near field and cut-ins (blind spots, truncation, FoV borders)

**Levels:** L2 (cut-in is the classic ACC/AEB late-reaction case; Euro NCAP AEB C2C cut-in targets), L3 (ALKS must react to cut-ins at short gaps on the highway, UNECE R157 lists cut-in as a reference scenario), L4/L5 (0-5 m around the vehicle without gaps: pedestrians at doors, parking, merging traffic) · **Capabilities:** CAP-07 (360° and near field), CAP-08 (truncated objects), CAP-21 (birth latency), CAP-15/CAP-16 (lateral velocity, yaw rate of the cutting vehicle), CAP-33 (FN criticality zones), CAP-36 (GT completeness) · **Setups:** GT, 1v5r

Aliases as in `../../docs/ground_truth/09_code_navigation.md` and `../../docs/ground_truth/11_findings.md`: `MM/`, `SD/`, `TC/`, `GT/`, `S1/` (= `V5/model.py`), `R1/`, `RFT/`, `PPV/` = `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py`, `RPV/`, `DCA` = `SD/deformable_cross_attention.py`, `XC/`, `XT/`, `GEO/` = `MM/configs/geometry.py`. Additional: `BBL` = `XC/datasets/common/bev_box3d_loader.py`, `TIM` = `XT/nn/heads/object_detection/track_id_manager.py`, `EVC` = `evil/src/evil/config/configs/prototypes/dynamic_objects/offline_ground_truth.yml`, `EBS` = `evil/src/evil/components/common/metrics/box_similarity.py`. Static reading of the read-only reference only; **all effects are hypotheses unless marked measured**. Nothing was run.

**Overriding caveat for GT.** F-58 (Loomy lidar `delta_t = NaN` plus the any-NaN validity mask, `XC/datasets/alliance/loader/lidar.py:235`, `PPV/:131,359`) may leave the GT lidar map empty. Every lidar statement below assumes F-58 does **not** hold; run its runtime check first.

Related: SC-03 (target turning/accelerating: constant-velocity propagation during the lateral move), SC-08 (occlusion by the vehicle being overtaken), SC-02 (high relative speed), `02_operating_conditions.md` (2 Hz training vs 15 Hz inference changes birth timing in wall-clock terms).

---

## 1. Scenario and requirements

| Sub-scenario | Geometry | Why it is hard |
|---|---|---|
| Cut-in from adjacent lane, 5-30 m ahead | lateral offset 3.5 m → 0 within 1.5-3 s (lateral speed 1-2.5 m/s) | lateral velocity and yaw rate must be estimated early; the object is near the FC1 FoV border at short range |
| Overtaking vehicle that cuts in directly in front of ego | appears from the rear-side blind spot, passes ego at 1-3 m lateral gap | object is truncated in every camera, partly below the lidar's lowest beam, inside corner-radar near range |
| Vehicle/VRU directly beside ego (0-2 m) | jam, parking, door opening, motorcyclist filtering | under minimum range or self-occluded by the ego body |
| Truncation at the image border | object partially in FC1 or a TV image | the object centre projects outside the image while part of it is visible |
| Merge from on-ramp | target in the 45-90° azimuth sector at 5-40 m | exactly the FC1 border (±55.8°) and the "radar-only" sector for 1v5r |

**Expectations per level** (working assumptions; see `../01_levels_and_capabilities.md` CAP-07, CAP-21):

| Level | Expectation | KPI proposal |
|---|---|---|
| L2 | cut-in target confirmed and classified before it enters the ego corridor (|y| < 1.5 m) | birth latency from first-visible ≤ 0.3 s; lateral velocity error ≤ 0.3 m/s within 0.5 s of birth |
| L3 | as L2 at 130 km/h with short gaps; side objects tracked through the blind spot for lane-change decisions | no track break when the object moves from radar/side camera to front camera; ID persistence ≥ 0.99 across the FoV transition |
| L4/L5 | 0-5 m near field complete, including truncated objects and VRUs next to the car | recall ≥ 0.99 at 0-5 m (incl. truncated); position error ≤ 0.1-0.2 m (closest point) |
| GT | complete near-field labels (incl. truncated and partially self-occluded objects); ignore regions where nothing can be sensed | completeness at 0-5 m audited against manual labels; birth frame of GT tracks equals first visibility |

Standards: SAE J3016 (2021); ISO 21448:2022 SOTIF (cut-in is a known triggering condition); UNECE R157 (2021, 01 series 2022) ALKS reference scenarios incl. cut-in; Euro NCAP AEB Car-to-Car protocols (cut-in/cut-out scenarios from 2023 on).

## 2. Physics and sensors

Classical background in `../../docs/sensors/lidar.md` §0.2, §3.4 (ego returns), `radar.md` §1, §3.9, `camera.md` §1.4.

**Lidar (GT).**
- Vertical FoV of a roof VLS-128 is about +15° to -25° (public datasheet; the sensor model is inferred from the 460,800-point cap, `lidar.md` §0.2). With an assumed mount height h ≈ 2 m (inference), the ground is not hit within h/tan 25° ≈ 4.3 m, and an object at 2 m horizontal distance is only hit above z ≈ 2 - 2·tan 25° ≈ 1.07 m (derivation). A car sill, a child or a crouching person next to the car can have **zero** lidar points; the ego roof edge shadows even more (inference).
- Close objects are densely sampled where hit: ~3.6 azimuth columns per 0.125 m pillar at 10 m (`lidar.md` §0.2); a vehicle side at 2 m produces thousands of points.
- **Self-returns:** no ego-box filter exists in the loader or voxeliser (`lidar.md` §3.4; the only geometric filter is the square `|x|,|y| < 304 m` cut at `XC/datasets/alliance/loader/lidar.py:239-240`). Mirrors, antennas and roof racks give a fixed pattern of occupied pillars around the ego footprint in every frame (inference).

**Cameras.**
- FC1: 1280 x 2304 px, cylindrical, ±55.8° (`S1/:397-403`; `../../docs/design_study/encoders/README.md` DC-E-02). A vehicle cutting in with 3.5 m lateral offset enters the FC1 sector only when it is ≥ 3.5/tan 55.8° ≈ 2.4 m ahead of the camera (derivation); before that only its front part may be in the image.
- TV: 4 surround fisheye cameras at 1536 x 1536 px, stride 16 (`GT/model.py:266-275`), deformed-cylinder images (F-11). Near objects are large (often truncated at the top/bottom of the image) and high elevation angles are where the deformed cylinder and the plain cylinder disagree (`../../docs/ground_truth/05_feature_extraction_and_sampling.md` §7.2).
- Truncation: the object centre often projects **outside** the image when only part of the object is visible (front half of an overtaking car in FC1).

**Radar (1v5r; GT only in `_5v5r1l`).**
- Corner radars cover the sides: Gen5 corners 10-90° / 90-170° per side, Gen7 corners -5..135° (front) and 65..205° (rear) (`RFT/:91-106`). The union covers 360° for both generations (derivation); Gen5 5R without LRR5_REAR leaves |azimuth| > 170° uncovered (derivation from the same table; contents of `RADAR_ID_IN_5R` are external and not verifiable, `../../docs/design_study/1v5r/README.md` §1.1).
- Near range: an extended target at 1-5 m returns many detections spread along its contour (wheel houses, mirrors), so the centroid of radar points is biased towards the visible side; minimum range of corner radars is typically a few tens of cm (typical value, not from code).
- Close following and overtaking trucks produce double-bounce and sidelobe ghosts (`radar.md` §3.4).
- Latency: points newer than 80 ms (Gen5) are removed and 6 scans in a [-0.6, 0] s window are accumulated (`RPV/:161-256`; `radar.md` §0.2). A cut-in vehicle moving laterally at 2 m/s is displaced by 0.16 m (80 ms) to 1.2 m (oldest scan) in the input, unless the model uses `delta_t` correctly (inference).

## 3. How the current models handle it (code-grounded)

### GT (5 cameras + reference lidar, offline)

**Ego box.** Nothing removes or marks the ego footprint:
- Lidar: no ego crop (above); self-return pillars enter the UNet like any other evidence.
- Labels: GT boxes are kept if their centre xy lies in the BEV grid (`BBL:466-477`; `XT/data/definitions/bev.py:493-507`); there is no ego-footprint ignore region (no code found that creates one; grep for ego-box/footprint filters in `XC/`, `XT/`, `MM/` returned nothing).
- Queries: learned reference points are initialised `U[0,1)^3` over the whole range (`SD/fusion_head.py:721`), so ~0.9 anchors per 28 m² ego footprint area are expected near the vehicle (derivation from one anchor per 30.9 m², `../../docs/design_study/queries_temporal/README.md` constants). They see the self-return pattern every frame and must learn to reject it (hypothesis: possible static FP at 0-3 m, `lidar.md` §3.4).
- Evaluation: the central 5 m metric bin is centred on the origin, i.e. on the ego body (`TC/:90-100`, "central bin at (0,0) around the ego vehicle").

**Camera validity near the vehicle** (`DCA:268-292`):
- Only `z_cam > 0.5` m is an explicit validity check (`DCA:273-274`); a point is sampleable only if its azimuth to the optical axis is below arccos(0.5/ρ): 60° at ρ = 1 m, 75.5° at 2 m (`05` §5.1). Points closer than 0.5 m in front of a camera are never sampled by that camera.
- Out-of-image points are clamped to ±1.1 (`DCA:289-290`) and read as zero by `grid_sample`; the `CameraEmbedder` then adds `ReLU6(calib_embed)` for that camera (**F-10**, `SD/head.py:790-791`). A truncated object whose centre is just outside the image therefore gets "leak + nothing" from that camera unless the per-layer offset (`DCA:181,196-199`, unbounded, bias init ±2 m) moves the single sampling point into the visible part (F-12: one point, no learned weighting).
- TV cameras are sampled with the plain cylinder (**F-11**, `SD/head.py:214,374-382`); the projection error is zero within the cut elevation and grows above/below it, which is exactly the near-field, tall-object case (overtaking truck at 2 m, `05` §7.2).

**Lidar near range.** BEV sampling is bilinear on the s4 (0.5 m) and s32 (4 m) maps (`DCA:346-359`). One s32 cell (4 m) covers both the ego body and an adjacent object at 1-2 m lateral gap, so the coarse level mixes ego self-returns with the neighbour (inference).

**Birth of a cut-in track** (`TIM:76-96`; `TC/:421-423`):
- An inactive slot gets a new ID **in the first frame** its score is ≥ 0.35; there is no M-of-N confirmation. Birth latency is therefore one model frame after the score crosses 0.35 (0.5 s at the 2 Hz cadence of the training sequences, inference from dataset naming; 67 ms at the 15 Hz the owner reports for online inference).
- A vehicle that was already tracked in the adjacent lane keeps its ID: the cut-in is then a state-estimation problem (lateral velocity/yaw rate, SC-03), not a birth problem.
- Scores in [0.25, 0.35) neither reset nor increment misses; death on the 5th consecutive frame < 0.25 (`TIM:93-95`). Memory is top-256 by score over 1152 tokens (`SD/memory_manager.py:462-463`); an overtaking vehicle that is temporarily low-scored while truncated can be evicted (**F-32**) and re-born with a new ID when it re-appears in FC1.

**Labels near the FoV and near field.** GT labels come 95% from auto-labelling (`GT/model.py:353-360`). Whether auto-labels contain truncated/self-occluded near-field objects is not visible in the code (inference: depends on the upstream auto-labeller).

### 1v5r (1 camera + 5 radars, online)

- **No side or rear camera.** The only camera is FC1, ±55.8° (`S1/:397-403`); the "radar-only" metric sector is the 248.4° complement (`../../docs/design_study/1v5r/README.md` DC-R-11). A vehicle overtaking on either side is radar-only until it reaches the FC1 sector, i.e. until it is ~2.4 m ahead of the camera at 3.5 m lateral offset (derivation above).
- **F-10 is the default state** for most near-field queries: with one camera, every query outside ±55.8° adds the constant `ReLU6(calib_embed)` of FC1 to its sum of 2 maps (1 camera + 1 radar) (DC-R-05).
- **Camera stride 32** on the FC1 feature map (`TC/:163-164,460-484`; DC-E-02): 1.55° per cell (mono). Near field is not resolution-limited, but a truncated object at the image border occupies only the outermost 1-2 columns of the 72-column map.
- **Radar near field:** one fused 1 m BEV map (`RADAR_HALF_RES`, 288 x 96, `S1/:238`; DC-R-01) and radar queries from the auxiliary heatmap head on a 2 m grid with 8 m MaxPool NMS (`TC/:396-405`; DC-R-03). Two objects within 8 m (e.g. the overtaking car and the car in front of it) produce one radar proposal; the second needs a learned query (inference).
- **Learned query density** is one per 108 m² (~10.4 m spacing; ~3.7 learned queries can reach any point with the ±10 m clip, `queries_temporal/README.md` constants), so near-field births without a radar proposal depend on few queries.
- **GT masking:** in training the loader masks boxes whose centre azimuth (from the ego origin) is outside FC1 (±60°) ∪ active radar FoVs (`RFT/:298-314`). The azimuth is computed from the vehicle origin, not the sensor mounting position, so a near-field object next to the front bumper has a very different azimuth seen from the corner radar (inference; the full 5R set covers 360° anyway).
- **Radar dropout:** on dropped samples GT is filtered to the camera FoV (`SD/head.py:557-566,795-826`), so near-field side objects become hard negatives for 11 steps while memory carries them (F-64).
- **Memory 192 vs decode 256 (F-61):** a newly born near-field object ranked 193-256 is output once and not propagated, so its ID can flicker during the most critical phase of a cut-in.
- **Rate:** trained at ~2 Hz, run at ~15 Hz (owner, unverified): constant-velocity propagation uses the real Δt (`SD/fusion_head.py:1555-1563`), but the score dynamics that decide birth were learned at 2 Hz (see `02_operating_conditions.md`).

## 4. Expected behaviour today (hypotheses)

| Symptom | Setup | Mechanism | Severity per level | Confidence |
|---|---|---|---|---|
| FN or late birth of vehicles/VRUs at 0-2 m lateral, esp. low objects | GT | lidar vertical FoV blind zone (~4.3 m ground radius), F-11 for TV at high elevation | L4/L5 high, L2/L3 low | medium (geometry derived; mount height assumed) |
| Static FPs or biased near-range anchors around the ego footprint | GT | self-returns, no ego crop, anchors see the pattern every frame | low-medium; easy to filter downstream but pollutes GT | low-medium |
| Score drop / FN for truncated objects at FC1 and TV image borders | both | centre outside image → zero sample + F-10 leak, one sampling point (F-12) | L2/L3 medium (cut-in), L4 high | medium |
| ID switch when an overtaking vehicle moves from the radar-only sector into FC1 | 1v5r | evidence changes from radar to camera; F-32 eviction; F-61 decode-not-memory | L3 high (lane-change and cut-in logic) | medium |
| Late lateral-velocity estimate for cut-ins | both | velocity regressed per frame, propagated with constant velocity; no yaw-rate in propagation (SC-03) | L2/L3 medium | medium |
| Radar-only near-field box biased towards the visible contour (lateral error 0.3-1 m) | 1v5r | radar centroid on the near side; 1 m map; no camera outside ±55.8° | L3 medium | medium |
| GT incomplete in the near field (missing truncated labels) | GT | auto-label source; not visible in code | high for GT role (CAP-36) | low (unknown) |

## 5. Observing it in the workbench

- **Detections** tab: BEV with a distance filter 0-10 m; camera views with projected boxes show truncation directly.
- **Sampling Microscope**: for a near-field query, per-camera validity (`cam_valid`) and per-sensor contribution bars show whether the sampling point fell outside the image (F-10 share).
- **FP / FN Investigation**: hypothesis badges *out-of-view/border* (sample invalid in ≥ k cameras) and *background*; evidence card fields `cams_visible`, `lidar_points` vs `lidar_points_expected` flag "under-observed" near-field objects (`../../docs/architecture/SENSOR_EXPLORER_DESIGN.md`).
- **Tracking** tab: births, evictions (left top-256 with misses ≤ 4) and ID switches around the FoV transition.
- **Sensors** tab (planned): average lidar occupancy in the vehicle frame (self-return hot pillars, `lidar.md` §3.4 check), points-in-box vs range.
- **Missing:** no ego-footprint overlay; no per-frame "first visible" time for GT tracks; no 1v5r capture (adapter assumes N = 1152, `adapters/capture/README.md`), so the radar-only → camera transition cannot be inspected for 1v5r yet.

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Ego-box crop of lidar points (± margin) in the loader, plus an ego-footprint ignore region in loss and metric | yes | n/a (radar: same idea for ego-body multipath) | small | removes self-return FPs; cleaner near-range anchors | `lidar.md` §3.4 |
| Camera validity mask: zero the embedded sample when the point is outside the image (fix F-10) | yes | yes (one Mul per layer, QNN-cheap) | small | correct "not visible" signal at borders; fewer border FPs/FNs | F-10, DC-F-02, DC-R-05 |
| Several sampling points per query (P = 4) with learned weights (after fixing F-16) | yes | test (QNN cost) | medium | truncated objects get evidence from their visible part | F-12, F-16, DC-F-05 |
| Implement the deformed-cylinder projection for TV in the head | yes | n/a | medium | correct TV sampling for near/tall objects | F-11, DC-F-04 |
| Offline: multi-sweep lidar (past + future), backward tracking to set the birth frame at first visibility | yes | no | medium | denser near-field coverage of low objects; GT births not delayed | DC-E-09, CAP-39 |
| Track-level birth hysteresis matched to the deployment rate (birth after N frames ≥ 0.35 or a single frame ≥ high value) | no (offline can use future frames instead) | yes | small | fewer one-frame FP births while keeping latency at 15 Hz | DC-Q-09, `02_operating_conditions.md` |
| Resolve decode 256 vs memory 192 | n/a | yes (config) | small | stable IDs for newly born near-field objects | F-61, DC-R-04 |
| `prioritise_tracks=True` (boost active tracks before top-k) | yes | yes | config | fewer evictions of truncated/low-score tracks | F-32 |
| Use sensor mounting position for FoV masking (azimuth per sensor, not from ego origin) | n/a | yes | small | consistent GT masking near the vehicle | `RFT/:298-314` |
| Add a side/rear camera or near-range sensor | yes (TV already there) | hardware decision | high | removes the radar-only near field | CAP-07 |

## 7. Experiments

**Data selection.**
- Cut-ins: GT tracks whose |y| goes from > 2.5 m to < 1 m within 3 s while 0 < x < 40 m (from label tracks; `per_sequence_track_id` in `BBL`).
- Overtaking: tracks with x from < -5 m to > +5 m while |y| < 5 m.
- Near field: any box with closest-point distance to the ego footprint < 2 m.
- FoV border strata: box-centre azimuth within ±5° of ±55.8° (FC1) and of TV image borders; number of cameras that see the centre (`cams_visible`).

**Metrics.**
- Recall and centre/closest-point error in distance bins 0-2-5-10-20 m (finer than evil's 40 m bins, `EVC:167`).
- Birth latency: frames (and seconds) between first GT frame inside the corridor and the first predicted track with matching ID; ID switches across the FoV transition.
- Lateral velocity error during the cut-in (|v_y| > 0.5 m/s).
- FP rate within 3 m of the ego footprint.

**Ablations.**
- A1 (GT): ego-box lidar crop on/off.
- A2 (both): camera validity mask on/off (F-10).
- A3 (GT): `drop_*_in_inference` for TV vs lidar (`SD/sparse_detection_parameters.py:136-140`) to see which sensor carries the near field.
- A4 (1v5r): TR = 256 (decode = memory) vs 192; `prioritise_tracks` on/off.
- A5 (1v5r): torch inference at 2 Hz vs 15 Hz on the same cut-in sequences (birth latency in seconds, FP births).

**Acceptance (proposal).** Near-field (0-5 m) recall ≥ 0.95 for PassengerCar/LargeVehicle in GT against manual labels; 1v5r: no ID switch at the FC1 border in ≥ 95% of overtaking tracks; cut-in birth ≤ 1 frame after the target enters the FC1 sector; lateral velocity error ≤ 0.5 m/s within 0.5 s.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-167 (SC10-C1) | ARCH | No ego-footprint handling anywhere: lidar self-returns are not cropped, no ego ignore region exists in loss or metrics, and the central metric bin is centred on the ego body. | `XC/datasets/alliance/loader/lidar.py:237-242` (only square range cut); `BBL:466-477`; `TC/:90-100`; repo grep for ego-box filters (none) | Confirmed by reading; effect unmeasured |
| F-102 (SC10-C2) | ARCH | The TrackIdManager has no confirmation stage: a slot becomes a track on the first frame with score ≥ 0.35. Birth latency in seconds depends on the inference rate, and one-frame FPs become tracks, which matters most for cut-ins at 15 Hz (1v5r) vs the 2 Hz training cadence. | `TIM:76-91`; `TC/:421-423` | Confirmed mechanism; rate effect hypothesis |
| F-73 (SC10-C3) | EVAL | Radar/camera FoV masking of GT and predictions uses the box-centre azimuth from the vehicle origin (`atan2(y, x)`), not the azimuth from each sensor. In the near field the two differ by tens of degrees (corner radar mounted ~1-2 m from the origin, inference), so masking can be wrong for objects next to the car when a radar subset is active. | `RFT/:304-314`; `SD/fusion_head.py:517-520` | Hypothesis (affects radar-subset eval variants; full 5R covers 360°) |
| F-115 (SC10-C4) | ARCH | Points closer than 0.5 m along a camera's optical axis are never sampled by that camera, and the reachable azimuth shrinks to ±60° at 1 m. Combined with the lidar vertical blind zone (~4.3 m ground radius for an assumed 2 m mount), low objects directly beside the vehicle may have no valid evidence in GT. | `DCA:273-274`; `05` §5.1; VLS-128 datasheet FoV (external) | Hypothesis (mount height and TV extrinsics not verified) |

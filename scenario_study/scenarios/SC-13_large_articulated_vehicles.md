# SC-13: Large and articulated vehicles (trucks, trailers, buses)

> Alias: `DRE/` = `MM/components/radar/deep_radar_encoder.py`

**Levels:** L2 (ACC behind trucks, lateral clearance when overtaking), L3 (lane-change gap needs the full truck + trailer length; R157 lane change), L4/L5 (articulated buses, car carriers, trams/trains at level crossings, turning trucks at intersections) · **Capabilities:** CAP-10 (large/articulated), CAP-13 (size/extent, stable along the track), CAP-14 (heading), CAP-16 (yaw rate), CAP-02 (bus vs truck vs trailer), CAP-37 (GT temporal consistency) · **Setups:** GT, 1v5r

Aliases as in `SC-10_near_field_and_cut_ins.md` (`MM/`, `SD/`, `TC/`, `GT/`, `S1/` = `V5/model.py`, `R1/`, `RFT/`, `PPV/`, `RPV/`, `DCA`, `XC/`, `XT/`, `BBL`, `TIM`, `EVC`, `EBS`), plus `LPD`, `DLU` as in SC-11 and `B3D` = `XT/nn/heads/object_detection/box3d.py`. Static reading only; effects are hypotheses. F-58 caveat as in SC-10.

**Background, not a source of truth:** the owner's prior work reports large vehicles predicted about 1.1 m too long on hand-picked tracks, possibly with a release model and without a root cause (`../../docs/ground_truth/11_findings.md`, prior owner work note). This study lists mechanisms that could contribute; none is confirmed as the cause.

Related: SC-04 (spray and mirror ghosts behind/next to trucks), SC-10 (overtaking trucks in the near field), SC-12 (trucks at range), SC-14 (trucks on ramps: pitch).

---

## 1. Scenario and requirements

| Object | Typical dimensions (EU; US longer) |
|---|---|
| Rigid truck | 7-12 m long, 2.55 m wide, ≤ 4 m high |
| Tractor + semi-trailer | ≤ 16.5 m (EU), articulation angle up to ~90° in tight turns |
| Truck + drawbar trailer / road train | ≤ 18.75 m (EU), 25.25 m (EMS in some countries) |
| City / articulated bus | 12 m / 18-21 m |
| Car + caravan / trailer | 8-12 m, two rigid bodies |
| Tram / train | 30-75 m |
| Car carrier | 4 m high, open structure, carries "cars" that are not road users |

**Expectations** (`../01_levels_and_capabilities.md` CAP-10): L2 one object per truck, length error ≤ 20%; L3 correct length for lane-change gaps, full extent incl. trailer, no splits; L4 articulated buses, trailers, car carriers; GT: extent error ≤ 0.2-0.3 m even for 18 m trucks and a consistent tractor/trailer convention; size constant along a track (CAP-37).

## 2. Physics and sensors

- **Lidar:** a truck at 20-60 m shows its rear face and one side; the far side and often the front are unobserved, so length is only observable after the object has been seen from the side (classical L-shape fitting problem, `../../docs/sensors/lidar.md` §4.3). Spray behind the wheels on wet roads extends the point cloud backwards by metres (`lidar.md` §3.3; SC-04). Open structures (car carriers, flatbeds, log trucks) give few points on the load.
- **Radar:** large flat surfaces are specular: very strong returns at normal incidence, weak at oblique angles; mirror ghosts across the truck side and double-bounce ghosts at short following distance; sidelobe ghosts near trucks (`radar.md` §3.1, §3.4). Points scatter over the whole contour, so extent from radar alone is poor (`radar.md` §3.9).
- **Camera:** at short range a truck fills and exceeds the image (FC1 ±55.8°, 1v5r's only camera); at 2 m lateral distance in the TV cameras the top of the truck is at high elevation where F-11 applies (`../../docs/ground_truth/05_feature_extraction_and_sampling.md` §7.2). Articulation is visible in the image (two bodies) but not modelled by a single box.

## 3. How the current models handle it (code-grounded)

### Shared: classes, box format, labels, metrics

- **Classes:** LargeVehicle is one parent class (`DLU:19-30`). GT trains parents only (`GT/model.py:300`); 1v5r additionally predicts Bus, Truck, Train and an OtherLargeVehicle placeholder (`DLU:33-37`; K = 11). evil's LargeVehicle identity collects `Caravan`, `Trailer`, `TruckTrailer`, `Bus`, `Truck`, `Train`, `Forklift`, construction and agricultural vehicles (`EVC:17-33`).
- **Box format:** one rigid box per object, `(cx, cy, cz, log l, log w, log h, sin yaw, cos yaw, …)` (`B3D:101-133`); predicted sizes are `exp` of the regression (`SD/fusion_head.py:467`), unbounded. Only yaw is represented: no articulation, no pitch.
- **Relations:** attached boxes (`is_attached_to`) are merged by the external `merge_box_objects_using_labeled_relations_vehicle_coordinates` (`LPD:21-26,509-511`); unresolvable relations become `IgnoreArea` (`LPD:73-110`). Whether tractor + trailer (or car + caravan) become **one** box, and with which class and yaw, is decided outside the repository (inference). This is the tractor/trailer convention CAP-10 asks to be consistent.
- **Label sanity:** dimensions are only clamped to ≥ 0.05 m (`BBL:49,464`); per-class size limits exist (`BBL:691-735`) but are not configured for the multimodal configs (grep), so a mislabelled 30 m "truck" is a valid target.
- **Edges:** a box is dropped if its centre is outside the BEV (`BBL:466-477`; SC12-C2). An 18 m truck at the rear edge (x ≈ -96 m) or the lateral edge (|y| ≈ 48 m) with its centre just outside has no target although 9 m of it is inside.
- **Loss and matching:** box L1 weights xy 0.5, z/lwh/sin/cos 0.25 (`SD/definitions.py:628-645`), applied to **log-sizes** (`B3D:101-133`). A log-size L1 is a relative error: a 1.1 m length error on a 16.5 m truck (log ratio 0.065) costs about the same as a 0.3 m error on a 4.5 m car (derivation). Absolute length accuracy on long objects is therefore weakly weighted (hypothesis relevant to the owner's observation).
- **Metrics:** evil matches by 3D centre distance only (`weight_size_score: 0.0`, `weight_yaw_score: 0.0`, `EVC:126-137`) with 0.5/1/2/4 m thresholds; a length error of 1.1 m that is anchored at the visible rear face shifts the centre by 0.55 m and fails the 0.5 m threshold (derivation). A separate `iop_3d_yaw_rotated` matcher uses 0.1 (`EVC:136-137`).

### GT (5 cameras + reference lidar, offline)

- **Single sampling point** at the query's predicted location (F-12; `DCA:171-200`): for an 18 m truck the point lies near the centre, i.e. mid-trailer. Extent and yaw must come from what the receptive field of the sampled cell encodes: the s4 (0.5 m) bilinear sample covers 1 m, the s32 (4 m) sample covers 8 m (`DCA:346-359`; `05` §5.2), the TV sample (stride 16) and FC1 sample (stride 8) one cell each. The rear and front ends of a long vehicle are never sampled directly (`05` §7.3, H-12).
- **±10 m residual clip** (`SD/fusion_head.py:1468`) bounds the **centre** only; for trucks it is sufficient (anchor spacing ~5.6 m), but no layer re-centres the sampling on the predicted box (F-13), so a query anchored at the truck's rear samples there in all 4 layers.
- **DN:** centre noise scales with the half extent (`TC/:439`; background if any |u| > 0.7, F-30): for an 18 m truck DN positives are up to ±6.3 m off-centre, so DN trains large-offset recovery for trucks but with mostly negative samples (inference).
- **Size along a track:** the memory state carries embedding, 3D reference point, velocity, track ID and misses (`../../docs/ground_truth/01_architecture_overview.md` inputs table), not the box size; size is regressed afresh each frame from the propagated embedding (DC-Q-07). There is no track-level size fusion, so length can grow as more of the truck becomes visible and shrink again (hypothesis).
- **Articulation:** one yaw per box; in a turn a 16.5 m semi-trailer with 30° articulation has its tractor front ~4 m lateral to the box axis (derivation, 8 m trailer arm), i.e. the rigid box either covers road that is free or misses the tractor. Yaw rate is regressed per box (`SD/fusion_head.py:1365-1485`).
- **TV near field:** an overtaking truck at 2 m lateral distance is seen by TV cameras at high elevation angles, where the plain-cylinder sampling diverges from the deformed-cylinder image (F-11).

### 1v5r (1 camera + 5 radars, online)

- **FC1 only, stride 32:** a truck beside ego in an adjacent lane is outside ±55.8° (radar-only) for most of the overtaking; in front at < 20 m it exceeds the image width (inference). Camera FoV masking uses the box centre azimuth (`RFT/:304-314`), so a long truck whose centre is outside ±60° is radar-only GT even if its front is in the image.
- **Radar extent:** one 1 m fused map (DC-R-01), 10 points per pillar sorted by `delta_t` and a 10,000-pillar cap (`RPV/:38`; `DRE/:81-82`); strong specular returns from the rear face dominate; the radar heatmap head (2 m grid, 8 m NMS, `TC/:396-405`) can produce **several** proposals along an 18 m truck (more than 8 m apart), each a candidate for a duplicate box (hypothesis).
- **Subclasses:** Bus/Truck/Train logits from radar-only evidence outside the camera are essentially a prior (hypothesis).
- **Memory 192 vs decode 256 (F-61)** and eviction (F-32) affect large vehicles less (they score high), but duplicates from radar proposals compete for memory slots (inference).

## 4. Expected behaviour today (hypotheses)

| Symptom | Setup | Mechanism | Severity | Confidence |
|---|---|---|---|---|
| Length error grows with object length; size jitter along tracks | both | single point, s32 dilution, log-size loss, no track-level size | L3 high (gap estimation), GT role high (CAP-37) | medium |
| Systematic over-length for trucks/buses | both | candidates: spray in lidar (SC-04), radar smear/ghosts behind trucks, merged tractor+trailer+drawbar convention, relative (log) size loss; none verified | L3 medium | low (owner background only) |
| Split (two boxes) or merge (one box) for tractor/trailer, inconsistent between manual and auto labels | both | external merge convention; no articulation model | L3/L4 medium | low-medium |
| Duplicate boxes along long trucks in the radar-only sector | 1v5r | radar proposals > 8 m apart along the truck | L3 medium | medium |
| Wrong yaw/extent of articulated vehicles in turns | both | one rigid box per object | L4 high (urban turning trucks) | high (by representation) |
| Truck at BEV edge lost (no target, no ignore) | both | centre-outside drop | low | high |
| Large vehicles near ego mis-sized in TV | GT | F-11 at high elevation | medium | low-medium |

## 5. Observing it in the workbench

- **Overview / Detections**: filter class LargeVehicle; BEV overlay shows length and centre errors; camera views show articulation.
- **FP / FN Investigation**: *duplicate* (another TP within 1 m, same class; extend τ for long vehicles) and *localisation* (2-4 m) badges; the centre-distance matcher (thresholds 0.5/1/2/4 m, mirrors `SD/metrics/detection_matcher.py:242-294`) will label long-vehicle predictions with good extent but shifted centre as FP + FN.
- **Sampling Microscope**: where the single sampling point lies relative to the GT box (inside? near which end?) per layer — directly tests H-12 (`05` §7.3).
- **Tracking**: per-track history of predicted length (needs a size-over-time plot; currently not listed).
- **Missing:** per-track size statistics (std of length over the track), a tractor/trailer convention check on labels, articulation tags, 1v5r capture of radar proposals.

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Multi-point sampling along the box (e.g. points at ±l/2 along the predicted heading) with learned weights; fix F-16 first | yes | test (QNN cost) | medium | extent and yaw from both ends | F-12, F-16, DC-F-05 |
| Iterative refinement: re-anchor sampling on the previous layer's box | yes | yes | medium | sampling moves to the object centre | F-13 |
| Box-aware query state: carry size/yaw in memory (Sparse4D-style anchor encoding) | yes | yes | medium | size consistency along tracks | DC-Q-02, DC-Q-07 |
| Offline track-level size fusion (rigid-body constraint: one size per track, estimated from the best views, incl. future frames) | yes | no | small-medium | constant size per track; length from side views propagates to rear-only frames | CAP-37, CAP-39 |
| Add an absolute-size term (e.g. L1 on metres for l, or IoU/GIoU loss) next to log-size L1 | yes | yes | small | penalises metre-level length errors on long vehicles | `SD/definitions.py:628-645`; B3D |
| Articulated representation: tractor and trailer as two linked boxes (or a hitch angle) | yes (label convention first) | later | high | correct footprint in turns | CAP-10 |
| Document and test the relation-merge convention; per-class size limits in the loader | yes | yes | small | consistent labels; outlier sizes ignored | `LPD:509-511`; `BBL:691-735` |
| Convert boxes straddling the BEV edge into ignores instead of dropping | yes | yes | small | no false negatives at edges | SC12-C2 |
| Lidar spray filtering / multi-sweep consistency for the truck rear | yes | n/a | medium | less over-length behind trucks on wet roads | SC-04, DC-E-09 |
| Size-aware metric thresholds (e.g. closest-point or IoU matching for long vehicles; evil supports `closest_bottom_corner`, `EBS:128-163`) | yes | yes | small | metrics that separate centre shift from extent error | `EVC:126-137` |

## 7. Experiments

**Data selection.** GT tracks with class LargeVehicle and labelled length > 10 m; subsets: overtaking/overtaken trucks (|y| < 5 m, x passes 0), turning trucks/buses (yaw rate > 0.2 rad/s), trucks on wet roads (SC-04 spray), car carriers (manual tags if available); source labels `Trailer`/`TruckTrailer`/`Caravan` in raw annotations before merge, to measure the merge convention.

**Metrics.** Length/width error (absolute and relative) vs GT length and vs range; std of predicted length along each track (and vs a track-level median); yaw error vs length; centre error decomposed into longitudinal/lateral (`EBS:297-320`); split/merge rate (two predictions on one GT, one prediction covering two GT); FP rate of radar-seeded duplicates along trucks (1v5r).

**Ablations.** A1: log-size L1 vs added metre-L1 on length; A2: P = 1 vs P = 4 sampling points (after F-16 fix); A3 (GT offline): track-level size fusion post-processing on existing predictions (no retraining; quick win check); A4 (1v5r): radar head NMS radius 8 m vs 16 m for LargeVehicle; A5: closest-point vs centre matching in evil for LargeVehicle.

**Acceptance (proposal).** GT: length error p50 ≤ 0.3 m and p95 ≤ 1 m for trucks > 10 m within 80 m against manual labels; length std along tracks ≤ 0.2 m after the object has been seen from the side; 1v5r: split/duplicate rate ≤ 2% for trucks in the radar-only sector.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-173 (SC13-C1) | ARCH | Box size is supervised only as L1 on log(l, w, h), i.e. a relative error, and evil matching ignores size (`weight_size_score: 0.0`). Metre-level length errors on 12-18 m vehicles are therefore weakly penalised in training and invisible in the main match criterion, while the resulting centre shift fails the 0.5 m threshold. | `B3D:101-133`; `SD/definitions.py:628-645`; `EVC:126-137` | Confirmed mechanism; contribution to the owner's length issue unknown |
| F-77 (SC13-C2) | ARCH | Memory carries no box size; size is regressed per frame, and no component (online or offline) enforces one size per rigid track. | `../../docs/ground_truth/01_architecture_overview.md` (MemoryState fields); `SD/fusion_head.py:1300-1330` | Confirmed by reading |
| F-169 (SC13-C3) | CFG/DOC | The tractor/trailer (and car/caravan) convention is set by an external relation-merge function; the repository neither documents nor tests which class, extent and yaw the merged box gets, and evil counts `Trailer`/`TruckTrailer`/`Caravan` as LargeVehicle. | `LPD:21-26,509-511`; `EVC:17-33` | Confirmed (external dependency); convention unknown |
| F-159 (SC13-C4) | ARCH | In 1v5r the radar heatmap head suppresses peaks within 8 m only, so an 18 m truck can seed two or three radar queries; with one-to-one matching the extra queries must learn to stay background, otherwise duplicates appear in the radar-only sector. | `TC/:396-405`; `SD/head.py:241-319` | Hypothesis |

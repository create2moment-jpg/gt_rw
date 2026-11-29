# SC-12: Long range (highway L3: 150-250 m)

**Levels:** L2 (ACC on cars at 150-200 m), L3 (ALKS up to 130 km/h needs stationary and moving vehicles at ≥ 200-250 m ahead and 100-150 m behind for lane changes), L4 (trucks: 300-500 m) · **Capabilities:** CAP-05 (forward long range), CAP-06 (rear/side range), CAP-12 (position accuracy vs range), CAP-15 (velocity), CAP-09 (stationary objects at range), CAP-31 (calibrated confidence vs range), CAP-35/CAP-36 (GT accuracy and completeness at range) · **Setups:** GT, 1v5r

Aliases as in `SC-10_near_field_and_cut_ins.md` (`MM/`, `SD/`, `TC/`, `GT/`, `S1/` = `V5/model.py`, `R1/`, `RFT/`, `PPV/`, `RPV/`, `DCA`, `XC/`, `XT/`, `GEO/`, `BBL`, `TIM`, `EVC`, `EBS`). Static reading only; effects are hypotheses. **F-58 caveat:** if the GT lidar map is empty, GT is camera-only at range and every lidar-density statement below is moot.

Related: SC-02 (high relative speed; lidar not target-motion compensated), SC-05 (stopped objects at the end of a jam), SC-14 (road grade pushes far objects out of z ±5 m).

---

## 1. Scenario and requirements

**Why 150-250 m.** At 130 km/h (36.1 m/s), with 0.5 s total latency and 4 m/s² comfortable deceleration, the stopping distance to a stationary obstacle is 18 + 163 ≈ 181 m; with 6 m/s² it is ≈ 127 m (derivation). A perception margin for detection, classification and track confirmation pushes the required range to 200-250 m. For a lane change, a vehicle approaching from behind with Δv = 60 km/h (16.7 m/s) closes 50 m in 3 s, which sets rear range at 100-150 m (derivation; `../01_levels_and_capabilities.md` CAP-06).

| Level | Forward | Rear | KPI proposal |
|---|---|---|---|
| L2 | cars 150-200 m | 70-80 m (BSD/LCA, R79 cat. C) | recall ≥ 0.9 for cars at 150 m; range error ≤ 2% |
| L3 | vehicles and stationary objects ≥ 200-250 m (R157 original minimum 46 m forward; 01 series extends speed and lane change) | 100-150 m | recall ≥ 0.95 at 200 m for vehicles in ego/adjacent lanes; lane assignment ≥ 0.99 at 150 m (lateral error < 0.5 m) |
| L4 truck | 300-500 m | 150 m | - |
| GT | ≥ 1.2x the online range with the same completeness; validated against manual labels at 150-250 m | same | centre error ≤ 0.5 m at 200 m; completeness audited per range bin |

Standards: UNECE R157 ALKS (2021; 01 series 2022 with 130 km/h and lane change), UNECE R79 (LCA categories), ISO 21448:2022.

## 2. Physics and sensors

Background in `../../docs/sensors/lidar.md` §0.2, §6 (calibration), `radar.md` §1, `camera.md` §1.5 (calibration).

**Lidar.** VLS-128 class sensor (inference from the 460,800-point cap, `lidar.md` §0.2): 0.2° azimuth steps are 0.52 m at 150 m and 0.70 m at 200 m; the finest vertical spacing (~0.11°) is 0.29-0.38 m. A car rear face (1.8 m x 1.5 m) gets on the order of 10-20 points at 150 m and < 10 at 200 m (derivation, best case near the horizon band; dark cars and wet roads lower). Range spec for low-reflectivity targets is typically well below the 200+ m quoted for high reflectivity (datasheet class knowledge, not from code). Extrinsic errors grow with range: 0.2° yaw error = 0.7 m lateral at 200 m (`lidar.md` §3.11).

**Camera.** FC1 1280 x 2304 px over ±55.8°, ~1183 px/rad (DC-E-02). Width of a 1.8 m car: 14 px at 150 m, 10.6 px at 200 m, 8.5 px at 250 m (derivation). Monocular depth from a 1.5 m tall object at 200 m: one pixel of height error is ~1.5% range error (derivation, pinhole approximation).

| Map | 1.8 m car at 150 m | 200 m | 250 m |
|---|---|---|---|
| GT FC1, stride 8 (6.8 mrad/cell) | 1.8 cells | 1.3 | 1.06 |
| GT TV, stride 16 (f_u ≈ 500 px/rad assumed) | 0.38 cell | 0.28 | 0.23 |
| 1v5r FC1 mono, stride 32 (27 mrad/cell) | 0.44 cell | 0.33 | 0.27 |
| 1v5r FC1 trifocal, 16 rel. wide (inference) | 0.89 cell | 0.67 | 0.53 |
| GT lidar s4 / s32 | 0.5 m / 4 m cells | | |
| 1v5r radar half-res | 1 m cells | | |

**Radar.** Range is the strength: front MRR/LRR typically 160-250 m for cars, corners 80-100 m (typical values; the radar models live in the external `data_formats`, `../../docs/design_study/1v5r/README.md` §7). Lateral error R·σ_θ: 0.35 m (0.1°) to 3.5 m (1°) at 200 m (`radar.md` §1), i.e. lane assignment at 200 m needs σ_θ ≲ 0.1°. Radial velocity is precise and is the best long-range cue for moving vs stationary.

## 3. How the current models handle it (code-grounded)

### Shared geometry and evaluation

- **BEV range:** x ∈ [-96, 192] m, y ∈ [-48, 48] m, z ∈ [-5, 5] m (`GEO/:124-131`; `TC/:376-383`). The forward limit is **192 m**, the rear limit **96 m**. 1v5r uses the same extent at 1 m (`GEO/:49-56`).
- **GT boxes beyond the range are dropped**, not ignored: the collector skips any box whose centre xy is outside the grid (`BBL:466-477`; also `XT/data/definitions/bev.py:493-507`). Predictions for an object at 200 m have no target and are pushed to background only if a query reaches there (learned anchors live in [0,1] normalised space, but are unconstrained, F-14; residual clip ±10 m, `SD/fusion_head.py:1468`).
- **Supervision-layout ignores:** the loader can add ignore regions outside a per-dataset supervision layout (`BBL:239-312`); only boxes fully outside it are converted to ignores (`BBL:267-312`). Whether a supervision layout smaller than the BEV is configured for the GT dataset was not traced (inference: `supervision_bev_layouts` is an optional argument, `TC/:118-150`).
- **Ignore tolerance in the loss:** prediction-to-ignore matching uses a radial tolerance of max(0.15·r, 1 m) and 1 m transverse (`SD/fusion_head_loss.py:192-193,606-620`): ±28.8 m radial at 192 m (**F-85**). A far-range FP within that window of any ignore box is silenced in training.
- **Metric bins:** detection-metric bins are 5 m cells from x -97.5 to 192.5 and y -47.5 to 47.5, per-class range 192 m, working point 0.3 (`TC/:90-100`). evil uses radial bins [0, 40, 80, 120, 160, 200, 300] (`EVC:167`): the 200-300 m bin is always empty (beyond 192 m), and 160-200 m is a single bin that mixes 160 m and 192 m.
- **Match thresholds** are absolute centre distances of 0.5/1/2/4 m (similarity 1 - d/10 at thresholds 0.95/0.9/0.8/0.6, `EVC:126-137`; `EBS:191`), independent of range. At 200 m, a 1° bearing error alone is 3.5 m.

### GT (5 cameras + reference lidar, offline)

- **Lidar at range:** single REF_LIDAR sweep (`../../docs/design_study/encoders/README.md` DC-E-09), points beyond 192 m are cut by the voxel space (`PPV/:245`). At 150-192 m a car occupies ~4 x 10 pillars at 0.125 m, but only 10-20 are occupied (derivation); on the s4 map that is a few 0.5 m cells; on s32 one 4 m cell. No multi-sweep accumulation, no future frames (CAP-39 gap).
- **Camera at range:** FC1 stride 8 gives 1-2 cells for a car at 150-250 m; TV stride 16 < 0.4 cell (table). Camera focal heads are off in GT (`GT/model.py:299`), so there is no 2D supervision of far-object features (DC-E-01).
- **Queries at range:** learned anchors are `U[0,1)^3` at init (`SD/fusion_head.py:721,922`). The strip x ∈ [150, 192] m is 14.6% of the BEV area, i.e. ~131 of 896 anchors at init (derivation); after training the anchors may concentrate where GT is dense (hypothesis, F-14: unconstrained). An object is reachable only from anchors within ±10 m per axis (F-13).
- **Memory:** objects at range move slowly in the ego frame when travelling at similar speed, so tracking is easy once born; oncoming traffic at 2 x 130 km/h crosses the 150-192 m strip in < 0.6 s, i.e. ~1 frame at 2 Hz (derivation).
- **Labels at range:** 95% auto-labels (`GT/model.py:353-360`), test on manual labels only (`GT/data_filters.py:26-33`). Auto-label quality vs range is not documented in the code (inference: likely decreasing with lidar density).

### 1v5r (1 camera + 5 radars, online)

- **Radar carries range:** one fused 1 m BEV map, full 288 m x 96 m extent thanks to crop level 1 (`S1/:239`; `R1/:317`; DC-R-01). Lateral position at 200 m is bounded by radar angle accuracy and the 1 m cell (inference: ≥ 0.5 m).
- **Camera stride 32** (`TC/:163-164`; DC-E-02): far vehicles are sub-cell (0.3-0.9 cell at 150-250 m), so classification and lateral refinement from the image are weak; the trifocal far crop helps (factor 2, inference on crop scale).
- **Queries:** 256 learned (~10.4 m spacing) plus 32 radar queries (DC-Q-03). In the 150-192 m strip ~37 learned anchors at init (derivation) and the radar proposals are the main data-dependent rescue; the radar head works on a 2 m grid with 8 m NMS (`TC/:396-405`).
- **No rear camera:** rear range (to 96 m) is radar-only (CAP-06 gap).
- **Rate and latency:** radar evidence is ≥ 80 ms old (Gen5) and accumulated over 0.6 s (`RPV/:161-256`); for a target moving at 36 m/s over ground (oncoming traffic at 130 km/h; ego motion is assumed compensated, inference) that is 2.9 m (80 ms) to 21.7 m (oldest scan) of smear along its path before `delta_t` is used (derivation; SC-02).

## 4. Expected behaviour today (hypotheses)

| Symptom | Setup | Mechanism | Severity | Confidence |
|---|---|---|---|---|
| No detections or GT between 192 and 250 m forward and beyond 96 m rear | both | BEV range; GT boxes outside dropped | L3 high (below the 200-250 m need), L2 low | high (by construction) |
| Recall drops in 150-192 m, especially dark cars and stationary objects | GT | sparse single-sweep lidar, FC1 1-2 cells, few anchors | L3 high | medium |
| Lane assignment errors (lateral error > 1 m) at > 120 m | 1v5r | radar angle accuracy, 1 m cells, stride-32 camera | L3 high | medium |
| Far FPs not penalised in training near ignore boxes | GT, 1v5r | F-85 radial tolerance ±15% of range | medium | medium |
| Metrics hide far-range behaviour | both | evil 160-200 m bin mixes 160-192 m; 200-300 m bin empty; absolute 0.5-4 m thresholds | medium (decision quality) | high |
| GT far-range labels inherit auto-label errors (missing far objects, bad size) | GT | 95% auto labels | high for GT role (CAP-35/36) | low-medium (not measured) |
| Velocity of oncoming far vehicles wrong in the first frames | both | one frame inside 150-192 m at 2 Hz; no history | L3 medium | medium |

## 5. Observing it in the workbench

- **Detections** tab: distance filter 120-192 m; BEV zoom to the far strip; camera view for FC1 with projected boxes (are they 1-2 cells?).
- **Queries**: learned point coverage vs GT density in the far strip; FN card "query origin" (was any learned anchor within ±10 m?).
- **FP / FN Investigation**: *under-observed* (lidar points vs expected), *localisation* (2-4 m) badges; points-in-box vs range curve (detection vs observability).
- **Compare** tab: run A vs B (e.g. multi-sweep) restricted to the far strip.
- **Missing:** no per-range label-quality view (auto vs manual on the same frames); no radar capture for 1v5r; no visualisation of objects just beyond 192 m (they are dropped in the loader, so even GT is not available to the workbench).

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Extend the BEV forward to 250-300 m (and rear to 150 m), possibly with a coarser far grid | yes (compute is free) | costly (map size; QNN) — consider a far-only radar level | medium | covers the L3 range; GT ≥ 1.2x online range | CAP-05/06 |
| Multi-sweep and future-sweep lidar (±0.5 s), ego-motion compensated | yes | no | medium | largest single gain in far recall (DC-E-09) | DC-E-09, CAP-39 |
| Far-range camera level: FC1 stride 4 (GT), FC1 stride 16 or the far crop at stride 16 (1v5r) | yes | yes | small-medium | 2x pixels per object | DC-E-02 |
| Data-dependent queries at range (lidar/radar heatmap peaks; camera 2D detections lifted with radar range) | yes | yes (radar K 64, far-specific) | medium | recall where anchors are sparse | DC-Q-01, DC-Q-03, Far3D (Jiang et al., AAAI 2024) |
| Bounded anchors with a far-range prior (fixed fraction of anchors in the far strip) | yes | yes (zero inference cost) | small | guaranteed coverage | F-14, DC-Q-01 |
| Range-dependent ignore tolerance cap (e.g. min(0.15·r, 5 m)) | yes | yes | small | far FPs penalised again | F-85 |
| Range-aware evaluation: bins 150-175-192 m, relative thresholds (e.g. 2% of range) next to absolute ones | yes | yes | small | far-range KPIs that match L3 needs | `EVC:126-167` |
| Offline: bidirectional tracking and track-level smoothing of far objects (extend tracks backwards into the far range) | yes | no | medium | GT births at first observability | CAP-39 |
| GT label audit at 150-250 m (manual labels on a far-range subset) | yes | consumer | medium (labelling) | quantified CAP-35 | - |
| Doppler-aware query motion init | 5v5r1l | yes | small | first-frame velocity of oncoming vehicles | DC-R-01 option 3 |

## 7. Experiments

**Data selection.** Highway sequences with ego speed > 25 m/s (odometry); frames with GT boxes at x > 120 m; manual-label frames with far objects; for the beyond-range question, raw JBF annotations with centres at 192-300 m (they exist before the loader drops them, `BBL:466-477`).

**Metrics.** Recall, precision, centre error (longitudinal and lateral separately, `EBS:297-320` radial/transversal decomposition) in 10-20 m bins from 100 to 192 m; lane-assignment accuracy (|lateral error| < 1.75 m) vs range; birth range (distance at which a GT track first gets a matched prediction); velocity error of the first 3 frames of each track.

**Ablations.** A1 (GT): single vs multi-sweep lidar; A2 (GT): FC1 stride 8 vs 4; A3 (1v5r): FC1 stride 32 vs 16; radar half vs quarter resolution and two radar levels (DC-R-01); A4 (both): F-85 tolerance capped; A5 (GT): BEV extended to 256 m (retrain) vs current, evaluated on 150-192 m to check that the extension does not hurt the old range.

**Acceptance (proposal).** GT: recall ≥ 0.9 for PassengerCar/LargeVehicle at 150-192 m against manual labels, lateral error p95 ≤ 0.5 m; 1v5r: lane assignment ≥ 0.95 at 150 m; both: KPIs reported in bins up to the BEV edge.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-170 (SC12-C1) | EVAL | evil GT bins `[0, 40, 80, 120, 160, 200, 300]` do not match the BEV edge (192 m): the 200-300 m bin is structurally empty and the last populated bin mixes 160-192 m, so far-range performance near the edge is invisible. Match thresholds are absolute (0.5-4 m) at all ranges. | `EVC:126-137,167`; `GEO/:124-131` | Confirmed config |
| F-171 (SC12-C2) | ARCH | GT boxes whose centre lies outside the BEV are dropped instead of being converted to ignores, so objects straddling the 192 m / 96 m / ±48 m edges have no target and no ignore; predictions near the edge on such objects are trained as FPs. | `BBL:466-477`; `XT/data/definitions/bev.py:493-507`; contrast `BBL:267-312` (supervision layout converts only to its own edge) | Confirmed mechanism; effect unmeasured |
| F-172 (SC12-C3) | CFG | The 192 m forward / 96 m rear BEV is below the 200-250 m forward and 100-150 m rear ranges typical for L3 at 130 km/h; the GT range is not ≥ 1.2x any online range because both setups share the same extent. | `GEO/:49-56,124-131`; `../01_levels_and_capabilities.md` CAP-05/06 | Confirmed (requirement gap) |
| F-158 (SC12-C4) | ARCH | Radar accumulation (6 scans, [-0.6, 0] s) with a fixed latency cut means fast targets (e.g. oncoming at 36 m/s over ground) are smeared by up to ~20 m along their path in the radar map; whether `delta_t` as a pillar feature is enough to undo this is unmeasured. | `RPV/:161-256`; `radar.md` §0.2 | Hypothesis |

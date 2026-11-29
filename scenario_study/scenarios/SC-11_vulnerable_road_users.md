# SC-11: Vulnerable road users (small, crowded, partially visible)

**Levels:** L2 (Euro NCAP AEB VRU pedestrian/cyclist scenarios, detection ≥ 40-60 m in path), L3 (VRUs are not expected on motorways under R157 but must still be detected, e.g. people leaving a broken-down car), L4/L5 (urban: crowds, children, partial visibility, 360°) · **Capabilities:** CAP-04 (VRU detection), CAP-02 (fine-grained classes), CAP-08 (small/occluded), CAP-12 (position accuracy), CAP-23 (multi-object capacity), CAP-24 (night), CAP-35/CAP-36 (GT accuracy and completeness) · **Setups:** GT, 1v5r

Aliases as in `SC-10_near_field_and_cut_ins.md` (`MM/`, `SD/`, `TC/`, `GT/`, `S1/` = `V5/model.py`, `R1/`, `RFT/`, `PPV/`, `RPV/`, `DCA`, `XC/`, `XT/`, `BBL`, `TIM`, `EVC`, `EBS`). Additional: `LPD` = `loomy_usecases/src/loomy_usecases/ada/processors/label_processor_dyo.py`, `DLU` = `MM/common/data/dyo_label_utils.py`. Static reading only; effects are hypotheses. F-58 caveat as in SC-10 (if confirmed, GT has no lidar and every VRU statement reduces to the camera path).

Related: SC-06 (night, rain, glare), SC-08 (occlusion), SC-09 (dense traffic vs 256/192 tokens), SC-10 (VRU next to the car).

---

## 1. Scenario and requirements

| Sub-scenario | Typical numbers |
|---|---|
| Single pedestrian crossing / walking along | footprint 0.5-0.7 m, height 1.0 (child) - 1.9 m, speed 1-2 m/s (running 3-5 m/s) |
| Cyclist / e-scooter / motorcyclist | 0.6-0.8 m wide, 1.7-2.2 m long, 5-12 m/s (cyclist), up to highway speed (PTW) |
| Crowd / group | inter-person gap 0.3-1 m; 10-100 people in a 20 m x 20 m area at events or crossings |
| Partially visible | behind parked cars (only head/shoulders), between vehicles, truncated by the image border |
| Unusual / rare | wheelchair, stroller, child, person pushing a bicycle, rider vs unridden bicycle, animals |
| Night | unlit pedestrians outside headlight cone; camera SNR low, lidar unaffected |

**Expectations** (from `../01_levels_and_capabilities.md` CAP-04): L2 r ≥ 0.95 in the critical zone, detection ≥ 40-60 m; L4 track recall ≥ 0.99-0.999 within 30-50 m, crowds, children, 360°; GT: position error ≤ 0.1 m near field, every person in a crowd labelled, occlusion attribute present.

Standards and protocols: Euro NCAP AEB VRU test protocols (CPNA/CPFA/CPLA pedestrian, CBNA/CBLA cyclist, incl. child target); ISO 21448:2022 SOTIF; UNECE R157 (pedestrians on motorway as a reasonably foreseeable case).

## 2. Physics and sensors

Classical background: `../../docs/sensors/lidar.md` §0.2, §4 (ground), `radar.md` §3.1 (RCS), §3.3 (CFAR masking), §3.9 (sparsity), `camera.md` §1.1-1.2 (HDR, motion blur).

**Feature resolution vs object size** (derivations; real TV focal length unknown, `05` §7.6 assumes f_u = 500 px/rad):

| Map | Cell | 0.6 m pedestrian at 20 m | at 40 m | at 60 m | at 100 m |
|---|---|---|---|---|---|
| GT TV, stride 16 (f_u ≈ 500 px/rad assumed) | 32 mrad | 0.94 cell | 0.47 | 0.31 | 0.19 |
| GT FC1, stride 8 (~0.39°/cell, 1183 px/rad over ±55.8°) | 6.8 mrad | 4.4 cells | 2.2 | 1.5 | 0.88 |
| 1v5r FC1 mono, stride 32 (~1.55°/cell) | 27 mrad | 1.1 cells | 0.55 | 0.37 | 0.22 |
| 1v5r FC1 trifocal, stride 32 rel. far crop = 16 rel. wide (inference on crop scale) | 13.5 mrad | 2.2 cells | 1.1 | 0.74 | 0.44 |
| GT lidar s4 | 0.5 m | ~1 cell (range independent) | | | |
| GT lidar s32 | 4 m | 0.15 cell | | | |
| 1v5r radar `RADAR_HALF_RES` | 1 m | 0.6 cell | | | |

FC1 numbers from 2304 px over ±55.8° (`../../docs/design_study/encoders/README.md` DC-E-02); vertical extent (1.7 m) is ~3x larger in cells, which helps classification.

**Lidar.** VLS-128 at 0.2° azimuth (inference, `lidar.md` §0.2): a 0.6 m wide pedestrian gets ~5.7 columns at 30 m and ~1.7 at 100 m; with the dense beam band near the horizon the order of magnitude is ~100 points at 30 m and ~10 at 100 m (inference). Ground and feet share pillars (one z layer), so a child (1.0 m) is mostly "ground plus 1 m" in a single pillar (`lidar.md` §3.7).

**Radar.** Pedestrian RCS about -10 to 0 dBsm vs a car 0-30 dBsm (`radar.md` §3.1). SNR ∝ σ/R⁴, so 10 dB less RCS cuts detection range by 10^(-10/40) ≈ 0.56x (derivation): if a front radar sees cars to ~160 m (typical MRR, not from code), pedestrians are seen to ~90 m at best. CA-CFAR masks weak targets next to strong ones (a pedestrian beside a parked car, `radar.md` §3.3). Angle resolution ~1-10° gives lateral error ≥ 0.35 m at 20 m for 1°. Micro-Doppler of limbs spreads radial velocity; the model gets only post-CFAR points with `v_r_og`, RCS, `delta_t` and **no SNR** (F-60).

**Camera at night.** Only cue for class in 1v5r; unlit pedestrians outside the headlight cone at 30-60 m are near the noise floor; motion blur for crossing pedestrians at 5 m (`camera.md` §1.2).

## 3. How the current models handle it (code-grounded)

### Class definitions (both)

- GT label set `boxes_generic_extended_vru_veh_only_5class` 1.0.2, background "Label" (`XC/datasets/combined/definitions.py:23-27`; `GT/model.py:239,297,322-324`). Parent classes: **PassengerCar, LargeVehicle, RidableVehicle, Pedestrian** (+ background) (`DLU:19-30`). VRU = Pedestrian + RidableVehicle.
- GT trains parent classes only (`predict_subclasses=False`, `GT/model.py:300`), so bicycle vs motorbike is **not** separated in GT. 1v5r predicts parents + subclasses Bicycle, Motorbike, OtherRidableVehicle (placeholder) (`DLU:34-43`; `TC/:73,372`; K = 11).
- Evaluation (evil `offline_ground_truth.yml`) maps many source labels into the RidableVehicle identity, including `Rider`, `WheelChair`, `Toy`, `BikeTrailer`, `CargoBicycle`, `Quad` (`EVC:34-55`), and defines an **`Animal` identity** (`EVC:63-77`) although no model class exists for it.
- Rider/vehicle relations: boxes with an `is_attached_to` relation are merged by `merge_box_objects_using_labeled_relations_vehicle_coordinates` from the external package `data_formats` (`LPD:21-26,509-511`); unresolvable relations become `IgnoreArea` (`LPD:73-110,506-508`). The merge rule is not in the repository (inference: rider + bicycle become one RidableVehicle box, consistent with `Rider` being a RidableVehicle selector in evil).
- Unridden ridable vehicles: the GT processors load `UNRIDDEN_VEHICLES_TO_MASK` but set `_apply_unridden_rideable_vehicles_filter = False` (`LPD:380,604-608`; the base processor too), so parked bicycles are kept as whatever the label set calls them (inference: RidableVehicle).
- Size-limit masking (`mask_boxes_outside_size_limits_in_dataloader`, `BBL:691-735`) exists but is not configured by any multimodal config (grep in `MM/` and `XC/datasets/loomy`), so mislabelled tiny or huge VRU boxes are not filtered; dimensions are only clamped to ≥ 0.05 m (`BBL:49,464`).

### GT (5 cameras + reference lidar, offline)

- **Single sampling point** per query and layer, fixed sum over 7 maps (F-12; `DCA:603-610`). For a pedestrian the s4 lidar bilinear sample mixes a 2x2 cell (1 m x 1 m) neighbourhood, the s32 sample mixes 8 m x 8 m (mostly background), and the TV sample at > 20 m covers less than one cell (table above). Evidence for a small object is diluted by the s32 term and by F-10 leak terms of the 3-4 cameras that do not see it (`05` §7.1, §7.6).
- **No refinement** (F-13): all 4 layers anchor at the same reference; the box centre is `r + clip(Δ, ±10 m)` (`SD/fusion_head.py:1468`). Centre accuracy for a 0.6 m object therefore rests on regression from one sample (bounded below by ~half an s4 cell when the camera is uninformative, H-SO in `05` §7.6).
- **Crowds:**
  - No NMS at inference (`InferenceBoxDecoder`, `SD/fusion_head.py:545`; no NMS in `fusion_head.py`/`head.py`/`memory_manager.py`); duplicate suppression relies on one-to-one Hungarian training and self-attention.
  - Learned anchors: one per 30.9 m² (~5.6 m spacing); a 10 m x 10 m crowd of 50 people has ~3 learned anchors inside it and ~13 within reach (±10 m) of each point (derivation, uniform-coverage assumption). Each person needs its own query, so most must be served by distant anchors or by memory tokens.
  - DN noise is scaled by the half extent (`TC/:439`, noise scale 1.0), i.e. ±0.3 m for a pedestrian: DN teaches fine localisation but not separation between people 0.5 m apart (inference).
  - Capacity: decode and memory are top-256 (F-01, `TC/:454`; `SD/memory_manager.py:462-463`) and **GT is capped at 250 boxes per frame** (`MAX_BOX_COUNT = 250`, `SD/definitions.py:30`; `TC/:147`). Boxes beyond 250 are silently dropped in label order before ignore regions are added (`BBL:459-460,631-637`), so in a crowd scene + parked cars the surplus persons are neither targets nor ignores, i.e. **hard negatives** (see SC11-C1).
- **Tracking:** pedestrians move slowly and change direction; constant-velocity propagation (`SD/fusion_head.py:1555-1563`) is adequate per frame but ID switches in crowds depend on query identity, not on a gating distance (DC-Q-09). Top-256 eviction (F-32) bites first in crowds.
- **Matching tolerances:** loss ignore matching uses r-φ tolerance max(0.15·r, 1 m) radial and 1 m transverse (`SD/fusion_head_loss.py:192-193,606-620`); evil matches on 3D centre distance with thresholds 0.5/1/2/4 m (`EVC:126-137`; `EBS:191`). At 0.5 m a pedestrian prediction off by one s4 cell fails the strictest threshold.

### 1v5r (1 camera + 5 radars, online)

- Inside ±55.8°: camera at stride 32 (one cell = 27 mrad; table above) is the only class cue; a pedestrian beyond ~40 m covers half a cell (mono). The FC1 focal head (2D supervision, `TC/:473-482`) helps the camera features, but sampling is still one point per query.
- Outside ±55.8° (248.4°): radar only. Pedestrian returns are few, weak and CFAR-masked next to cars; RCS is a noisy class cue (`radar.md` §3.1). Radar queries come from the heatmap head with 8 m NMS on a 2 m grid (`TC/:396-405`), so a group of people within 8 m yields one radar proposal (inference).
- Learned queries are sparse (~10.4 m spacing, ~3.7 reachable per point); 32 radar queries + 256 learned + 192 memory = 480 tokens, decode 256, memory 192 (F-61): a crowd exceeds memory first.
- Subclass logits (Bicycle/Motorbike) from radar-only evidence outside the camera FoV are essentially a prior (hypothesis).
- On radar dropout, GT is filtered to the camera FoV (DC-R-06), so radar-only VRUs become negatives for 11 steps (F-64).

## 4. Expected behaviour today (hypotheses)

| Symptom | Setup | Mechanism | Severity | Confidence |
|---|---|---|---|---|
| Pedestrian recall drops faster with range than car recall | both (GT: beyond ~40 m in TV, ~100 m in FC1; 1v5r: beyond ~30-40 m) | sub-cell objects, single point, s32 dilution, F-10 leak | L2 medium, L4 high | medium |
| Centre error floor ~0.25-0.5 m for pedestrians without good camera evidence | GT | s4 0.5 m cells, no refinement | GT role high (CAP-35 asks ≤ 0.1 m) | medium |
| Merges (one box for two people) and missed persons in groups | both | sparse anchors, no NMS, one-to-one matching, radar NMS 8 m | L4 high | medium |
| Duplicate boxes on cyclists (rider + bicycle) or articulated groups | both | relation merge rule external; labels may differ between manual and auto | medium | low |
| FNs and wrong FP labels in very dense scenes (> 250 GT boxes) | both (training) | GT cap 250, surplus dropped without ignore | high in event/parking scenes | medium (mechanism confirmed) |
| Side/rear VRU missed or misclassified | 1v5r | radar-only, low RCS, CFAR masking | L4 high; L2 low (front-only protocols) | high |
| Night recall drop for VRUs | 1v5r strongly, GT weakly (lidar) | camera is the sole class cue in 1v5r | L2/L4 medium-high | medium |
| Bicycle vs motorbike confusion not measured in GT | GT | parent classes only | GT as teacher for 1v5r subclasses: medium | high |

## 5. Observing it in the workbench

- **Overview / Detections**: per-class TP/FP/FN with distance filter; BEV canvas with GT vs prediction for crowds.
- **FP / FN Investigation**: hypothesis badges *duplicate* (another TP within 1 m, same class), *localisation* (nearest GT 2-4 m), *class confusion*; evidence `lidar_points` vs `lidar_points_expected` (under-observed), `radar_points`, `radar_rcs_sum` (`../../docs/architecture/DEBUGGER_DESIGN.md` §6; `SENSOR_EXPLORER_DESIGN.md`).
- **Queries**: learned point coverage vs GT density; how many anchors lie within ±10 m of a crowd.
- **Sampling Microscope**: per-sensor contribution share for pedestrian queries (is s32 or the leak dominating?).
- **Missing:** no count of GT boxes dropped by the 250 cap (the collector does not log it, `BBL:459-460`); no night/illumination tags; no 1v5r capture; no per-class radar RCS histogram yet (planned Sensors tab).

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| Raise `MAX_BOX_COUNT` (e.g. 500-1000) or turn surplus boxes into ignore regions; log the number dropped | yes | yes | small | no hard negatives in crowds/parking lots | SC11-C1, F-01 |
| Data-dependent queries (lidar heatmap peaks for GT, finer radar/camera proposals for 1v5r) | yes (P1-1) | partly (radar K 32→64, lower NMS radius for small classes) | medium | one query per person in crowds | DC-Q-01, DC-Q-03 |
| Multi-point sampling with learned per-sensor weights (fix F-16 first); visibility mask (F-10) | yes | test QNN cost | medium | less dilution of small-object evidence | F-10, F-12, DC-F-05/06 |
| Finer camera level: GT FC1 stride 4, TV stride 8; 1v5r FC1 stride 16 | yes | yes (stride 16 already computed by the neck, DC-E-02) | small-medium | VRU recall at 40-100 m | DC-E-02 |
| Iterative reference refinement | yes | yes | medium | sub-cell centre accuracy | F-13 |
| Multi-z pillars or sparse voxel lidar backbone; height-above-ground feature | yes | n/a | medium-high | children/low VRUs separated from ground | DC-E-06, `lidar.md` §3.7 |
| Multi-sweep lidar and offline smoothing along tracks | yes | no | medium | denser VRU points, stable centres | DC-E-09, CAP-39 |
| GT: train subclasses (bicycle/motorbike/wheelchair) so GT can teach 1v5r | yes | consumer | small (config) + label check | fine-grained classes for 1v5r distillation | O4 in DC-R §5.2 |
| Radar: add SNR and per-pillar RCS max/sum features | 5v5r1l | yes | small (loader + QNN buffers) | weak-target reliability | F-60, DC-E-11 |
| Decide and document the rider/vehicle and unridden-bike conventions; align evil identities (Animal, WheelChair) with model classes | yes | yes | small | consistent labels and metrics | SC11-C2, SC11-C3 |

## 7. Experiments

**Data selection.** Frames with ≥ 20 Pedestrian/RidableVehicle GT boxes within 30 m (crowds); frames with > 250 GT boxes before the cap (count in the raw JBF annotations); manual-label subset (`alliance_manual_labels`, `EVC:107-115`) for VRU accuracy; night via mean image luminance (planned Sensors tab) or timestamp/sun elevation.

**Metrics.** Per-class AP and recall in 10 m bins 0-100 m (evil bins are 40 m, `EVC:167`; add finer bins); centre error p50/p95 for Pedestrian; merge rate (one prediction matched within 1 m of ≥ 2 GT) and duplicate rate; ID switches per pedestrian-minute; 1v5r per sector (`fc1` vs `radar-only`).

**Ablations.** A1: `MAX_BOX_COUNT` 250 vs 1000 (retrain short); A2: camera validity mask; A3: FC1 stride 8 vs 16 (1v5r) / 4 vs 8 (GT); A4: `_lidar_only` and `_camera_only` GT variants to see which sensor limits VRU recall (`05` §7.6); A5: radar NMS radius 8 m vs 4 m for the radar head (1v5r).

**Acceptance (proposal).** GT Pedestrian recall ≥ 0.95 within 50 m and centre error p95 ≤ 0.3 m against manual labels; merge rate ≤ 2% in crowd frames; 1v5r Pedestrian recall ≥ 0.9 within 40 m inside FC1 at night.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-98 (SC11-C1) | BUG/CFG | GT boxes beyond `MAX_BOX_COUNT = 250` per frame are silently dropped: `add_box` returns when the buffer is full, valid boxes are added before ignore regions, and nothing turns the surplus into ignores or logs it. In crowded or parking scenes the dropped objects become hard negatives in the loss and FNs are not counted in evaluation. | `SD/definitions.py:30`; `TC/:147`; `BBL:459-460,631-637` | Confirmed by reading; frequency of > 250 boxes unknown |
| F-168 (SC11-C2) | EVAL | evil's GT config defines an `Animal` identity and maps `WheelChair`, `Toy`, `Rider`, `BikeTrailer` into RidableVehicle, while the model's label set has only the 4 parent classes; the Animal identity can only produce FNs (if animal GT exists) and the RidableVehicle identity mixes object types the training labels may treat differently. | `EVC:34-77`; `DLU:19-30` | Confirmed config; whether animals occur in the GT stream not checked |
| F-169 (SC11-C3) | CFG/DOC | The DYO GT label processors load `UNRIDDEN_VEHICLES_TO_MASK` but disable the unridden-ridable-vehicle filter, and rider/vehicle merging is done by an external function whose rule is not in the repository. The convention for parked bicycles and riders is therefore undocumented for the GT model. | `LPD:380,509-511,604-608` | Confirmed (config); intent unknown |
| F-159 (SC11-C4) | ARCH | The radar heatmap head NMS radius (8 m on a 2 m grid) is class-agnostic; groups of VRUs within 8 m produce one radar proposal, so in the radar-only sector 1v5r depends on ~3.7 reachable learned queries per location for the rest of the group. | `TC/:396-405`; `queries_temporal/README.md` constants | Hypothesis |

# SC-09: Dense traffic exceeding query and memory capacity

**Levels:** L3 (traffic-jam pilot: multi-lane jams at 0-60 km/h, the main L3 ODD), L4/L5 (urban: parking lots, intersections, crowds, bus stations, toll plazas). L2 is less exposed: ACC/AEB need only the few objects in and near the ego path, but a capacity failure must not drop *those*. GT: must label all objects in range (CAP-36); a cap must never truncate · **Capabilities:** CAP-04, CAP-19, CAP-23, CAP-33, CAP-36, CAP-21, CAP-29 · **Setups:** GT, 1v5r

Path aliases as in `docs/ground_truth/09_code_navigation.md` and `../02_operating_conditions.md`, plus `BBL/` = `xtorch_common/src/xtorch_common/datasets/common/bev_box3d_loader.py`, `PAR/` = `SD/sparse_detection_parameters.py`.

Evidence labels: **(code)**, **(derivation)**, **(hypothesis)**, **(assumption)**. Frame spacing: training Δt ≈ 0.467 s (2.14 Hz; `docs/ground_truth/deep_dives/DD-06_temporal_dynamics.md` DD06-C1), 1v5r online ~15 Hz (owner).

---

## 1. Scenario and requirements

**What happens.** More objects lie within the detection range than the model has slots for: learned queries, memory tokens, decoded boxes, training GT slots. Range for both setups: x ∈ [−96, 192] m, y ∈ [−48, 48] m, 27,648 m² (`MM/configs/geometry.py:49-56,124-131`; `TC/:376-383`).

**How many objects (derivation, assumed geometry):**

| Scene | Assumption | Objects in range |
|---|---|---|
| Motorway jam, 2 x 4 lanes | 7 m per vehicle per lane, 288 m | 8 · 288/7 ≈ **330** |
| Motorway jam, 2 x 3 lanes + shoulder trucks | 7-18 m per vehicle | ≈ 200-250 |
| Urban arterial, 2 x 2 lanes, queues + parked cars both sides | 7 m moving, 5.5 m parked | ≈ 165 + 105 ≈ **270** |
| Parking lot (50% of the range area; 50% occupancy) | 1 car per 25 m² incl. aisles | 0.5 · 27,648/25 · 0.5 ≈ **275**; full lot ≈ 550+ |
| Pedestrian crowd (plaza, station, event) | 0.5 ped/m² over 2,000 m² | **1,000** |

So 250-550 objects is a realistic L3/L4 condition, not an edge case.

**Requirements** (`../01_levels_and_capabilities.md` §3.3, CAP-23):
- capacity 64-100 objects (L2+), 100+ (L3), 200-300+ (L4); GT: all objects in range, uncapped.
- **Graceful degradation:** when overloaded, keep the objects that matter (ego path, adjacent lanes, near field, VRUs; CAP-33) and drop far, static, already-safe objects first.
- IDs stay stable (CAP-19); new objects still get born quickly (CAP-21).

---

## 2. Physics and sensors

| Sensor | Dense-scene behaviour | Typical numbers |
|---|---|---|
| Lidar | The first row of vehicles occludes the rest; far rows get few points; point budget is not limiting | 10 Hz; occluded rows rely on roof/top points |
| Camera | Crowding and truncation: many overlapping 2D boxes; monocular depth ambiguity between rows | FC1 only for 1v5r (±55.8°) |
| Radar | Angular resolution of a few degrees: at 50 m, 3° ≈ 2.6 m, so vehicles in adjacent lanes merge into one cluster; slow/stationary jam traffic gives weak Doppler separation; multipath between vehicles | assumption (typical automotive radar) |
| Physics of occlusion | Dense = mutual occlusion (SC-08); objects flicker in and out of visibility | - |

Classic trackers degrade gracefully because their capacity limit is compute, not a fixed slot count. Query-based detectors have a **hard slot budget**. With set prediction, every slot competes for the objects, so overload shows up as missing objects, not as a slower system.

---

## 3. How the current models handle it (code-grounded)

### Capacity table

| Budget | GT | 1v5r | Evidence |
|---|---|---|---|
| Learned queries Q | 896 (one per 30.9 m², ~5.6 m spacing) | 256 (one per 108 m², ~10.4 m spacing) | `GT/model.py:222`; `TC/:413` default; derivation |
| Radar proposal queries R | 0 | 32, from a radar BEV heatmap with **8 m L1 NMS** (9x9 max-pool on a 2 m grid), score ≥ 0.01 | `PAR/:211-214`; `TC/:396-404` |
| Memory tokens M | 256 | **192** | `GT/model.py:221`; `R1/:359`; `S1/:387` |
| Token pool R+Q+M | 1152 | 480 | derivation |
| Decoded boxes (head, ONNX/QNN, metric) | 256 | 256 | `TC/:454`; `SD/head.py:208-213` |
| Savers / publishers | 300 (F-01) | 100 (F-67) | `GT/model.py:225`; `TC/:285` |
| Decoded = memory set? | yes (k = M = 256) | **no**: ranks 193-256 output once, never propagated (F-61) | `SD/fusion_head.py:160-161`; `SD/memory_manager.py:462-463` |
| Training GT boxes per frame | **250** | **250** | `SD/definitions.py:30`; `TC/:147` |
| Hungarian requirement N_GT ≤ pool | 250 ≤ 1152 | 250 ≤ 480 | `XE/matching/hungarian_matcher.py:196` |
| Track reservation in memory | none (`prioritise_tracks=False`) | none | `TC/:415`; F-32 |

### GT (5 cameras + reference lidar, offline)
- **Output ceiling 256** (300 in the saver path). In the 330-vehicle jam, at least 74 objects are never output (derivation). Recall drops by construction, and no score threshold can recover it (FN-1 in `07`).
- **Memory competition.** All 1152 tokens compete for 256 memory slots by score (`SD/memory_manager.py:462-478`). The winners are not only active tracks: duplicates (D-2), learned-query re-detections of tracked objects, and coasting tokens also compete. In a scene with ≥ 256 confident objects every frame, any track whose score dips below the 256th score is evicted with its ID (F-32). That gives ID churn even without occlusion.
- **Learned-query coverage** is sufficient at ~13 queries reaching each point (`04` §2.2) unless the learned reference points cluster (F-14, F-27).
- **Training labels are capped at 250 (new).** The box collector returns early once 250 in-range boxes are collected (`BBL/:459-460`). It adds valid boxes before ignore regions (`BBL/:632-638`).
  - In a frame with > 250 labelled in-range objects, the surplus boxes are **silently dropped**, in annotation order (not by distance or importance).
  - They are **not** converted into ignore regions (only invalid-label boxes and explicit ignore regions are masked, `BBL/:486-495,615-628`).
  - All ignore boxes are dropped from the box list as well, though their area mask was already set (`BBL/:615-628`).
  - Consequence: predictions on the dropped objects are unmatched and trained as **background**. Dense scenes teach the model to suppress real objects, and the suppressed set is arbitrary (hypothesis on effect; SC09-C1).
- Offline freedom is unused: GT could tile the range, run multiple passes, or raise every cap (no latency constraint).

### 1v5r (1 camera + 5 radars, online)
- **Learned queries are scarcer than objects** in dense zones: 1 per 108 m² vs one vehicle per ~25 m² of jam (7 m x 3.5 m). Reach ±10 m (`SD/fusion_head.py:1468`) gives ~3.7 queries per point at uniform spread (derivation). Neighbouring vehicles compete for the same few learned queries, so births in dense rows are slow.
- **Radar queries saturate.** 8 m NMS allows at most one proposal per ~18 x 18 m window, i.e. about one per 2-3 vehicles x 5 lanes in a jam, capped at 32 overall (`TC/:396-404`; `PAR/:211`). Radar proposals stop scaling with density far below 100 objects.
- **Memory 192 < 250 training GT < 256 decoded.** In the urban/jam scenes of §1:
  - at most 192 objects can be tracked;
  - up to 64 more are output for one frame with fresh IDs that vanish (F-61), which shows as ID flicker at 15 Hz (up to 64 x 15 = 960 one-frame IDs per second);
  - in training, memory cannot hold all supervised objects either.
- **Rate interaction (`02` §2.7).** Evictions are per-frame events, so at 15 Hz eviction and re-birth churn per second is ~7x higher than at 2.14 Hz. Self-confirmed ghosts (`02` OC-FP1/2) occupy memory slots, which is the OC-FN2 mechanism.
- **Sector/FOV.** Out-of-FOV GT handling under radar dropout (F-64) and FOV conventions (F-73) change how many targets are "in scope" per frame; KPIs per sector are not comparable across torch/QNN (F-68).
- **Cost.** Self-attention is O(N²) in N = 480 tokens; FFN dominates decoder MACs (F-81). Raising M to 256 adds 13% tokens (N = 544) and ~28% self-attention cost (derivation).

---

## 4. Expected behaviour today (hypotheses)

| Symptom | Mechanism | GT | 1v5r | Severity | Confidence |
|---|---|---|---|---|---|
| Recall ceiling in jams/parking lots | 256 decode (GT 300 saver); 192 memory (1v5r) | > 256 objects | > 192-256 objects | L3 jam pilot / L4 parking: high | high |
| Arbitrary objects missing, not the least important | score-only top-k; no range/zone priority | yes | yes | **critical if an ego-lane object is dropped** (CAP-33) | medium |
| ID churn / fragmentation without occlusion | eviction of active tracks (F-32); 1v5r one-frame IDs on ranks 193-256 (F-61) | moderate | high (worse at 15 Hz) | L3/L4 IDSW | high |
| Suppressed real objects in dense training scenes → low recall even below the cap | >250 boxes dropped as background (SC09-C1) | if label counts exceed 250 | same | moderate | medium (needs label count statistics) |
| Late births in dense rows | few learned queries per area (1v5r); radar NMS 8 m; over-wide suppression (`02` OC-FN1) | low | moderate-high | L3 cut-in from a jam row | medium |
| Duplicates waste capacity | no NMS; D-2 births next to tracked objects | moderate | moderate | amplifies all of the above | medium |
| Merged objects | radar resolution; one query for two close vehicles | low (lidar) | moderate | L3 lane assignment | medium |

---

## 5. Observing it in the workbench

- **Queries** tab: learned reference-point coverage vs GT density heatmap; score heat for all tokens.
- **Learned vs Tracked:** per-frame counts of learned vs memory slots among the decoded boxes.
- **Tracking:** evictions vs explicit deaths (F-32 split); ID births per frame.
- **Overview / worst frames:** sort frames by GT count; recall vs GT-count curve.
- **Missing:**
  - **memory occupancy card** per frame: active tracks / coasting / inactive / duplicates / background among the M slots, plus the 256th-score margin;
  - a **GT-cap overflow counter** (labelled in-range boxes > 250 and what was dropped);
  - 1v5r ranks 193-256 marker (decoded but not propagated);
  - radar-proposal count vs NMS saturation per frame.

---

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect | Links |
|---|---|---|---|---|---|
| **Raise or remove the 250 label cap; overflow → ignore regions, never background** | **yes (P0)** | yes | S | Stops training the model to suppress real objects in dense scenes | SC09-C1/C2 |
| Decode K = memory M (no output-once IDs) | yes | **yes (P0)**: K = 192, or M = 256 | S | No ID flicker; "decoded = memory" invariant restored | F-61, F-67 |
| **Reserved memory for active tracks** (`prioritise_tracks` + F-66 fix) with eviction by priority (age, zone, class) instead of raw score | yes | yes | S-M | No implicit death of confirmed tracks; graceful degradation | F-32, F-66 |
| **Zone/importance-aware selection**: memory and decode priority = score x w(zone), ego path / adjacent lanes / near field / VRU first | optional | **yes** | S | When overloaded, the objects that matter stay (CAP-33) | CAP-33 |
| Larger M and K (GT 512+; 1v5r 256) | **yes** | yes if latency allows (+13% tokens) | S (config) | Higher ceiling | DC-Q-05 |
| More learned queries or **data-dependent query selection** (top-k from an encoder/radar heatmap, two-stage like Deformable DETR / DINO) | yes | yes: replace part of the 256 static queries by heatmap proposals | M | Queries go where objects are; density-adaptive | DC-Q-01/03, F-13/F-14 |
| Radar NMS radius 8 m → 2-4 m and more radar proposals (32 → 64) | - | yes | S | Radar queries scale with jam density | `TC/:396-404` |
| Duplicate cleanup before memory (score-aware, class-aware NMS or de-dup of births next to active tracks) | yes | yes | S | Frees slots taken by duplicates | D-2, `07` §6.3 |
| **Offline tiling / multi-pass**: split the range into overlapping tiles, run each with full capacity, merge | **yes** | no | M | Effectively unlimited capacity for labelling | CAP-36/39 |
| One-to-many auxiliary matching (H-DETR / Group-DETR style) for faster convergence in crowded scenes | yes | yes (training only) | M | Better recall in crowds at the same slot count | DC-T-03 |
| Dense-scene oversampling in training (sample weights by GT count) | yes | yes | S | More training signal where capacity binds | F-71 (hook currently a no-op) |

---

## 7. Experiments

**Data selection.**
- Frames by labelled in-range object count: ≥ 150, ≥ 192, ≥ 250, ≥ 300.
- Scene tags: jam, parking lot, crowd, toll plaza.
- Label statistics first: the share of frames whose annotation lists > 250 in-range boxes. This tells whether SC09-C1 is real in the data.

**Metrics.**
- Recall vs object count, overall and **in the ego path / adjacent lanes / near field** (CAP-33).
- Eviction rate (tracks leaving memory with misses ≤ 4) per track-minute.
- IDSW/h, one-frame-ID rate (1v5r ranks 193-256).
- Memory occupancy breakdown; duplicate share of decoded boxes.
- Birth latency of objects entering dense rows.
- 1v5r at 2.14 Hz and at 15 Hz (`02` §5).

**Ablations.**
1. Re-decode with K ∈ {192, 256, 300, 512} on the same raw outputs (debugger, no retraining; F-01 test).
2. `prioritise_tracks` on (with the F-66 fix).
3. Zone-weighted selection.
4. M ∈ {192, 256} for 1v5r (retrain, latency check on QNN).
5. Label cap 250 → 600 with overflow-as-ignore (retrain).
6. Radar NMS 8 → 4 m.

**Acceptance (proposal).**
- L3 jam (≤ 330 objects): ego-lane and adjacent-lane recall in dense frames within 2 points of sparse frames; no confirmed-track eviction in those zones; IDSW/h not worse than in sparse traffic.
- GT: no truncation, i.e. output and label capacity ≥ the maximum annotated count.

---

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-98 (SC09-C1) | BUG/DATA | Training labels are capped at `MAX_BOX_COUNT = 250` by an early return in the box collector. Surplus in-range boxes are dropped in annotation order and **not** converted to ignore regions, so predictions on them are trained as background. Dense scenes teach suppression of real objects | `SD/definitions.py:30`; `TC/:147`; `BBL/:459-460,632-638,486-495` | Confirmed (code); frequency in data unknown |
| F-98 (SC09-C2) | BUG (minor) | When valid boxes reach the cap, all ignore boxes are dropped from the box list as well (they are added after the valid boxes). Their area mask is already set, but any consumer of ignore boxes (F-24, ignore matching in the loss) loses them | `BBL/:615-638` | Confirmed (code); impact depends on which consumer reads the list vs the mask |
| F-159 (SC09-C3) | ARCH (1v5r) | Radar proposals cannot scale with density: 8 m L1 NMS (9x9 max-pool on a 2 m grid) allows about one peak per 18 x 18 m, capped at 32 proposals | `TC/:396-404`; `PAR/:211-214` | Confirmed (code); effect hypothesis |
| F-61 (SC09-C4) | ARCH (1v5r) | Learned-query density is 1 per 108 m² (256 queries over 27,648 m²) vs ~1 vehicle per 25 m² in a jam; combined with M = 192 < 250 supervised GT, dense scenes exceed both detection and tracking capacity | `TC/:413`; `R1/:359`; `SD/definitions.py:30` | Confirmed (derivation) |
| F-32 (SC09-C5) | ARCH | Selection into memory and decode is score-only with no zone, range or class priority, so overload drops arbitrary objects rather than the least important ones | `SD/memory_manager.py:462-478`; `SD/fusion_head.py:160-161,1222-1230` | Confirmed (code) |

# SC-04: False positives from clutter and ghosts (radar multipath, mirror ghosts, sign bridges, tunnels, lidar blooming/spray/exhaust, camera reflections)

**Levels:** L2 (phantom braking in ACC/AEB is the most visible customer-facing failure), L3 (highway ALKS: a confident FP in the ego lane forces an unneeded braking or take-over request), L4/L5 (no driver fallback, so every confident FP is either a hard brake or a blocked manoeuvre) · **Capabilities:** CAP-xx for detection precision at high confidence, existence/confidence calibration, track confirmation, sensor-consistency (IDs assigned in `../01_levels_and_capabilities.md`) · **Setups:** GT, 1v5r

Aliases as in `../../docs/ground_truth/11_findings.md` and `../../docs/ground_truth/09_code_navigation.md`: `MM/`, `SD/`, `TC/`, `GT/`, `R1/`, `S1/` (= `V5/`), `XC/` = `xtorch_common/src/xtorch_common/`, `RFT/`, `DCA` = `SD/deformable_cross_attention.py`, `EV/` = `evil/src/evil/config/configs/prototypes/dynamic_objects/`, `AF/` = `SD/autolabel_filter/`. Everything is static reading of the read-only reference; **effects are hypotheses unless marked measured**. No metric was run.

**Owner framing.** This study is about **confident** false positives: a box with score above the operating threshold that is either born as a track (score ≥ 0.35, `TC/:421`) or survives evil's F1-optimal threshold. Low-score clutter that never crosses the threshold is a recall/compute issue, not a safety issue.

---

## 1. Scenario and requirements

**What happens on the road.**

| Sub-scenario | Typical location | Primary sensor that produces the FP evidence |
|---|---|---|
| Mirror ghost behind guardrail, wall, noise barrier or truck side | highway, tunnels | radar |
| Double-bounce ghost (≈ 2x range, ≈ 2x v_r) | close following of trucks | radar |
| Sign bridge / gantry / bridge underside / tunnel entrance projected onto the road | highway gantries, overpasses | radar (no or poor elevation), lidar only if the structure is below z = 5 m |
| Static roadside clutter: poles, manholes, cans, drainage grates, crash attenuators | everywhere | radar |
| Blooming halo around retro-reflectors (signs, plates, road studs, vests) | everywhere, worst at night with headlights | lidar |
| Spray behind wheels on wet road, snow plumes, cold exhaust | highway in rain, winter | lidar (and camera, less) |
| Reflections: wet-road mirror images, glass facades, vehicles on car carriers, vehicle images on billboards/trailers | urban, highway | camera |
| Vegetation, flags, rotating fans (moving clutter, random Doppler) | rural, urban | radar |

**What each level expects** (KPIs; values are working assumptions for this study, not taken from a standard):

| Level | Expectation | KPI proposal |
|---|---|---|
| L2 | No phantom braking from ghosts in ego lane; FP in adjacent lanes tolerable if not confirmed as track | confident in-lane FP rate per 1000 km (target order of 1 or below for AEB-relevant FPs); track-confirmed FP rate in ego corridor 0-150 m |
| L3 | Same, plus no confident FPs that trigger lane-change blocking at 0-100 m rear/side; FP must not persist (track death within 1 s after evidence stops) | precision at the operating point ≥ 0.99 for PassengerCar/LargeVehicle in 0-120 m (assumption); FP track lifetime p95 |
| L4/L5 | All of the above in all ODD weather; FP that is persistent across > 1 s is a safety event | FP-track-seconds per hour; calibrated existence (ECE) per range bin |

Standards that frame this: SAE J3016 (2021) for levels; ISO 21448:2022 SOTIF (ghosts and clutter are textbook *triggering conditions*, and unintended braking from a false object is the canonical SOTIF hazard); UNECE R157 ALKS (2021, amendments 2022) for L3 highway; UNECE R152 AEBS for the L2 false-activation concern. NHTSA opened a preliminary evaluation into phantom braking of a series L2 system in 2022, which shows the customer and regulatory weight of this failure (cited as context only).

## 2. Physics and sensors

Details in `../../docs/sensors/radar.md` §3.4 (ghosts), §3.7 (clutter), §3.8 (elevation), `lidar.md` §3.1 (blooming), §3.3 (spray/exhaust), `camera.md` §1.1, §1.7.

**Radar (1v5r; GT `_5v5r1l` only).**
- Mirror ghost: position mirrored across the reflector line, Doppler consistent with mirrored motion, plausible `v_r_og`, no lidar/camera support, typically in a "lane" outside the road boundary (`radar.md` §3.4 table).
- Double bounce: ≈ 2x range at the same azimuth, ≈ 2x v_r; appears when following a truck at 10-30 m.
- Sign bridge / overhead structure: static (`v_r_og` ≈ 0), high RCS (specular steel), in-lane, because the elevation is unmeasured or coarse and `z` is normalised over ±15 m so it carries little signal (`MM/components/radar/nn/voxelizers/radar_pypillars_voxelizer.py:126-128`; `radar.md` §3.8).
- Angle resolution ≈ 10° for a 12-channel array vs ≈ 0.6° for 192 channels (`radar.md` §1): lateral error R·σ_θ ≈ 0.87 m at 50 m for 1°, so a gantry leg at the road edge and a car in the shoulder are not separable by angle at range.
- Accumulation: 6 scans per sensor in a 0.6 s window (`radar_pypillars_voxelizer.py:206-235`), so one ghost hit persists in the input for up to 0.6 s even if it appears in a single scan.
- Point budget: truncation at 100,000 points (F-59) bites exactly in clutter-rich scenes (tunnels, guardrails); which points survive depends on PCD order (unknown, `radar.md` §0.2).
- Missing information: SNR, three quality flags, raw `radial_velocity` and the ambiguity interval are in the PCD but not loaded (F-60; `ADEF/:62-67`). A low-SNR sidelobe ghost and a high-SNR real target look the same to the model apart from RCS.

**Lidar (GT).**
- Blooming: saturated retro-reflector plus halo at the same range (arc of pillars at one radius in BEV); range walk; widened rear faces by tens of cm (`lidar.md` §3.1).
- Spray/exhaust: dense low-intensity cloud 0.3-2 m high behind wheels; classic highway lidar FP and box-lengthening source (`lidar.md` §3.3).
- Overhead structures above z = 5 m are cut by the PointPillars volume z ∈ [-5, 5] m (`MM/configs/geometry.py:124-131`), so a gantry is mostly invisible to lidar while it is visible to radar and camera. Low signs and bridge piers remain.
- **Caveat that dominates every GT lidar statement:** F-58 (Loomy `delta_t = NaN`, any-NaN invalidation) may mean the GT lidar input is empty. If it holds, GT is camera-only in practice, and lidar-based FP mechanisms below are moot while camera depth errors dominate.

**Camera (both).**
- Reflections and pictures of vehicles are semantically correct "cars" in 2-D; the error is depth/3-D placement. Wet-road mirror images appear below the horizon at plausible image rows (camera FP at the right azimuth, wrong range).
- With single-point sampling (F-12) a 3-D query point that projects onto a reflected car's pixels gets "car" features regardless of its true depth; there is no epipolar or multi-view check unless two cameras overlap (GT TV overlaps are small, 1v5r has one camera).

## 3. How the current models handle it (code-grounded)

### GT (5 cameras + reference lidar, offline)

| Mechanism | Code | FP relevance |
|---|---|---|
| Fusion is a **fixed sum** of 7 sampled maps (5 cameras + 2 lidar levels), no learned per-sensor or per-query weights | `TC/:338,431` (`cross_attn_compute_weights=False`); `DCA:603-610` (F-12) | A strong single-sensor sample (blooming lidar pillar, reflected car in one TV camera) enters the token unattenuated. There is no structural "agreement" requirement; the decoder must learn disagreement from summed features. |
| Out-of-view cameras add `ReLU6(calib_embed)` | `SD/head.py:790-791`; `DCA:687-701`; F-10 | 3-4 constant leak terms per query (a query sees 1-2 of 5 cameras). "Camera sees empty road" (evidence against an object) and "camera cannot see" (no evidence) are confounded, so camera counter-evidence against a lidar artefact is weakened, especially at FOV borders. |
| One sampling point per query and layer; no iterative refinement | `SD/sparse_detection_parameters.py:55`; `SD/fusion_head.py:1464-1468` (F-13) | The query cannot look around the box to check extent consistency (e.g. a spray cloud has no rear face, a ghost has no lidar contour). |
| No NMS, no forward threshold: 256 boxes always decoded | `SD/fusion_head.py:559-560`; `../../docs/ground_truth/07_inference_and_tracking.md` FP-1 | Any clutter box above evil's F1-optimal threshold is a reported FP; duplicates are suppressed only by learning. |
| **Ghost GT filter** removes listed boxes (become background, not ignore) | `TC/:321` `gt_filter_path="sign_bridge_ghosts_in_training.json"`; `SD/gt_filter.py:180-252`; `SD/data_converter.py:102-104` | It cleans **labels**, not radar or lidar points. Listed autolabel ghosts become negatives: the model is trained *not* to fire there. Matching bugs F-25 (`abs(sum(diff))`, `.item()` on multi-match, `SD/gt_filter.py:203-221`) and F-26 (in-place mutation, applied at eval) apply. |
| Ignore regions mask only classification loss of unmatched predictions, radial tolerance 15% of range | `SD/fusion_head_loss.py:192,604-607,742`; F-85 | At 192 m an ignore box silences unmatched predictions over ±28.8 m radially: clutter FPs near rejected autolabels are never pushed down (FP-5 in `07`). |
| Temporal memory: top-256 tokens carried, constant-velocity propagation, coast in [0.25, 0.35), death after > 4 misses | `SD/memory_manager.py:462-463`; `SD/fusion_head.py:1558-1563`; `TC/:421-423` | **FP persistence**: once a clutter box is born, its memory token keeps its content embedding (FP-2 "ghost continuation", `SD/fusion_head.py:1314-1332`) and needs 5 low-score frames to die. |
| Radar | default GT has none; `_5v5r1l` has radar but the radar head is off (`GT/:301,529`) | Radar ghosts enter GT only in `_5v5r1l` through the summed radar BEV sample. |

**The ghost list in numbers** (read from `AF/sign_bridge_ghosts_in_training.json`, 3.75 MB, parsed outside the reference with a read-only script):
- 2,354 sequences; per sequence one `metadata` record, one `num_static_objects` record, and either track-id entries or centre entries.
- 1,860 **track-id** entries with `object_class` and `mean_shell_point_count`: PassengerCar 1,333, Truck 334, LargeVehicle 110, OtherLargeVehicle 49, RidableVehicle 19, Bus 9, Train 5. `mean_shell_point_count` quantiles (min/25/50/75/95%): 0 / 0.5 / 2.6 / 29.8 / 549. Most removed labels have almost **no lidar support**, which is how the list was presumably built (inference: an offline lidar-support cross-check over static autolabels).
- 5,744 **centre** entries (`frame_idx`, `timestamp_ns`, `x_world`, `y_world`, `z_world`): median x 87 m (5-95%: -57 to 168 m), median y -0.1 m (5-95%: -13.8 to 21.3 m), median z 0.9 m. Frame-to-frame dx/dt has median -23 m/s, i.e. the "world" coordinates behave like ego-relative positions of static objects approached at highway speed (inference; see candidate SC04-C2).
- Metadata of listed sequences: road type highway 1,751 / urban 248 / highway_ramp 212 / rural 141; time Day 1,747 / Night 427 / Dusk 89 / Dawn 77; precipitation None 1,779 / Rain 219 / HeavyRain 173 / Snow 99 / HeavySnow 72; atmospheric RoadSpray 96, Fog 30; `task_info` "auto" 2,333 of 2,354.

Reading: the autolabeller (which is a GT-family model; inference) produced confident static PassengerCar/Truck boxes, mostly on highways, mostly in or near the ego corridor at 50-170 m, with nearly no lidar points. That is **direct evidence that the offline pipeline itself has a confident static-ghost FP mode** at sign bridges and similar structures, and that the fix applied so far is label-side only.

### 1v5r (1 camera + 5 radars, online)

| Mechanism | Code | FP relevance |
|---|---|---|
| **Radar queries from the radar heatmap**: top-32 heatmap peaks (NMS 8 m on a 2 m grid, threshold 0.01) become positional queries, content zero | `SD/head.py:241-307`, `:283-304`; `TC/:396-405`; `R1/:353`; `SD/sparse_detection_parameters.py:211-214` | Radar clutter is converted into **query placement**. A guardrail or gantry line yields peaks every 8 m; with a 0.01 threshold, almost every top-32 slot is filled in clutter-rich scenes (hypothesis), so the decoder spends its data-dependent queries on clutter and each one is one cross-attention step from a confident box. No velocity or Doppler is attached to the query (`radar.md` §5). |
| Radar head trained with focal loss on BEV GT; proposals decoded under `no_grad` | `SD/bev_auxiliary_head.py:57-78`; `SD/head.py:455-461`; `SD/task.py:657-663` | The heatmap head learns "where are objects" from radar only; it has no negative signal from the camera. Ghost GT boxes removed by the label filter become heatmap negatives, but only on listed sequences. |
| Fixed sum over **2 maps** (FC1 + radar) | `TC/:338`; `DCA:607-610`; `../../docs/design_study/fusion_decoder/README.md` DC-F-06 | Inside the ±55.8° FC1 FOV the camera can only *add* features; it cannot gate radar down. Outside the FOV the camera term is the constant `ReLU6(e_FC1)` (F-10), so 248.4° of the 360° azimuth (`../../docs/design_study/1v5r/README.md` DC-R-05) is effectively **radar-only evidence plus a constant**. A radar ghost in the rear/side sector has no possible counter-evidence. |
| Radar expander bias | `SD/head.py:169-176` (fusion candidate C-3) | Out-of-range radar samples add a constant `b_r2`; small extra bias. |
| Radar features: `v_r_og`, RCS, `delta_t`, xyz, pillar counts; no SNR/quality/LoS | `ADEF/:62-67`; `radar_pypillars_voxelizer.py:41-58`; F-60 | Doppler is present but its direction (sensor line of sight) is not (R-2 in `radar.md` §3.6), so a Doppler-consistency test (§3.11) cannot be learned exactly. |
| Ghost GT filter is shared | `TC/:321` (S1 and R1 use `TC`) | Same label-side cleanup. 1v5r labels come from the Loomy `ada` catalogue (DC-R §3.3), so the list coverage for 1v5r sequences is unknown. |
| Memory 192 tokens; decode 256; 64 boxes output once (F-61); same tracker thresholds | `S1/:387`; `R1/:359`; `TC/:421-423` | Persistent ghost tracks carried with constant velocity. If 1v5r runs at ~15 Hz but was trained at ~2 Hz (`../02_operating_conditions.md`, owner, to verify), death after > 4 misses is 0.33 s at 15 Hz instead of 2.5 s at 2 Hz: FPs die faster in wall time but each frame re-samples the same 0.6 s radar accumulation, so a ghost that is in the input for 0.6 s can be re-confirmed for ~9 frames (derived). |
| Radar dropout path | F-56, F-62, F-64 | Training sees radar queries generated from zeroed features in ~10% of samples, and radar-only tracks become hard negatives during simulated outages; this trains the classification head on a distribution never seen at inference and could shift its calibration in either direction (hypothesis). |

## 4. Expected behaviour today (hypotheses)

| ID | Symptom | Setup | Mechanism | Severity per level | Confidence |
|---|---|---|---|---|---|
| H4-1 | Confident static in-lane PassengerCar/Truck FP at 50-170 m under gantries/bridges | GT | Evidenced by the ghost list (2,354 autolabelled sequences); mechanism likely camera-driven or radar-driven depth errors with almost no lidar support (consistent with F-58) | L2 high (phantom braking at long range is usually filtered by AEB logic, less so for ACC), L3/L4 high | **Medium-high** (data evidence that it existed in autolabels; current GT not measured) |
| H4-2 | Same in 1v5r, plus off-road FPs mirrored behind guardrails | 1v5r | Radar heatmap peak → radar query → fixed-sum token with radar-only evidence; camera cannot veto (sum) or is absent (out of FOV) | L2 medium (off-road), L3 high (lane-change blocking in side/rear sectors) | Medium |
| H4-3 | FP rate in the radar-only sector (|az| > 55.8°) higher than in the FC1 sector at equal range | 1v5r | F-10 constant + no camera evidence | L3/L4 high (rear/side objects drive lane change) | Medium; directly testable with `fov_metric_ranges_deg` (`R1/:369-375`) |
| H4-4 | Double-bounce ghost at 2x range behind a followed truck, with 2x speed | 1v5r | Radar point with plausible `v_r_og`; no LoS feature to test consistency | L2 medium, L3 medium | Low-medium |
| H4-5 | Lidar spray FP behind trucks in rain, or rear box extension by 0.5-2 m | GT (only if F-58 does not hold) | spray points summed into lidar s4/s32 samples; no weather tag | L4 high (labels for training online models inherit it) | Low (depends on F-58) |
| H4-6 | Blooming halo FP near signs at night | GT (only if F-58 does not hold) | high-intensity arcs | low-medium | Low |
| H4-7 | Camera reflection FP (car carrier, wet-road mirror) at wrong depth | both | single-point sampling, no epipolar check, fixed sum | L2 low-medium, L3+ medium | Low (not observed) |
| H4-8 | **FP persistence**: once born, clutter FPs survive several frames (track-confirmed) | both | FP-2 ghost continuation; coasting in [0.25, 0.35); memory top-k does not favour evidence | All levels: converts a single-frame FP into a track | Medium (mechanism confirmed, rate unknown) |
| H4-9 | Far-range clutter FPs near ignore boxes not penalised in training | both, GT more | F-85 (±28.8 m at 192 m) | L3 medium | Medium (mechanism confirmed) |

## 5. Observing it in the workbench

Available (GT capture layout only):
- **FP/FN Investigation (tab 3)**: FPs ranked by score, i.e. confident errors first. Hypothesis codes that matter here: `background` (no GT within 4 m), `temporal_carryover` (memory slot whose parent was not a TP; this is H4-8), `fov_border` (valid in ≤ 1 camera; F-10), `ignore_region` (H4-9) (`backend/gtdebug_backend/hypotheses.py:20-27`). The "Query origin and lineage" card shows whether the FP came from a learned or memory query; the "Sensor contributions" card shows the norm share per sensor and per-camera validity, which is the direct readout of "single-sensor evidence" (`../../features/fp_fn_investigation.md`).
- **Sampling Microscope** (`detailed` capture): `sensor_norm` per map and `cam_valid` per camera; a leak shows as non-zero norm on invalid cameras (DC-F-02).
- **Tracking analysis (tab 8)**: FP track lifetime, birth/death reason (miss rule vs eviction).
- **Run comparison (tab 9)**: before/after a mitigation on the same frames.
- evil already produces `false_positives_analysis` with the 200 worst frames at confidence 0.6 (`EV/offline_ground_truth.yml:217-225`; `EV/offline_multimodal.yml:265-273`): use it to seed scene lists.

Missing:
- **Sensor data explorer (W5, planned)**: per-object `radar_points`, `radar_rcs_sum`, `radar_snr_max`, `radar_doppler_consistency`, `lidar_points` vs expected, and the planned hypotheses `radar_ghost_candidate` and "lidar blooming candidate" (`../../docs/architecture/SENSOR_EXPLORER_DESIGN.md`). Without it there is no evidence card that says "radar-only, Doppler-inconsistent".
- **1v5r capture**: the adapter assumes N = 1152, M = 7; radar-query slots `[0, 32)` have no slot type, so "FP born from a radar query" cannot be shown (DC-Q-03).
- **Ghost-filter visibility**: which GT boxes the filter removed is not captured (only a counter, `SD/gt_filter.py:236-238`).

## 6. Improvements

| Improvement | GT (offline) | 1v5r (online) | Effort | Expected effect (hypothesis) | Links |
|---|---|---|---|---|---|
| **Verify F-58 first** (lidar NaN) | decides whether GT lidar contributes at all | - | S (1-minute check) | If confirmed, fixing it removes the low-lidar-support ghost mode at its root | F-58, I-01 |
| Camera validity mask after the embedder | mask 3-4 leak terms per query | removes constant in the 248° radar-only sector; camera counter-evidence becomes meaningful at FOV borders | S + retrain | fewer FOV-border and radar-only FPs | F-10, DC-F-02, P0-3 |
| **Learned per-sensor, per-query weighting** | softmax weights, multi-point (after F-16 fix) | `compute_weights=True`, `avoid_softmax=True` (ReLU6 gates), init bias b = K = 2 to match the fixed-sum scale | S-M, QNN check | camera can down-weight radar at gantries; radar can down-weight a reflected car in camera | F-12, F-16, DC-F-06 |
| **Sensor-consistency requirement for confident output** | offline: require lidar support (points in shell ≥ N, class/range dependent) *or* two-camera agreement before a box is accepted as label; demote others to ignore/review | online: a learned consistency head (or rule) that caps score of radar-only boxes inside the FC1 FOV when the camera disagrees | M | targets H4-1/H4-2 directly; offline it is exactly the cross-check that produced the ghost list, run systematically | ghost list stats above; I-21 |
| **Doppler-consistency check** | for `_5v5r1l` and for label QA: residual of in-box `v_r_og` vs box velocity on LoS | auxiliary loss and a score feature; needs LoS features (sensor-relative azimuth or sensor-id embedding) | M | suppresses mirror and multipath ghosts with inconsistent Doppler | `radar.md` §3.11; I-09, I-14; H-5 |
| Radar query hygiene | n/a | (a) per-sample masking under dropout (F-56); (b) raise threshold 0.01 → 0.05-0.1 and/or ROI-pooled content (`radar_query_roi_pooling`, implemented, off); (c) velocity-aware queries | S-M | fewer clutter-seeded queries; better confidence calibration | DC-Q-03, I-13 |
| **Ghost-aware training: hard negatives vs ignore** | keep listed ghosts as **negatives** where the list is precise (high RCS static, ≤ 2 lidar points); use **ignore** for uncertain ones; fix F-25/F-26 | same; extend list to 1v5r sequences | S | negatives teach suppression; ignore protects against wrong list entries | DC-T-01; P0-6 |
| Synthetic ghost augmentation | inject mirrored radar points behind detected guardrails without GT (for `_5v5r1l`) | same; also double-range copies of followed vehicles | M-L | teaches suppression of unseen ghost geometries | I-25, R-5 |
| Ghost tag / static-boundary features | static radar grid map as extra BEV channel | same, if QNN budget allows (one extra input map) | M | road-boundary context for off-road ghosts | `radar.md` §3.7, §4 |
| Load SNR and quality flags | for `_5v5r1l` | per-point features | M | low-SNR sidelobe ghosts separable | F-60, I-08 |
| Lidar artefact tags | bloom candidate, DROR isolation flag as features (not deletion); ego crop | - | S-M | fewer spray/bloom FPs | I-19, I-20, I-29 |
| Calibration and time sync | per-recording lidar-camera and radar-lidar alignment check; exclude bad recordings | per-sensor ego-Doppler residual (mounting yaw, time offset) as data filter | S | removes systematic offsets that look like ghosts | I-03, I-27 |
| **Track confirmation instead of single-frame birth** | offline: bidirectional confirmation (object must be supported in ≥ k of n frames, past and future) | existence probability with P_D-aware misses (H-4) instead of 0.35/0.25/4; Doppler-gated association (H-5) | M | breaks FP persistence (H4-8) | I-11, H-4, H-9 |
| Offline cross-checks for GT | multi-sweep lidar accumulation, RTS smoothing with rigid size, TTA/ensembles; flag boxes whose evidence is single-sensor; reuse the existing OWLv2-vs-GT frame-quality filter on FC images (`MM/scripts/dyo/filter_data_quality/README.md`) as an independent camera detector for "no vehicle visible here" checks on in-FOV static boxes | - | M | GT FPs do not leak into online training labels | I-10, I-12, P2-8 |
| Consumer-specific ignore tolerance | `max(1 m, 0.03 r)` | `0.10 r` | S | far-range FPs penalised again | F-85, DC-T-02 |

## 7. Experiments

**Data selection.**
1. The 2,354 sequences in `AF/sign_bridge_ghosts_in_training.json` (keys are split hashes, matching `metadata.split_hash`); prefer the 5,744 centre entries for frame-exact ghost positions.
2. evil `false_positives_analysis` worst 200 frames at confidence 0.6, per run.
3. Loomy metadata filters: `road_type in {highway, highway_ramp}`; tunnels and gantries if a map layer exists (not found in the reference; inference).
4. 1v5r: per-sector split with the existing `fov_metric_ranges_deg` (`fc1` vs `radar-only`).

**Metrics.**
- Confident-FP rate: FPs with score ≥ tracker birth (0.35) and ≥ evil F1 threshold, per frame and per km, in range bins 0-40-80-120-160-200 m (evil bins `EV/offline_ground_truth.yml` `bin_limits`).
- FP-track-seconds and FP track lifetime p50/p95 (tracking analysis).
- Share of FPs with single-sensor evidence: norm share > 0.8 for one sensor (Sampling Microscope), split by `fov_border`.
- Precision at fixed recall in the ego corridor (|y| < 2 m) for GT and 1v5r.

**Ablations.**
- A1 (GT): run the F-58 check; if confirmed, compare GT with `delta_t = 0` vs current on ghost sequences.
- A2 (both): camera validity mask (P0-3) on/off: FP rate by number of cameras seeing the box, and (1v5r) by sector.
- A3 (1v5r): radar query threshold 0.01 / 0.05 / 0.1 and K = 32 vs 16; ROI pooling on/off: recall vs confident-FP rate in the radar-only sector.
- A4 (1v5r): `compute_weights=True, avoid_softmax=True` fine-tune; check QNN accuracy.
- A5 (both): ghost labels as negative vs ignore vs not filtered (three retrains on the same budget); measure FP at listed positions in held-out ghost sequences.
- A6 (1v5r, eval only): `drop_radar_in_inference=True` (`SD/head.py:974`): if ghost FPs vanish while camera-visible TPs remain, the FP is radar-seeded.

**Acceptance criteria (proposal).** Confident in-lane FP rate on ghost sequences reduced by ≥ 50% at ≤ 2% recall loss for PassengerCar/LargeVehicle in 0-120 m; FP track lifetime p95 ≤ 1 s; no regression on `alliance_manual_labels`.

## Candidate findings

| ID | Cat | Finding | Evidence | Status |
|---|---|---|---|---|
| F-26 (SC04-C1) | EVAL | The ghost list covers 2,354 sequences named "in_training"; evaluation sequences not on the list keep their autolabelled sign-bridge ghosts, so a model that correctly suppresses a ghost is scored FN and a model that reproduces it is scored TP. Combined with F-26 (training filter applied at eval) the eval GT is cleaned only where the list happens to cover it. | `TC/:321`; `AF/sign_bridge_ghosts_in_training.json` (file name, 2,333 of 2,354 sequences `task_info = auto`); F-26 | Hypothesis (coverage of eval splits not checked) |
| F-25 (SC04-C2) | BUG (potential) / DOC | Centre entries are named `x_world/y_world/z_world` but are matched against per-frame `box_center` with `abs(sum(diff)) <= 1e-5` (`SD/gt_filter.py:203-206`). Their frame-to-frame dx/dt (median -23 m/s) fits ego-relative coordinates of static objects. If they are ego-relative, the naming is misleading; if they are truly world-frame, none of the 5,744 centre entries can match. Either way, `abs(sum)` (F-25) lets unrelated boxes match when coordinate differences cancel. Separately, the 1,860 track entries use `object_id` values of order 10^18 (e.g. 3851486075707728502), matched by `torch.isin` against `per_sequence_track_id` (`SD/gt_filter.py:181-187`); that the Loomy loader fills `per_sequence_track_id` with the same identifier was not verified (the generic loader comment says "same as global instance id", `XC/datasets/common/bev_box3d_loader.py:912`). | `SD/gt_filter.py:115-129,181-221`; JSON statistics above | Hypothesis; check the `boxes_removed` log counter (`SD/gt_filter.py:236-238`) against the expected count per epoch |
| F-159 (SC04-C3) | ARCH | Radar query threshold 0.01 with 8 m NMS on a 2 m grid lets linear static structures (guardrails, gantries, tunnel walls) occupy most of the 32 radar query slots; queries carry no Doppler, so the decoder cannot separate static clutter seeds from stopped vehicles at query level. | `SD/sparse_detection_parameters.py:211-214`; `TC/:396-405`; `SD/head.py:283-304` | Hypothesis (needs 1v5r capture of proposals) |
| F-160 (SC04-C4) | ARCH | The ghost list carries per-object `mean_shell_point_count` and `num_static_objects`, i.e. an offline lidar-support criterion already exists, but it is used only to delete labels once; nothing in training or evaluation uses lidar support or single-sensor evidence as a confidence feature or acceptance rule. | JSON record types; `SD/gt_filter.py` uses only track id / centre | Confirmed (by reading) |

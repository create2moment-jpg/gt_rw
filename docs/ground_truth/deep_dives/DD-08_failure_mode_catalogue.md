# DD-08 Failure-mode catalogue (GT model)

Every known mechanism that can make the GT model (`sparse_detection_temporal_ground_truth_loomy`) produce a wrong output, collected from the findings register (`../11_findings.md`, F-xx), the design study (`../../design_study/*/README.md`, DC-xx and their candidate findings), the sensor study (`../../sensors/*.md`, I-xx, L-x, R-x, C-x), the reference docs (`../07_inference_and_tracking.md` FP-x / FN-x / D-x) and DD-06 (`DD-06_temporal_dynamics.md`). Each entry links a mechanism to a symptom, a trigger, a workbench signature, a confirming experiment and fix options.

**How to use it:**
- Start from an observed error: go to §7 (lookup table) or §8 (flowchart), then read the candidate entries.
- Start from a mechanism: find it by subsystem in §2-§6.

Status: analysis only. Every mechanism is grounded in code or in the cited documents; **none of the symptom links has been measured**. They are hypotheses for the workbench to confirm or reject. "(inference)" and "(derivation)" as in the other docs.

Path aliases as in `DD-06_temporal_dynamics.md` (`MM/`, `SD/`, `GT/`, `TC/`, `XT/`, `XE/`, `XC/`, `TIM`, `TTM`).

---

## 1. Vocabulary

### 1.1 Symptom classes

| Code | Symptom | Typical measurement |
|---|---|---|
| FP | false positive (no GT) | FP rate per frame, by range/class |
| FN | missed object | recall by range/class/observability |
| LOC | centre error | centre distance to matched GT, lateral/longitudinal |
| SIZE | dimension error | l, w, h residual |
| YAW | heading error | yaw residual, 180° flips |
| VEL | velocity error | velocity residual magnitude/direction |
| IDSW | ID switch: one track ID moves to another GT | ID switches per 100 tracks |
| FRAG | fragmentation: one GT track gets several IDs | IDs per GT track |
| DUP | duplicate: two outputs for one GT | pairs within 1 m, same class |
| CAL | score calibration: objectness does not match precision | reliability curve, ECE |

Sensor extrinsic errors appear as LOC (and DUP when two sensors disagree); "CAL" means confidence calibration only.

### 1.2 Workbench signatures used below

| Short name | What it is | Page |
|---|---|---|
| Overview | tab 1: totals, per class, calibration curve, worst frames | `../../../features/run_overview.md` |
| Detections | tab 2: BEV + cameras, filters by status, slot type, score, distance | `../../../features/detection_explorer.md` |
| FP/FN | tab 3: ranked errors with hypothesis codes `duplicate`, `localization`, `class_confusion`, `background`, `temporal_carryover`, `fov_border`, `late_layer_rise`, `ignore_region`; decoder-layer evolution; query origin and lineage; sensor contributions | `../../../features/fp_fn_investigation.md` |
| Queries | tab 4: slots in BEV, learned reference-point coverage | `../../../features/query_explorer.md` |
| L-vs-T | tab 5: learned vs memory slot groups | same |
| Microscope | tab 6: sampling points per layer, per-camera validity, norm shares | `../../../features/sampling_microscope.md` |
| SelfAttn | tab 7: top-K partners, mutual attention in duplicate pairs (`detailed`) | `../../../features/self_attention.md` |
| Tracking | tab 8: births, explicit deaths, evictions (misses ≤ tolerance), sequence ends, ID switches, fragmentation; per-track score/misses/slot | `../../../features/tracking_analysis.md` |
| Compare | tab 9: run A vs B | `../../../features/run_comparison.md` |
| TRACE | introspection tracer: `memory_ref_points3d_before/after_motion_compensation` (`SD/fusion_head.py:1309-1319`), tag filter `+no_tags,tracking,attention` (F-52) | `../12_evaluation_and_visualization_infra.md` |
| **[SE]** | needs the planned sensor data explorer (S0-S4 stages, per-object evidence, checks L0-L10 / R0-R10 / C1-C8, planned hypotheses `under_observed`, `radar_only`, `radar_ghost_candidate`, `out_of_fov`) | `../../architecture/SENSOR_EXPLORER_DESIGN.md` |
| **[TR]** | training-time only; not observable in inference captures | - |
| **[1v5r]** | mechanism exists only (or mainly) in the 1v5r online model; no 1v5r capture yet | - |

Applicability column: **GT** = offline GT model; **1v5r** = online model. "●" applies, "○" partly or only in a variant (e.g. GT `_5v5r1l`), "-" not applicable.

---

## 2. Inputs and sensors (FM-S)

| ID | Mechanism (code; refs) | Symptom | Triggers | Workbench signature | Confirming experiment | Fix options | GT / 1v5r |
|---|---|---|---|---|---|---|---|
| FM-S01 | Loomy lidar `delta_t = NaN` invalidates every point in the PointPillars voxeliser (`XC/datasets/alliance/loader/lidar.py:234-235`; `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:131,359`; F-58, I-01) | FN (all ranges, worst where cameras are weak), LOC (depth from cameras only), VEL | every frame, all lidar GT variants | [SE] S1 valid points / pillar occupancy, S2 lidar map stats (dead map). Today: Microscope lidar norm share nearly constant across queries | `python -B -m gtdebug_capture.check_lidar_nan` (`../11_findings.md` F-58); lidar-only eval | fill `delta_t = 0` in the loader (smallest); mask on xyz only; drop the column | ● / - |
| FM-S02 | Lidar sparsity ∝ 1/R², single sweep, 0.125 m pillars degenerate at range (`../../sensors/lidar.md` §3.9; DC-E-06, DC-E-09) | FN far, LOC far, SIZE (partial extent) | > 80-100 m, small or dark objects | [SE] L9 points-in-box vs range (TP vs FN); FP/FN FN list sorted by distance | recall vs points-in-box and range | multi-sweep accumulation (I-10), observability strata (I-21) | ● / - |
| FM-S03 | No motion evidence in one frame: single sweep, NaN `delta_t`, no radar in GT (DC-E-09; DD06-C2) | VEL at track age 0-1; DUP/FRAG 1-2 frames after birth of fast objects | oncoming/crossing traffic, fast newborns | Tracking: new birth on the same GT within 2 frames of a birth; velocity error vs track age (backend computation) | velocity error and anchor-to-GT distance by track age and speed | fill `delta_t` + multi-sweep (I-01, I-10) | ● / ○ (radar Doppler, I-13) |
| FM-S04 | Lidar blooming at retro-reflectors (`../../sensors/lidar.md` §3.1) | FP near signs/plates, SIZE (rear widened) | signs, plates, vests, guardrail reflectors | [SE] L5 halo detector; FP/FN `background` at static structures | FP footprint max-intensity vs TP | bloom tag feature, halo augmentation | ● / - |
| FM-S05 | Spray, rain, fog, exhaust (`../../sensors/lidar.md` §3.3) | FP behind vehicles, SIZE (length +), FN far in fog | wet roads, highways, cold weather | [SE] L6 near-range noise; FP/FN `background` behind vehicles | length error by weather proxy (L6) | weather augmentation (I-29), DROR tag feature | ● / - |
| FM-S06 | Ego-vehicle returns, no ego crop (`../../sensors/lidar.md` §3.4) | FP < 3 m | always | Detections filter `dist<3`; [SE] L7 static hot pillars | FPs inside/near the ego box | ego crop (I-20) | ● / - |
| FM-S07 | No deskew, unknown lidar/camera time offset (`../../sensors/lidar.md` §3.5, §3.12; `../../sensors/camera.md` §1.6) | LOC biased with relative speed and azimuth; DUP when camera and lidar evidence separate | fast relative motion, seam azimuth | Detections camera view vs BEV offset; [SE] L8 seam step, C6 offset vs speed | centre bias vs v_rel, by azimuth | deskew (I-24), time-aligned sampling (I-15) | ● / ● (I-15) |
| FM-S08 | One z layer, ground mixed into object pillars (`../../sensors/lidar.md` §3.7) | FN low objects, LOC (z) on slopes | children, debris, ramps | [SE] L3 z histograms, z_min/z_max | recall vs object height | height-above-ground feature (I-23) | ● / - |
| FM-S09 | Intensity scale differs between lidar models/recordings (`../../sensors/lidar.md` §3.8; `GT/model.py:822`) | FN/FP shift between recordings | sensor or firmware change | [SE] L4 intensity histograms; Compare across recordings | eval with intensity zeroed | normalisation, intensity dropout (I-19) | ● / - |
| FM-S10 | Extrinsic drift lidar/camera (`../../sensors/lidar.md` §3.11; `../../sensors/camera.md` §1.5) | LOC lateral ∝ range; DUP from camera/lidar disagreement | after maintenance, far range | Detections camera projection residual; [SE] L10, C5 | per-recording alignment score as stratum | perturbation augmentation (I-27), alignment monitoring | ● / ● |
| FM-S11 | TV deformed-cylinder cameras sampled as plain cylinders (F-11; DC-F-04) | LOC, FN in TV views, worse at image edges | TV cameras, near lateral objects | Microscope: projected sample vs object in TV image; [SE] C4 | projection error map | implement the deformed model | ● / - |
| FM-S12 | Camera exposure, blur, rolling shutter, soiling (`../../sensors/camera.md` §1.1-1.7) | FN, LOC (lateral) | night, glare, ego yaw, dirt | [SE] C1-C3, C8 | metrics per stratum | augmentation; rolling-shutter correction (I-31) | ● / ● |
| FM-S13 | No free/unknown distinction; occlusion counted as absence (`../../sensors/lidar.md` §3.10) | FN occluded; drives T-misses (FM-T02) | crowded scenes | [SE] visibility map; Tracking misses during occlusion | FN vs occlusion fraction | visibility channel (I-28); P_D-aware misses (I-11) | ● / ○ |
| FM-S14 | Radar loader keeps the first 100k points (F-59; I-02) | FN for truncated sensors/scans | dense radar frames | [SE] R0 counts vs cap | counts before/after truncation | stratified truncation | ○ (`_5v5r1l`) / ● |
| FM-S15 | Radar ghosts: multipath, guardrail mirrors, gantries (`../../sensors/radar.md` §3.4; I-25) | FP | highways, tunnels | [SE] R7; planned `radar_ghost_candidate` | FP rate with/without guardrails | ghost tag features, mirror augmentation | ○ / ● |
| FM-S16 | Radar line of sight not encoded; SNR, raw v_r, quality not loaded (F-60; I-08, I-09) | VEL (direction), LOC far/FOV edge | crossing traffic near corner radars | [SE] R2, R6 | velocity error vs LoS angle | load fields, LoS features | ○ / ● |
| FM-S17 | Radar multi-scan smearing; online latency cut also applied offline (`../../sensors/radar.md` §3.10; encoders candidate issues 8-9) | LOC along velocity, SIZE (length +) of moving objects | fast objects | [SE] R8 position vs `delta_t` | in-box spread vs speed | radial de-smearing (I-17); drop the latency cut offline | ○ / ● |
| FM-S18 | LOCAL override changes sensor layouts but not the head range (F-33) | everything (LOC offsets, FN) in local runs | `--environment local` | run card; the capture F-33 guard refuses such runs | compare layouts | fix the override | ● / ● |
| FM-S19 | Camera init absent unless an env var is set; TV init ReLU6 vs ReLU (encoders candidate issue 11) | FN in camera-only regions; weak camera branch | runtime environment | run card / logs | check which init was loaded | explicit init path | ● / ○ |
| FM-S20 | MAPE softmax over channels: pillar features scale with point count (encoders candidate issue 1) | CAL varying with range/density (inference) | near vs far | [SE] S2 channel stats vs range | ablation | fix pooling | ● / - |

---

## 3. Queries, sampling, fusion, decoder (FM-Q)

| ID | Mechanism (code; refs) | Symptom | Triggers | Workbench signature | Confirming experiment | Fix options | GT / 1v5r |
|---|---|---|---|---|---|---|---|
| FM-Q01 | No iterative reference refinement; one fixed anchor for 4 layers; ±10 m clip (`SD/fusion_head.py:991,1001,1464-1468`; F-13; DC-F-12) | LOC (systematic residual), FN beyond reach | objects far from any anchor; under-propagated tracks | FP/FN decoder-layer evolution: displacement saturating at 10 m; Microscope: sample far from the object | count `|Δ| ≈ 10 m`; FN vs distance to nearest anchor | iterative refinement (P1-2) | ● / ● |
| FM-Q02 | Learned reference points unconstrained and pulled by weight decay; coverage holes (F-14, F-27; DC-Q-01) | FN clustered in space | regions with few anchors | Queries: coverage vs GT density; FP/FN query origin ("no learned query within ±10 m") | FN rate vs anchors within reach | sigmoid/clamp; lidar heatmap queries (P1-1) | ● / ● |
| FM-Q03 | One sampling point per query per layer, fixed sum over maps (F-12; DC-F-05/06) | LOC and SIZE for large/near objects; FN small/far | trucks, buses, near range | Microscope: one point per map; SIZE residual vs object length | size error vs length; P = 1 vs 4 ablation | multi-point weighted sampling (P1-3) | ● / ● |
| FM-Q04 | Out-of-view camera samples add `ReLU6(calib_embed)` (`SD/deformable_cross_attention.py:687-701`; `SD/head.py:790-791`; F-10; DC-F-02) | FP at FOV borders; FN where few cameras see | FOV borders; for 1v5r everywhere outside FC1 | FP/FN `fov_border`; Microscope out-of-view cameras and norm shares; [SE] C7 leak share | FP rate vs number of valid cameras | validity mask after the embedder (P0-3) | ● / ● (stronger, DC-R-05) |
| FM-Q05 | No memory type embedding (F-46); low-frequency positional MLP (DC-Q-02) | DUP (learned and memory copies look alike), LOC | tracked objects; first frame | SelfAttn mutual attention in duplicate pairs | duplicate rate | `e_memory`; Fourier features | ● / ● |
| FM-Q06 | Memory positions not clamped (`SD/fusion_head.py:1322`; DC-Q-02) | FP ghost near range edges; odd boxes after objects leave | objects leaving the range | Queries: points outside the BEV canvas | count memory tokens outside `[0,1]^3` | clamp (same as radar path `:782`) | ● / ● |
| FM-Q07 | FFN BatchNorm over DN + padded tokens; possible double update under checkpointing (F-18, F-50; DC-F-09) | CAL and global FP/recall shift between training and eval | always | not observable (no FFN hooks) [TR] | eval with BN in batch-stat mode vs running stats | LayerNorm, or exclude DN/padding from statistics | ● / ● |
| FM-Q08 | No modality dropout at B = 1 (F-57) | FN under sensor outage for models trained at B = 1 | debug/small-GPU trainings | [TR]; eval with `drop_*_in_inference` | outage evaluation | keep one sample, not the minimum, at B = 1 | ● / ● |
| FM-Q09 | Radar queries from zeroed radar under per-sample dropout (F-56, CF-1/C1/C-1) | FP (polluted query pool in training) | radar dropout in training | [1v5r] [TR] | dropped-radar eval | per-sample masking of radar queries | - / ● |
| FM-Q10 | Low learned-query density (~3.7 per location) and zero-bias radar expander (DC-Q-01; fusion C-3) | FN outside radar support; FP/FN like F-10 for radar | 1v5r far range, radar dropout | [1v5r] | recall by distance | anchor grid; mask | - / ● |

---

## 4. Temporal memory and tracking (FM-T)

DD-06 gives the timelines and the Δt-dependent numbers (Δt ≈ 0.467 s, DD06-C1).

| ID | Mechanism (code; refs) | Symptom | Triggers | Workbench signature | Confirming experiment | Fix options | GT / 1v5r |
|---|---|---|---|---|---|---|---|
| FM-T01 | Active tracks evicted when below the 256th score (`SD/memory_manager.py:462-478`; `TC/:415`; F-32; DC-Q-05) | FRAG, IDSW, FN | dense scenes, many duplicates (DD-06 §4.4, §6.3) | Tracking: "evicted with misses ≤ tolerance" | `prioritise_tracks=True` at inference (P0-5); termination split | prioritise tracks; larger TR offline; ID handover | ● / ● |
| FM-T02 | Explicit death on the 5th low frame, no resurrection (`TIM:83,96-100`; DC-Q-09) | FRAG after occlusions > 4 frames (1.87 s) | occlusions, partial views | Tracking: end reason "explicit death", then a new birth on the same GT | replay the TIM rule offline on `standard` scores with tolerance 4/8/12 | offline association (DC-Q-09 option 1); existence probability (I-11) | ● / ● |
| FM-T03 | Coasting band `[0.25, 0.35)` never accumulates misses; ghost continuation (FP-2; I-11) | FP after the object vanished; ghost tracks | objects leaving FOV or range, behind occluders | FP/FN `temporal_carryover`; Tracking score trace in the band after the GT ends | FP in the N frames after GT end | max coast age; existence probability; offline smoothing | ● / ● |
| FM-T04 | 256 identical zero memory tokens at the ego origin on frame 0 (FP-4, D-4; DC-Q-12; DD06-C8) | FP stack near ego; birth burst; DUP | every sequence start | Detections at frame 0, slot type memory, near ego; Tracking births at frame 0 from memory slots | DC-Q-12 option 1 (frame 0 vs ≥ 1 within 10 m of ego) | learned empty state; frame-0 double pass (GT) | ● / ● |
| FM-T05 | Learned + memory copy both ≥ 0.35, no spatial gate at birth (`TIM:85-94`; D-2; I-05) | DUP (persistent second ID) | tracked object with propagation error; partially visible objects | FP/FN `duplicate` with one learned and one memory slot; SelfAttn mutual attention; Tracking two IDs on one GT | duplicate-ID event rate | birth gate (I-05, H-8); bias sweep (DC-Q-10) | ● / ● |
| FM-T06 | Two memory tokens converge on one object, both keep IDs (D-3) | DUP, persistent | after near-misses, crossings | as FM-T05 but both slots memory | count | diversity-aware selection; gate | ● / ● |
| FM-T07 | No identity term in matching; token can drift to the neighbour; swap threshold = half the separation (DC-Q-10; DD08-C3) | IDSW without birth/death | neighbours closer than about twice the propagation error | Tracking ID-switch tile; selected track's GT association changes | swaps vs neighbour separation and anchor error | ID-aware assignment (TALA) where IDs exist; distance-gated bias; offline association | ● / ● |
| FM-T08 | Constant-velocity propagation, error grows with Δt² (`SD/fusion_head.py:1554-1565`; DC-Q-06; CF-5; DD06-C1) | LOC of memory slots, IDSW, DUP on reacquisition | braking `|a| > 2 m/s²`, turns `|ω| > 0.2 rad/s`, coasting | TRACE before/after compensation; Tracking per-track history | anchor-to-GT distance at t by `|a|`, `|ω|` bins (DD-06 §5.2-5.4) | CTRA with predicted a, ω (I-04, H-1); offline RTS (I-12) | ● / ● |
| FM-T09 | Birth-velocity gap (DD06-C2) | VEL at age 0-1; DUP/FRAG in the first frames | fast newborns | Tracking: re-birth on the same GT within 2 frames; FP/FN lineage | velocity error by track age | see FM-S03 | ● / ○ |
| FM-T10 | Memory content not rotated by ego motion (DC-Q-07): 8° stale per frame at 0.3 rad/s ego yaw (DD-06 §5.5) | YAW (and VEL direction) of tracked objects during ego turns | ego yaw rate > 0.1 rad/s | L-vs-T or Compare: yaw error memory vs learned slots, by ego yaw rate (ego yaw from frame poses) | mAOE of memory slots vs ego yaw-rate bins | motion-aware LayerNorm (MLN) | ● / ● |
| FM-T11 | 3x2 velocity rotation shifts z (F-47) | LOC (z) of memory slots | pitch changes, slopes | per-slot z residual memory vs learned | z error vs ego pitch rate | 2x2 rotation | ● / ● |
| FM-T12 | Track ages beyond training (10-frame sequences) and no BPTT (F-28; DC-Q-11; DC-T-14; DD-06 §8.1) | quality degrading with track age: SIZE/VEL drift, ghost persistence | tracks older than 9 frames (85% of eval frames) | Tracking: score/size over track age; metrics by age bin | metrics ≤ 9 vs > 9 frames | k-BPTT; longer finetune sequences | ● / ○ |
| FM-T13 | Tracking metric counts only active IDs; new detections in `[0.3, 0.35)` have ID -1 (FN-5; `SD/metrics/access_functions.py:110`) | FN in tracking only (TP in detection) | partial views, entering objects | Detections: track -1 and score 0.3-0.35 | count such boxes per frame | align birth and metric thresholds | ● / ● |
| FM-T14 | Reacquisition suppressed after eviction or death: learned queries trained silent near tracks (FN-6) | FN for some frames after FM-T01/T02 | after evictions or deaths | Tracking: gap between end and new birth while GT visible | gap-length distribution | prioritise tracks; offline association | ● / ● |
| FM-T15 | Only one memory frame (F-20; DC-Q-08) | FRAG after occlusions (no older evidence) | occlusions | via FM-T02 | torch-only `memory_num_frames=2` | F > 1 offline | ● / ○ |
| FM-T16 | First-frame rule = "no track born yet"; bias on every memory slot incl. background (F-29; DD06-C9) | DUP/FP from memory slots (training dynamics) | early training, empty scenes | [TR]; indirect via L-vs-T | bias only on active slots | sequence-index rule | ● / ● |
| FM-T17 | 1v5r decodes 256 but keeps 192 (CF-2, C9) | FRAG (one-frame IDs) | dense 1v5r scenes | [1v5r] | count decoded active IDs not in next memory | align k and TR | - / ● |
| FM-T18 | Training memory written in train mode by older weights (DD06-C6) | CAL of memory slots differs between train and eval | always | L-vs-T score distributions, eval vs train-mode validation | validation with train-mode memory writing | eval-mode memory write in training (inference) | ● / ● |
| FM-T19 | State reset disabled or sequence start misflagged (`MM/modules/training.py:635,764-778`) | FP ghosts at sequence start; IDs continuing across recordings | config or data-flag error | Tracking: a track spanning a sequence boundary; frame 0 with non-empty memory | check `is_new_sequence` per slot | fix config | ● / ● |

---

## 5. Training, supervision and labels (FM-L)

| ID | Mechanism (code; refs) | Symptom | Triggers | Workbench signature | Confirming experiment | Fix options | GT / 1v5r |
|---|---|---|---|---|---|---|---|
| FM-L01 | `dn_class_average_factor=0.22` never passed (F-02) | DUP, FP (weaker rejection), CAL | always | Overview calibration; duplicate rate | retrain with P0-1 | forward the field | ● / ● |
| FM-L02 | Focal parameters differ between matching and loss (F-21) | CAL; best-scoring query not the matched one, DUP | always | Overview calibration curve | retrain aligned (P0-8) | align | ● / ● |
| FM-L03 | 66% of DN queries negatives, threshold includes z (F-30; DC-T-09) | LOC refinement weaker | flat objects | [TR]; LOC residual by class | DN threshold ablation | per-axis/xy-only rule | ● / ● |
| FM-L04 | Negative DN queries still receive motion L1 toward the GT's motion (F-49) | VEL: background-labelled off-centre queries learn object motion; FPs near moving objects carry velocity and are propagated with it (inference) | near moving objects | Detections: FP velocity near moving GT | fix mask, compare VEL of FPs | intersect motion mask with positive mask | ● / ● |
| FM-L05 | DN loss ignores `batch_mask` and sample weights (F-23) | noise from invalid frames | invalid frames | [TR] | apply masks (P0-7) | fix | ● / ● |
| FM-L06 | Zero-padded ignore rows sit at the origin: `r_tol = max(0, 1) = 1 m`, `φ_tol = 1 rad`, so unmatched predictions within 1 m of the ego origin in a ±57° forward wedge lose their classification loss whenever the batch has any ignore box (`SD/fusion_head_loss.py:602-617,741-742`; F-24; DD08-C1) | FP near the ego, incl. the frame-0 origin stack (FM-T04) not pushed down | batches containing ignore boxes | Detections: FPs within 1 m ahead of the origin, frame 0 | count; mask padded rows and retrain | mask padded ignore rows | ● / ● |
| FM-L07 | Ignore radial tolerance 15% of range: 57.6 m strip at 192 m (C7) | FP near far ignore boxes not penalised; eval disagreement (FP-5) | far range | FP/FN `ignore_region` and FPs just outside ignore boxes | FP rate vs distance to ignore box | smaller tolerance for lidar GT | ● / ○ |
| FM-L08 | Ghost-filter centre match `abs(sum(diff))`; in-place GT mutation; training filter at eval (F-25, F-26) | FN/FP artefacts near gantries; eval GT differs from raw GT | sign bridges | Detections GT vs raw labels | P0-6 | norm-based match, copy | ● / ● |
| FM-L09 | 95% auto labels, no noise model (DC-T-15) | SIZE, YAW, LOC bias; ID noise in labels | auto-labelled data | Overview per subset (manual vs auto) | eval on `alliance_manual_labels` only | noise-aware loss; ID-consistent supervision (P1-5) | ● / ● |
| FM-L10 | Hard one-hot classification, no localisation quality (DC-T-06) | CAL: poorly localised TPs scored high | always | Overview calibration; score vs IoU scatter | IoU-aware target ablation | quality-aware focal | ● / ● |
| FM-L11 | L1 on log size and sin/cos, no IoU loss (DC-T-07) | SIZE (large-vehicle bias), YAW 180° flips | large/symmetric objects | SIZE residual vs length; bimodal yaw error at 180° | IoU auxiliary loss ablation | IoU aux, range-aware weights | ● / ● |
| FM-L12 | Warmup frozen from release (F-04); weight decay on log-sigmas/norms/biases (F-27); post-UW normalisation (F-36) | no specific symptom; global quality and CAL | always | Overview only | retrain | rebuild schedule, param groups | ● / ● |
| FM-L13 | Modality-dropout window drifts against sequences (DD06-C4) | behaviour at sensor transitions (onset/recovery mid-sequence) | sensor outage | [TR]; eval with mid-sequence drop | eval with outage starting at frame k | document or align | ● / ● (CF-6) |

---

## 6. Decoding and evaluation (FM-D)

| ID | Mechanism (code; refs) | Symptom | Triggers | Workbench signature | Confirming experiment | Fix options | GT / 1v5r |
|---|---|---|---|---|---|---|---|
| FM-D01 | Head decodes top-256, task saver 300 (1v5r: 100) (F-01; C3; CF-R-8) | FN in dense scenes; torch vs ONNX disagreement | > 256 candidates | Compare torch vs ONNX runs; frames where all 256 boxes are above threshold | re-decode at 300 | make consistent (P0-2) | ● / ● |
| FM-D02 | No NMS, no score threshold in the forward (`SD/fusion_head.py:559-560`; FP-1, D-1) | FP at low thresholds, DUP | always | Detections min-score filter; Overview PR | threshold sweep | eval threshold; offline association/NMS (GT) | ● / ● |
| FM-D03 | Matching distances differ: tracking 2 m, evil 10 m, detection matcher (F-54) | LOC errors of 2-10 m are TP in evil but FP + FN in tracking | all | Overview centre-distance slider vs evil numbers | recompute with one gate | standardise | ● / ● |
| FM-D04 | Coasting error exceeds the 2 m tracking gate (DD08-C6) | FP + FN in tracking KPIs although the ID is right | braking/turning objects after ≥ 3 coast frames | Tracking: track keeps ID while frames are FP/FN | per-frame residual during coast vs gate | report LOC separately from association | ● / ● |
| FM-D05 | Tolerant checkpoint loading in the Loomy Browser; finetune checkpoint precedence (F-53, F-31) | everything looks weak | tooling | run card (capture loads strictly) | strict reload | strict load | ● / ● |
| FM-D06 | IDs unique only per (sequence, slot); raw IDs numerically fragile (DD-06 §7; DD06-C3) | apparent IDSW in cross-run comparison | comparisons torch/ONNX, GPUs | Compare: IDs differ while boxes agree | associate by boxes | analysis keys | ● / ● |
| FM-D07 | Torch vs QNN FOV masking differ under subset variants (CF-R-3) | FP in QNN KPIs | 1v5r subset evals | [1v5r] | compare masks | pass dropout info | - / ● |
| FM-D08 | Trace tag filter drops the frame delimiter (F-52) | misaligned debug traces (tooling) | `+tracking,attention` filter | traces without frame boundaries | use `+no_tags,tracking,attention` | tooling | ● / ● |

---

## 7. Symptom → candidate mechanisms

Ordered within each row by (expected frequency × ease of checking), inference.

| Observed symptom | First check (workbench) | Candidate mechanisms |
|---|---|---|
| **Everything weak, lidar seems unused** | Microscope lidar norm share; [SE] S1 | FM-S01, FM-S18, FM-D05, FM-S19 |
| FP, no GT within 4 m (`background`) | FP/FN hypotheses; slot type | FM-D02, FM-S04, FM-S05, FM-S15, FM-L07, FM-Q04 |
| FP within 3 m of the ego / at frame 0 | Detections frame 0, slot type memory | FM-T04, FM-L06, FM-S06 |
| FP at a camera FOV border (`fov_border`) | Microscope validity | FM-Q04, FM-S10, FM-S11 |
| FP after the object vanished (`temporal_carryover`) | Tracking score trace | FM-T03, FM-Q06, FM-L04, FM-T12 |
| DUP: one learned + one memory slot | SelfAttn mutual attention; Tracking | FM-T05, FM-Q05, FM-L01, FM-T08, FM-T09 |
| DUP: two memory slots | Tracking lineage | FM-T06, FM-T04 (frame 0), FM-S07, FM-S10 |
| FN, far range | FN by distance; [SE] L9 | FM-S02, FM-S01, FM-Q03, FM-Q02 |
| FN, dense scene | Overview frames with 256 boxes; Tracking evictions | FM-D01, FM-T01, FM-T14 |
| FN, no learned anchor within ±10 m | FP/FN query origin; Queries coverage | FM-Q02, FM-Q01 |
| FN after a track ended | Tracking end reason | FM-T14, FM-T02, FM-T01 |
| FN only in the tracking metric | Detections: track -1, 0.3 ≤ s < 0.35 | FM-T13, FM-D03 |
| FN of low or occluded objects | [SE] L3, visibility | FM-S08, FM-S13, FM-S12 |
| LOC, all slot types | decoder-layer evolution; Microscope | FM-Q01, FM-Q03, FM-S07, FM-S10, FM-S11, FM-L03 |
| LOC, memory slots only | TRACE before/after; L-vs-T | FM-T08, FM-T11, FM-T12, FM-Q06 |
| SIZE (e.g. large vehicles too long) | SIZE residual vs length, weather, source | FM-L11, FM-Q03, FM-S05, FM-S04, FM-L09, FM-S17 |
| YAW | yaw residual: 180° flips vs small bias; memory vs learned | FM-L11, FM-T10, FM-L09, FM-S11 |
| VEL | velocity error vs track age | FM-T09/FM-S03 (age 0-1), FM-L04, FM-T10, FM-S16, FM-L09 |
| IDSW without birth/death | Tracking ID switches | FM-T07, FM-T08 |
| FRAG (new ID on the same GT) | Tracking end reason: eviction vs explicit death | FM-T01, FM-T02, FM-T09, FM-T15, FM-T17 |
| CAL (reliability curve off) | Overview calibration; L-vs-T per slot type | FM-L10, FM-L02, FM-L01, FM-Q07, FM-T18, FM-S20 |
| Torch and ONNX disagree | Compare | FM-D01, FM-D06 |

## 8. Diagnostic flowchart

```mermaid
flowchart TD
  START["Observed error"] --> ALL{"Whole run weak?"}
  ALL -- "yes" --> S01["FM-S01 lidar NaN / FM-S18 local geometry / FM-D05 checkpoint"]
  ALL -- "no" --> KIND{"Error type"}

  KIND -- "FP" --> FPGT{"Same-class GT within 1 m?"}
  FPGT -- "yes (duplicate)" --> DUPS{"Slot types of the pair"}
  DUPS -- "learned + memory" --> T05["FM-T05 birth gate / FM-Q05 / FM-L01 / FM-T08-T09"]
  DUPS -- "memory + memory" --> T06["FM-T06 / FM-T04 if frame 0"]
  FPGT -- "no" --> FPNEAR{"GT within 2-4 m?"}
  FPNEAR -- "yes" --> LOC
  FPNEAR -- "no" --> FPWHERE{"Where / when?"}
  FPWHERE -- "frame 0 or near ego" --> T04["FM-T04 / FM-L06 / FM-S06"]
  FPWHERE -- "after GT vanished" --> T03["FM-T03 / FM-Q06 / FM-L04"]
  FPWHERE -- "FOV border" --> Q04["FM-Q04 / FM-S10 / FM-S11"]
  FPWHERE -- "near ignore box" --> L07["FM-L07 / FM-D03"]
  FPWHERE -- "elsewhere" --> SENS["[SE] FM-S04 / S05 / S15; FM-D02"]

  KIND -- "FN" --> FN256{"256 boxes all above threshold?"}
  FN256 -- "yes" --> D01["FM-D01 / FM-T01"]
  FN256 -- "no" --> FNTRK{"Track ended just before?"}
  FNTRK -- "yes" --> T14["FM-T14 / FM-T02 / FM-T01"]
  FNTRK -- "no" --> FNMET{"Detected with id -1, 0.3-0.35?"}
  FNMET -- "yes" --> T13["FM-T13"]
  FNMET -- "no" --> FNREF{"Learned anchor within 10 m?"}
  FNREF -- "no" --> Q02["FM-Q02 / FM-Q01"]
  FNREF -- "yes" --> FNOBS["[SE] observability: FM-S02 / S08 / S13 / S12; FM-Q03"]

  KIND -- "box error" --> BOX{"Which quantity?"}
  BOX -- "centre" --> LOC{"Memory slot only?"}
  LOC -- "yes" --> T08["FM-T08 / T11 / T12 / Q06"]
  LOC -- "no" --> Q01["FM-Q01 / Q03 / S07 / S10 / S11"]
  BOX -- "size" --> SIZE["FM-L11 / Q03 / S05 / S04 / L09 / S17"]
  BOX -- "yaw" --> YAW["FM-L11 (180 deg) / T10 (ego turns) / L09"]
  BOX -- "velocity" --> VEL{"Track age 0-1?"}
  VEL -- "yes" --> T09["FM-T09 / FM-S03"]
  VEL -- "no" --> VEL2["FM-L04 / T10 / S16 / L09"]

  KIND -- "identity" --> ID{"What happened?"}
  ID -- "ID moved to another GT" --> T07["FM-T07 / FM-T08"]
  ID -- "new ID on same GT" --> END{"Tracking end reason"}
  END -- "eviction, misses <= 4" --> T01["FM-T01 / FM-T17"]
  END -- "explicit death" --> T02["FM-T02 / FM-T15 / FM-S13"]
  END -- "within 2 frames of birth" --> T09
  ID -- "two IDs on one GT" --> T05

  KIND -- "score calibration" --> CAL["FM-L10 / L02 / L01 / Q07 / T18"]
```

---

## Candidate findings

| ID | Cat | Title | Evidence | Status |
|---|---|---|---|---|
| F-24 (DD08-C1) | BUG (interaction) | Zero-padded ignore rows act as an ignore box at the ego origin: `r_tol = max(0·0.15, 1) = 1 m` and `φ_tol = 1.0/max(0, 1) = 1 rad`, so unmatched predictions within 1 m of the origin and within ±57° of +x lose their classification loss whenever the batch contains any ignore box. This removes the loss pressure on exactly the region where the frame-0 memory stack (FM-T04) predicts. Refines F-24 (which states the padding issue but not its geometry or this interaction) | `SD/fusion_head_loss.py:602-617,741-742`; padding per F-24 / `MM/utils/bbox.py:363,389` (zero padding, inference) | Tolerance arithmetic confirmed by reading; zero padding of ignore rows not re-verified |
| no F-id: tool proposal (DD08-C2) | DEBUG (workbench gap) | The FP/FN hypothesis set has one temporal code (`temporal_carryover`). The temporal mechanisms in §4 need rule-based codes: `first_frame_stack` (frame 0, memory slot, within 10 m of ego), `newborn_duplicate` (learned birth within 2 m of an active same-class track), `evicted_reborn` / `death_reborn` (new ID on a GT whose previous track ended by eviction / explicit death), `propagation_miss` (memory anchor more than 2.5 m from the matched GT), `coasting_ghost` (score in `[0.25, 0.35)` after the GT ended), `beyond_training_age` (track age > 9) | `../../../features/fp_fn_investigation.md`; DD-06 §4-§6 | Proposal |
| F-125 (DD08-C3) | ARCH | Training swap threshold: with no identity term and the memory bias applied equally to every memory slot, a memory token is matched to the nearer of two GTs, so for neighbours at separation `d` an anchor error above `d/2` (1.75 m for adjacent lanes) makes the neighbour its supervised target. At Δt ≈ 0.467 s, 3 coasting frames of a braking car (2-4 m, DD-06 §5.4) exceed it | `SD/fusion_head_loss.py:247-255,366-388`; DD06-C1 | Derivation |
| F-102 (DD08-C4) | EVAL | One threshold set (birth 0.35, miss 0.25, tracking 0.3) is applied to learned and memory slots, although memory slots start with content and high L0 scores (Learned vs Tracked "typical reading"). No per-slot-type calibration view exists, so thresholds may mean different things per slot type (coasting ghosts for memory, suppressed births for learned) | `TIM:76-94`; `TC/:106,421-423`; `../../../features/query_explorer.md` | Hypothesis; add a per-slot-type reliability curve |
| no F-id: experiment design (DD08-C5) | EVAL | The size bias reported by the prior owner (large vehicles about 1.1 m too long) has at least five candidate mechanisms here (FM-L11, FM-Q03, FM-S05, FM-S04, FM-L09; FM-S17 for radar variants). A discriminating experiment exists without retraining: regress the length error on (wet/dry proxy L6, range, speed, label source, object length) over a capture | `../11_findings.md` (prior owner note); §7 | Experiment design |
| F-137 (DD08-C6) | EVAL | Coasting tracks of braking or turning objects leave the 2 m tracking gate after about 3 frames at Δt ≈ 0.467 s, so tracking KPIs count FP + FN while the ID is correct; localisation and association errors are not separable in the current tracking metric | `XE/metrics/tracking/tracking.py:108`; DD-06 §5.4 | Derivation; check with per-frame residuals during coasting |

# Revisit: 1v5r trifocal sparse detection, encoder and head (2026-12-08)

Scope: `sparse_detection_temporal_1v5r_loomy_trifocal` (S1) and `release_temporal_1v5r_trifocal` (R1). Question: is there room to improve the **encoder** and the **head**? This note re-checks the earlier records (DC-R, DC-E, DC-F, F-xx) against the reference code, adds one new proposal (§2, E1) and puts everything in one priority order.

Status: static reading of the read-only reference only. Nothing was trained, converted or profiled. `artifacts/training/r1v5r_reference` is **synthetic** (`training_meta.json`: "say nothing about the real model"), so no real 1v5r metric was available. Every expected effect is a **hypothesis**; "(derivation)" = arithmetic on verified values; "(inference)" = not shown directly by code. Path aliases as in `README.md` (`MM/`, `SD/`, `S1/`, `R1/`, `RT/`, `TC/`); also `YOLO/` = `xtorch/src/xtorch/nn/backbones/image/yolo_v4_tiny/yolo_v4_tiny.py`, `MFY/` = `xtorch_common/src/xtorch_common/training/multifocal_yolo_v4_tiny_network.py`, `CAMB/` = `MM/components/camera/vision_multiview_camera_backbone.py`, `DCA/` = `SD/deformable_cross_attention.py`, `ICFG/` = `xtorch_common/src/xtorch_common/config/input_configs.py`, `CBC/` = `xtorch_common/src/xtorch_common/config/camera_backbone_config.py`, `ADEF/` = `xtorch_common/src/xtorch_common/datasets/alliance/definitions.py`.

## 1. What the trifocal path really does (verified in code)

| Stage | Fact | Evidence |
|---|---|---|
| Views | FAR_CROP 640x1152 (L0), WIDE_CROP ("mid") 512x1408 (L1), WIDE_L2 640x1152 | `ICFG/:25-32,100-119` |
| View fusion | Inside YOLOv4-tiny: far enters at stride 4; mid is **padded-in and concatenated** before block 1 (stride 8 rel. far); wide is concatenated before block 2. Output strides are relative to FAR | `YOLO/:398-413`; `MFY/:281-284` |
| Trifocal topology | blocks (96, 96, 96, 160, 256), extra conv (128, 128, 128, 192, 384); monofocal is (96, 160, 256, 320, 384) / (128, 192, 384, 448, 640) | `YOLO/:121-129,159-167` |
| Neck and output | Modified BiFPN, 5 levels, 192 ch (default neck); then a 1x1 `ConvBnAct2d` 192→64 per requested stride | `CBC/:57-58` (xtorch_common `camera_backbone_config.py`); `CAMB/:78-88` |
| Map the head samples | Only STRIDE_32 rel. far = 80 x 144 cells over the whole wide view, about **0.78° per cell** (derivation: 111.6° / 144) | `SDT/:305`; `PAR/:52` (`cross_attn_num_camera_levels=1`) |
| Finer maps | STRIDE_16 rel. far exists (the release already requests `{16: 64, 32: 64}`) but covers **only the mid crop** because `pad_trifocal_feature_maps=False`; S1 prunes it at finalize | `RT/:702-712`; `R1/:573-585`; `CAMB/:165-188` |
| Head projection | One projection per camera, normalised by the **wide-L2** image size, and reused for every level of that camera | `DCA/:283-292`, `:687-701` |
| Out-of-view | Invalid points → `u = 1.1` → zero sample → `ReLU6(W·0 + calib)` = a **constant** vector, summed into the query | `DCA/:286-290`; `SD/head.py:780-792` (F-10) |

Consequences:
- Far objects get far-view detail only after it has been pooled to 0.78° per cell, which is about 2.0 m at 150 m and 2.7 m at 200 m (derivation). A 0.6 m pedestrian at 80 m spans about 0.55 of a cell.
- About 69% of the azimuth (outside ±55.8°) receives "radar + constant" in the fixed sum (F-10, DC-R-05).
- Sampling STRIDE_16 with today's head would read the **wrong image region**, because the cropped map is normalised with wide-L2 coordinates (F-139).

## 2. New proposal E1: foveated two-level camera sampling (crop-aware coordinates)

**Idea.** Use the STRIDE_16 (rel. far) map, which the backbone and neck already compute, as a second camera level for the sparse-detection head. It covers the mid crop (about ±34°, derivation from `ICFG/:111`: 1408/2304 of the width) at about **0.39° per cell**, and it already contains the fused far-view features (`YOLO/:403-411`). To fix the coordinates, either:

- **(a) Pad in the head**, as `Lane3dHead` already does in the release (`MM/tasks/lane3d/head.py:435-449`, offset `mid_view_offset_hw_s16`). The backbone comment at `R1/:576-580` names this pattern ("each task needs to pad the stride_8/16 feature maps in the respective head"). The camera-graph output keeps its cropped size, so the ONNX slicing and bandwidth at the partition boundary do not change.
- **(b) Recommended: crop-aware sampling coordinates.** Keep the cropped map and remap the normalised coordinates per level: `u' = (u - c_u) / s_u`, `v' = (v - c_v) / s_v`, using the crop rectangle from the existing `multifocal_view_config` helpers, not hand-typed constants. `grid_sample(padding_mode="zeros")` (`DCA/:691-697`) already returns 0 outside the crop. This adds two multiply-adds per point and level and never builds the padded 160 x 288 map.

**Config and code.**
- `cross_attn_num_camera_levels=2` (`PAR/:52`).
- Camera strides (16, 32) for FC1 in the task config (`TC/:160-260`, `restrict_to_single_camera` `TC/:460-484`).
- Keep the STRIDE_16 output encoding (unpruned).
- A per-level coordinate transform in `PositionProjector` / `CameraToImageCoordinates` (`DCA/:250-292`).
- Layer-name mapping and quantisation overrides for the new tensor (`S1/:83-103` trifocal mapping; `QD/`).

**Expected effect (hypothesis).**
- Better classification and lateral accuracy for small and far objects inside ±34°: pedestrians and two-wheelers beyond about 60 m, and cars beyond about 120 m.
- Little change elsewhere.
- A later step could add STRIDE_8 rel. far: the far crop, about ±14° at 0.19° per cell, for objects beyond 150 m.

**Cost (derivation).**
- Camera graph: one 1x1 conv 192→64 on 64 x 176, about 138 MMAC, plus a second output tensor of 64 x 64 x 176, about 0.72 M values. This roughly doubles the camera→head interface.
- Head: one more `grid_sample` over 480 points and one more 64→256 embedder per layer, about 32 MMAC in total. That is under 1.5% of the decoder's ~3 GMAC (DC-R-04).

**Risk.**
- **Depends on H1.** Outside the crop the new level also yields `ReLU6(calib)`, so without the validity mask it adds a second constant leak.
- The fixed-sum scale changes between in-crop and out-of-crop queries.
- The crop offsets must come from one source for TRAIN and for CONVERT_QNN. The QC configs crop differently: `ICFG/:121-147`, F-141.

**Experiment.**
- S1 trifocal: baseline, H1 only, and H1 + E1.
- Metrics: `fc1` sector AP and lateral error by class x range (0-40, 40-80, 80-120, 120+ m), and recall vs projected cells-per-object (`../../online_1v5r/05_feature_extraction_and_sampling.md` H-1V-RES).
- QNN BASIC profile of the camera and SD graphs.

**GT effect.** GT uses monofocal FC1 at s8, so it is not affected. The crop-aware sampler is reusable if GT ever moves to trifocal FC1.

**Workbench.** Not observable until a 1v5r capture exists (DC-R-01 note). The Sampling Microscope (`detailed`) would show per-level validity once the capture covers N = 480, M = 3.

## 3. Prioritised list (encoder and head)

Order: confirmed bugs first (cheap, low risk), then architecture changes that are QNN-cheap, then retrain-heavy ones. "Both" states the GT effect, as `AGENTS.md` §3 requires.

### Head

| # | Change | Records | 1v5r expected effect (hypothesis) | Cost / QNN | GT effect |
|---|---|---|---|---|---|
| **H0a** | Per-sample radar-dropout masking for radar queries and the radar aux-head loss | F-56, F-62, CF-R-4, DC-F-17 | Removes training on "objects from zeroed radar" for ~10% of samples; cleaner radar proposals | Training only; no export change | None (radar head off in GT) |
| **H0b** | Remove the decode-256 vs memory-192 mismatch (decode 192, or `memory_num_tokens=256`) | F-61, F-32, CF-2, DC-R-04 | Fewer one-frame IDs and flicker in dense scenes | Config. TR 256 adds 64 tokens, about +13% tokens and +28% attention (DC-R-04) | GT already 256/256 |
| **H0c** | "No radar" and "out of range" encoded as zero: drop the bias of the 64→256 radar projector or mask it | F-63, DC-F-02 opt. 4 | Removes a learned constant in radar-dropout and out-of-range regions | Trivial | 5v5r1l only |
| **H1** | **Camera validity mask** after the camera embedder: `v = [z > 0.5]·[|u| ≤ 1]·[|v| ≤ 1]`, `s ← v·s` (per level once E1 lands) | F-10, DC-R-05, DC-F-02 opt. 1, ROADMAP P0-3 | Largest structural win: 69% of the azimuth stops receiving a constant camera vector. Expect fewer FPs and better calibration in the radar-only sector and the 45-65° border band | One Mul per sample and layer; the mask is already computed (`DCA/:276-290`) | Same fix helps at TV/FC1 borders |
| **E1** | Foveated two-level camera sampling (§2) | new; F-139 | Far and small-object accuracy in ±34° | §2 | n/a (mono FC1) |
| **H2** | Learned sensor weights: `cross_attn_compute_weights=True`, `avoid_softmax=True`, initial bias = number of maps | DC-F-06 opt. 3, F-12 | Lets the query down-weight radar inside the camera FOV and the camera outside it; most useful after H1 and E1 (3 maps) | Small Linear per layer; ReLU6 instead of softmax, QNN-friendly | Same mechanism; bigger effect with 7 maps |
| **H3** | P = 2 sampling points (centre + learned offset), funded by FFN 2048→1024 | DC-F-05 opt. 2, DC-F-09 opt. 3 | Radar is sparse at 1 m; a second point raises the chance of hitting returns. FFN 1024 saves about 0.25 GMAC per layer (DC-F-09) | Roughly latency-neutral as a pair | GT can take P = 2-4 without the FFN trade |
| **H4** | Iterative reference refinement between decoder layers | F-13, DC-F-12 | Standard DETR gain; measure on GT first and port if > 1 AP | Two small Linears per layer over 480 tokens | Test here first |
| **H5** | Quality head (IoU-aware score) on the last layer | DC-F-15 | Better top-k ranking and tracker births; tracker thresholds 0.35/0.25 need retuning | Two outputs per token | Same |

### Encoder

| # | Change | Records | 1v5r expected effect (hypothesis) | Cost / QNN | GT effect |
|---|---|---|---|---|---|
| **E1** | Second camera level (§2) | new | see §2 | see §2 | n/a |
| **E2** | Camera output width 64 → 96 or 128 at the sampled stride(s) | DC-E-02 | More information per sample. The camera embedder runs **after** sampling (`DCA/:691-700`), so compute barely changes; only map memory and partition bandwidth grow | 1.5-2x the interface tensor; check the QNN profile | GT: same lever, cheaper offline |
| **E3** | Lidar→radar feature distillation during training (frozen GT lidar s4 → `RADAR_HALF_RES`) | DC-E-14 | Better radar-only sector AP and velocity at **zero runtime cost** | Training only; needs REF_LIDAR in 1v5r training recordings | GT is the teacher; no change |
| **E4** | Radar point features: add SNR and quality flags (not loaded today) and a line-of-sight (cos, sin) | F-60, DC-E-11 | Fewer ghost FPs; better far-radar confidence | Changes the on-target radar buffer contract (`ADEF/:81-82`): do this offline first | 5v5r1l only |
| **E5** | Radar map choice: HALF vs QUARTER, or two levels, A/B | DC-R-01, DC-F-07 | Latency/accuracy trade in the radar-only sector; prefer H3 (P = 2) over a second level | Config | 5v5r1l only |
| **E6** | Trifocal backbone width: early blocks are 96 ch (mono 160/256 at the same stage), ablate at matched latency, or a MobileNetV4 candidate | DC-E-01 opt. 4, `YOLO/:159-167` | Unknown. The BiFPN may already compensate. Lowest priority | Full retrain and QNN profile | n/a |

## 4. Suggested sequence

1. **Bug batch (H0a-c).** One S1 trifocal run against the baseline. Expect small aggregate change and clearer radar-dropout behaviour.
2. **H1**, then **H1 + E1** as two S1 runs. These are the main accuracy levers specific to 1v5r trifocal.
3. **H2** on top, then **H3** (with FFN 1024) as a latency-neutral pair. QNN BASIC profile after each.
4. Training-only levers that cost nothing at runtime: **E3** distillation; **E2** if the profile leaves bandwidth headroom.
5. Confirm the winners on **R1** (8 epochs, multi-task). S1 results do not transfer 1:1 (DC-R-10), and mono results do not transfer to trifocal (`../../online_1v5r/03_module_reference.md` §1).

Evaluate every step with the `fc1` and `radar-only` sector metrics (DC-R-11), torch and QNN. Mind F-145: R1 EVALUATE_QNN filters radar after conversion, so fix or account for it before comparing QNN KPIs.

## 5. Open questions (need the model machine)

- Real baseline KPIs per sector and range for the trifocal checkpoint (none in this workspace).
- The latency budget per graph (DC-R-09). E1, E2, H0b and H3 should be judged against it.
- Whether R1 already exports STRIDE_16 for another task. If it does, E1's camera-graph cost falls to near zero (inference).
- Whether `ReLU6` outputs at the camera map saturate (QNN ranges): relevant for E2 and H2.

## 6. Re-prioritisation when the objective is "no FP that stops the vehicle" (2026-12-08)

A braking FP is **confident, persistent and in the ego corridor ahead**: |y| < ~2 m, about 20-170 m, mostly inside the FC1 FOV. Typical sources are static radar returns from gantries, bridges, guardrail ends and multipath (`../../../scenario_study/scenarios/SC-04_clutter_and_ghost_false_positives.md`, `SC-05_stationary_and_stopped_objects.md`). The counter-risk is late detection of a real stopped queue (SC-05 H5-3), so every change is judged at **fixed recall on stopped in-lane vehicles**.

| Prio | Item | Why it matters for braking FPs |
|---|---|---|
| 0 | KPI first (eval only): confirmed-track FPs per hour in the ego corridor ahead, at the deployment rate (F-101), with stopped-vehicle recall at the same operating point; A6 attribution run (`drop_radar_in_inference=True`, SC-04 §7) | Without it, no change can be accepted or rejected |
| 1 | Fix the ghost-label path F-25 / F-26 and extend the ghost list to 1v5r sequences; listed ghosts as negatives, uncertain ones as ignore (SC-04 §6) | If the filter never matches, ghost boxes stay in the labels as **positives**: the model is trained to produce phantom objects |
| 2 | H0a (F-56, F-62) and F-64 (ignore instead of delete) | **Revised after the deep check in §7:** the bugs are real, but the expected direct effect on braking FPs is **low**. Keep as a cheap hygiene fix, not as an FP lever |
| 3 | H1 + H2: camera validity mask, then learned per-sensor weights | The reducer is `ReduceConv1x1` with the default `ReductionType.SUM` (`DCA/:532`; `xtorch/nn/blocks/reduce_conv.py`): a **fixed, non-learned** plain sum (weights 1, `requires_grad=False`). Camera and radar samples are added in the same 256 channels before `_output_proj`. The camera cannot gate radar per query, and "camera cannot see here" (constant `ReLU6(calib)`) and "camera sees empty road" give similar vectors, so a learned veto has little to work with. *(2026-12-09: an intermediate correction claiming a learned 1x1 conv with possibly negative weights was wrong and is withdrawn; F-12 "unweighted sum" stands.)* |
| 4 | E1 (finer camera level in ±34°) | Gantry and bridge ghosts sit at 80-170 m, where stride 32 gives the camera 1-3 cells per car; the veto needs resolution there |
| 5 | Radar seeding: threshold, K sweep (SC-04 A3, F-159); E4 (SNR, quality flags) | Static clutter fills the 32 radar-query slots and then needs only weak support to be confirmed |
| 6 | H5 quality head plus calibration (torch and QNN) and tracker birth/persistence retuned at 15 Hz | Birth threshold 0.35 is only meaningful if scores are calibrated; persistence is the last filter |

Lower priority for this objective: H3, H4, E2, E3, E6 (mainly recall/localisation), and the radar-only sector, which matters for lane-change blocking (L3) but rarely for longitudinal braking.

## 7. Deep check: radar modality dropout (F-56, F-57, F-62, F-64, F-65) (2026-12-08)

Static reading of `SD/head.py`, `SD/loss.py`, `MM/tasks/box3d/{head,loss}.py`, `SD/bev_auxiliary_head.py` and `xtorch/nn/heads/object_detection/heatmap_nms.py`. Nothing was executed.

### 7.1 What the code does (verified)

1. **Drawing the mask** (`SD/head.py:927-941`).
   - Every 11 head calls (`TC/:444`; training runs one frame per batch slot per step, DD-06), each sample gets `rand ≥ 0.9` **and** "not the batch minimum".
   - If any sample is selected, the dropped modality is chosen at random among the droppable ones. In 1v5r that is always radar (`droppable_modality_indices=(1,)`, `S1/:380-384`).
   - Expected dropped fraction at B = 16 is about 10%. About 21% of windows drop nothing (0.9^15, derivation).
2. **Applying it.**
   - The radar map is zeroed per sample before everything else: `torch.where(radar_dropout, 0, features)` (`SD/head.py:439-441`).
   - The fusion GT (including DN) keeps only `camera_visibility_mask` boxes for dropped samples (`:557-566`, `:795-826`); `SD/loss.py:86-94` filters the original GT the same way (idempotent).
3. **The guard** `radar_is_dropped = radar_dropout.all()` (`:446`).
   - The minimum sample is never dropped, so for B ≥ 2 the mask is either `None` or contains a False: **the guard can never fire**.
   - For B = 1 nothing is ever dropped (F-57).
   - The radar head therefore always runs on the full batch, including zeroed samples. **F-56 confirmed.**
4. **Radar aux-head loss** (`SD/loss.py:146-152` → `MM/tasks/box3d/loss.py:84-158`).
   - The call passes no dropout information. The loss keeps batch elements by `target[VALID]` only (`:110-124`).
   - Its own `valid` argument (`:88`) is **never used** inside `forward`. Passing a mask there would have no effect: the fix must AND the mask into `target[VALID]` or wire up `valid`. **F-62 confirmed**, with this extra detail.
5. **Radar head on an all-zero map.**
   - `Conv3x3(bias) → ReLU → Upsample` turns zero input (and zero padding) into an **exactly constant** map (`SD/bev_auxiliary_head.py:57-61`).
   - The `BevBox3dHead` adapter `ConvBnAct2d(3x3, padding="same")` then gives a constant interior with different border cells (`MM/tasks/box3d/head.py:180-182`).
   - `HeatmapNms` works on `sigmoid(objectness)` (`:94-95`) and keeps cells with `x - maxpool(x) ≥ 0` (`heatmap_nms.py:56-67`). On a constant interior **every cell is a tied peak**, so top-32 returns 32 cells of equal score at an index chosen by the tie-break.
   - `_extract_radar_queries` then moves them to the **origin** if the score is below 0.01 (`SD/head.py:299-304`). Otherwise they stay as 32 near-duplicate references.
   - Proposals are computed under `no_grad` (`:458-460`).
6. **GT for dropped samples.** Boxes outside the FC1 visibility mask (and FOV-occluded ones) are **deleted**, not set to ignore (`:795-826`), while the memory still carries the tracks of the previous frames (F-64). The 11-step window against 10-frame sequences lets outages start and end mid-sequence (F-65).

### 7.2 Which earlier claims hold

| Claim | Verdict |
|---|---|
| F-56: the guard never fires for B ≥ 2 | **True** |
| F-62: the radar-head loss ignores dropout | **True**; the fix needs `target[VALID]` because `valid` is unused |
| "Dropped samples teach the radar head to hallucinate objects" (my §6 wording) | **Overstated.** With constant input the head *cannot* localise anything. The loss mostly pushes the constant objectness toward the background rate (desirable) and adds an unreachable target at GT centres. It cannot learn "phantom at position X" |
| Code comment: degenerate proposals "pollute the query pool" | **Partly.** If the constant score is < 0.01 (likely after training, inference), all 32 go to the origin (ego centre), where no GT can match: harmless negatives. If ≥ 0.01, 32 duplicated tokens sit at the tie-break location. Either way it affects ~10% of training samples, 32 of 480 tokens, and **never occurs at inference** (no dropout there) |
| F-64: deleting instead of ignoring trains track suppression | **Plausible**: memory queries on real out-of-FOV objects become negatives at outage onset. The direction is **fewer detections (FN)**, not FPs |
| BN statistics corrupted by zero samples | **Not an issue**: running stats are averages of the same mixed batches, so train and inference normalisation agree |

### 7.3 Expected impact (hypotheses)

- **Braking FPs: low.** No mechanism here creates a confident in-corridor object at inference.
- **Radar-head quality: small to moderate (indirect).**
  - About 10% of radar-head samples carry an irreducible loss: GT positives that constant features cannot fit.
  - This adds gradient noise to the head and its box-regression biases.
  - Under uncertainty weighting it may raise the learned σ of the `radar_head_*` sublosses, which down-weights the radar auxiliary signal for **all** samples (inference, not measured).
  - Effect: slightly weaker radar proposals, i.e. mostly recall in the radar-only sector.
- **Behaviour under a real radar outage: uncertain.** Simulated outages zero the encoder output, while real ones remove points before the encoder (F-114). F-64 additionally teaches track suppression. This matters for robustness KPIs, not for phantom braking.

### 7.4 Fix (small, training-only, no export change)

1. **Radar head loss:** `target[VALID] &= ~radar_dropout[:, 0, 0, 0]` before `BevBox3dLoss`, or make `BevBox3dLoss` honour `valid`.
2. **Radar queries:** after `_extract_radar_queries`, `scores = where(dropped, 0, scores)`, `ref_points = where(dropped, 0, ref_points)` (same pattern as the threshold, `SD/head.py:299-304`). Delete the dead `.all()` guard or keep it only as a whole-batch shortcut.
3. **F-64:** convert out-of-FOV boxes on dropped samples to **ignore** boxes (reuse the loader's ignore path, `MM/utils/bbox.py:361-363`) instead of deleting them.
4. **Unit tests** (fakes are fine): B = 2 with one dropped sample. Assert (a) the radar-head loss is unchanged when the dropped sample's GT changes, (b) the dropped sample's radar queries are at the origin with score 0, (c) the non-dropped sample is bit-identical to the unfixed path.

### 7.5 How to measure before and after (cheap, one short run)

- Log per step, split by dropped vs kept samples: radar-head objectness loss, the constant score `sigmoid(o)` on dropped samples (is it < 0.01?), and the radar-query score histogram.
- Log the UW log-σ of `radar_head_*` sublosses in the baseline and the fixed run. If σ drops after the fix, the indirect down-weighting was real.
- A/B (S1 trifocal, same seed): radar-head AP, fusion AP and FP/h in the `radar-only` and `fc1` sectors, track continuity under eval-time `drop_radar_in_inference=True`.
- Expected: no change in FC1-sector FPs; possibly small gains in radar-head AP and radar-only recall; better track continuity under simulated outage (from 3).

## 8. Expected-gain table (2026-12-09)

**Status of every number below: hypothesis (prior), not measurement.** No baseline KPI for the trifocal checkpoint exists in this workspace (§5). The ranges come from the mechanism, its share of the affected region, and published ablations where one exists (cited). Gains are **not additive**; the stack H1 + H2 + E1 is expected to give less than the sum. Use the table to choose the order of experiments, not to promise results.

**FP categories used below**

| ID | Category | Braking-relevant? |
|---|---|---|
| FP-A | Static ghosts in the ego corridor ahead (gantry, bridge, guardrail end, multipath), 20-170 m | **Yes, the main one** |
| FP-B | Camera-border and out-of-FOV FPs (45-65° band, radar-only sector) | Rarely longitudinal; matters for lane-change blocking |
| FP-C | Duplicates, one-frame IDs, flicker | Indirect (tracker births) |
| FP-D | Mislocalised true objects counted as FP at the IoU threshold | Indirect (wrong distance or lane) |

**Scale:** mAP in absolute points (overall S1 eval unless a sector is named). FP change is relative, at fixed recall on stopped in-lane vehicles. Confidence = how sure we are of the **direction and rough size**.

| # | Idea | mAP (overall) | Where the gain lands | FP effect | Other effects | Confidence | Cost / risk | Testable in GT core today? |
|---|---|---|---|---|---|---|---| --- |
| 0 | KPI: corridor FP/h at 15 Hz + stopped-vehicle recall; radar-dropped attribution run | none | enables decisions | none | none | n/a | Eval only | **Partly.** Metric code can run on GT runs; FP/h at 15 Hz and tracker numbers only mean something on 1v5r |
| G | Ghost-label fix F-25/26 *(for completeness)* | -0.5 to +0.5 (eval GT may itself hold ghosts) | corridor, static | **FP-A: large, -20 to -50 %** if ghost boxes are frequent in labels; ~0 if rare | Fewer static phantom tracks | Medium on direction, low on size | Label pipeline; count listed ghosts first | **Yes.** Same label path; check the ghost list also covers 1v5r sequences |
| D | Radar dropout fix H0a + F-64 *(for completeness)* | ±0.3 | radar head | ~0 | Better behaviour under real radar outage | High (that it is small) | Training only | **Partly.** `5v5r1l` variant has radar and modality dropout (F-64 testable); radar head is off in GT (`GT/model.py:301`), so the H0a radar-head part is not |
| 1 | **H1** camera validity mask | +0.3 to +1 | radar-only sector +0.5 to +2; border band | FP-B: medium, -10 to -25 %; FP-A: small | Better score calibration outside FOV | Medium | 1 Mul per layer; retrain | **Yes, after a changeset.** Same `DCA/` code path; GT has TV/FC1 border and out-of-image samples to test it on |
| 2 | **H2** learned per-query sensor weights (after H1) | +0.3 to +1.5 | fc1 sector, conflict cases | **FP-A: medium, -10 to -30 %** (radar peak with no camera support can be down-weighted per query) | Sensor weights are inspectable in the workbench | Low-medium (depends on the model learning to gate; F-79 default trap) | Small Linear per layer; retrain | **Yes, config only.** `cross_attn_compute_weights=True` (default False, `TC/:338`; GT does not override). Mind F-79 (`avoid_softmax`) |
| 3 | **E1** finer camera level in ±34° | +1 to +3 (fc1 sector) | far range 80-170 m: +2 to +5 AP; small objects | FP-A at long range: medium, mostly via H2; FP-D: small | Better far distance estimate | Medium | Camera-graph bandwidth; retrain; QNN profile | **Partly.** `cross_attn_num_camera_levels` exists but GT sets 1 (`GT/model.py:207-209`); a second level needs the backbone to output it. No trifocal in GT |
| 4 | Radar seeding: threshold, K, static/moving slot split | -0.5 to +0.5 | corridor | FP-A: small-medium, -5 to -20 % | Risk: stopped-vehicle recall if static slots shrink | Medium | Threshold/K at inference only; a slot split needs retrain | **No.** Radar queries come from the radar head, which is off in GT |
| 5 | E4 radar SNR, quality flags, line of sight | +0.5 to +1.5 (radar-only sector) | ghosts, far radar | **FP-A: medium, -10 to -30 %** | Better far-radar confidence | Low-medium | Changes the on-target radar buffer contract; offline first | **Partly, offline.** `5v5r1l` has radar input; new point features need a data-loader changeset |
| 6 | H5 IoU-aware quality score + calibration (torch and QNN) | +0.5 to +1.5 (IoU-aware heads report +1 to +2 AP in 2D) | ranking | FP-D: medium; makes thresholds meaningful | Tracker thresholds must be retuned | Medium | Two outputs per token; retrain | **Yes, after a changeset.** Not implemented in `SD/` today |
| 7 | Tracker birth/persistence retuned at 15 Hz | none (frame-level unchanged) | confirmed tracks | **Confirmed-track FP/h: large, -20 to -50 %** | Costs confirmation latency (+1 to 3 frames, 70-200 ms) | Medium | Cheapest: no retrain; trade-off against stopped-queue reaction | **No.** Online tracker settings; not part of GT |
| 8 | H0b decode 256 = memory 256 | ~0 | dense scenes | FP-C: small-medium | Fewer ID switches | Medium | +13 % tokens, +28 % attention | **Already the GT setting** (256/256, `GT/model.py:221`); nothing to A/B there |
| 9 | H0c no learned constant for "no radar" | ~0 | radar gaps | FP-B: small | Cleaner inputs | Medium (that it is small) | Trivial | **Partly.** Only in `5v5r1l` (radar input) |
| 10 | H3 two sampling points + FFN 1024 | +0 to +1 | radar-only sector +0.5 to +1.5 | FP-D: small | Latency about neutral | Low-medium | Retrain; QNN profile | **Yes, config only.** `cross_attn_num_points` (default 1) |
| 11 | H4 iterative reference refinement | +0.5 to +2 (Deformable DETR: +1.6 AP on COCO) | localisation | FP-D: small-medium | Lower translation error | Medium | Two Linears per layer; test on GT first | **Yes, after a changeset.** No refinement in `SD/` today; GT is the right place to try it first |
| 12 | E2 camera width 64 → 96/128 | +0.3 to +1 | fc1 sector | small | none | Low | Interface bandwidth 1.5-2x | **Yes, config only.** `num_output_features_camera` (`TC/:330`) |
| 13 | E3 lidar→radar distillation | +0 to +1 overall; radar-only sector +1 to +3 | radar-only sector, velocity | FP-B: small | Zero runtime cost | Low-medium | Needs REF_LIDAR in 1v5r training data | **n/a.** GT is the teacher; the student is 1v5r |
| 14 | E5 radar map resolution / E6 backbone width | unknown, likely ±0.5 / 0 to +1 | n/a | unknown | E6 is a full retrain | Low | Lowest priority | **Partly.** E5: `5v5r1l` already uses QUARTER-res radar (`GT/model.py:294`) vs HALF in 1v5r. E6: no |

**GT-core caveat:** a GT result shows whether the mechanism works, not the size of the 1v5r gain. GT is lidar-dominated, embed 512, 896 queries (`GT/model.py:218-222`), so camera and radar levers move less there. Port a lever to 1v5r only if it helps in GT **or** its mechanism is 1v5r-specific (H1 out-of-FOV share, E1, seeding, tracker).

**Reading the table for the braking objective:** the largest expected FP-A reductions are the ghost-label fix (G), tracker tuning (7), H2 (needs H1, and E1 to be effective at range) and E4. The largest mAP gains are E1, H4 and H5. H1 is the enabler for H2 and fixes the out-of-FOV leak. Items 0, 4 and 7 need no retraining and should run first.

## 9. First training pick (2026-12-09): H2 learned per-query sensor weights

**Why H2 first:** highest expected FP-A effect among the training levers, and it is **config only**. The weighted path already exists and was written with QNN in mind (`DCA/:646-649` "speed up ... on qualcomm"). It is already used in the lidar-only fusion config (`sparse_detection_temporal/model.py:392`). 1v5r runs the fixed plain sum (`ReduceConv1x1`, SUM, not learned) because `TC/:338` defaults `cross_attn_compute_weights=False` and the trifocal config (`release_temporal_1v5r/model.py`) does not override it.

**What the weights see (verified):** `AttentionPredictor` (`DCA/:383-460`): per head, per point, per map, a Linear of `query + query_pos` (+ the camera embedding for camera maps). Init weight 0, bias 1; with `avoid_softmax=True`, ReLU6 normalised by count (`DCA/:416-418`). So at init it is an equal-weight average, and it can learn trust by query **content and position**, including in-FOV vs out-of-FOV. It does **not** see the sampled features or the projection validity, so H1 is still worth adding next.

**Run:** S1 trifocal, baseline vs `cross_attn_compute_weights=True`, `avoid_softmax=True` (set both explicitly: F-79), same seed, data and epochs.

**Accept if:** corridor FP/h at fixed stopped-vehicle recall goes down, and `fc1` / `radar-only` mAP is not worse; QNN latency within budget; QNN-vs-torch score gap not worse.

**Also log:** mean camera vs radar weight per layer, binned by azimuth (in-FOV / border / out-of-FOV) and range.


**Initialisation when fine-tuning (2026-12-09):** with `avoid_softmax=True` the weights are `ReLU6(bias)/N`, N = points x maps (`DCA/:364-380`). Bias 1 with N = 2 gives 0.5 per map, i.e. **half** the current sum. From scratch this does not matter; when starting from an existing checkpoint, set the predictor biases to N (here 2) so the first step reproduces the old sum. The bias init is hard-coded (`DCA/:416-426`), so this needs a small override after model build.

**Corrections from a parallel code study (2026-12-09), accepted:**
- The 69 % out-of-FOV figure is azimuth. By detection **area** only about 39.6 % is outside the FC1 view (9.4 % of the area ahead). H1's expected effect is smaller than §3 suggested.
- Camera cells: 0.77° (stride 32) / 0.39° (stride 16); a car is about 1.7 cells wide at 80 m and 0.8 cells at 170 m (not "1-3 cells").
- Radar queries carry no proposal score: a slot just above 0.01 enters like a strong peak. Candidate: a radar-score embedding.
- Radar proposal NMS is ±8 m in x and y: it mainly costs adjacent-lane recall, not FPs.
- All code facts here were read from the local `main` 1v5r trifocal config; the deployed `_gen7` config was not available. Re-verify flags on that branch.
- Sign-bridge ghosts were found to be mainly a labelling problem; judge H2 and the other levers on ghosts that remain with v4 labels.

## 10. Second deep pass, 1v5r trifocal (2026-12-09)

Three parallel read-only reviews (training side; temporal/inference/QNN; inputs/encoders), merged here. Paths are relative to `MM/`. **V** = I re-checked it in the code myself; **R** = reported by a review with path:line, not re-checked yet. All effects are hypotheses until measured on corridor FP/h and stopped-vehicle recall, 20-170 m.

### 10.1 New findings

| ID | Finding | Evidence | Status |
|---|---|---|---|
| N-1 | Track birth on a single frame at score ≥ 0.35; no hit counter / M-of-N. Misses count only below 0.25, so a track in [0.25, 0.35) never dies | `xtorch/nn/heads/object_detection/track_id_manager.py:76-94` | V |
| N-2 | Memory = plain top-192 by score (`prioritise_tracks=False`); low-score tokens re-enter with full content | `SD/memory_manager.py:462-463`; `TC/:415` | V |
| N-3 | Memory carries no age, previous score or dt; training sequences are 10 frames (`backprop_for_n_states=1`), online is unbounded | `SD/memory_manager.py:81-88`; `release_temporal/model.py:983`; `R1/:571` | V (seq len), R (rest) |
| N-4 | Hungarian cost uses focal α=0.25, γ=2 (default), the loss uses α=0.4, γ=1.0: matching and loss optimise different objectives | `SD/fusion_head_loss.py:252`; `SD/definitions.py:648-649` | V |
| N-5 | Under uncertainty weighting each subloss's constant multiplier cancels at equilibrium, so `class_loss_weight`, `dn_loss_weight` etc. are near-inert for the total loss; α/γ and loss structure are the real knobs | `uncertainty_weighted_task_loss.py:52,186` | R (math is standard) |
| N-6 | Denoising ON (10 groups); noise on x, y **and z**, relabel to background if any axis > 0.7·half-extent → many long-range negatives caused only by z offset | `TC/:436-442`; `SD/denoising.py:291-304` | V (on), R (z) |
| N-7 | No sensor-evidence filter on GT: fusion GT `camera_based_fusion_gt_filtering=False`; radar-head GT = all valid boxes, no radar-point count. Invisible boxes train as positives (hallucination) | `SD/data_converter.py:60,140`; `SD/gt_builder.py:316-327` | V (flag), R (radar GT) |
| N-8 | Unmapped / UNLABELED GT objects are not ignore boxes, they train as background | `bev_box3d_loader.py:487-496`; `utils/bbox.py:363` | R |
| N-9 | No augmentation: `train_transforms=[]`, random per-sensor radar dropout commented out; radar augmenters exist unused | `R1/:444`, `R1/:885-911`; `xtorch_common/.../augmenter/` | V |
| N-10 | Radar aux head: hard one-hot centre target (no gaussian), heatmap on 2 m grid (`radar_head_grid_downsample_factor=2`) | `MM/tasks/box3d/decoding.py:160-162`; `TC/:295` | V |
| N-11 | Radar query RoI pooling exists but is off; threshold 0.01 | `SD/sparse_detection_parameters.py:213-214` | V |
| N-12 | `predict_quality=True` would emit `d*_loss_centerness/yawness` that `task.py` does not register → KeyError under UW (latent bug) | `SD/task.py:836-913` | R |
| N-13 | QNN: head is PTQ (no QAT); calibration uses 5 frames/sequence with float-model memory states, so int16 ranges never see long-lived tokens or the quantised loop's drift | `R1/:182,680,687`; `SD/memory_manager.py:197-207` | R |
| N-14 | Radar voxel input fake-quantised to 8 bit (v_r step ≈ 0.39 m/s); the 16-bit override is commented out (lidar gets 16-bit) | `efficient_pillar_scatter.py:453`; `sparse_detection_temporal/definitions.py:172-185` | R |
| N-15 | No sensor identity in radar point features (Gen5 / Gen7 / corner mixed); 10k pillar cap vs 110k cells, cell priority by recency and input order | `radar_pypillars_voxelizer.py:150-152`; `deep_radar_encoder.py:80` | R |
| N-16 | Memory positions not clamped before the positional encoding and not dropped when out of range | `SD/fusion_head.py:1323` vs `:781-782` | R |
| N-17 | Matching bias `memory_query_cost_bias=-1.25` lets a poorly localised memory token keep the positive | `TC/:500` | R |
| N-18 | QNN eval uses YUV420_QC, train/convert YUV444 (TODO in code): untested chroma gap on target | `xtorch_common/config/input_configs.py:422-440` | R |

### 10.2 Ranked plan (FP reduction per effort)

**Tier 0: no retraining (eval, post-processing, conversion)**
1. Track confirmation: N-of-M hits before an ID is output, plus ageing of tracks that sit in [0.25, 0.35) (N-1). Cost: ~1-3 frames of birth latency.
2. Radar-query threshold sweep 0.01 → 0.05 / 0.1 / 0.2 at eval (N-11), with stopped-vehicle recall.
3. QNN: calibrate on frames 20-200 of long sequences with the quantised loop's own states; 300-frame torch-vs-QNN score-drift test (N-13). Also QNN eval with YUV420 (N-18).
4. Audits: share of corridor predictions masked by ignore boxes (F-85), 10k pillar-cap saturation rate, voxelizer C++/torch parity (N-15).

**Tier 1: training only, no export change (one "label and loss hygiene" run)**
5. Evidence-based GT: boxes with 0 radar points **and** not camera-visible → ignore, for fusion and radar-head GT; unmapped labels → ignore (N-7, N-8).
6. Radar-head loss masked for radar-dropped samples (§7).
7. Align matcher focal cost with the loss α/γ; then sweep α/γ, not loss weights (N-4, N-5).
8. Denoising: exclude z from the background relabel (N-6).
9. Clutter emphasis: `sample_weights` > 1 on mined gantry / bridge / guardrail frames; later, clutter negative queries at static radar peaks with no GT nearby.
10. Augmentation: random per-sensor radar dropout, existing radar augmenters, small extrinsic jitter, camera photometric (N-9). Separate run; it changes the data distribution.

**Tier 2: model changes with small export cost**
11. H2 learned per-query sensor weights (§9, first pick, unchanged).
12. Radar queries with evidence: `radar_query_roi_pooling=True` + proposal-score embedding (N-11).
13. Memory: entry gate on score and an age/score/dt embedding; longer or stride-randomised training sequences (N-2, N-3).
14. Quality head fused into the score (fix N-12 first).
15. 16-bit radar voxel input; sensor-type channels (N-14, N-15; on-target buffer change).
16. E1 finer camera level (with H2).

**Suggested order of runs:** Tier 0 now (no GPU training) → run A = H2 (§9) → run B = Tier 1 items 5-8 as one hygiene bundle on top of the winner → run C = items 12 + 13. Bundling 5-8 trades attribution for budget; they are all label/loss consistency fixes with the same expected sign.

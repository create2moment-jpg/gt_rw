# 06 Training and losses (online model `sparse_detection_temporal_1v5r`)

Scope: targets, matching, every loss term with its weight, loss aggregation, modality dropout and its ground-truth handling, the temporal training loop, schedule, datasets and sample weights, for the SD-only 1v5r builders `get_run_config_loomy` / `get_run_config_loomy_trifocal` (`V5/model.py:244,266`). Where the multi-task release builder (`RT5/`) differs, it is noted. Shared mechanics are documented for GT in `../ground_truth/06_training_and_losses.md` and are only summarised here.

Method: read-only static reading, 2026-11-29; nothing executed or trained. "(inference)" = derived from code, not observed. "(derivation)" = arithmetic on verified values. Query kinds and slot layout: `04_query_lifecycle.md`.

Path aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `SDT/` = `MM/configs/model/sparse_detection_temporal/`, `V5/` = `MM/configs/model/sparse_detection_temporal_1v5r/`, `RT5/` = `MM/configs/model/release_temporal_1v5r/`, `RT/` = `MM/configs/model/release_temporal/`, `BOX/` = `MM/tasks/box3d/`, `RFT/` = `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py`, `XT/` = `xtorch/src/xtorch/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`.

Key values: `B = 16` per GPU (H200: 24) (`RT/model.py:1035`), 10-frame training sequences (`RT/model.py:983-999`), 480 main tokens (`R 32 + Q 256 + TR 192`), `L = 4`, `G = 10`, `K = 11` (`TC/:372`), at most 250 GT boxes per frame (`SD/definitions.py:30`).

---

## 1. Target generation

### 1.1 Pipeline

```mermaid
flowchart TD
  L0["Loomy LABEL_DYO stream<br/>FAR_RANGE_EXTENDED layout, subclass ids, max 250 boxes<br/>TC/:113-157"] --> L1["Loader transform FixedRadarDropout(FC1_MRR_CRF_CRR)<br/>box_mask &= centre azimuth in FC1 ±60° ∪ active radar FOVs<br/>RFT/:298-314"]
  L1 --> G0["ghost filter (sign_bridge_ghosts_in_training.json)<br/>SD/gt_filter.py, TC/:321"]
  G0 --> G1["GroundTruthBuilder<br/>offset removal, motion zeroing<br/>SD/gt_builder.py:80-128"]
  G1 --> CAM["camera GT for FC1 (FILTER occlusion)<br/>-> focal head + camera_visibility_mask<br/>SD/data_converter.py:118-146"]
  G1 --> BEV["BEV GT (radar present)<br/>-> radar aux head loss<br/>SD/gt_builder.py:297-327"]
  G1 --> FUS["fusion GT: valid boxes left-packed,<br/>masked-with-size -> ignore boxes<br/>MM/utils/bbox.py:361-398"]
  FUS --> DROP{"radar dropped<br/>for sample? (train)"}
  DROP -- "yes" --> FIL["keep camera-visible boxes only<br/>(removed, not ignored)<br/>SD/head.py:795-826"]
  DROP -- "no" --> KEEP["unchanged"]
  FIL --> DN["DN targets + Hungarian targets"]
  KEEP --> DN
```

1. **Loader.** The task stream loads `LABEL_DYO` with the 1v5r BEV layout (`FAR_RANGE_EXTENDED_BEV_LAYOUT`, x [-96, 192], y [-48, 48], 1 m) and, because `predict_subclasses=True`, the source-label → subclass mapping `SOURCE_LABEL_TO_CLASS` (`TC/:113-157`, `:132`; layout passed at `SDT/model.py:190`). Box cap `MAX_BOX_COUNT = 250`.
2. **Sensor-coverage masking in the loader.** `common_transforms = [FixedRadarDropoutConfig(FC1_MRR_CRF_CRR)]` (`RT/model.py:1051`, inherited by both 1v5r builders). For every frame it keeps radar points of the active sensors only and sets `box_mask = False` for GT whose **centre azimuth from the ego origin** is outside `FOV_FC1` (±60°) ∪ the FOVs of the active radars of the detected generation (`RFT/:171-194,298-314`; FOV tables `:91-106`, `FOV_FC1` `:129-131`). The box keeps its size, so in the fusion GT it becomes an **ignore box** (`ignore_mask = ~gt_mask & (dims != 0).any(-1)`, `MM/utils/bbox.py:361-363`) (derivation from the two code paths). For the full 5R set the union is the whole circle for Gen7 (CR front ±135°, CR rear, MRR ±70°, derivation from `RFT/:100-106`); for Gen5 it depends on whether `LRR5_REAR` is in `RADAR_ID_IN_5R`, which lives in the external `data_formats` package (not verifiable).
3. **Ghost filter, builder, motion zeroing**: as GT (`../ground_truth/06_training_and_losses.md` §1.1; converter selection `MM/modules/data.py:96-98`, ghost file `TC/:321`).
4. **Camera GT** for the cameras present in `CameraOrder` (FC1 only) with `OcclusionMode.FILTER` (`SD/data_converter.py:118-130`; `SD/gt_builder.py:169-295`). Its per-box mask, aggregated over cameras, becomes `camera_visibility_mask` on the fusion GT (`SD/data_converter.py:145-150`). For trifocal configs the FC1 stream provides the camera model used here (inference: the trifocal sub-view IDs are not in `CameraOrder`, `SD/definitions.py:584-589`).
5. **BEV GT** for the radar head whenever radar is in the sample (`SD/data_converter.py:133-136`). Its visibility mask is a copy of the builder mask (`SD/gt_builder.py:316-317`), so the AND with the fusion mask at `SD/data_converter.py:142-143` is a no-op. Its `VALID` entry is the frame validity (`SD/gt_builder.py:322-325`).
6. **Fusion GT**: 16-d box `[x, y, z, log l, log w, log h, sin, cos, 3 lights, vx, vy, ax, ay, yaw_rate]`, left-packed valid boxes plus packed ignore boxes plus `camera_visibility_mask` (`MM/utils/bbox.py:361-398`).
7. **Radar-dropout filter (training only).** If a sample's radar is dropped (§7), `fusion_gt.filter(camera_visibility_mask | ~dropped)` removes every non-camera-visible box of that sample **entirely** (`SD/head.py:795-826`; `DenseFusionGT.filter`, `SD/definitions.py:265-286`, which keeps ignore boxes unchanged and does not add new ones). Applied before DN (`SD/head.py:560-566`) and again in the loss (`SD/loss.py:86-94`, idempotent). This is **F-64**.

Two different "not sensed" treatments therefore coexist (derivation): loader coverage masking produces ignore boxes, radar dropout produces background. See candidate 1V-C4.

### 1.2 Ignore handling
As GT (`../ground_truth/06_training_and_losses.md` §1.2): an unmatched prediction near an ignore box (r-phi rule with 15 % radial tolerance, F-85, or BEV containment) loses its classification loss (`SD/fusion_head_loss.py:553-671,742`). In the radar head loss, masked-out boxes become non-trainable regions (`BOX/loss.py:141,267-295`).

---

## 2. Matching

One-to-one Hungarian, each layer separately, all layers in one batched call (`SD/fusion_head_loss.py:443-483`):

$$ C_{ij} = 2.0\,[\mathrm{FC}^{+}_{ij} - \mathrm{FC}^{-}_{ij}] + \sum_{k=0}^{7} w_k |b_{ik} - g_{jk}| + \beta\,\mathbb{1}[i \ge 288]\,\mathbb{1}[\neg\mathrm{first}_b],\qquad p = \sigma(z_{i,\pi(y_j)}) $$

| Symbol | 1v5r value | Evidence |
|---|---|---|
| `π(y)` | parent of the GT class (subclass labels mapped to parents for matching) | `SD/fusion_head_loss.py:305-310` |
| `FC` | focal cost, `α_m = 0.25, γ_m = 2` (matcher defaults) | `SD/fusion_head_loss.py:247-255`; F-21 |
| `w` | 0.5, 0.5, 0.25 x 6 over (x, y, z, log dims, sin, cos) | `SD/definitions.py:628-636` |
| `β` | -1.25 on the last 192 slots (memory), when a track exists in the sequence | `TC/:500`; `SD/fusion_head_loss.py:384-388`; `SD/task.py:631-632` |
| kernel | standard CUDA Hungarian (480 < 1024 workers) | `SD/definitions.py:650` |

Size: 64 matrices of `480 x N_b` per H100 step (derivation). Every valid GT is matched since `N_b <= 250 < 480`. Ties and semantics of the bias as in GT (F-29).

---

## 3. Fusion-head losses (main queries)

All four layers in one dense pass (`SD/fusion_head_loss.py:673-840`). `M_l = max(1, Σ matched · w_b)` with per-sample weights `w_b` (§9), local to the GPU (`:728-730`).

### 3.1 Classification: multi-label sigmoid focal loss
`sigmoid_focal_loss(z, t, α = 0.4, γ = 1)` (`SD/fusion_head_loss.py:733-738`; `SD/definitions.py:648-649`), forwarded from the config (`SD/task.py:627-628`):

$$ \mathcal{L}^{l}_{cls} = \frac{2.0}{M_l}\sum_{b} w_b \sum_{i,k} m^{ign}_{bi}\, m^{sub}_{bik}\, \mathrm{FL}(z_{bik}, t_{bik}) $$

- Targets `t` are **multi-hot**: a subclass GT activates its own column and its parent column (`DyoLabelClasses.to_multilabel_targets`, `MM/common/data/dyo_label_utils.py:109-132`; used at `SD/fusion_head_loss.py:532-533`). Example: BUS → LargeVehicle + Bus.
- Subclass mask `m^sub` (`targets_to_mask`, `dyo_label_utils.py:135-164`; applied `SD/fusion_head_loss.py:739-740`): parent columns are always trained; subclass columns only for rows whose target has an active subclass of that parent. Unmatched queries and parent-only GT never train subclass columns. This is why scoring and memory selection use parent columns only (`SD/fusion_head.py:1091-1094`).
- `m^ign` = not ignored or matched (`:741-742`).

### 3.2 Box regression
Identical to GT (`../ground_truth/06_training_and_losses.md` §3.2): SmoothL1 (β = 0.3 m) on x, y, z; L1 on log dims and (sin, cos); L1 on vx, vy, ax, ay, yaw rate normalised by the number of matched predictions with valid motion; lights computed with weight 0 (`SD/fusion_head_loss.py:756-836`; weights `SD/definitions.py:628-645`). Per-sample weights multiply every term (`:726-729,800,820`).

### 3.3 Deep supervision
`d{0..3}_loss_cls`, `d{0..3}_loss_bbox` (`SD/fusion_head_loss.py:1146-1147`), shared `PredictionHead`, no box refinement (F-13). `loss_proj` is not emitted (image cost 0, `SD/definitions.py:651`).

---

## 4. Denoising

Construction (training only, `SD/head.py:552-555`): 10 groups, centre noise `u ~ U[-1,1]^3` times half the rotated extent, `noise_scale 1.0`, `noise_trans 0.0`, background if `max_d |u_d| > 0.7` (`TC/:436-442`; `SD/denoising.py:276-304`). `P(positive) = 0.343` (F-30). DN uses the radar-dropout-filtered GT (§1.1 step 7).

Loss (`SD/fusion_head_loss.py:1162-1196`):
- Class targets multi-hot; background rows all zero (`:1166-1173`).
- `class_average_factor = 1.0`, because `SparseDetectionTask.loss` does not forward `dn_class_average_factor = 0.22` (`SD/task.py:621-637` vs `TC/:499`) (F-02, applies to 1v5r).
- No ignore mask, no `batch_mask`, no `sample_weights` (`:1180-1193`) (F-23).
- Negative DN queries still receive motion L1 (F-49).
- `dn_loss_weight = 1.0` (`SD/definitions.py:646`).

---

## 5. Camera focal head loss (FC1)

One `FocalHead` on the FC1 stride-32 feature map (`SD/head.py:161-163,402-419`; `restrict_to_single_camera`, `TC/:460-484`, called at `V5/model.py:386`). It runs outside `ModuleState.INFERENCE` only and does not feed the decoder (`SD/head.py:403`). Loss stride relative to the WIDE output view: `stride / VIEW_SCALE[view] · VIEW_SCALE[WIDE]` (`TC/:226-233`), i.e. 32 for the monofocal config (WIDE reference) and 16 for the trifocal config (FAR_CROP reference, `SDT/model.py:305`) (derivation, as in `../design_study/1v5r/README.md` §3.1).

Matching (per image, Hungarian): class cost weight 2 (copied from the loss weight), GIoU cost 2, L1 cost 0, centre cost 0 (`TC/:502-511`; `SD/camera_head_loss.py:113-133`).

Losses (`SD/camera_head_loss.py:378-450`), with `M` = weighted number of matched locations:

| Subloss | Formula | Weight | Evidence |
|---|---|---|---|
| `class_loss` | sigmoid focal, `α = 0.5, γ = 2` (hard-coded), targets = **one-hot × IoU(pred, GT)**; ignored unmatched locations masked | 2 | `:427-433`; targets `:345-349` |
| `bbox_l1_loss` | L1 on normalised `(cx, cy, w, h)` of matched | 5 | `:440-447` |
| `bbox_giou_loss` | `1 - GIoU` of matched | 2 | `:434-446` |
| `centerness_loss` | Gaussian focal on the centre heatmap | 1 (implicit) | `:421-425` |
| `center_loss` | L1 on 2D centre | 10 | `:442-444` |

Batch mask = `valid_frame & camera valid_frame`; sample weights forwarded (`SD/loss.py:133-144`). Note the class targets use the raw GT label id (subclass where present) as a one-hot (`SD/camera_head_loss.py:348`, labels from `SD/gt_builder.py:269`), unlike the fusion head's multi-hot parent+subclass targets: see candidate 1V-C5.

---

## 6. Radar auxiliary head loss

`BevBox3dLoss(volumetric_grid = 2 m grid, num_classes = 11, use_focal_loss=True)` (`SD/task.py:657-663`; grid `SD/task.py:547-555`), called as `radar_head_loss(preds.radar_head_output, ground_truth.bev)` (`SD/loss.py:146-152`). On the 144 x 48 grid (derivation):

| Subloss (`radar_head_*`) | Definition | Mask | Evidence |
|---|---|---|---|
| `objectness_loss` | torchvision sigmoid focal (defaults `α 0.25, γ 2`) against objectness labels smoothed by 0.01 | trainable region (ignore regions from masked boxes and BEV grid mask removed) | `BOX/loss.py:70-75,207-215` |
| `class_loss` | cross-entropy over 11 classes, label smoothing 0.04 | cells with a GT object | `BOX/loss.py:77,218` |
| `delta_center_xy_loss`, `delta_front_xy_loss`, `z_center_loss`, `width_loss`, `height_loss` | L1 | cells with a GT object | `BOX/loss.py:220-239` |

Properties (all from `BOX/loss.py:110-174,241-249`):
- Invalid frames are removed: the loss keeps only batch elements with `target[VALID]`, which is the frame validity (`BOX/loss.py:110-124`; `SD/gt_builder.py:322-325`). Correction to F-62 (candidate 1V-C3).
- **Radar dropout is not masked**: dropped samples are trained to predict the full BEV GT from a zeroed map (F-62, with F-56). The camera-FOV filter of §1.1 step 7 is not applied to the BEV GT either.
- Every subloss is a plain **sum** over cells and batch, not normalised by the number of cells or objects (`BOX/loss.py:241-249`). Its magnitude scales with `B` and the grid (derivation). Uncertainty weighting absorbs a constant scale at equilibrium (§8), but the transient and the clipping interaction differ from the normalised fusion losses (inference).
- Sample weights are not passed (`SD/loss.py:149`).

---

## 7. Modality dropout (radar only)

Configuration: `probability = 0.1`, `droppable_modality_indices = (1,)` (radar only), `filter_gt_to_camera_fov_on_radar_dropout = True` (`V5/model.py:380-384`), `steady_dropout_iterations = 11` (`TC/:444`); same in `RT5/model.py:355-357`.

Mechanism (`SD/head.py:892-946`):
- Every 11 forward calls, draw `u ~ U[0,1]^B`; sample b drops iff `u_b >= 0.9` and `u_b != min(u)` (`:929-930`). Only radar is droppable (`:916-921`), so the modality choice is fixed (`:934-937`). The flags are held for 11 calls (`:927-946`). Expected dropped fraction per step `0.1 · 15/16 = 9.4 %` (derivation).
- Dropped radar features are set to 0 before the embedder and the radar head (`SD/head.py:439-441`).

What a dropped sample sees in training (derivation from the code paths):

| Consumer | Dropped-sample behaviour | Evidence | Finding |
|---|---|---|---|
| Fusion decoder radar term | constant `ReLU6(BN(0))` map, projected with bias | `SD/head.py:169-176,481-485` | F-63 |
| Radar head | runs on zeros (batch guard never fires for B ≥ 2) | `SD/head.py:446,451` | F-56 |
| Radar queries | 32 proposals from the zero-map head output | `SD/head.py:473` | F-56 |
| Radar head loss | full BEV GT, no mask | `SD/loss.py:146-152` | F-62 |
| Fusion and DN GT | only camera-visible boxes; others **removed** | `SD/head.py:560-566`; `SD/loss.py:86-94` | F-64 |
| Temporal memory | memory tokens of radar-only objects tracked before the drop have no GT to match for up to 11 steps | `TC/:444`; F-64 | F-64, F-65 |

Other properties: the dropout counter is per forward call, not per sequence, so a pattern can start mid-sequence and carry across sequence boundaries (F-65); with `B = 1` nothing is ever dropped (F-57). At inference no radar is dropped unless `drop_radar_in_inference=True` (default False, `SD/sparse_detection_parameters.py:139`; `SD/head.py:948-981`). Per-radar dropout exists as `RandomRadarDropoutConfig` but is commented out in the release builder (`RT5/model.py:907-912`); radar subsets are evaluated, never trained (`../design_study/1v5r/README.md#dc-r-07`).

---

## 8. Loss aggregation: uncertainty weighting

`loss_aggregation = "uncertainty_weighted"`, `normalize_post_uw_subloss_weights = True` (`RT/model.py:637-638`; `RT5/model.py:521`). Per subloss (`XT/losses/multi_task/uncertainty_weighted_task_loss.py:176-200`):

$$ \mathcal{L} = \sum_i w_{task}\,\tilde w_i\left(\frac{L_i}{c_i e^{2 s_i} + 10^{-10}} + s_i\right),\quad c_i = 1\ (\text{cls}),\ 2\ (\text{reg}),\quad \tilde w_i = \frac{\omega_i}{\sum_{j\in\text{configured}}\omega_j} $$

Configured sublosses and post-UW weights `ω` (`SD/task.py:833-913`; `TC/:456`; `SD/sparse_detection_parameters.py:305`; `SublossConfig` default 1.0, `uncertainty_weighted_task_loss.py:42-53`):

| Group | Sublosses | `ω` each | Configured mass | Emitted in 1v5r training |
|---|---|---|---|---|
| Fusion | per layer: `loss_cls`, `loss_bbox`, `loss_proj`, `dn_loss_cls`, `dn_loss_bbox` (20) | 1.5 | 30 | 16 (no `loss_proj`) |
| Camera (1 head) | `class`, `bbox_l1`, `bbox_giou`, `centerness`, `center` (5) | 0.5 | 2.5 | 5 |
| Radar head | 7 sublosses | 1.0 | 7 | 7 |
| Total | 32 | | 39.5 | 28 |

Normalised weights (derivation): fusion `1.5/39.5 = 0.038`, camera `0.0127`, radar `0.0253`; emitted mass `16·0.038 + 5·0.0127 + 7·0.0253 = 0.848`. Task weight `w_task = loss_weight = 1.0` for the SD-only builders (`TC/:269`; `SD/task.py:581-583`) and **42.0** in the release builder (`RT5/model.py:349`, occupancy 12.2 at `:382`); with gradient clipping at 1.0 the absolute task weight acts mainly through relative gradient shares (F-83, hypothesis). At equilibrium each subloss is effectively log-weighted (`e^{2s_i} = 2 L_i / c_i`), so constant factors inside a subloss (class weight 2.0, missing DN 0.22, the unnormalised radar sums of §6) are largely absorbed (derivation, `../design_study/training/README.md#dc-t-10-uncertainty-weighted-multi-task-loss`). Log-sigmas are optimised with weight decay (F-27).

---

## 9. Sample weights (`fence_scenes`)

`use_weighted_loss=True` sets `weight_loss_groups = {"fence_scenes": LossWeightGroup(split_hashes=[], weight=2.0, task_id="sparse_detection")}` (`V5/model.py:221-228`); both builders default to `False` (`V5/model.py:245,267`). Plumbing: `inject_sample_weights` reads sequence names from `FRAME_META`, takes the highest weight of groups whose split hashes prefix the name, returns `None` if all weights are 1.0 and otherwise writes `sample_weights` into the task GT (`MM/utils/sample_weights.py:22-93`; call `MM/modules/training.py:577`). With `split_hashes=[]` no sequence matches, so the feature is a no-op even when enabled (**F-71**).

If it were active, the weights would reach: fusion main losses (`SD/loss.py:161`; `SD/fusion_head_loss.py:719-729,800,820`) and the camera focal head (`SD/loss.py:142`); not the DN loss (F-23) and not the radar head loss (`SD/loss.py:149`). Normalisation divides by the weighted match count, so a uniform weight cancels (`SD/fusion_head_loss.py:729-748`).

---

## 10. Temporal training loop, schedule, data

| Item | 1v5r SD-only value | Evidence |
|---|---|---|
| Temporal training | `enable_temporal_training=True`, `update_every_n_steps=1`, `backprop_for_n_states=1` | `RT/model.py:698-700` |
| Gradient through time | none: memory fields detached on write | `SD/memory_manager.py:489-496` (F-28) |
| Sequence length / subsampling | 10 frames, subsampling 3 (train); full recordings (evaluate); 5 frames (convert) | `RT/model.py:983-1004`; `CALIBRATION_SAMPLES_PER_SEQ = 5` at `RT/model.py:236` |
| Iterators | only `sparse_detection_default` kept | `SDT/model.py:187-189` |
| Shuffle | frame-level, across 40 recordings (train) | `RT/model.py:1040-1041` |
| Dataset | Loomy `release_multitask`, ADA catalog index revision 6; versions train 136, val 152, test 153, calib 149 | `RT/model.py:243,958-970` |
| Legacy alliance names | `dynamic_objects_bev_multimodal_2Hz:5` (likely unused on the Loomy path, inference as F-05) | `SDT/model.py:191` |
| Epoch length | `678,296 / (16 · GPUs · nodes)` steps | `SDT/model.py:104,194-196` |
| Epochs | 5 | `SDT/model.py:198` (`RT5`: 8, `RT5/model.py:466`) |
| Optimiser | AdamW, lr 1e-3, weight decay 0.01 on all params | `RT/model.py:617-621`; F-27 |
| Schedule | `LinearLR(0.1 → 1.0)` for `int(0.15 · E_RT)` steps, then cosine to `0.001 · lr` | `RT/model.py:622-636` |
| Warmup base | `E_RT` uses `NUM_TOTAL_FRAMES = 650,000` of the release base, frozen before SDT overrides the epoch length (about 4 % short, F-04 pattern) | `RT/model.py:239,585-587`; `SDT/model.py:194-196` |
| Precision / clipping | bf16-mixed / `gradient_clip_val = 1.0` | `RT/model.py:595,606` |
| Online validation in TRAIN | disabled (`limit_val_batches` 0 for train, "OOM issues") in the trifocal base | `RT/model.py:592-593` |
| NaN tolerance | 10 non-finite-gradient steps per epoch | `RT/model.py:636` (`tolerated_nan_gradients_per_epoch`) |

Distribution shift (inference, as GT): training memory never exceeds 10 frames, evaluation runs whole recordings.

---

## 11. Gradient flow

```mermaid
flowchart LR
  subgraph Enc["Encoders (trainable)"]
    CAM["FC1 camera backbone (mono or trifocal)"] --> CE["CameraEmbedder 64->256 (after sampling)"]
    CAM --> FOC["FocalHead (FC1)"]
    RAD["Radar DeepRadarNet + FPN (QAT)"] --> REM["radar embedder 64->64 (map)"]
    REM --> RPJ["projector 64->256 (after sampling)"]
    RAD --> RH["radar aux head"]
  end
  RH -- "no grad (proposals)" --> RQ["radar query refs"]
  RP["learned refs (256x3)"] --> QE["_query_embedder"]
  RQ --> QE
  TE["e_learned, e_radar"] --> POS["query pos"]
  QE --> POS
  MEMS["MemoryState t-1 (detached)"] -. "no grad" .-> QE
  POS --> DEC["Decoder x4"]
  CE --> DEC
  RPJ --> DEC
  DEC --> PH["PredictionHead"]
  PH --> LM["fusion losses x4"]
  PH --> LD["DN losses x4"]
  FOC --> LC["camera focal losses"]
  RH --> LR["radar head losses"]
  LM --> UW["UW (log-sigmas trainable)"]
  LD --> UW
  LC --> UW
  LR --> UW
  UW --> OPT["AdamW + clip 1.0"]
```

Notes (inference from the cited paths): the radar encoder receives gradient from three sources (fusion via sampled radar features, the radar head losses, and, for dropped samples, nothing from fusion because the map is zeroed before the embedder); radar query positions receive no gradient; the camera backbone receives gradient from fusion sampling and the focal head.

---

## 12. Training-stability notes specific to 1v5r

1. Radar-dropped samples carry three inconsistent signals at once: zero radar features, radar-head targets of the full GT, and fusion targets reduced to the camera FOV (F-56, F-62, F-64).
2. The radar head losses are unnormalised sums over 6,912 cells x 16 samples, while all other sublosses are normalised by match counts (§6). Their raw values are several orders of magnitude larger than the fusion losses early in training (inference; not measured), which UW compensates through the log-sigmas.
3. Subclass columns are trained only on rows whose GT has a subclass; parent columns on all rows (§3.1). Any consumer that scores with all 11 columns (not the case in the head) would see uncalibrated subclass logits.
4. The hybrid DN mask at `B = 16` can reach about 1.1 GB per step in the worst case (`04_query_lifecycle.md` §8, F-76 mechanism).
5. Shared GT notes apply unchanged: F-02, F-21, F-23, F-27, F-28, F-29, F-30, F-49, F-50 (`../ground_truth/06_training_and_losses.md` §10-11).

---

## Differences from GT training (summary)

| Aspect | GT | 1v5r SD-only | Evidence (1v5r) |
|---|---|---|---|
| Classes | parents, one-hot | 11, multi-hot + subclass mask | `TC/:372`; `SD/fusion_head_loss.py:532-533,739-740` |
| Matching labels | as is | parents | `SD/fusion_head_loss.py:305-310` |
| Aux losses | none emitted | camera focal (5), radar head (7) | `SD/loss.py:128-152` |
| Modality dropout | any modality, GT kept | radar only, GT filtered to camera FOV | `V5/model.py:380-384` |
| Coverage masking | inert (no radar) | FC1 ±60° ∪ radar FOVs, masked GT → ignore boxes | `RFT/:304-314`; `MM/utils/bbox.py:361-363` |
| Batch / epochs / frames per epoch | 6 / 8 / 600k | 16 / 5 / 678,296 | `RT/model.py:1035`; `SDT/model.py:104,198` |
| UW emitted mass | 0.649 | 0.848 | §8 |
| Hungarian | jumbo, 1152 | standard, 480 | `SD/definitions.py:650` |

---

## Candidate findings

Not registered; take F-numbers from `../ground_truth/11_findings.md` when confirming. Registered findings this document relies on: F-02, F-04, F-21, F-23, F-27, F-28, F-29, F-30, F-49, F-56, F-57, F-62, F-63, F-64, F-65, F-71, F-76, F-83, F-85.

| ID | Category | Finding | Evidence | Status |
|---|---|---|---|---|
| F-62 (1V-C3) | DOC (correction) | F-62 says the radar-head loss "ignores radar dropout and `valid_frame`". The `valid_frame` part is wrong: the BEV GT's `VALID` is the frame validity and `BevBox3dLoss` keeps only valid batch elements for predictions and targets. Only the radar-dropout mask (and the camera-FOV GT filter) is missing. | `SD/gt_builder.py:322-325`; `SD/data_converter.py:135-136`; `BOX/loss.py:110-124` | Confirmed by reading |
| F-64 (1V-C4) | ARCH | Two "not sensed" GT treatments: loader coverage masking (`FixedRadarDropout`) keeps the box size, so the box becomes an **ignore box** in the fusion loss and a non-trainable region in the radar-head loss; radar-dropout filtering **deletes** the box, so it becomes background (F-64). The ignore path already exists and could be reused for the dropout case. | `RFT/:304-314`; `MM/utils/bbox.py:361-363`; `SD/definitions.py:265-286`; `SD/head.py:795-826` | Confirmed by reading; F-64 impact still a hypothesis |
| F-143 (1V-C5) | BUG (minor, training) | The FC1 focal head trains a single-label one-hot on the raw label id (the subclass where present, e.g. BUS only) scaled by IoU, and matches on raw labels; the fusion head uses multi-hot parent + subclass targets and parent-label matching. For subclass GT the camera head therefore pushes the parent column (e.g. LargeVehicle) towards 0. The camera head is auxiliary only, so the effect is on camera features (unmeasured). | `SD/camera_head_loss.py:345-349,129-133`; `SD/gt_builder.py:269`; `SD/fusion_head_loss.py:305-310,532-533` | Confirmed by reading; impact unknown |
| F-144 (1V-C6) | DOC/PERF | The seven radar-head sublosses are raw sums over cells and batch (no normalisation), unlike every other subloss. Their scale depends on `B` (16 vs 24 on H200) and the grid size, so changing the batch or `radar_head_grid_downsample_factor` changes the UW transient and clipping behaviour. | `BOX/loss.py:212-249`; `SD/task.py:547-555`; `RT/model.py:1035` | Confirmed by reading; effect inference |

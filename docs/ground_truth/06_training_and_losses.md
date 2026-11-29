# 06 Training and losses (GT model `sparse_detection_temporal_ground_truth_loomy`)

Line references are relative to the reference project root and were re-read for this document. "(inference)" = derived from code, not executed. "(derivation)" = arithmetic on verified values. Query kinds and slot layout are defined in `04_query_lifecycle.md`.

Path aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `RT/` = `MM/configs/model/release_temporal/model.py`, `XT/` = `xtorch/src/xtorch/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`.

Key values: `B = 6` (H200: 10) (`GT/model.py:329-331`), sequences of 10 frames (`GT/model.py:337,349-351`), `Q + TR = 1152`, `L = 4`, `G = 10`, at most 250 GT boxes per frame (`SD/definitions.py:30`).

---

## 1. Target generation

### 1.1 Pipeline
`convert_ada_box3d_gt_to_sparse_detection_gt` (`SD/data_converter.py:55-183`), called through `ada_data_to_sparse_detection_converter` with only the ghost-box filter (`SD/data_converter.py:203-208`; no `bev_layout`, no camera-based fusion filtering).

1. Ghost-box filter (optional, `gt_filter_path="sign_bridge_ghosts_in_training.json"`, `TC/:321`): removes boxes by `(sequence, track_id)` or by centre at a timestamp, by zeroing all per-box fields in place (`SD/gt_filter.py:180-221,236-250`). A zeroed box has zero size, so it becomes padding, not an ignore box (`MM/utils/bbox.py:363`).
2. `GroundTruthBuilder.from_bev_box3d_gt_tuple` (`SD/gt_builder.py:80-128`): class offset removed so IDs start at 0 (`:97-98`); velocity, acceleration, yaw rate set to 0 where the motion mask is false, **in place** on the batch tensors (`:106-111`, F-26).
3. Camera GT is built for every camera (`SD/data_converter.py:121-130`) although the camera focal heads are disabled in GT (`GT/model.py:299`) (wasted work, F-17b).
4. Fusion GT `build_gt_boxes_per_frame` (`MM/utils/bbox.py:312-398`): yaw `= atan2(R10, R00)` (`:356`); 16-d target box `[x, y, z, log l, log w, log h, sin, cos, 3 lights, vx, vy, ax, ay, yaw_rate]` (encoding at `:366-379`); valid boxes left-packed with a `valid_mask`; **ignore boxes** = boxes with mask false but non-zero dimensions, packed separately (`:363,389`).

Range filtering is done in the loader through the task stream config (BEV layout passed at `GT/model.py:310-317`); the converter does not filter by range (inference: whether out-of-range boxes arrive masked-with-size, and thus become ignore boxes, depends on the loader and was not traced).

### 1.2 Ignore handling in the loss
`_calculate_ignore_mask` (`SD/fusion_head_loss.py:553-671`), per layer on the predicted centres. A prediction matches an ignore box if

- r-phi criterion (`:604-622`): `|r_ign - r_pred| < max(0.15 r_ign, 1 m)` and `|phi_pred - phi_ign| < 1 m / max(r_ign, 1 m)`; or
- BEV containment (`:627-648`): centre inside the oriented ignore rectangle; or
- 2D criterion (only with image cost, off in GT, `:654-669`).

Effect: the classification loss of an **unmatched** prediction matching any ignore box is zeroed (`:742`); matched predictions are never ignored. The mask is computed from the padded ignore tensor without its validity mask (`SD/fusion_head_loss.py:1035,1100-1105`), so zero padding entries behave like a 1 m box at the ego origin (r-phi rule with `r = 0`) (F-24, minor).

---

## 2. Matching cost

One-to-one Hungarian, every decoder layer separately, all layers in one batched call (`SD/fusion_head_loss.py:443-483`). DN predictions are not matched (`SD/fusion_head.py:1049-1062` removes them before the loss).

$$ C_{ij} = \lambda_{cls}\big[\mathrm{FC}^{+}_{ij} - \mathrm{FC}^{-}_{ij}\big] + \lambda_{box}\sum_{k=0}^{7} w_k\,|b_{ik} - g_{jk}| + \beta\,\mathbb{1}[i \ge 896]\,\mathbb{1}[\neg\,\mathrm{first}_b] $$

$$ \mathrm{FC}^{+} = \alpha_m (1-p)^{\gamma_m}(-\log(p+\epsilon)),\quad \mathrm{FC}^{-} = (1-\alpha_m)\,p^{\gamma_m}(-\log(1-p+\epsilon)),\quad p = \sigma(z_{i,y_j}) $$

| Symbol | Value | Evidence |
|---|---|---|
| `lambda_cls` | 2.0 (`class_loss_weight`) | `SD/definitions.py:627`; `SD/fusion_head_loss.py:252-253` |
| `alpha_m, gamma_m` | 0.25, 2.0 (matcher defaults, not configurable here) | `XE/matching/hungarian_matcher.py:317-345`; `SD/fusion_head_loss.py:251` |
| `lambda_box` | 1.0 | `SD/fusion_head_loss.py:250` |
| `w_0..w_7` (x, y, z, log l, log w, log h, sin, cos) | 0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 | `SD/definitions.py:628-636`; `SD/fusion_head_loss.py:84,110-117` |
| `beta` (memory query bias) | -1.25 on the last 256 slots | `TC/:500`; `SD/fusion_head_loss.py:366-388` |
| `first_b` | `max_track_id == -1` of the incoming state | `SD/memory_manager.py:158-165`; `SD/head.py:605`; `SD/loss.py:155-163` |
| Image cost | off (`image_cost_weight = 0`) | `SD/definitions.py:651`; `SD/fusion_head_loss.py:240` |

Box cost units are metres (x, y, z), log metres, and raw (sin, cos) outputs (no normalization). Motion terms (velocity etc.) are not in the cost (`num_coords = 8`, `SD/fusion_head_loss.py:66,84`). The bias is a per-query additive constant (`XE/matching/hungarian_matcher.py:187-188`). Jumbo CUDA kernel (`GT/model.py:227`; `XE/matching/hungarian_matcher.py:223-227`), followed by a device synchronization (`:255`).

---

## 3. Per-layer losses (main queries)

Computed for all 4 layers in one dense pass (`SD/fusion_head_loss.py:673-840`). Per layer l: `M_l = max(1, number of matched predictions in the local batch)` (`:728-730`; sample weights are `None` for GT, `SD/data_converter.py:175-182`, so each match counts 1). There is no cross-GPU reduction of `M_l` in this function (`:728-730`).

### 3.1 Classification: sigmoid focal loss (torchvision)
`sigmoid_focal_loss(logits, one_hot_targets, alpha=0.4, gamma=1.0)` (`SD/fusion_head_loss.py:18,733-738`; values `SD/definitions.py:648-649`):

$$ \mathrm{FL}(z,t) = -\alpha_t\,(1-p_t)^{\gamma}\log p_t,\quad p_t = t\,\sigma(z) + (1-t)(1-\sigma(z)),\quad \alpha_t = 0.4\,t + 0.6\,(1-t),\ \gamma = 1 $$

$$ \mathcal{L}^{l}_{cls} = \frac{2.0}{c \cdot M_l}\sum_{b,i,k} m_{bi}\,\mathrm{FL}(z_{bik}, t_{bik}),\quad m_{bi} = \mathbb{1}[\text{not ignored} \lor \text{matched}] $$

with `c = class_average_factor = 1` for main queries (`:744-749`). Targets are hard one-hot (no IoU-aware/varifocal target). Sum runs over all 1152 queries and K classes; unmatched queries get all-zero targets.

### 3.2 Box regression
SmoothL1 for the centre, L1 for size and (sin, cos), L1 for motion with its own normaliser (`SD/fusion_head_loss.py:276,756-836`):

$$ \mathrm{SL1}_{\beta}(x) = \begin{cases} 0.5\,x^2/\beta & |x| < \beta \\ |x| - 0.5\,\beta & \text{otherwise}\end{cases},\quad \beta = 0.3\ \mathrm{m} $$

$$ \mathcal{L}^{l}_{box} = \sum_{d \in \{x,y,z\}} w_d \frac{\sum_{matched}\mathrm{SL1}_{0.3}(\hat b_d - g_d)}{M_l} + \sum_{d \in \{\log l,\log w,\log h,\sin,\cos\}} w_d \frac{\sum_{matched}|\hat b_d - g_d|}{M_l} + \sum_{d \in \{v_x,v_y,a_x,a_y,\dot\psi\}} w_d \frac{\sum_{motion}|\hat b_d - g_d|}{\max(1, M^{mot}_l)} + 0\cdot\mathcal{L}_{lights} $$

| Term | Weight | Evidence |
|---|---|---|
| x, y | 0.5 each | `SD/definitions.py:629-630` |
| z, log l, log w, log h, sin, cos | 0.25 each | `SD/definitions.py:631-636` |
| left/right turn signal, brake light | 0.0 (computed, no gradient) | `SD/definitions.py:637-639`; `SD/fusion_head_loss.py:770-814` |
| vx, vy, ax, ay, yaw rate | 0.25 each | `SD/definitions.py:640-644` |

`M^mot_l` = number of matched predictions whose GT motion is valid (`:820-822`). There is no IoU/GIoU loss and no direct yaw-angle loss (sin and cos are regressed independently and unnormalized, `SD/fusion_head.py:1470`). Projection, quality and sparsity losses are off in GT (`SD/fusion_head_loss.py:838,945-946,1127-1160`).

### 3.3 Deep supervision
All 4 decoder layers share the `PredictionHead` (`SD/fusion_head.py:1365-1369`) and each contributes its own `d{l}_loss_cls`, `d{l}_loss_bbox` (`SD/fusion_head_loss.py:1146-1147`), each with its own uncertainty weight (section 6). The same reference points feed every layer, so deeper layers only change the content vector (no box refinement, F-13).

---

## 4. Denoising (DN) construction

Training only (`SD/head.py:552-555`). Parameters (`TC/:436-442`): `G = 10`, `noise_scale = 1.0`, `noise_trans = 0.0`, `large_displacement_threshold = 0.7`.

### 4.1 Noise distribution (`SD/denoising.py:276-304`)
For each GT copy: `u ~ U[-1,1]^3` iid (`:291`), half extents `e/2` of the rotated box's axis-aligned hull in x/y and half height in z (`:279-287`):

$$ c' = c + u \odot \tfrac{e}{2} \cdot 1.0,\qquad \hat c = \mathrm{clamp}\Big(\frac{c' - r_{min}}{r_{max}-r_{min}}, 0, 1\Big) $$

Only centres are noised. Dimensions, yaw, and class are not injected into the query (content is zero, `SD/fusion_head.py:976`); the DN query only knows its position.

### 4.2 Positive/negative split and P(positive) = 0.343
Label set to background (`num_classes`) iff `max_d |u_d| > 0.7` (`SD/denoising.py:301-304`).

Derivation: `|u_d| ~ U[0,1]`, so `P(|u_d| <= 0.7) = 0.7`. Independence over the three axes gives

$$ P(\text{positive}) = P\big(\max_d |u_d| \le 0.7\big) = 0.7^3 = 0.343,\qquad P(\text{negative}) = 0.657 $$

Per GT and frame (10 groups): 3.43 positive and 6.57 negative DN queries on average. Because z is one of the three axes, a vertical offset above 70% of the half height alone makes a negative (for a 1.5 m tall car: 0.53 m) (F-30). All DN centres, positive or negative, lie inside the object's axis-aligned hull (`|u_d| <= 1`), so "negatives" are off-centre queries inside the object (derivation).

### 4.3 Layout and mask
Padded block of `P = 10 * max_b N_b` slots in front of the 1152 main tokens, group-wise mask (no cross-group DN attention; main tokens cannot see DN). Details and the full visibility table: `04_query_lifecycle.md` section 8.

---

## 5. DN loss

Same `_compute_losses` with fixed DN-to-GT assignment (`SD/fusion_head_loss.py:1162-1196`):

- Class target: one-hot over `K+1` classes with the background column dropped, so negatives have all-zero targets (`:1175`).
- `is_matched = any(target > 0)`, so only positive DN queries count as "matched" (`:728`): `M^DN_l = max(1, #positive DN)`. Position, size and yaw losses are applied to positive DN queries only.
- Motion loss uses the GT motion mask of the source GT (`SD/denoising.py:242`; `SD/fusion_head_loss.py:1187-1189`), not intersected with positives, so **negative DN queries also receive motion L1 loss** (`SD/fusion_head_loss.py:817-822`) (proposed F-49).
- `class_average_factor = self._dn_class_average_factor`, which is **1.0**, not the configured 0.22: `SparseDetectionTask.loss` does not forward `dn_class_average_factor` (`SD/task.py:617-637` vs `TC/:499`; default `SD/fusion_head_loss.py:191`) (F-02). Intended DN classification loss is `1/0.22 = 4.55` times the actual one.
- `ignore_mask=None`, `batch_mask` and `sample_weights` not passed (`SD/fusion_head_loss.py:1180-1193`) (F-23): DN loss also runs for frames that `valid_frame` excludes from the main loss (`SD/loss.py:160`).
- `dn_loss_weight = 1.0` multiplies both DN terms (`SD/fusion_head_loss.py:1195-1196`; `SD/definitions.py:646`).

$$ \mathcal{L}^{l}_{dn,cls} = \frac{2.0}{1.0 \cdot M^{DN}_l}\sum_{DN}\sum_k \mathrm{FL},\qquad \mathcal{L}^{l}_{dn,box} = \text{as } \mathcal{L}^{l}_{box} \text{ with } M^{DN}_l $$

---

## 6. Uncertainty-weighted aggregation

`loss_aggregation = "uncertainty_weighted"`, `normalize_post_uw_subloss_weights = True` (`RT/:1610-1611`); built in `MM/modules/training.py:290-296`. The task-level `SparseDetectionLoss` returns all sublosses (`SD/loss.py:153-168`); the UW loss ignores the task total and weights each subloss (`XT/losses/multi_task/uncertainty_weighted_task_loss.py:176-200,224`):

$$ \mathcal{L} = \sum_{i} w_{task}\,\tilde w_i \left( \frac{\mathcal{L}_i}{c_i\,e^{2 s_i} + 10^{-10}} + s_i \right) $$

| Symbol | Value | Evidence |
|---|---|---|
| `s_i` | learnable log sigma per subloss, init 0 | `uncertainty_weighted_task_loss.py:110-115`; `:52` |
| `c_i` | 1 for classification, 2 for regression | `:35-38`; types in `SD/task.py:847-868` |
| `w_task` | 1.0 | `TC/:269`; `SD/task.py:581-583` |
| `tilde w_i` | `post_uw_weight / sum(post_uw_weight)` over all configured sublosses of the task | `:280-306` |

Configured sublosses (`SD/task.py:833-913`): per layer `loss_cls, loss_bbox, loss_proj, dn_loss_cls, dn_loss_bbox` with `post_uw_weight = 1.5` (`TC/:456`), i.e. `4*5*1.5 = 30`; no camera heads (`num_camera_heads = 0`); 7 radar-head sublosses with weight 1.0 = 7. Sum = 37, so `tilde w = 1.5/37 = 0.0405` for each fusion subloss (derivation). Only 16 of those are emitted in GT (`loss_proj` needs image cost; radar head is off), so the realised fusion weight mass is `16 * 1.5 / 37 = 0.649` (derivation).

Equilibrium (derivation): `d/ds_i` of one term is zero at `e^{2 s_i} = 2 L_i / c_i`, where the effective gradient scale on the network becomes `tilde w_i / (2 L_i)`. At the UW optimum each subloss is normalized by its own magnitude, so constant factors inside a subloss (the 2.0 class weight, the missing 0.22 DN factor of F-02) are largely absorbed by `s_i`; they matter mostly during the transient before `s_i` adapts and through the weight decay on `s_i` (F-27).

Each subloss is checked `subloss.item() >= 0` (`uncertainty_weighted_task_loss.py:181`), one host sync per subloss per step (F-17b). Enabling quality or token-halting losses would emit subloss names missing from `subloss_configs` and raise a `KeyError` at `:186` (F-22).

---

## 7. Temporal training loop

- Config: `enable_temporal_training = True`, `update_every_n_steps = 1`, `backprop_for_n_states = 1`, `automatic_optimization = True` (`GT/model.py:396-399`).
- One optimizer step per frame batch. Each batch slot holds one sequence; consecutive steps feed consecutive frames of the same 10-frame sequences (`GT/model.py:337,349-367`; iterator `XE/datasets/loomy/iterator.py:160-188`).
- Sequence start detection: Loomy `first_frame_in_sequence` flag (`xtorch_common/src/xtorch_common/datasets/alliance/new_sequence_check.py:64-88`); masked per-slot reset to the initial state (`MM/modules/training.py:466-490`; `SD/memory_manager.py:167-195`). State is (re)initialized when the batch size changes, e.g. train 6 vs val 8 (`XT/training/temporal_training_module.py:257-262`).
- Step: `_handle_state_and_forward_temporal` (`XT/training/temporal_training_module.py:244-269`) -> loss -> Lightning automatic backward/step; with automatic optimization the state is detached after every step (`:186-193`).
- The memory manager detaches every field already when writing the state (`SD/memory_manager.py:489-496`). Hence **no gradient flows through time**, independent of `backprop_for_n_states` (F-28). The model learns to consume memory tokens but never receives a gradient for producing good tokens for the next frame (inference).
- Memory tokens in a training step come from the previous step's weights and include dropout noise (training mode) (inference).
- Training sequences are 10 frames, evaluation sequences are full contiguous runs (`MAX_POSSIBLE_SEQUENCE_LENGTH = -1`, `GT/model.py:337`, `XE/datasets/loomy/iterator.py:36,166-167`): track ages above 10 frames are never seen in training (inference, distribution shift).

---

## 8. Optimizer, scheduler, precision, clipping

| Item | GT value | Evidence |
|---|---|---|
| Optimizer | AdamW over `model.parameters()` + `loss.parameters()` (log sigmas), single param group, `eps = 1e-5` | `MM/modules/training.py:326-341` |
| LR / weight decay | 1e-3 / 0.01 on **all** params (norms, biases, `_reference_points`, type embeddings, log sigmas) | `RT/:1593-1594`; `MM/modules/training.py:333-341` (F-27) |
| Schedule | `SequentialLR`: `LinearLR(0.1 -> 1.0, total_iters = int(0.15 * E_release))`, milestone at the same step, then `CosineAnnealingWarmRestarts(T_0 = estimated_stepping_batches, T_mult = 4, eta_min = 0.001 * lr)` | `RT/:1595-1607`; `xtorch_common/src/xtorch_common/config/learning_rate_scheduler.py:59-90` |
| Epochs / length | 8 epochs, `600,000 / (6 * GPUs * nodes)` steps per epoch | `GT/model.py:374-378`; `GT/definitions.py:25-26` |
| Precision | `bf16-mixed`; loss inputs cast to float32 | `RT/:1579`; `SD/fusion_head_loss.py:1049-1050` |
| Matmul precision | `"high"` (TF32) | `MM/modules/training.py:227` |
| Grad clipping | `gradient_clip_val = 1.0` (Lightning, automatic optimization) | `RT/:1568` (0.5 only in the lidar-only SDT schedule, `MM/configs/model/sparse_detection_temporal/model.py:366`) |
| NaN gradients | params with non-finite grads get `grad = None`; more than 10 such steps per epoch abort | `RT/:1609`; `MM/modules/training.py:248-271` |
| DDP | `DDPStrategy(static_graph=True)` | `MM/train.py:119-122` |
| Activation checkpointing | encoders (GPU-dependent: on except H200, `GT/model.py:257-259`) **and every decoder layer** (`use_checkpoint = True`) | `SD/sparse_detection_parameters.py:60`; `SD/transformer.py:223-227` |
| Dropout | 0.1 in self-attention, cross-attention, FFN | `SD/sparse_detection_parameters.py:48-58` |
| Modality dropout | p = 0.1, one modality, pattern held for 11 steps | `TC/:443-444`; `SD/head.py:892-946` |
| EMA | none found (inference) | - |

The warmup length uses the release config's epoch length `E_release` (computed at `RT/:1558-1560` before the GT override of `train_epoch_length` at `GT/model.py:378`), and the cosine `T_0` spans all estimated steps although it starts after the warmup milestone, so the LR does not reach `eta_min` at the end (F-04, inference for the exact Lightning estimate).

---

## 9. Gradient flow

```mermaid
flowchart LR
  subgraph Enc["Encoders (trainable)"]
    CAM["Camera YOLOv4-tiny x5"] --> CE["CameraEmbedder (after sampling)"]
    LID["PointPillars + UNet"] --> LE["lidar ConvBnAct 64->512"]
  end
  RP["_reference_points (896x3)"] --> QE["_query_embedder MLP"]
  RP --> RS["PositionRescaler (metres)"]
  TE["_query_type_embed_learned"] --> POS["query pos"]
  QE --> POS
  MEMS["MemoryState t-1 (detached)"] -. "no grad" .-> TPd["TemporalPrediction"]
  TPd -. "p_pred no grad" .-> QE
  MEMS -. "content no grad" .-> DEC
  POS --> DEC["Decoder x4<br/>self-attn, deform. cross-attn, FFN(BN)"]
  RS --> DEC
  RS --> PH
  CE --> DEC
  LE --> DEC
  DEC --> PH["PredictionHead (shared)"]
  PH --> LM["Main losses x4 layers"]
  PH --> LD["DN losses x4 layers"]
  HM["Hungarian matcher (no_grad)"] -. "indices only" .-> LM
  PH -. "detached scores" .-> TIM["TrackIdManager (no_grad)"]
  PH --> MMg["MemoryManager"] -. "detach()" .-> MEMN["MemoryState t"]
  LM --> UW["Uncertainty weighting<br/>(log sigmas trainable)"]
  LD --> UW
  UW --> OPT["AdamW + clip 1.0"]
```

Notes (inference from the code paths cited):
- `_reference_points` receives gradient three ways: through the positional MLP (`SD/fusion_head.py:923-925`), through the sampling location `r + offset` and bilinear `grid_sample` (`SD/deformable_cross_attention.py:171-200,687-701`), and directly through the predicted centre `r + clip(Delta)` (`SD/fusion_head.py:1468`), which is a direct SmoothL1 pull of matched reference points towards GT centres.
- The clip at `+-10 m` has zero gradient for the offset branch when saturated (`SD/fusion_head.py:1468`).
- Memory queries contribute gradient only to the current-frame network (embedder MLP, decoder, heads); their content and positions are constants.
- Out-of-view camera samples have constant coordinates (`u = 1.1`, `SD/deformable_cross_attention.py:289`) and therefore no position gradient.

---

## 10. Training-stability notes

1. `nan_to_num` on all decoder outputs in training (`SD/fusion_head.py:1005-1006`) and on loss values (`SD/fusion_head_loss.py:749,836`) can hide numerical problems; the NaN-gradient guard drops affected parameter updates up to 10 times per epoch (`MM/modules/training.py:255-268`).
2. FFN BatchNorm1d statistics are computed over all tokens of the batch, including DN tokens and padded DN slots (`XT/nn/blocks/linear_norm.py:75-80`; `SD/transformer.py:79-86`); the token mix changes with `max_b N_b` per batch and differs from inference (no DN) (F-18, inference). With decoder activation checkpointing (`SD/transformer.py:223-227`) the BN forward is re-run in the recomputation, which may update the running statistics twice per step (inference: depends on PyTorch checkpoint behaviour).
3. Weight decay 0.01 on `_reference_points` pulls the normalized learned points towards 0, i.e. towards the corner `(-96, -48, -5) m`, unless opposed by the loss gradient (inference; magnitude about `lr * wd = 1e-5` per step).
4. Focal parameters differ between matching (`alpha 0.25, gamma 2`) and loss (`alpha 0.4, gamma 1`) (F-21): the matcher prefers queries that are confident by a different criterion than the one the loss optimizes.
5. Independent per-layer matching plus a shared head: different layers may assign the same query to different GTs (inference); DN (fixed assignment) stabilizes early training as in DN-DETR.
6. First frame of each training sequence: 256 identical zero memory tokens at the ego origin enter matching without bias (`04_query_lifecycle.md` section 4.4).
7. The bias `-1.25` is only active once a track has been born in the sequence (`max_track_id != -1`); early in training, when no score reaches 0.35, memory queries are matched without preference (F-29, inference).

---

## 11. Training findings

| ID | Finding | Evidence | Status |
|---|---|---|---|
| F-02 | `dn_class_average_factor = 0.22` configured but not forwarded; DN cls loss uses 1.0 (intended loss 4.55x larger). Effect largely absorbed by UW at equilibrium (section 6) | `TC/:499`; `SD/task.py:617-637`; `SD/fusion_head_loss.py:191,246,1190` | confirmed (code); impact plausible-low |
| F-21 | Matching focal `alpha 0.25, gamma 2` vs loss focal `alpha 0.4, gamma 1` | `XE/matching/hungarian_matcher.py:317-318`; `SD/fusion_head_loss.py:251`; `SD/definitions.py:648-649` | confirmed |
| F-22 | Quality or token-halting sublosses are not in `subloss_configs` -> `KeyError` in UW loss | `SD/task.py:833-913`; `SD/fusion_head_loss.py:1127-1160`; `XT/losses/multi_task/uncertainty_weighted_task_loss.py:186` | confirmed (latent, off in GT) |
| F-23 | DN loss ignores `batch_mask` (`valid_frame`) and `sample_weights` | `SD/fusion_head_loss.py:1180-1193`; `SD/loss.py:157-162` | confirmed |
| F-24 | Ignore mask uses padded ignore boxes without validity mask; zero padding acts like a 1 m box at the origin | `SD/fusion_head_loss.py:1035,590-622` | confirmed, minor |
| F-25 | Ghost-filter centre match uses `abs(sum(diff))` (not a norm; opposite-sign errors cancel), tolerance `10e-6 = 1e-5`, `.item()` fails if several boxes match | `SD/gt_filter.py:203-205,220` | confirmed |
| F-26 | In-place mutation of shared batch tensors (ghost filter zeroing, motion zeroing) | `SD/gt_filter.py:250`; `SD/gt_builder.py:106-111` | confirmed; eval impact inference |
| F-27 | Weight decay on all params incl. log sigmas, norms, biases, reference points | `MM/modules/training.py:333-341` | confirmed |
| F-28 | `backprop_for_n_states` has no effect: memory is detached when written | `SD/memory_manager.py:489-496`; `GT/model.py:398` | confirmed |
| F-29 | "First frame" = no track born yet; memory bias applied to every memory slot regardless of activity | `SD/memory_manager.py:165`; `SD/fusion_head_loss.py:384-388` | confirmed |
| F-30 | About 66% DN negatives because the 0.7 threshold is per axis incl. z | `SD/denoising.py:301-304`; `TC/:441` | confirmed (derivation) |
| F-31 | Checkpoint precedence: `checkpoints_pretrained` (step 2) wins over `config.train_checkpoint` (step 3); finetune builder stores `str(None)` into `train_checkpoint` before the assert | `MM/train.py:223-251`; `GT/model.py:703-704` | confirmed |
| F-04 | Warmup sized from release epoch length; cosine does not reach `eta_min` | `RT/:1558-1607`; `xtorch_common/src/xtorch_common/config/learning_rate_scheduler.py:85-89` | confirmed (code), exact numbers inference |
| F-17b | Per-subloss `.item()`, CUDA sync in matcher, unused camera GT | `uncertainty_weighted_task_loss.py:181`; `XE/matching/hungarian_matcher.py:255`; `SD/data_converter.py:118-130` | confirmed (performance) |
| F-49 (proposed) | Negative DN queries receive motion L1 loss towards the source GT's motion | `SD/denoising.py:242`; `SD/fusion_head_loss.py:817-822,1187-1189` | confirmed (code); impact unknown |
| F-50 (proposed) | Decoder layers are activation-checkpointed; BN running stats may be updated twice | `SD/sparse_detection_parameters.py:60`; `SD/transformer.py:223-227` | checkpointing confirmed; double update inference |

F-31 detail: if the finetune builder finds no checkpoint, `config.train_checkpoint = "None"` is set and then the assert on `ckpt_resolved` fails (`GT/model.py:703-704`), so the bad value is never used; the precedence issue (step 2 before step 3) is the substantive part.

---

## Corrections to discovery notes

| Note | Claim | Correction | Evidence |
|---|---|---|---|
| 03 section 4 | "Negatives get only cls loss" | Negative DN queries also get motion L1 loss | `SD/fusion_head_loss.py:817-822,1187-1189`; `SD/denoising.py:242` |
| 03 section 5 | "Activation checkpointing on encoders only" | Decoder layers are checkpointed too (`use_checkpoint = True` default, not overridden) | `SD/sparse_detection_parameters.py:60`; `SD/transformer.py:223-227` |
| 03 section 6 | Scheduler described without factors | Warmup `start_factor 0.1`, cosine `eta_min = 0.001 * lr` | `RT/:1598,1602` |
| 03 section 6 | "grad clip 1.0" | Correct for the default GT config; 0.5 exists only in the lidar-only SDT schedule, not on the GT path | `RT/:1568`; `MM/configs/model/sparse_detection_temporal/model.py:349-366` |
| 03 section 3 | "M ... not all-reduced (inference)" | Confirmed from code: `M_l` is a local clamp-at-1 sum | `SD/fusion_head_loss.py:728-730` |
| 03 section 3 | UW `w~ = 1.5/37` | Correct, but only 16 of the 20 fusion sublosses are emitted (`loss_proj` absent) and the 7 radar sublosses are absent, so the realised fusion mass is 0.649 | `SD/task.py:833-913`; `SD/fusion_head_loss.py:1148-1149` |
| 03 section 2 | Bias "skipped when `max_track_id == -1`" | Correct; this is "no track born yet", not frame index 0 | `SD/memory_manager.py:158-165` |
| 03 section 1 | "Range filtering only in loader" | Correct for the fusion GT (converter called without `bev_layout`); whether out-of-range boxes become ignore boxes depends on the loader (not traced) | `SD/data_converter.py:203-208`; `MM/utils/bbox.py:363` |

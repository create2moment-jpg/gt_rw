# 04 Query lifecycle (GT model `sparse_detection_temporal_ground_truth_loomy`)

Scope: every kind of decoder query the GT config builds, from creation to consumption. Line references are relative to the reference project root and were re-read for this document. "(inference)" marks statements derived from reading code but not executed or observed at runtime. "(derivation)" marks arithmetic derived from verified code.

Path aliases:

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `XT/` | `xtorch/src/xtorch/` |
| `XE/` | `xtorch_extensions/src/xtorch_extensions/` |

GT constants used throughout: `Q = 896` learned queries, `TR = 256` memory (tracked) queries, `C = 512`, `L = 4` decoder layers, `G = 10` DN groups, `B = 6` training batch (`GT/model.py:217-223`, `GT/model.py:329-331`, `TC/:425,438`). Detection range `r_min = (-96, -48, -5) m`, `r_max = (192, 48, 5) m` (`MM/configs/geometry.py:124-131`, `TC/:376-385`). `K` = foreground classes = `len(label_definition.classes) - 1` (`TC/:245`); 4 per the documentation plan (inference, label-set file not in repo).

---

## 1. Query taxonomy

| Kind | Count | Exists in GT | Train | Inference | Content init | Positional init | Slot range (train) | Slot range (inference) |
|---|---|---|---|---|---|---|---|---|
| Learned object queries | 896 | yes | yes | yes | zeros | `MLP(r_i) + e_learned` | `[P, P+896)` | `[0, 896)` |
| Generated (radar dynamic) queries | 32 (if on) | code path only, **disabled** | no | no | zeros or ROI features | `MLP(clamp(norm(p))) + e_radar` | would be `[P, P+R)` | would be `[0, R)` |
| Memory / tracked / propagated queries | 256 | yes | yes | yes | previous frame last-layer embedding | `MLP(norm(p_pred))` (no type embedding) | `[P+896, P+1152)` | `[896, 1152)` |
| Denoising (DN) queries | `P = G * max_b N_b` | yes | yes | **no** | zeros | `MLP(norm(c + noise)) + e_learned` | `[0, P)` | absent |

`N_b` = number of valid GT boxes in batch element b, at most 250 (`SD/definitions.py:30`), so `P <= 2500`. Layout construction: DN is prepended in front of the learned block (`SD/fusion_head.py:950-976`, `SD/denoising.py:361`), memory is appended behind it (`SD/fusion_head.py:1327-1332`). Training token count per frame is `P + 1152`; inference is exactly `1152` (`SD/fusion_head.py:989` comment, `SD/fusion_head.py:1003`).

"Matched/unmatched" and "positive/negative" are training-time labels attached to queries by the loss, not separate query kinds (section 7).

```mermaid
flowchart LR
  subgraph Train["Training token sequence (length P + 1152)"]
    direction LR
    DN["DN block<br/>[0, P)<br/>G=10 groups of max_b N_b"] --> LQ["Learned Q<br/>[P, P+896)"] --> TRm["Memory TR<br/>[P+896, P+1152)"]
  end
  subgraph Infer["Inference token sequence (length 1152)"]
    direction LR
    LQ2["Learned Q<br/>[0, 896)"] --> TR2["Memory TR<br/>[896, 1152)"]
  end
```

---

## 2. Learned object queries (896)

### 2.1 Creation
- Parameter `self._reference_points = nn.Parameter(torch.rand(896, 3))`, i.e. normalized coordinates initialized `U[0,1]^3` (`SD/fusion_head.py:721`). It is a free parameter: no sigmoid, no clamp, no anchor grid (inference: nothing in the code keeps it inside `[0,1]`, see F-14).
- Every frame, the same 896 points are broadcast to the batch: `ref_points3d = self._reference_points.unsqueeze(0).expand(B, -1, -1)` (`SD/fusion_head.py:922`). There is no data-dependent query selection (no heatmap/top-k from encoder features).

### 2.2 Embedding
- Content: `input_queries = torch.zeros_like(query_pos)` (`SD/fusion_head.py:926`).
- Positional: `query_pos = MLP(r_i) + e_learned` where `MLP = Linear(3, 512) -> ReLU6 -> Linear(512, 512) -> LayerNorm(512)` (`SD/fusion_head.py:715-720,923-925`) and `e_learned = _query_type_embed_learned`, a zero-initialized `[512]` parameter (`SD/fusion_head.py:746,929`).
- Metric reference point used by cross-attention and the prediction head: `rescaled = r * (r_max - r_min) + r_min` (`SD/fusion_head.py:100,991`).

Mean spacing (derivation): BEV area `288 m * 96 m = 27,648 m^2`, so one learned query per `30.9 m^2` (about 5.6 m spacing if uniform). Each query can move its box centre by at most `+-10 m` per axis from its reference (`SD/fusion_head.py:1468`), so at initialization a point in BEV is reachable by roughly `20*20/30.9 ~ 13` learned queries (derivation, assumes the uniform init has not collapsed).

### 2.3 Fate
Learned-query slots are re-created from scratch every frame. Their track IDs are re-initialized to `INACTIVE_ID = -1` every frame (`SD/fusion_head.py:1205-1211`). A learned query survives into the next frame only by having its last-layer token selected into memory (section 5), at which point it becomes a memory query.

---

## 3. Generated queries (radar dynamic queries): present in code, disabled in GT

### 3.1 What the code would do
- Proposals come from the auxiliary radar BEV head: top `num_radar_queries = 32` decoded proposals with score `>= 0.01` (`SD/sparse_detection_parameters.py:211-214`, `SD/head.py:241-307`).
- Embedding: reference points normalized and **clamped** to `[0,1]` (`SD/fusion_head.py:781-782`), positional `MLP(.)` (shared `_query_embedder`) plus `_query_type_embed_radar` (`SD/fusion_head.py:939`); content is zeros unless `radar_query_roi_pooling` (default False) projects ROI features through `_radar_feature_projector` (`SD/fusion_head.py:788-791,812-816`).
- They are **prepended** to the learned queries (`SD/fusion_head.py:841-845`), so the training layout would be `[DN | R | Q | TR]`. The track ID manager and memory size calculations account for them through `num_radar_queries_actual` (`SD/fusion_head.py:1104,1204`).

### 3.2 Why they are off in GT
1. `radar_queries` is only produced when the auxiliary radar head exists: `if self._radar_head is not None and not radar_is_dropped:` (`SD/head.py:451-473`). The head is built only when `params.enabled` (`SD/head.py:233-237`), which comes from `enabled_radar_head`. All three GT builders that create the task config pass `enabled_radar_head=False` (`GT/model.py:301,529,855`).
2. In the default variant there is no radar input at all: `radar_data_id` is `None` unless `InputDataId.RADAR` is in `enabled_modalities` (`GT/model.py:294`); the default modalities are camera TV/FC1 + REF_LIDAR (`GT/model.py:240`). `_process_radar_inputs` is then never called (`SD/head.py:582-585`).
3. In FusionHead the branch is guarded by `inputs.radar_queries is not None and self._use_radar_queries` (`SD/fusion_head.py:933`), so it is skipped.

Side effect: `use_radar_queries` keeps its default `True` (`SD/sparse_detection_parameters.py:212`; only the lidar-only SDT config sets it False, `MM/configs/model/sparse_detection_temporal/model.py:505`), so FusionHead still constructs `_radar_feature_projector` and `_query_type_embed_radar` (`SD/fusion_head.py:747-752`). They receive no gradient (dead parameters, F-15). The head-params sanity assert also counts 32 radar queries into the minimum pool (`SD/sparse_detection_parameters.py:312-318`), which is harmless because `896 + 256 + 32 >= 256`.

---

## 4. Memory / tracked / propagated queries (256)

### 4.1 Creation (end of frame t-1)
After the last decoder layer of frame t-1, the memory manager selects 256 of the 1152 tokens (section 5) and stores, per selected token (`SD/fusion_head.py:1109-1125`, `SD/memory_manager.py:472-496`):

| Field | Shape | Value stored | Source |
|---|---|---|---|
| `token_embedding` | `[B,256,512]` | last-layer decoder output (post-LN3) | `SD/fusion_head.py:1089,1114` |
| `reference_points` | `[B,256,3]` | last-layer **predicted box centre in metres**, ego frame t-1 | `SD/fusion_head.py:1096,1115` |
| `velocities` | `[B,256,2]` | last-layer predicted `(vx, vy)` | `SD/fusion_head.py:1116` |
| `track_indices` | `[B,256]` int32 | track IDs after TrackIdManager | `SD/fusion_head.py:1117` |
| `num_misses` | `[B,256]` int32 | miss counters | `SD/fusion_head.py:1118` |
| `max_track_id` | `[B]` int32 | highest ID ever issued in this sequence | `SD/fusion_head.py:1119` |

All six are `.detach()`ed (`SD/memory_manager.py:489-496`). With `memory_num_frames = 1` (`GT/model.py:220`) there is no older-frame queue (`SD/memory_manager.py:481-487` is skipped).

Initial state (sequence start): all zeros except `track_indices = -1`, `max_track_id = -1` (`SD/memory_manager.py:404-413`).

### 4.2 Propagation into frame t (ego-motion + constant velocity)
`TemporalPrediction.forward` (`SD/fusion_head.py:1554-1565`, `:1581-1587`). With `T = curr_T_last[:3, :] = [R | t]` (3x4, previous ego frame to current), `p` the stored centre (metres), `v = (vx, vy)` and `dt` the positive time difference (`SD/fusion_head.py:1555-1558`):

Ego-motion compensation (`SD/fusion_head.py:1581-1582`):

$$ p_{ego} = R\,p + t \quad\text{unless } p = (0,0,0)\text{ exactly, then } p_{ego} = 0 \;\;(\texttt{SD/fusion\_head.py:1586-1587}) $$

Velocity rotation (`SD/fusion_head.py:1562`), using only the first two columns of `R`:

$$ v_{cur} = R_{[:,0:2]}\,v \in \mathbb{R}^3 $$

Constant-velocity prediction (`SD/fusion_head.py:1563`):

$$ p_{pred} = p_{ego} + v_{cur}\,\Delta t $$

Note: `v_cur` is 3-D, so the z coordinate also moves by `(R_{20} v_x + R_{21} v_y) dt` (derivation; small for near-planar ego motion). The rotated 2-D velocity `v_cur[:2]` is returned (`SD/fusion_head.py:1565`) but, with one memory frame, it is not stored: the memory manager overwrites velocities with the new predictions (`SD/memory_manager.py:476,489-492`).

The velocity is rotated but not ego-translated, which is consistent with the stored velocity being an over-ground velocity expressed in ego axes (inference: the GT velocity frame is not documented in the code read here).

### 4.3 Embedding
- Normalization **without clamp**: `p_hat = (p_pred - r_min) / (r_max - r_min)` (`SD/fusion_head.py:1322`). Tracks predicted outside the range feed out-of-distribution inputs to the MLP (F-14); radar dynamic queries clamp, memory queries do not (compare `SD/fusion_head.py:782`).
- Positional: `memory_query_pos = MLP(p_hat)` with the **same** `_query_embedder` as the learned queries (`SD/fusion_head.py:1323`) and **without** `_query_type_embed_learned` (which is only added to learned and DN queries, `SD/fusion_head.py:929,974`). The learned type embedding is therefore the only explicit marker that distinguishes a learned slot from a memory slot at the same position (inference).
- Content: `memory_queries = memory_state.token_embedding` (`SD/fusion_head.py:1324`).
- Appended behind the learned (and DN) block: `torch.cat([curr, memory[:, :256]], dim=1)` for content, positional and normalized reference (`SD/fusion_head.py:1327-1332`).
- No separate temporal K/V memory: `memory_queries = None` when `num_memory_frames == 1` (`SD/fusion_head.py:1334-1339`), so the decoder self-attention keys are just the token sequence (`SD/transformer.py:153-160`).

### 4.4 First frame of a sequence
On a fresh state all 256 memory tokens have `p = 0`, `v = 0`, content `0`, ID `-1` (`SD/memory_manager.py:404-413`). They stay at `p_pred = 0` (`SD/fusion_head.py:1586-1587`, with `v = 0`), so their normalized reference is `((0+96)/288, (0+48)/96, (0+5)/10) = (0.333, 0.5, 0.5)` (derivation). All 256 are **identical tokens at the ego origin** with zero content and identical positional embedding; they produce identical predictions in every layer (inference: identical inputs into permutation-equivariant attention). They participate in the first-frame Hungarian matching without the memory bias (section 7.3).

### 4.5 Slot order
`torch.topk` returns indices sorted by descending score (`SD/memory_manager.py:463`) and `reorder_topk=False` (`TC/:420`), so memory slot `896 + j` holds the token with the j-th highest score of the previous frame. Slot index is not stable across frames; identity is carried only by `track_indices` (section 6).

---

## 5. Selection into memory (top-256)

Executed every frame in training, validation and inference, on the last decoder layer only, after DN tokens have been split off (`SD/fusion_head.py:1023-1062`, `:1086-1125`).

1. Score per token: `s = sigmoid(max_k logit_k)` over parent classes (all K classes since `predict_subclasses=False`) (`SD/fusion_head.py:1094`, `:847-867`).
2. Track IDs and miss counters are updated first (section 6).
3. `prioritise_tracks = False` (`TC/:415`), so no score boost for active tracks (`SD/fusion_head.py:1226-1230` is skipped) and `selection_indices = None`.
4. `selection_indices = torch.topk(scores, k=256, dim=1).indices` over all 1152 tokens (`SD/memory_manager.py:462-463`); embeddings, positions, velocities, IDs, misses are gathered with these indices (`SD/memory_manager.py:472-478`).

Consequences (derivation from the code):
- Memory always holds exactly 256 tokens; it is filled with the next-best tokens (possibly background) when fewer than 256 objects exist.
- Active tracks have no reserved capacity: an active track whose score falls below the 256th-best score of the frame is dropped together with its ID (implicit death, section 6.3, F-32).
- The inference decoder ranks by `max_k logit_k` then `topk(256)` on the same last layer (`SD/fusion_head.py:160-161`, `SD/head.py:208-213`, `TC/:454`); since `sigmoid` is monotonic, **the 256 decoded detections and the 256 memory tokens are the same set of tokens** (ties aside). Every output detection becomes a memory query in the next frame. This does not hold for the 300-detection saver path (`GT/model.py:225`, `SD/task.py:732`, F-01): its 44 extra boxes are not in memory.

---

## 6. Track identity (TrackIdManager)

### 6.1 Inputs and parameters
`TrackIdManager(high=0.35, low=0.25, miss_tolerance=4, in_place=False)` (`SD/fusion_head.py:694-699`, `TC/:421-423`), decorated `@torch.no_grad()` (`XT/nn/heads/object_detection/track_id_manager.py:59`). Inputs per frame (`SD/fusion_head.py:1201-1220`):
- `scores` `[B,1152]` (section 5 step 1)
- `track_indices = cat([-1]*896, memory.track_indices)`; learned slots always start inactive
- `num_misses = cat([0]*896, memory.num_misses)`
- `max_track_id = memory.max_track_id`

### 6.2 Update rule (`XT/nn/heads/object_detection/track_id_manager.py:76-101`)
For every slot, in this order:
1. `num_misses = 0` where `score >= 0.35` (`:82`).
2. `num_misses += 1` where the slot is active (`id != -1`) and `score < 0.25` (`:83`).
3. Birth: every inactive slot with `score >= 0.35` gets a new consecutive ID `max_track_id + 1, +2, ...` in slot order; `max_track_id` is advanced (`:85-94`).
4. Death: `id = -1` where `num_misses > 4` (`:96,100`), i.e. on the 5th consecutive low-score frame.

Scores in `[0.25, 0.35)` neither reset nor increment the miss counter (hysteresis, derivation from `:76-83`).

```mermaid
stateDiagram-v2
  [*] --> Inactive: learned slot each frame / empty memory slot
  Inactive --> Active: score >= 0.35 (birth, new ID = max_track_id+1)
  Inactive --> Inactive: score < 0.35
  Active --> Active: score >= 0.35 (misses = 0)
  Active --> Active: 0.25 <= score < 0.35 (misses unchanged)
  Active --> Missing: score < 0.25 (misses += 1)
  Missing --> Active: score >= 0.35 (misses = 0)
  Missing --> Missing: score < 0.25 and misses <= 4
  Missing --> Dead: misses > 4 (ID = -1)
  Active --> Evicted: token not in top-256 of 1152
  Missing --> Evicted: token not in top-256 of 1152
  Dead --> Inactive: token may stay in memory as inactive
  Evicted --> [*]: ID gone forever (implicit death)
  note right of Dead
    a later score >= 0.35 on the same token
    gives a NEW ID (no ID resurrection)
  end note
```

### 6.3 Death paths
- Explicit: 5 consecutive frames with score `< 0.25` while the token stays in memory (`track_id_manager.py:83,96`).
- Implicit: the token falls out of the top-256 (`SD/memory_manager.py:462-478`). Its ID, embedding and miss counter are discarded; nothing remembers the ID (F-32).
- Sequence reset: the whole state is replaced by the initial state (section 9).

### 6.4 ID carried by tokens, not by GT
There is no identity supervision. A memory query keeps its ID because the same token (selected again) carries `track_indices`; training only supervises it through Hungarian matching to whichever GT is cheapest (section 7). A memory query that drifts to a neighbouring object keeps its ID (inference: ID switch mechanism, see `07_inference_and_tracking.md`).

Minor: `max_track_id` is modified in place on the tensor object of the incoming memory state (`SD/fusion_head.py:1217-1220`, `track_id_manager.py:94`). No consumer of the old state was found that reads it afterwards (inference).

---

## 7. Matching: matched vs unmatched, positive vs negative

### 7.1 Main (non-DN) queries: one-to-one Hungarian per layer
- The loss receives the 1152 non-DN predictions of each of the 4 layers (`SD/fusion_head.py:1049-1061`). All layers are matched independently in one batched call (`SD/fusion_head_loss.py:449-483`); a query can be matched to different GTs in different layers (inference).
- Cost for prediction i and GT j (`SD/fusion_head_loss.py:247-255`, `XE/matching/hungarian_matcher.py:173-188,317-345`, `SD/fusion_head_loss.py:110-117`):

$$ C_{ij} = 2.0\,[\mathrm{FC}^{+}_{ij} - \mathrm{FC}^{-}_{ij}] + \sum_{k=0}^{7} w_k\,|b_{ik} - g_{jk}| + \beta_i $$

with `p = sigmoid(logit_{i, y_j})`, `FC+ = 0.25 (1-p)^2 (-log(p+eps))`, `FC- = 0.75 p^2 (-log(1-p+eps))`, box coordinates `(x, y, z, log l, log w, log h, sin, cos)` in metres / log metres / raw, `w = (0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25)` (`SD/definitions.py:628-636`, `SD/fusion_head_loss.py:84`). Motion and lights are not in the cost (`num_coords=8`, `SD/fusion_head_loss.py:66,84`).
- Memory bias: `beta_i = -1.25` for the last 256 slots (memory queries), `0` otherwise, applied only to batch elements with `is_first_frame == False` (`SD/fusion_head_loss.py:366-388`, `TC/:500`). Scale (derivation): `1.25` equals the cost of `2.5 m` of x or y error. The bias is applied to every memory slot, active track or not (F-29).
- "First frame" is `memory_state.max_track_id == -1` of the incoming state (`SD/memory_manager.py:158-165`, captured before the forward in `SD/head.py:605`). This means "no track has ever been born in this sequence", not "frame index 0": as long as no token reached 0.35, the bias stays off (derivation, F-29).
- Every valid GT is matched (requires `N_b <= 1152`, asserted at `XE/matching/hungarian_matcher.py:196`). The jumbo CUDA kernel is used because the matrix exceeds the 1024-worker limit (`GT/model.py:227-228`, `XE/matching/hungarian_matcher.py:223-227`). The kernel is compiled (source not in repo); the row/column-to-pred/target mapping after `swapaxes` (`:221,247-252`) is assumed correct because training would otherwise not converge (inference, open question in `00_DOCUMENTATION_PLAN.md`).

### 7.2 Labels assigned by matching
- Matched query (positive): one-hot class target, box and motion targets of its GT (`SD/fusion_head_loss.py:517-551`). Gets classification, box and (if motion-valid) motion losses.
- Unmatched query (negative): all-zero class target; classification loss towards background only; zeroed if its predicted centre matches an ignore box (`SD/fusion_head_loss.py:742`, ignore rules in `06_training_and_losses.md`).
- With the memory bias, a memory query and a learned query predicting the same object compete; the memory query wins ties up to 1.25 cost units and the learned query becomes a negative. This is how the model is taught "the track owns the object; new queries must stay silent" (inference, mirrors MOTR/StreamPETR practice). There is no separate track-query assignment by GT identity.

### 7.3 DN queries: fixed assignment
DN queries are not matched; each DN slot is bound to the GT it was generated from (section 8.4).

---

## 8. Denoising queries (training only)

### 8.1 When
Only if `denoising_params.enabled and self.training` (`SD/head.py:552-555`); `enabled=True` (`TC/:437`). Never at validation or inference (module in eval mode), never exported.

### 8.2 Creation (`SD/denoising.py:229-306`)
- Each GT box is repeated for `G = 10` groups (`:238-242`).
- Noise on the **centre only**; size, yaw, class are not noised and not embedded (`:276-304`). Effective half extents of the rotated box in x/y and half height in z (`:279-287`), `noise_trans = 0.0` (`TC/:440`), `noise_scale = 1.0` (`TC/:439`):

$$ c' = c + u \odot \tfrac{1}{2}e,\quad u \sim \mathcal{U}[-1,1]^3,\quad e = (\sqrt{(l\cos\psi)^2+(w\sin\psi)^2},\ \sqrt{(l\sin\psi)^2+(w\cos\psi)^2},\ h) $$

- Normalized and clamped: `c_hat = clamp((c' - r_min)/(r_max - r_min), 0, 1)` (`:295-296`).
- Positive/negative: background label if `max_d |u_d| > 0.7` (`:301-304`, `TC/:441`). `P(positive) = 0.7^3 = 0.343` (derivation; per-axis independence incl. z). Per GT and frame: 3.43 positive and 6.57 negative DN queries on average (F-30).

### 8.3 Embedding and slots
- Content zeros; positional `MLP(c_hat) + e_learned` (`SD/fusion_head.py:970-976`).
- Padded block: `P = G * max_b N_b` (`SD/denoising.py:342-343`); group g occupies `[g*max_b N_b, (g+1)*max_b N_b)` (`:347-353`). Unused slots of smaller frames have reference `(0,0,0)` normalized, i.e. the corner `r_min` in metres (`:357-358`), and are masked out (section 8.5).
- Reference point for cross-attention and prediction: the noisy centre, rescaled to metres (`SD/fusion_head.py:991`).

### 8.4 Supervision
Fixed assignment to the source GT. DN predictions are extracted per layer at `(batch_indices, box_indices)` (`SD/fusion_head.py:1064-1075`). Positive DN: class + box + motion loss. Negative DN: zero class target (`SD/fusion_head_loss.py:1175`); no position/size/yaw loss (not "matched"), **but motion L1 loss is still applied** because the DN motion mask is the GT motion validity, not intersected with the positive mask (`SD/denoising.py:242`, `SD/fusion_head_loss.py:817-822,1187-1189`) (proposed finding F-49, see `06`).

### 8.5 Self-attention visibility
The DN module builds the hybrid mask (`SD/denoising.py:364-459`), `True = blocked`, shape `[B*8, P+1152, P+1152]` (`:452-457`); `num_temporal_q = 256`, `num_temporal_kv = 1*256` (`SD/fusion_head.py:741-742`).

| Row (query) \ Column (key) | DN same group | DN other group | Learned Q | Memory TR |
|---|---|---|---|---|
| DN | allowed (`:416-419`) | blocked | allowed (`:424`) | allowed (`:436-437`) |
| Learned Q | blocked | blocked | allowed (`:424`) | allowed (`:432-433`) |
| Memory TR | blocked | blocked | allowed (`:424`) | allowed (`:440-441`) |

Padded DN rows and columns are additionally blocked per batch element (`:444-456`). At inference no mask is passed (`hybrid_mask = None`, `SD/fusion_head.py:946`), so all 1152 tokens see each other, which equals the Q/TR part of the training mask. Learned and memory queries can attend to each other in both directions in training and inference; DN queries never influence them.

Note on fully blocked padded DN rows: in training the attention runs through `scaled_dot_product_attention` with a boolean mask (`XT/nn/blocks/sliced_multihead_attention.py:289,356`); the output for an all-blocked row depends on the SDPA backend (inference). The FusionHead applies `nan_to_num` to all decoder outputs when not inferencing (`SD/fusion_head.py:1005-1006`), which suggests NaNs were observed (inference).

---

## 9. Transformation per decoder layer

All query kinds go through the same 4 post-norm layers with shared `PredictionHead` (`SD/transformer.py:111-213,305-314`; `SD/fusion_head.py:1365-1485`). For layer l with token content `h`, positional `pos`, fixed metric reference `r` (the same for all layers, `SD/fusion_head.py:991,1001`):

1. Hybrid self-attention, 8 heads, pos added to Q and K only, residual, dropout 0.1 (`SD/transformer.py:53-62,163-179`; `XT/nn/blocks/skip_attention.py:165-183`; `SD/sparse_detection_parameters.py:48`), then LN1 (`SD/transformer.py:188`).
2. Multimodal deformable cross-attention (`SD/transformer.py:191-194`): one sampling point per token `s = r + Linear_l(h + pos)` in metres, unbounded (`SD/deformable_cross_attention.py:171-200`, `SD/sparse_detection_parameters.py:55`); bilinear sampling in 5 camera maps and 2 lidar levels; fixed sum, output projection, dropout, residual (`SD/deformable_cross_attention.py:599-613`).
3. LN2, FFN `512 -> 2048 -> 512` with BatchNorm1d over tokens, ReLU6 and identity residual, LN3 (`SD/transformer.py:79-86,202`; `XT/nn/blocks/ffnn.py:31,87`; `XT/nn/blocks/linear_norm.py:57,75-80`).
4. Prediction from the layer output: `position_l = r + clip(Delta_l, -10, 10)` (metres), log dims, (sin, cos), velocity, acceleration, yaw rate, lights, class logits with prior 0.01 (`SD/fusion_head.py:1418,1464-1474`).

There is no iterative reference refinement: layer l+1 samples around the same `r`, not around `position_l` (F-13). The only "refinement" of a reference point happens across frames for memory queries, whose next reference is the previous last-layer predicted centre (section 4.1).

---

## 10. Per-frame lifecycle

```mermaid
flowchart TD
  S0["MemoryState(t-1)<br/>emb, p, v, ids, misses, max_id"] --> TP["TemporalPrediction<br/>p_pred = R p + t + R[:, :2] v dt"]
  TP --> ME["memory pos = MLP(norm(p_pred))<br/>content = stored emb"]
  LP["learned r_i (896)"] --> LE["pos = MLP(r_i) + e_learned<br/>content = 0"]
  GTn["GT boxes (train only)"] --> DNG["QueryDenoising<br/>10 groups, centre noise<br/>pos/neg labels, mask"]
  DNG --> SEQ
  LE --> SEQ["token sequence<br/>[DN | Q | TR]"]
  ME --> SEQ
  SEQ --> DEC["4 decoder layers<br/>self-attn (mask) -> deform. cross-attn -> FFN"]
  DEC --> PH["PredictionHead per layer"]
  PH --> SPLIT["split off DN (train)"]
  SPLIT --> LOSS["train: Hungarian per layer + memory bias<br/>focal / SmoothL1 / L1, DN loss"]
  SPLIT --> SC["last-layer score s = sigmoid(max_k logit)"]
  SC --> TIM["TrackIdManager<br/>birth >= 0.35, miss < 0.25, death misses > 4"]
  TIM --> TOPK["top-256 of 1152 by s"]
  TOPK --> S1["MemoryState(t) (detached)"]
  SC --> DECO["inference: InferenceBoxDecoder<br/>top-256 by max logit (same set as memory)"]
```

```mermaid
sequenceDiagram
  autonumber
  participant Loop as Training/Inference loop
  participant Head as SparseDetectionHead
  participant FH as FusionHead
  participant DN as QueryDenoising
  participant Dec as TransformerDecoder
  participant TIM as TrackIdManager
  participant MM as MemoryManager
  participant Loss as FusionHeadLoss
  Loop->>Loop: is_new_sequence? reset slot state to initial (ids -1, max_id -1)
  Loop->>Head: forward(batch, state t-1)
  Head->>Head: is_first_frame = (state.max_track_id == -1)
  Head->>FH: inputs, state t-1
  FH->>FH: learned refs, pos = MLP + e_learned, content 0
  opt training (self.training)
    FH->>DN: GT boxes, labels, motion masks
    DN-->>FH: noisy refs [B,P,3], hybrid mask, targets
  end
  FH->>FH: TemporalPrediction (ego + const. velocity), memory pos/content, append TR
  FH->>Dec: [DN|Q|TR] content, pos, metric refs, mask
  Dec-->>FH: 4 x [B, P+1152, 512]
  FH->>FH: PredictionHead x4, split DN outputs
  FH->>TIM: last-layer scores [B,1152], ids, misses, max_id
  TIM-->>FH: ids, misses, max_id
  FH->>MM: top-256 by score, gather, detach
  MM-->>FH: state t
  FH-->>Head: outputs (4 layers), DN outputs, state t
  alt training
    Head-->>Loss: preds, is_first_frame
    Loss->>Loss: Hungarian (bias -1.25 on TR if not first frame), losses x4 layers, DN losses
  else inference
    Head->>Head: InferenceBoxDecoder top-256, sigmoid, track_id gather
  end
  Head-->>Loop: outputs, state t (kept by module/backend)
```

---

## 11. Consumption at inference

- The torch backend feeds `state t-1` and keeps the returned `state t` (`XT/inference/backend.py:203-210`); the ONNX backend flattens the 6 MemoryState tensors into inputs and reads them back from outputs (`XE/onnx/inference_backend.py:218-232`, `SD/memory_manager.py:127-141`). See `07_inference_and_tracking.md`.
- Output per frame: `TrackedBox3dInferenceDecoding` with 256 boxes (centre, `exp` dims, quaternion from (sin, cos), sigmoid objectness, label, lights, velocity, acceleration, yaw rate, `track_id`) gathered with the same top-256 indices (`SD/fusion_head.py:215-272,465-486`; `SD/head.py:635-661`). `track_id = -1` for inactive tokens. No NMS and no score threshold in the forward (`SD/fusion_head.py:559-560`).

---

## Corrections to discovery notes

| Note | Claim | Correction | Evidence |
|---|---|---|---|
| 02 section 3 | Memory queries are re-embedded with the same `_query_embedder` | Correct, but they do **not** get `_query_type_embed_learned`; learned and DN queries do. The type embedding is the only explicit learned/memory marker | `SD/fusion_head.py:929,974,1323` |
| 02 section 3 | "Radar dynamic queries exist but are off (no radar head)" | Correct; additionally `use_radar_queries` stays True by default so the radar projector and radar type embedding are built as dead parameters, and the layout would be `[DN | R | Q | TR]` | `SD/sparse_detection_parameters.py:212`; `SD/fusion_head.py:747-752,841-845`; `GT/model.py:301` |
| 02 section 3 | `v_curr = R[:, :2] v`, `p_pred = p_curr + v dt` | Correct, but `v_curr` is 3-D (rows of R include z), so z is also shifted; the rotated velocity is not stored with 1 memory frame | `SD/fusion_head.py:1562-1565`; `SD/memory_manager.py:476,489-492` |
| 02 section 6 / 03 section 4 | "Negatives get only cls loss" | DN negatives also receive the motion L1 loss (velocity, acceleration, yaw rate) when the GT motion is valid | `SD/denoising.py:242`; `SD/fusion_head_loss.py:817-822,1187-1189` |
| 02 section 8 (F-18) | NaN from fully masked DN rows hidden by `nan_to_num` | Plausible but not verified: training attention uses SDPA with a boolean mask; the all-blocked-row result is backend-dependent | `XT/nn/blocks/sliced_multihead_attention.py:289,356`; `SD/fusion_head.py:1005-1006` |
| 04 section 1 | "Born but not kept -> ID never seen again (inference)" | For the 256-box decoder the decoded set equals the memory set (same last-layer ranking), so every output ID is kept for the next frame; "born but not kept" only applies to the 44 extra boxes of the 300-box saver path | `SD/fusion_head.py:160-161,1094`; `SD/memory_manager.py:462-463`; `GT/model.py:225` |
| 03 section 2 | Bias "skipped when `max_track_id == -1`" | Correct; semantically this is "no track born yet in the sequence", which can last several frames | `SD/memory_manager.py:158-165`; `SD/head.py:605` |

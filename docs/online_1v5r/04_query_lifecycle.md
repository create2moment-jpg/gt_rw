# 04 Query lifecycle (online model `sparse_detection_temporal_1v5r`)

Scope: every kind of decoder query the 1v5r head builds, from creation to consumption, and how this differs from the GT model (`../ground_truth/04_query_lifecycle.md`). Shared mechanics (decoder layer, DN noise law, TrackIdManager rule, temporal propagation formulae) are only summarised here; the GT document has the full derivations and they apply unchanged unless stated.

Method: read-only static reading of the reference project, 2026-11-29. Nothing was executed. "(inference)" marks statements derived from code but not observed at runtime. "(derivation)" marks arithmetic on verified values. `project/tmp/` was not used.

Path aliases:

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/` |
| `V5/` | `MM/configs/model/sparse_detection_temporal_1v5r/` (start file `V5/model.py`) |
| `RT5/` | `MM/configs/model/release_temporal_1v5r/` |
| `XT/` | `xtorch/src/xtorch/` |

1v5r constants used throughout (all verified):

| Symbol | Value | Evidence |
|---|---|---|
| `R` radar dynamic queries | 32 | `SD/sparse_detection_parameters.py:211`; `use_radar_queries=True` at `V5/model.py:378` |
| `Q` learned queries | 256 (TC default, not overridden) | `TC/:329,413` |
| `TR` memory (tracked) tokens | 192 | `V5/model.py:387` (TC default 64 at `TC/:419` is overwritten) |
| `N = R + Q + TR` | 480 tokens per frame (inference) | (derivation) |
| `C` embed dim | 256 | `TC/:333,412` |
| `L` decoder layers | 4 | `TC/:425` |
| `G` DN groups | 10 | `TC/:438` |
| `K` classes | 11 = `DyoLabelClasses.num_valid_classes()` (4 parents + 7 subclasses), `predict_subclasses=True` | `TC/:73,372`; `MM/common/data/dyo_label_utils.py:23-63` (exact IDs come from the runtime label set, inference) |
| Detection range | x [-96, 192], y [-48, 48], z [-5, 5] m (`FAR_RANGE_EXTENDED_BEV_LAYOUT`, 1 m) | `MM/configs/geometry.py:49-56`; `TC/:376-383`; `SDT/model.py:233,285` |
| Decoder top-k `max_detections` | 256 | `TC/:454` |
| Task `max_num_detections` (torch savers) | 100 | `TC/:285` |

---

## 1. Query taxonomy and slot layout

| Kind | Count | Train | Inference | Content init | Positional init | Slot range (train) | Slot range (inference) |
|---|---|---|---|---|---|---|---|
| Denoising (DN) | `P = 10 * max_b N_b` | yes | **no** | zeros | `MLP(clamp(norm(c + noise))) + e_learned` | `[0, P)` | absent |
| Radar dynamic queries | 32 | yes (see §3.4) | yes | zeros (`radar_query_roi_pooling=False`) | `MLP(clamp(norm(p_radar))) + e_radar` | `[P, P+32)` | `[0, 32)` |
| Learned object queries | 256 | yes | yes | zeros | `MLP(r_i) + e_learned` | `[P+32, P+288)` | `[32, 288)` |
| Memory / tracked queries | 192 | yes | yes | previous last-layer embedding | `MLP(norm(p_pred))`, no type embedding, **no clamp** | `[P+288, P+480)` | `[288, 480)` |

Order verified in code:
- Radar queries are **prepended** to the learned block: `torch.cat([dynamic, learned])` (`SD/fusion_head.py:841-845`, called at `:941-943`).
- DN is prepended in front of everything that exists at that moment (`[R | Q]`): `torch.cat([padding_bbox, ref_points3d])` (`SD/denoising.py:361`; positional/content concatenation `SD/fusion_head.py:970-976`). The DN mask uses `num_clean_queries = ref_points3d.shape[1] = 288` (`SD/denoising.py:179-185`).
- Memory is appended last: `torch.cat([curr, memory[:, :192]])` (`SD/fusion_head.py:1327-1332`).

So the brief's layout `[radar 0..32 | learned 32..288 | memory 288..480]` is correct for inference; in training the same block is shifted by `P` (DN in front). `N_b <= 250` (`SD/definitions.py:30`), hence `P <= 2500` and at most 2980 tokens per training frame (derivation).

The head-params assertion `Q + TR + R >= max_detections` holds: `256 + 192 + 32 = 480 >= 256` (`SD/sparse_detection_parameters.py:307-319`).

```mermaid
flowchart LR
  subgraph Train["Training token sequence (length P + 480)"]
    direction LR
    DN["DN block<br/>[0, P)<br/>10 groups x max_b N_b"] --> RQ["Radar R<br/>[P, P+32)"] --> LQ["Learned Q<br/>[P+32, P+288)"] --> TRm["Memory TR<br/>[P+288, P+480)"]
  end
  subgraph Infer["Inference / ONNX / QNN token sequence (length 480)"]
    direction LR
    RQ2["Radar R<br/>[0, 32)"] --> LQ2["Learned Q<br/>[32, 288)"] --> TR2["Memory TR<br/>[288, 480)"]
  end
```

Side-by-side with GT: GT has `[DN | Q=896 | TR=256]` (1152 tokens) and no live radar block (`../ground_truth/04_query_lifecycle.md` §1). 1v5r has 2.4x fewer tokens, and 6.7 % of them (32/480) are data-dependent proposals (derivation).

---

## 2. Learned object queries (256)

- Creation: `nn.Parameter(torch.rand(256, 3))`, normalised coordinates initialised `U[0,1]^3`, no clamp (`SD/fusion_head.py:721`; same F-14 caveat as GT). Broadcast unchanged to every batch element and frame (`SD/fusion_head.py:922`).
- Embedding: content zeros (`:926`); positional `MLP(r_i) + e_learned`, `MLP = Linear(3,256) -> ReLU6 -> Linear(256,256) -> LayerNorm(256)` (`:715-720,923-929`); `e_learned` zero-initialised (`:746`).
- Metric reference: `r * (r_max - r_min) + r_min` (`SD/fusion_head.py:100,991`).
- Fate: re-created each frame, track IDs reset to `-1` each frame (`SD/fusion_head.py:1204-1211`); survives only by being selected into memory (§5).

Coverage (derivation): 27,648 m² / 256 = one learned query per 108 m² (about 10.4 m spacing if uniform). With the ±10 m residual (`SD/fusion_head.py:1468`) a BEV point is reachable by about `20·20/108 ≈ 3.7` learned queries, versus about 13 in GT. Learned coverage is therefore thin; radar proposals (§3) and memory (§4) carry most of the recall burden outside the FC1 sector (inference; design rationale in `../design_study/1v5r/README.md#dc-r-04`).

---

## 3. Radar dynamic queries (32): live in 1v5r

### 3.1 Where they come from
1. The radar half-resolution BEV map (`RADAR_HALF_RES`, `V5/model.py:238`; 288 x 96 x 64 at 1 m, derivation) is zeroed per sample on radar dropout (`SD/head.py:439-441`).
2. The auxiliary radar head `BevAuxiliaryHead` runs `Conv3x3 -> ReLU -> Upsample(size=grid)` and a CenterPoint-style `BevBox3dHead` (`SD/bev_auxiliary_head.py:57-78`). The head grid is the task BEV layout scaled by `radar_head_grid_downsample_factor = 2` (`TC/:295`; `SD/task.py:547-555`): 2 m cells, **144 x 48** for the 1v5r layout (derivation). The `TC` comment about an "identity" upsampler assumes the quarter-res input, which 1v5r does not use (F-74).
3. `HeatmapNms`: a MaxPool with kernel `2·int(8.0 m / 2 m) + 1 = 9` (`TC/:404`; `XT/nn/heads/object_detection/heatmap_nms.py:41-43`), keep cells equal to the local max (`:56-62`), then `topk(k = num_proposals = 32)` over the 6,912 flattened cells (`:67`; `SD/sparse_detection_parameters.py:268`; `SD/bev_auxiliary_head.py:66-70`). The decoder turns the 32 peaks into box centres (`BevBox3dPredictionDecoder`, not traced in detail).
4. `_extract_radar_queries` (`SD/head.py:241-319`): `k = min(32, 32) = 32`, so a second `topk` only re-sorts the NMS output (`:283-285`); the zero-padding branch never fires (`:289-295`) (derivation). Proposals with score `< 0.01` are **moved to the origin** `(0, 0, 0)` m and their score set to 0 (`:299-304`; threshold buffer `:186-188`, value `SD/sparse_detection_parameters.py:213`). No boolean indexing, so shapes stay static for ONNX/QNN (`:248-252`).
5. Training: the decode runs under `torch.no_grad()`, so proposals carry no gradient into the radar head (`SD/head.py:455-460`). Validation returns `(train_output, (decoding, topk))` (`:461-466`), inference only `(decoding, topk)` (`:467-469`). At inference the radar-head output itself is suppressed so it does not become an ONNX output (`:487-490`).

### 3.2 Embedding
`_generate_dynamic_query_embeddings` (`SD/fusion_head.py:754-793`):
- `p_hat = clamp((p - r_min) / (r_max - r_min), 0, 1)` (`:781-782`); clamping because aux heads can predict centres outside the range (comment `:779-780`).
- Positional: the **shared** `_query_embedder` MLP (`:785`) plus `_query_type_embed_radar` (`:939`). The radar type embedding is initialised to `1e-6 · randn` instead of 0 so the ONNX simplifier cannot fold the Add away and break its quantisation override (`:749-752`; override `SDT/definitions.py:121-124`).
- Content: zeros, because `radar_query_roi_pooling=False` (`SD/sparse_detection_parameters.py:214`; `SD/fusion_head.py:788-791,812-816`). `_radar_feature_projector` (`Linear(64, 256)`, `:748`) is therefore built but unused (dead parameter, the same pattern as F-15 in GT).

### 3.3 Degenerate radar queries at the origin
A proposal below 0.01 sits at `(0,0,0)` m, i.e. normalised `(96/288, 48/96, 5/10) = (0.333, 0.5, 0.5)` (derivation), with zero content. On the first frame of a sequence all 192 memory tokens sit at the same normalised point with zero content (§4.4). These tokens differ only by the radar type embedding, which starts at `1e-6 · randn` (inference: until `e_radar` is trained, origin radar queries and empty memory tokens are nearly indistinguishable inputs). The code comment says the transformer "suppresses these low-confidence queries via self-/cross-attention" (`SD/head.py:297-298`); there is no explicit mask (candidate 1V-C1).

### 3.4 When radar queries are absent
The branch is `if self._radar_head is not None and not radar_is_dropped` with `radar_is_dropped = radar_dropout.all()` (`SD/head.py:446,451`) and `if inputs.radar_queries is not None and self._use_radar_queries` (`SD/fusion_head.py:933`). Because `ModalityDropout` always keeps the minimum-draw sample (`SD/head.py:930`), `radar_dropout.all()` is never true for `B >= 2` (**F-56**). Consequences:
- In practice every training step has the 32 radar slots, including samples whose radar was zeroed: their proposals come from the radar head run on a zero map (F-56; the head is also trained on those samples, F-62).
- If the guard ever fired (all samples dropped), the token count would shrink to 448 and `num_radar_queries_actual = 0` (`SD/fusion_head.py:932`); the TrackIdManager and memory manager handle this through that variable (`:1104,1123,1204`), but the DN mask would be built for 256 clean queries (inference; never exercised because of F-56/F-57).
- With `B = 1` modality dropout never drops (F-57), so radar queries are always present.

---

## 4. Memory / tracked queries (192)

### 4.1 Creation (end of frame t-1)
On the last decoder layer, after DN has been split off (`SD/fusion_head.py:1023-1062`), the memory manager keeps 192 of the 480 tokens (§5) and stores per token (`SD/fusion_head.py:1109-1125`; `SD/memory_manager.py:472-496`):

| Field | Shape | Value | On target (QNN) |
|---|---|---|---|
| `token_embedding` | `[B, 192, 256]` | last-layer decoder output | 16-bit fixed point (`SDT/definitions.py:50,91`) |
| `reference_points` | `[B, 192, 3]` | last-layer predicted centre, metres, ego frame t-1 | 16-bit float (`:49,90`) |
| `velocities` | `[B, 192, 2]` | last-layer `(vx, vy)` | 16-bit float (`:51,89`) |
| `track_indices` | `[B, 192]` int32 | IDs after TrackIdManager | int32 |
| `num_misses` | `[B, 192]` int32 | miss counters | int32 |
| `max_track_id` | `[B]` int32 | highest ID issued in the sequence | int32 |

All fields are detached (`SD/memory_manager.py:489-496`); `memory_num_frames = 1` (`TC/:418`) so there is no older-frame queue (`:481-487` skipped). Initial state: zeros, IDs `-1`, `max_track_id = -1` (`SD/memory_manager.py:404-413`).

### 4.2 Propagation and embedding
Identical to GT (`../ground_truth/04_query_lifecycle.md` §4.2-4.3): ego-motion `p_ego = R p + t` (zero vectors stay zero), `v_cur = R[:, :2] v`, `p_pred = p_ego + v_cur Δt` (`SD/fusion_head.py:1554-1565,1581-1587`); `p_hat = (p_pred - r_min)/(r_max - r_min)` **without clamp** (`:1322`); positional `MLP(p_hat)` with the shared embedder and **no type embedding** (`:1323`); content = stored embedding (`:1324`). On target the whole `_temp_prediction` path runs in 16-bit float (`SDT/definitions.py:52,98`).

Type-embedding asymmetry (inference): learned and DN queries add `e_learned`, radar queries add `e_radar`, memory queries add nothing. The three kinds are distinguishable by the decoder only through these two vectors and the memory content.

### 4.3 No separate temporal K/V
`memory_queries = None` for one memory frame (`SD/fusion_head.py:1334-1339`), so self-attention runs over the 480 tokens (plus DN in training) only.

### 4.4 First frame of a sequence
All 192 memory tokens are zero-content tokens at the ego origin, normalised `(0.333, 0.5, 0.5)`, with identical positional embedding (derivation from `SD/memory_manager.py:404-413` and `SD/fusion_head.py:1586-1587`). They produce identical predictions in every layer (inference, as in GT §4.4). Unlike GT they share that point with every sub-threshold radar query (§3.3).

### 4.5 Slot order
`torch.topk(scores, k=192)` returns indices sorted by descending score (`SD/memory_manager.py:463`) and `reorder_topk=False` (`TC/:420`), so memory slot `288 + j` holds the j-th best token of the previous frame. Identity is carried only by `track_indices`.

---

## 5. Selection into memory (top-192 of 480) vs decoding (top-256 of 480)

Executed every frame (train, val, inference) on the last layer:
1. Score `s = sigmoid(max_k z_k)` over the **parent** columns only: `box_logits[-1][..., :num_parent_classes]` (`SD/fusion_head.py:1091-1094`; `num_parent_classes` from `DyoLabelClasses`, `:680-683`). The comment states subclass logits are not trained on background and would inflate scores (`:1091-1093`). `ReduceMax` and `Sigmoid` carry 16-bit QNN overrides (`SD/fusion_head.py:847-867`; `SDT/definitions.py:82-83`).
2. Track IDs and misses are updated (§6).
3. `prioritise_tracks=False` (`TC/:415`): no boost, `selection_indices=None` (`SD/fusion_head.py:1225-1230`).
4. `topk(scores, 192)` over all 480 tokens; gather embeddings, positions, velocities, IDs, misses (`SD/memory_manager.py:462-478`). On target the `TopK` output is 16-bit (`SDT/definitions.py:84`).

The inference decoder ranks by the same parent max logit (`SD/fusion_head.py:148-150`) and takes `topk(256)` (`:161`; `max_num_detections = 256`, `SD/head.py:208-213`, `TC/:454`). Because sigmoid is monotonic, **memory set = the first 192 entries of the decoded list** (ties aside, derivation). The invariant "decoded set = memory set" documented for GT (`../ground_truth/04_query_lifecycle.md` §5) does **not** hold: decoded ranks 193-256 are never propagated (**F-61**). Practical reading (inference): ranks 193-256 are usually low-score background tokens, so the ID impact appears only in scenes with more than 192 tokens above the birth threshold 0.35; their detection-metric impact is the low-score tail of the PR curve.

Decoded class label: the parent argmax, replaced by the best child for parents that have subclasses (`SD/fusion_head.py:148-158`).

Consequences, as in GT but with tighter numbers (derivation): memory always holds 192 tokens, padded with background when fewer objects exist; active tracks have no reserved capacity, so a track ranked below 192 is evicted with its ID (F-32 mechanism, now with 192 instead of 256 slots).

---

## 6. Track identity

`TrackIdManager(high=0.35, low=0.25, miss_tolerance=4, in_place=False)` (`SD/fusion_head.py:694-699`; `TC/:421-423`). Inputs (`SD/fusion_head.py:1201-1220`):
- `scores [B, 480]` (§5 step 1)
- `track_indices = cat([-1] * 288, memory.track_indices)`: **both radar and learned** slots start inactive every frame (`num_new_query = Q + R`, `:1204-1210`)
- `num_misses = cat([0] * 288, memory.num_misses)`

Update rule, hysteresis band and death paths are identical to GT (`../ground_truth/04_query_lifecycle.md` §6.2-6.3; `XT/nn/heads/object_detection/track_id_manager.py:76-101`). 1v5r-specific points:
- Births are assigned in slot order (`track_id_manager.py:85-94`), so in a frame where a radar query and a learned query both cross 0.35, the radar slot receives the lower ID (derivation; cosmetic).
- A radar query that becomes a track survives into the next frame **as a memory query**; the next frame's radar slots are fresh proposals again. There is no association between a new radar proposal and an existing track: a radar proposal on an already-tracked object competes with the memory token (duplicate risk D-2 in `../ground_truth/07_inference_and_tracking.md` §6.3 applies with an extra source of duplicates, inference).
- Implicit death threshold is rank 192 of 480 (GT: 256 of 1152).

```mermaid
stateDiagram-v2
  [*] --> Inactive: radar or learned slot each frame / empty memory slot
  Inactive --> Active: s >= 0.35 (birth, ID = max_track_id+1)
  Active --> Active: s >= 0.35 (misses = 0) or 0.25 <= s < 0.35 (coast)
  Active --> Missing: s < 0.25 (misses += 1)
  Missing --> Active: s >= 0.35
  Missing --> Dead: misses > 4 (ID = -1)
  Active --> Evicted: token not in top-192 of 480
  Missing --> Evicted: token not in top-192 of 480
  Active --> Emitted_once: decoded rank 193-256 (output, then evicted; F-61)
  Evicted --> [*]
  Emitted_once --> [*]
```

---

## 7. Matching

### 7.1 Main queries (480 per layer)
- Predictions of all four layers (DN removed, `SD/fusion_head.py:1049-1061`) are matched in one batched Hungarian call (`SD/fusion_head_loss.py:443-483`). Size per matrix `480 x N_b`; `L x B = 4 x 16 = 64` matrices per H100 step (derivation, batch 16 from the release loader, `MM/configs/model/release_temporal/model.py:1035`). `use_jumbo_hungarian=False` (`SD/definitions.py:650`; not overridden), which fits because 480 < 1024 workers.
- Cost: `2.0 [FC+ - FC-] + Σ w_k |b_ik - g_jk| + β_i` as in GT (`SD/fusion_head_loss.py:247-255`). Under `predict_subclasses` the class cost uses the **parent** label of the GT (`SD/fusion_head_loss.py:305-310`), so subclass logits never influence assignment.
- Memory bias `β = -1.25` on the **last 192** prediction slots (`cost_bias[~is_first_frame, -num_memory_tokens:]`, `SD/fusion_head_loss.py:384-388`; `num_memory_tokens = memory_num_tokens = 192` passed at `SD/task.py:631-632`; value `TC/:500`). Radar and learned slots get no bias. First-frame semantics are GT's (`max_track_id == -1`, F-29).

### 7.2 What matching teaches the three query kinds (inference)
- Memory vs radar vs learned on the same object: the memory token wins ties up to 1.25 cost units; radar and learned copies become negatives. Radar queries therefore learn to fire on objects not yet tracked, which is the intended Far3D-style role (`../design_study/queries_temporal/README.md#dc-q-03`).
- Radar vs learned (no memory competitor): no bias, plain cost. A radar proposal starts at the radar peak, usually closer to the object than a learned point 10 m away, so it tends to win the match (inference).
- Radar-dropped samples: the GT set is first reduced to camera-visible boxes (§8.4), so radar queries placed at prior peaks of a zero map are mostly negatives.

### 7.3 DN queries
Fixed assignment to their source GT (`SD/fusion_head.py:1064-1075`), as in GT §8.

---

## 8. Denoising queries (training only)

Same construction as GT (`../ground_truth/04_query_lifecycle.md` §8; parameters `TC/:436-442`): 10 groups, centre-only uniform noise of half the rotated extent, clamp to `[0,1]`, background label if `max_d |u_d| > 0.7` (`SD/denoising.py:229-306`), `P(positive) = 0.343` (F-30). Differences for 1v5r:

1. **GT source.** DN is built from `inputs.gt.fusion` only when DN is enabled and in training (`SD/head.py:552-555`). On radar dropout that GT has already been filtered to camera-visible boxes (`SD/head.py:560-566`; `filter_fusion_gt_to_camera_fov`, `:795-826`), so dropped samples receive DN queries only for FC1-visible objects.
2. **Class targets.** DN labels are converted to multi-hot parent+subclass targets, background rows become all-zero (`SD/fusion_head_loss.py:1166-1173`).
3. **Mask sizes.** `num_temporal_q = 192`, `num_temporal_kv = 1 · 192` (`SD/fusion_head.py:741-742`); the hybrid mask is `[B·8, P+480, P+480]` (`SD/denoising.py:400-403,452-457`). With `B = 16`, `P = 2500` the mask is `16·8·2980² ≈ 1.14 G` booleans, about 1.1 GB (derivation; F-76 mechanism, larger than GT's worst case because of `B = 16`).

Visibility (True = blocked; `SD/denoising.py:412-441`), where "clean" = radar + learned (288 columns):

| Row \ Column | DN same group | DN other group | Clean (R + Q) | Memory TR |
|---|---|---|---|---|
| DN | allowed | blocked | allowed | allowed |
| Radar + learned | blocked | blocked | allowed | allowed |
| Memory TR | blocked | blocked | allowed | allowed |

At inference no mask is used (`SD/fusion_head.py:946`), which equals the R/Q/TR part of the training mask. Radar, learned and memory queries see each other in both directions in training and inference.

---

## 9. Per-layer transformation

As in GT §9 (`SD/transformer.py:111-213`; `SD/fusion_head.py:1365-1485`), with 1v5r widths: 8 heads of 32 dimensions (`C = 256`), FFN `256 -> 2048 -> 256` (F-81), and a cross-attention that sums **two** sampled maps with fixed weights: the FC1 stride-32 map (one camera, `cross_attn_num_cameras=1`, `V5/model.py:395`) and the radar half-res map (`TC/:335-338`). Radar is embedded `64 -> 64` on the full map and projected `64 -> 256` after bilinear sampling (`SD/head.py:169-176,481-485`; `radar_embed_dim=64` at `V5/model.py:379`). One sampling point per query per layer, no reference refinement across layers (F-12, F-13). Prediction: `position = r + clip(Δ, -10, 10)` (`SD/fusion_head.py:1468`).

Out-of-FOV camera samples (most of the 360° for a single ±55.8° camera) contribute the constant `ReLU6(calib_embed)` term (F-10 mechanism); dropped radar contributes the constant `ReLU6(BN(0))` map through a biased projector (F-63).

---

## 10. Per-frame lifecycle

```mermaid
flowchart TD
  RB["radar BEV half-res 288x96x64<br/>(zeroed if dropped)"] --> RH["radar aux head<br/>conv3x3, resize 144x48, BevBox3dHead"]
  RH --> NMS["HeatmapNms 9x9 MaxPool<br/>top-32 peaks"]
  NMS --> RQ["radar queries R=32<br/>score < 0.01 -> origin<br/>pos = MLP(clamp(norm p)) + e_radar"]
  S0["MemoryState(t-1) 192 tokens"] --> TP["TemporalPrediction<br/>p_pred = R p + t + R[:, :2] v dt"]
  TP --> ME["memory pos = MLP(norm(p_pred)) (no clamp)<br/>content = stored emb"]
  LP["learned r_i (256)"] --> LE["pos = MLP(r_i) + e_learned"]
  GTn["fusion GT (train)<br/>camera-FOV filtered on radar drop"] --> DNG["QueryDenoising 10 groups"]
  DNG --> SEQ["[DN | R | Q | TR]"]
  RQ --> SEQ
  LE --> SEQ
  ME --> SEQ
  SEQ --> DEC["4 decoder layers<br/>self-attn -> FC1 + radar fixed-sum cross-attn -> FFN"]
  DEC --> PH["PredictionHead x4 (K=11 logits)"]
  PH --> LOSS["train: Hungarian (parent labels) + bias -1.25 on last 192<br/>fusion, DN, camera focal, radar head losses"]
  PH --> SC["s = sigmoid(max parent logit), 16-bit on target"]
  SC --> TIM["TrackIdManager 0.35 / 0.25 / 4"]
  TIM --> TOPK["top-192 of 480 -> MemoryState(t)"]
  SC --> DECO["InferenceBoxDecoder top-256 of 480<br/>ranks 1-192 = memory, 193-256 not propagated"]
```

```mermaid
sequenceDiagram
  autonumber
  participant Loop as Training / inference loop
  participant Head as SparseDetectionHead
  participant MD as ModalityDropout
  participant RH as Radar aux head
  participant FH as FusionHead
  participant TIM as TrackIdManager
  participant MM as MemoryManager
  Loop->>Head: forward(batch, state t-1)
  Head->>MD: flags (train: radar only, p 0.1, held 11 steps)
  opt train and radar dropped for some samples
    Head->>Head: fusion GT := camera-visible boxes for dropped samples
  end
  Head->>RH: radar map (zeroed where dropped)
  RH-->>Head: 32 proposals (no grad in train)
  Head->>FH: camera input, radar input, 32 radar proposals, GT (train)
  FH->>FH: [DN] + [R | Q] + TemporalPrediction -> [TR]
  FH->>FH: 4 decoder layers, PredictionHead
  FH->>TIM: parent scores [B,480], ids, misses
  FH->>MM: top-192, detach
  FH-->>Head: outputs, state t
  alt inference
    Head->>Head: decode top-256, AL entropy; radar head output dropped
  else train / val
    Head-->>Loop: full outputs + radar head output + dropout mask + is_first_frame
  end
```

---

## 11. Consumption at inference

- Torch, ONNX and QNN all carry the six `MemoryState` tensors between frames (`SD/memory_manager.py:62-141`); on QNN they are graph inputs `temporal_state_sparse_detection_<field>` and outputs with bare field names (`SD/memory_manager.py:28,90-98`; output list `V5/model.py:74-79`). See `07_inference_and_tracking.md`.
- Per frame: 256 decoded boxes with centre, `exp` dims, quaternion, sigmoid objectness, label, light probabilities, velocity, acceleration, yaw rate and `track_id` (`SD/fusion_head.py:215-272,465-486`), plus the active-learning entropy over the top 300 parent scores (`SD/head.py:85,639-642`). No NMS and no score threshold in the graph (`SD/fusion_head.py:559-560`).

---

## Differences from the GT lifecycle (summary)

| Aspect | GT | 1v5r | Evidence (1v5r) |
|---|---|---|---|
| Layout (inference) | Q 896, then TR 256 | R 32, then Q 256, then TR 192 | `SD/fusion_head.py:841-845,1327-1332` |
| Data-dependent queries | none (radar head off) | 32 radar heatmap proposals, threshold 0.01, origin parking | `SD/head.py:241-319` |
| Scoring for memory/decode | max over K | max over the 4 parent columns | `SD/fusion_head.py:148-161,1094` |
| Decoded vs memory | equal sets (256 / 256) | memory = top-192 subset of decoded 256 (F-61) | `TC/:454`; `V5/model.py:387` |
| Matching class cost | label as is | parent label | `SD/fusion_head_loss.py:305-310` |
| Memory bias slots | last 256 | last 192 | `SD/fusion_head_loss.py:386-387` |
| Hungarian kernel | jumbo | standard | `SD/definitions.py:650` |
| Training GT | full | camera-FOV only for radar-dropped samples | `SD/head.py:560-566` |

---

## Candidate findings

Not registered; take F-numbers from `../ground_truth/11_findings.md` when confirming. Already registered findings that this document relies on: F-10, F-12, F-13, F-14, F-15, F-29, F-30, F-32, F-56, F-57, F-61, F-62, F-63, F-74, F-76, F-81.

| ID | Category | Finding | Evidence | Status |
|---|---|---|---|---|
| F-112 (1V-C1) | ARCH | Sub-threshold radar proposals are parked at `(0,0,0)` m, normalised `(0.333, 0.5, 0.5)`, with zero content; on the first frame all 192 memory tokens sit at the same normalised point with zero content. The only distinguishing input is `e_radar`, initialised to `1e-6·randn`. Suppression relies on attention (comment `SD/head.py:297-298`); no attention or loss mask exists. Possible stacked low-score boxes near the ego origin, and the radar slots' query budget is wasted whenever the radar head finds fewer than 32 peaks above 0.01. | `SD/head.py:297-304`; `SD/fusion_head.py:749-752,781-782,1322`; `SD/memory_manager.py:404-413` | Mechanism confirmed by reading; frequency and score of origin predictions unmeasured |
| F-140 (1V-C2) | DOC | With `num_proposals = num_radar_queries = 32`, the second `topk` and the zero-padding branch in `_extract_radar_queries` are inert; the docstring's "Pad with zeros ... if fewer raw proposals than requested" never applies to 1v5r. The effective proposal selection is `HeatmapNms` top-32 alone. Changing `num_radar_queries` without `radar_head_params.num_proposals` (default 32, not set in `TC`) silently caps the radar queries at 32 or pads with origin queries. | `SD/head.py:283-295`; `SD/sparse_detection_parameters.py:211,268`; `TC/:396-405` | Confirmed by reading |

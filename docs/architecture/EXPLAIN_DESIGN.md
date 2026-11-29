# Explainable sparse detection: internals capture and FP backtrace (design, schema 1.3)

**Owner priority (2026-11-29):** the debugging tool comes first. It must plot sensor data and features, show the
internals of `MM/tasks/sparse_detection` (Hungarian matching, scoring, feature-sampling statistics, queries, DN queries,
top-k filtering, memory selection) and **trace backwards from an FP** to gather evidence for why it happened and what
contributed. Multimodal is not an excuse: the head is built so that most of it can be decomposed exactly.

## 1. Why this head is explainable (code facts)

| Fact | Code | Consequence for explanation |
|---|---|---|
| Cross-attention concatenates the sampled vectors of all M feature maps and applies one linear `_output_proj` | `SD/deformable_cross_attention.py:601-612` | Output = Σ_m W_m·f_m + b. **Exact additive per-sensor (per-map) decomposition** of every cross-attention update, per layer, per query. No approximation. |
| One sampling point per map (fixed sum when weights are off, F-12) | `SD/deformable_cross_attention.py:603-605` | Where the query looked is a single point per map and layer: fully plottable |
| Scores = sigmoid(max logit over classes); output = `topk(max_num_detections)` with optional slot-keeping reorder | `SD/fusion_head.py:126-177` | Exact top-k funnel: rank, logit margin to the cut, class margin |
| Memory selection = `topk(scores + active_track_mask·max)` (`prioritise_tracks`) | `SD/fusion_head.py:1225-1231`; `SD/memory_manager.py:463` | Which slots survive into the next frame, and whether only the boost kept them (FP carry-over mechanism) |
| Track IDs/misses via `TrackIdManager` | `TIM/` | Birth/kill decisions per slot are replayable |
| Hungarian matching: list of box/label cost functions × weights + memory-query cost bias, all layers in one call | `SD/fusion_head_loss.py:247,366-388,449-483`; `xtorch_extensions/matching/hungarian_matcher.py` | Each cost term can be recomputed separately: **why slot A got the GT and FP slot B did not** |
| DN: noisy GT copies with attention masks, training only | `SD/denoising.py:46-364` | Training-mode no-grad replay shows how well the decoder denoises per class/noise level |

## 2. Capture additions (schema 1.3, all optional, capability-flagged)

Capability flags in `manifest.model.capabilities`: `explain_logits`, `explain_topk`, `explain_matching`, `explain_dn`,
`explain_contrib`, `explain_attrib`. Capture level `explain` = `detailed` + all of these; individual flags via CLI.

N = all decoder slots in head order ([radar | learned | memory] as in `manifest.model.slot_groups`), L layers,
M feature maps (`manifest.model.feature_maps` order), G GT rows, K classes.

### 2.1 Scoring and top-k funnel (`explain_logits`, `explain_topk`)
| Key | dtype/shape | Meaning |
|---|---|---|
| `q.layer.logits` | f16 [L,N,K] | raw class logits (pre-sigmoid), parent+subclass order as in the head |
| `q.layer.quality` | f16 [L,N,Qd] | quality-head output if present |
| `post.rank` | i32 [N] | rank of the slot's final max logit among all N (0 = best) |
| `post.topk_keep` | u8 [N] | selected by `_compute_scores_indices_labels_keep_slot` (after reorder) |
| `post.out_index` | i32 [N] | output detection index or −1 |
| `post.score_thr_keep` | u8 [N] | passes the metric/export score threshold (value in `manifest.model.score_threshold`) |
| `mem.boosted_score` | f32 [N] | score used for memory selection (incl. active-track boost) |
| `mem.keep` | u8 [N] | slot propagated to the next frame's memory |
| `mem.kept_by_boost` | u8 [N] | kept only because of the boost (would be cut on raw score) |
| `trk.decision` | u8 [N] | 0 none, 1 birth, 2 continue, 3 miss, 4 kill (TrackIdManager outcome) |

### 2.2 Hungarian matching (`explain_matching`; needs GT; eval mode, no grad, model's own matcher and weights)
| Key | dtype/shape | Meaning |
|---|---|---|
| `m.assign` | i32 [L,N] | matched GT row per layer or −1 (the training assignment the loss would use) |
| `m.cost_terms` | json list in manifest | names + weights of every box/label cost term and the bias |
| `m.cost` | f16 [L,T+1,N,G] | each weighted term (T terms) + total; stored only for the R nearest GTs per slot if G·N too large: then `m.cost_sparse_idx` i32 [N,R] |
| `m.bias` | f32 [N] | memory-query cost bias |
| `m.gt_rows` | i32 [G] | GT row → frame `gt[].id` mapping |

### 2.3 Feature sampling and exact contributions (`explain_contrib`)
| Key | dtype/shape | Meaning |
|---|---|---|
| `q.layer.contrib` | f32 [L,N,M] | signed share of map m in the cross-attn update: ⟨W_m f_m, u⟩/‖u‖², u = Σ W_m f_m (shares sum to 1 − bias share) |
| `q.layer.contrib_norm` | f32 [L,N,M] | ‖W_m f_m‖ |
| `q.layer.xattn_delta` | f32 [L,N] | ‖cross-attn update‖ / ‖query before‖ (how much sensors moved the query) |
| `q.layer.sattn_delta` | f32 [L,N] | same for self-attention |
| `q.layer.sample_oob` | u8 [L,N,M] | sample outside the map (zero padding) |
| `q.layer.sample_feat_stats` | f16 [L,N,M,3] | mean, std, max-abs of the sampled raw vector |

### 2.4 DN replay (`explain_dn`; training-mode forward of the head only, dropout off, no grad, separate pass)
| Key | dtype/shape | Meaning |
|---|---|---|
| `dn.gt_row` | i32 [D] | GT row each DN query was built from |
| `dn.group` | i32 [D] | DN group |
| `dn.is_negative` | u8 [D] | negative (rejection) DN query if used |
| `dn.noisy_center`, `dn.noisy_size`, `dn.noisy_yaw`, `dn.noisy_label` | f32 [D,3], [D,3], [D], i32 [D] | noisy input reference |
| `dn.layer.center`, `.size`, `.yaw`, `.score`, `.cls` | per layer [L,D,…] | DN predictions |

### 2.5 Attribution for selected detections (`explain_attrib`; `--explain-top K`, default all FPs ≤ 64 + 16 TPs)
Head-only replay from cached head inputs (encoders run once). For each selected output slot s:
| Key | dtype/shape | Meaning |
|---|---|---|
| `x.slots` | i32 [S] | selected slots |
| `x.ablate_names` | json in manifest | e.g. `drop:<map_id>` per map, `drop:camera_all`, `drop:lidar`, `drop:radar`, `no_memory_input`, `no_self_attn`, `no_prev_query` (slot's memory embedding reset to a fresh learned query) |
| `x.ablate_score` | f32 [S,A] | final score of slot s under ablation a (baseline in `x.base_score`) |
| `x.ablate_center` | f32 [S,A,3] | centre under ablation |
| `x.grad_contrib` | f32 [S,L,M] | gradient×input of the final max logit w.r.t. each map's contribution W_m f_m per layer |
| `x.grad_query_init` | f32 [S,2] | gradient×input w.r.t. initial content / positional embedding |
| `x.attn_rollout` | f32 [S,N] sparse top-16 → `x.rollout_idx` i32 [S,16], `x.rollout_w` f32 [S,16] | self-attention rollout across layers |

Ablation semantics: the ablation is applied to slot s only (its W_m f_m zeroed in every layer) unless the name ends
in `_global`; the head is re-run, everything else identical. Results are **measured** evidence; heuristics stay
labelled hypotheses.

## 3. FP backtrace (backend `explain` module + Explain tab)

For a detection d (FP, TP or FN-near-miss) the backend assembles an ordered evidence chain. Every link states
whether it is **measured** (from captured tensors / ablation) or **hypothesis** (rule).

1. **Outcome**: status, nearest GTs (class, distance, IoU), ignore regions.
2. **Output stage**: rank, top-k keep, logit margin to the cut, class margin (top-2 logits), score threshold.
3. **Query origin**: slot group (learned/memory/radar), initial reference point; for memory, lineage back through
   frames (when born, from which learned/radar slot, was the GT ever matched along the way, kept by boost?).
4. **Layer evolution**: score/class/box per layer; the layer where it crossed the threshold; which update drove it
   (cross-attn vs self-attn delta).
5. **Where it looked**: sample points per layer and map, camera projections/validity, OOB.
6. **What it saw**: exact contribution shares per map/layer; ablation Δscore per sensor; ranked contributors.
7. **Who it talked to**: self-attention top-K/rollout; duplicates that did not suppress it.
8. **Matching view**: under Hungarian, was this slot assigned a GT? Which slot won the nearest GT, and by which cost
   terms (margin decomposition)? A slot never assigned = trained as background.
9. **Memory consequence**: kept for the next frame? (carry-over risk) and what it became.
10. **Sensor evidence**: points per sensor in/near the box (schema 1.2), radar Doppler consistency, lidar count vs
    expectation; camera crop.
11. **Verdict**: ranked contributing factors (measured first), plus suggested next checks and links to findings
    (F-ids) and design records.

Aggregations (Sparse Internals tab): per-run top-k funnel, logit/score distributions per slot group, Hungarian
assignment stability across layers (switches), cost-term histograms, DN error vs noise level per class, contribution
shares per map/layer/class/distance, OOB rates, kept-by-boost rate and its FP share.

## 4. Work split
- **Capture** (`adapters/capture/`): §2, stdlib-testable with fakes; real validation needs the GPU machine (B1).
- **Backend/frontend/synthetic** (`backend/gtdebug_backend/explain/`, `ext/explain.py`, `frontend/js/tabs/ext/explain*.js`,
  `internals*.js`, `tools/synth/`): §3 on synthetic runs whose planted FP causes are known, so the backtrace can be tested
  for recovering the planted cause.

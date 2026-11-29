# Explainable sparse detection: internals capture and FP backtrace (design, schema 1.3)

**Owner priority (2026-11-29):** the debugging tool comes first. It must plot sensor data and features, show the
internals of `MM/tasks/sparse_detection` (Hungarian matching, scoring, feature-sampling statistics, queries, DN queries,
top-k filtering, memory selection) and **trace backwards from an FP** to gather evidence for why it happened and what
contributed. Multimodal is not an excuse: the head is built so that most of it can be decomposed exactly.

## 1. Why this head is explainable (code facts)

| Fact | Code | Consequence for explanation |
|---|---|---|
| Cross-attention concatenates the sampled vectors of all M feature maps, reduces them linearly (bias-free `ReduceConv1x1` sum, or the query-weighted sum when weights are on) and applies one linear `_output_proj` | `SD/deformable_cross_attention.py:601-613`; `xtorch/nn/blocks/reduce_conv.py` | Update = W·Σ_m R(f_m) + b. **Exact additive per-sensor (per-map) decomposition** of every cross-attention update, per layer, per query (R(f_m) = the reduction with the other maps' channel blocks zeroed; W is not split per map because the reduction precedes the projection). No approximation. |
| One sampling point per map (fixed sum when weights are off, F-12) | `SD/deformable_cross_attention.py:603-605` | Where the query looked is a single point per map and layer: fully plottable |
| Scores = sigmoid(max logit over classes); output = `topk(max_num_detections)` with optional slot-keeping reorder | `SD/fusion_head.py:126-177` | Exact top-k funnel: rank, logit margin to the cut, class margin |
| Memory selection = `topk(scores + active_track_mask·max)` (`prioritise_tracks`) | `SD/fusion_head.py:1225-1231`; `SD/memory_manager.py:463` | Which slots survive into the next frame, and whether only the boost kept them (FP carry-over mechanism) |
| Track IDs/misses via `TrackIdManager` | `TIM/` | Birth/kill decisions per slot are replayable |
| Hungarian matching: list of box/label cost functions × weights + memory-query cost bias, all layers in one call | `SD/fusion_head_loss.py:247,366-388,449-483`; `xtorch_extensions/matching/hungarian_matcher.py` | Each cost term can be recomputed separately: **why slot A got the GT and FP slot B did not** |
| DN: noisy GT copies with attention masks, training only | `SD/denoising.py:46-364` | Training-mode no-grad replay shows how well the decoder denoises per class/noise level |

## 2. Capture additions (schema 1.3, all optional, capability-flagged)

Implemented in `adapters/capture/gtdebug_capture/explain/` (validation: `adapters/capture/EXPLAIN_VALIDATION.md`).
Writers set `schema_version: "1.3.0"` and `source.capture_level: "explain"` (or the 1.x level when only individual
flags are used).

Capability flags in `manifest.model.capabilities`: `explain_logits`, `explain_topk`, `explain_matching`, `explain_dn`,
`explain_contrib`, `explain_attrib`. A flag is `true` only when the capture actually produced the tensors (e.g.
`explain_matching` stays `false` without loss GT). Capture level `explain` = `detailed` + all of these; individual
flags via CLI: `--explain-logits` (logits + top-k), `--explain-matching`, `--explain-contrib`, `--explain-dn`,
`--explain-attrib` (implies logits/top-k), `--explain-top K`, `--explain-chunk C`.

Static per-run information goes to `manifest.model.explain`: `flags`, `matching.cost_terms`, `attrib.ablate_names`
(+ full ablation specs), `tracker` thresholds, `prioritise_tracks`, `decision_codes`; `manifest.model.score_threshold`
= the task's `eval_objectness_threshold`. Per-frame self-checks go to `frame.capture_checks.explain`.

N = all decoder slots in head order ([radar | learned | memory] as in `manifest.model.slot_groups`), L layers,
M feature maps (`manifest.model.feature_maps` order), G loss-GT rows, K classes.

### 2.1 Scoring and top-k funnel (`explain_logits`, `explain_topk`)
| Key | dtype/shape | Meaning |
|---|---|---|
| `q.layer.logits` | f16 [L,N,K] | raw class logits (pre-sigmoid), parent+subclass order as in the head |
| `q.layer.quality` | f16 [L,N,Qd] | quality-head output if present (centerness, yawness) |
| `post.rank` | i32 [N] | rank of the slot's final max (parent) logit among all N (0 = best) |
| `post.topk_keep` | u8 [N] | selected by `_compute_scores_indices_labels_keep_slot` (after reorder) |
| `post.out_index` | i32 [N] | output detection index or −1 |
| `post.score_thr_keep` | u8 [N] | final score ≥ `manifest.model.score_threshold` |
| `mem.boosted_score` | f32 [N] | score used for memory selection (incl. active-track boost; = raw score without `prioritise_tracks`) |
| `mem.keep` | u8 [N] | slot propagated to the next frame's memory |
| `mem.kept_by_boost` | u8 [N] | kept only because of the boost (not in the raw-score top-k) |
| `trk.decision` | u8 [N] | 0 none, 1 birth, 2 continue, 3 miss (alive, miss counter grew), 4 kill (TrackIdManager in/out) |

Rank and top-k call the reference `_compute_scores_indices_labels_keep_slot`; scores call `FusionHead._compute_max_scores`.
The boost is re-implemented (it is inline in `_update_tracking_state`, which must not be re-called because
`TrackIdManager` writes `max_track_id` in place) and verified per frame against the selection the model used.

### 2.2 Hungarian matching (`explain_matching`; needs GT; eval mode, no grad, model's own matcher and weights)
| Key | dtype/shape | Meaning |
|---|---|---|
| `m.assign` | i32 [L,N] | matched GT row per layer or −1 (the training assignment the loss would use) |
| `m.cost` | f16 [L,T+1,N,G] | the T weighted terms (order of `manifest.model.explain.matching.cost_terms`) + total (incl. bias); when L·(T+1)·N·G > 4·10⁶: [L,T+1,N,R] for the R = 8 lowest-total GTs per slot (last layer; the slot's own assigned GT always included), indices in `m.cost_sparse_idx` i32 [N,R] (−1 = none) |
| `m.bias` | f32 [N] | memory-query cost bias |
| `m.gt_rows` | i32 [G] | loss GT row → frame `gt[].id` (geometric, nearest centre ≤ 5 cm, −1 if unmapped) |

Cost terms: every label cost function × weight, every box cost function × weight; a `BoxCost` with p = 1 and no
image cost is split exactly into `box:BoxCost.pos` / `.size` / `.yaw` (`split_of` in the manifest), otherwise it is
one term (`min(cdist, image cost)` cannot be split). The assignment comes from the loss's own calls
(`_prepare_gt_matching_context` → `_project_and_match_decoder_layers`); the GT is the `SparseDetectionGT` the data
pipeline puts into the model inputs for the task.

### 2.3 Feature sampling and exact contributions (`explain_contrib`)
u = cross-attention update of the slot = `output − query` = W·Σ_m R(f_m) + b; c_m = W·R(f_m).
| Key | dtype/shape | Meaning |
|---|---|---|
| `q.layer.contrib` | f32 [L,N,M] | signed share ⟨c_m, u⟩/‖u‖² (shares sum to 1 − `contrib_bias`) |
| `q.layer.contrib_bias` | f32 [L,N] | bias share ⟨b, u⟩/‖u‖² |
| `q.layer.contrib_norm` | f32 [L,N,M] | ‖c_m‖ |
| `q.layer.xattn_delta` | f32 [L,N] | ‖cross-attn update‖ / ‖query before‖ (how much sensors moved the query) |
| `q.layer.sattn_delta` | f32 [L,N] | same for self-attention (skip-connection output − input) |
| `q.layer.sample_oob` | u8 [L,N,M] | number of the map's P sampling points outside the map (zero padding); 0/1 for P = 1 |
| `q.layer.sample_feat_stats` | f16 [L,N,M,3] | mean, std, max-abs of the sampled raw vector (all P points) |

### 2.4 DN replay (`explain_dn`; separate no-grad pass of the fusion head, dropout off)
Replay = the cached `FusionHeadInput` re-fed to `FusionHead` **in eval mode with `gt` set** (the DN branch depends
only on `inputs.gt`; eval = training forward with dropout off, and additionally BatchNorm statistics and modality
dropout stay untouched); fixed seed in `fork_rng`; cloned memory; result discarded. Skipped when DN is disabled in
the config. DN queries carry only a noisy *centre* (size/yaw/label are not part of the query), so the design's
`dn.noisy_size`/`dn.noisy_yaw` are not emitted.
| Key | dtype/shape | Meaning |
|---|---|---|
| `dn.gt_row` | i32 [D] | loss GT row each DN query was built from (same rows as `m.gt_rows`) |
| `dn.group` | i32 [D] | DN group |
| `dn.is_negative` | u8 [D] | relabelled to background (large displacement), a rejection query |
| `dn.noisy_center` | f32 [D,3] | noisy reference point (metric) |
| `dn.noisy_label` | i32 [D] | target label (raw label id), −1 for negatives |
| `dn.layer.center`, `.size`, `.yaw`, `.score`, `.cls` | f32 [L,D,3], [L,D,3], [L,D], [L,D], i32 [L,D] | DN predictions per layer |

### 2.5 Attribution for selected detections (`explain_attrib`; `--explain-top K`, default all FPs ≤ 64 + 16 TPs)
Head-only replay of `FusionHead` from the cached `FusionHeadInput` (encoders run once); slots selected like the
backend (score ≥ 0.3, same-class BEV distance ≤ 2 m; without GT: top-K by score, status "unlabelled").
| Key | dtype/shape | Meaning |
|---|---|---|
| `x.slots` | i32 [S] | selected slots (status per slot in `capture_checks.explain.attrib_status`) |
| `x.base_score`, `x.base_center` | f32 [S], [S,3] | un-ablated replay (must equal the capture) |
| `x.ablate_score` | f32 [S,A] | final score of slot s under ablation a (NaN = not applicable) |
| `x.ablate_center` | f32 [S,A,3] | centre under ablation |
| `x.grad_contrib` | f32 [S,L,M] | gradient×input of the final max logit w.r.t. each map's contribution c_m per layer |
| `x.grad_query_init` | f32 [S,2] | gradient×input w.r.t. the initial content / positional embedding |
| `x.rollout_idx`, `x.rollout_w` | i32 [S,16], f32 [S,16] | top-16 of the self-attention rollout (N×N current-slot block, ½(A+I)) |

Ablation names (`manifest.model.explain.attrib.ablate_names`): `drop:<map_id>` per map, `drop:camera_all`,
`drop:lidar`, `drop:radar` (only existing groups; skipped when identical to a per-map entry), `no_self_attn`,
`no_memory_input` (slot blocked from attending to memory slots/older frames), `no_prev_query` (memory slot's content
reset to a learned query's zero content, position kept; memory slots only), `drop:<group>_global`.
Ablation semantics: applied to slot s only (its c_m subtracted in every layer) unless the name ends in `_global`;
the head is re-run, everything else identical. Results are **measured** evidence; heuristics stay labelled hypotheses.
Rows are batched along the batch axis (`--explain-chunk`, validated against the B = 1 baseline, sequential fallback).
Parameters/buffers are fingerprinted per frame and sha256-hashed at start/end; a change aborts the capture.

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

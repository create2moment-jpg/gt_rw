# Design study: queries, temporal memory, tracking (DC-Q-xx)

Part of the design study (`../README.md`). This file records the design decisions behind **what the decoder queries are, how they persist through time, and how track identities are produced**. Description of the mechanics lives in `../../ground_truth/04_query_lifecycle.md` and `../../ground_truth/07_inference_and_tracking.md`; bugs are in `../../ground_truth/11_findings.md` (F-xx). This file adds the *why*, the *alternatives*, and a *verdict per consumer*.

Status: analysis only. Nothing in the reference project was changed or executed. All line references were read for this document. "(inference)" marks reasoning not directly verified in code; "(derivation)" marks arithmetic from verified values. Expected effects are hypotheses until measured.

## Path aliases

| Alias | Path (relative to the reference root) |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/model.py` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `R1/` | `MM/configs/model/release_temporal_1v5r/model.py` |
| `S1/` | `MM/configs/model/sparse_detection_temporal_1v5r/model.py` |
| `RT/` | `MM/configs/model/release_temporal/model.py` |
| `QD/` | `MM/configs/model/sparse_detection_temporal/definitions.py` (quantisation overrides) |
| `XT/` | `xtorch/src/xtorch/` |
| `TIM` | `XT/nn/heads/object_detection/track_id_manager.py` |
| `TTM` | `XT/training/temporal_training_module.py` |

## Consumer constants (read from code)

| Quantity | GT (offline) | 1v5r (online, QNN) | Evidence |
|---|---|---|---|
| Sensors in the head | TV + FC1 cameras, REF_LIDAR (radar only if enabled) | FC1 camera (1 view) + 5 radars (half-res BEV) | `GT/:240,294-300`; `R1/:339-367`; `S1/:366-395` |
| Embed dim `C` | 512 | 256 (default, not overridden) | `GT/:218-219`; `TC/:333` |
| Learned queries `Q` | 896 | 256 (default) | `GT/:222`; `TC/:329,413` |
| Radar dynamic queries `R` | 0 (radar head off) | 32 | `GT/:301`; `TC/:179,243`; `SD/sparse_detection_parameters.py:211-214`; `R1/:353`; `S1/:378` |
| Memory tokens `TR` | 256 | 192 | `GT/:221`; `R1/:359`; `S1/:387` |
| Tokens per frame at inference `N = R+Q+TR` | 1152 | 480 | (derivation) |
| `memory_num_frames` | 1 ("higher value breaks onnx") | 1 | `GT/:220`; `TC/:418` |
| Decoder layers | 4 | 4 | `GT/:223`; `TC/:425` |
| Tracker high / low / miss tolerance | 0.35 / 0.25 / 4 | 0.35 / 0.25 / 4 | `TC/:421-423` (class defaults 0.7/0.6, `SD/sparse_detection_parameters.py:218-220`) |
| `prioritise_tracks`, `reorder_topk` | False, False | False, False | `TC/:415,420` |
| Memory matching cost bias | -1.25 | -1.25 | `TC/:500` |
| Head `max_detections` (decoder top-k) | 256 | 256 | `TC/:454` |
| Task `max_num_detections` (saver) | 300 | 100 | `GT/:225`; `TC/:285` |
| DN groups / noise | 10 / centre only | 10 / centre only | `TC/:436-442` |
| Training sequence length | 10 frames | 10 frames (inherited, inference) | `GT/:337`; `RT/:983-999` |
| Train batch | 6 (H200: 10) | 16 (H200: 24) | `GT/:330`; `R1/:434` |
| TBPTT | update 1, backprop 1, automatic optimisation | same | `GT/:396-399`; `R1/:569-572` |
| Detection range | x -96..192, y -48..48, z -5..5 m (`GROUND_TRUTH_BEV_LAYOUT`) | same (`FAR_RANGE_EXTENDED_BEV_LAYOUT`) | `TC/:376-383`; `GT/:238`; `MM/configs/geometry.py:124-131` (GT), `:49-56` (1v5r) |
| Memory state precision on target | n/a (fp32 torch / ONNX) | 16-bit (positions/velocities float16, embeddings 16-bit fixed point) | `GT/:230` (overrides cleared); `QD/:46-92` |

Derived quantities used below (derivation): BEV area 288 m x 96 m = 27,648 m^2. Learned-query density: GT one per 30.9 m^2 (~5.6 m spacing), 1v5r one per 108 m^2 (~10.4 m spacing). With the +-10 m residual (`SD/fusion_head.py:1468`) a BEV point is reachable by ~13 GT learned queries but only ~3.7 1v5r learned queries (uniform-coverage assumption). Self-attention cost per layer (QK^T plus AV, 2·N^2·C MAC): GT inference 1.36 GMAC, 1v5r 0.118 GMAC; GT training with P = 2500 DN slots 13.7 GMAC.

## Index

| ID | Decision | GT verdict | 1v5r verdict |
|---|---|---|---|
| [DC-Q-01](#dc-q-01-learned-static-3d-reference-point-queries-with-zero-content) | Learned static 3D reference points, zero content | change | revisit |
| [DC-Q-02](#dc-q-02-query-positional-embedding-and-query-type-embeddings) | MLP positional embedding, additive type embeddings (none for memory) | revisit | revisit |
| [DC-Q-03](#dc-q-03-radar-dynamic-queries-far3d-like) | Radar dynamic queries (Far3D-like), 1v5r only | change (add a lidar analogue) | keep, fix dropout path |
| [DC-Q-04](#dc-q-04-temporal-memory-as-propagated-top-k-queries-streampetr-like) | Temporal memory = propagated top-k queries | keep as base, add offline stage | keep |
| [DC-Q-05](#dc-q-05-memory-size-and-score-based-selection) | Memory size, score top-k, no track priority | change (`prioritise_tracks`) | revisit (size vs decoder k) |
| [DC-Q-06](#dc-q-06-ego-motion-and-constant-velocity-propagation) | Ego-motion + constant-velocity propagation | revisit | keep, cheap upgrades |
| [DC-Q-07](#dc-q-07-memory-content-is-the-raw-last-layer-embedding-no-motion-or-time-conditioning) | Memory content = raw last-layer embedding, no motion/time conditioning | revisit | revisit (MLN is cheap) |
| [DC-Q-08](#dc-q-08-memory_num_frames--1-onnx-constraint) | `memory_num_frames = 1` | change | keep (measure 2) |
| [DC-Q-09](#dc-q-09-track-id-management-motr-style-thresholds-on-query-scores) | Threshold-based IDs on query scores | change (offline association) | keep, tune |
| [DC-Q-10](#dc-q-10-memory-cost-bias-in-matching-as-implicit-track-supervision) | -1.25 memory cost bias as implicit track supervision | change (ID-aware assignment) | revisit |
| [DC-Q-11](#dc-q-11-no-bptt-detached-temporal-state) | No BPTT, detached state | revisit | keep |
| [DC-Q-12](#dc-q-12-first-frame-handling) | First-frame handling (zero memory at ego origin) | change | change |
| [DC-Q-13](#dc-q-13-hybrid-self-attention-over-dn--r--q--tr-and-its-mask) | Hybrid self-attention over `[DN \| R \| Q \| TR]` and its mask | keep, extend | keep |

Ranked opportunities and candidate findings are at the end ([Summary](#summary-ranked-opportunities-and-candidate-findings)).

---

## DC-Q-01: Learned static 3D reference-point queries with zero content

**Code:** `SD/fusion_head.py:715-721` (`_query_embedder`, `_reference_points`), `:921-929` (broadcast, zero content, type embedding), `:1464-1468` (`PredictionHead`: `position = r + clip(Δ, ±10)`) · **Config:** `num_queries` (GT 896 / 1v5r 256 / task default 256, `TC/:329`)

### What is implemented
Each learned query `i` owns a free parameter `r_i ∈ R^3`, initialised `U[0,1]^3` in normalised detection-range coordinates (`SD/fusion_head.py:721`), never clamped or squashed (F-14). Every frame:

$$ q^{(0)}_i = \mathbf{0}\in\mathbb{R}^C,\qquad p_i = \mathrm{LN}\big(W_2\,\mathrm{ReLU6}(W_1 r_i + b_1) + b_2\big) + e_{\text{learned}},\qquad \bar r_i = r_i\odot(r_{\max}-r_{\min}) + r_{\min} $$

(`:922-929`, `:100`). The metric reference `r̄_i` is the fixed sampling anchor in all 4 layers (no iterative refinement, F-13) and the base of the predicted centre `c_i^{(l)} = r̄_i + clip(Δ_i^{(l)}, -10, 10)` (`:1468`). There is no image-, lidar- or radar-dependent query selection for these slots. Shapes: GT `[B, 896, 3]` → `[B, 896, 512]`; 1v5r `[B, 256, 3]` → `[B, 256, 256]`.

Because `r_i` and `p_i` do not depend on the input, the whole learned-query block is a per-model constant at inference (inference: the ONNX simplifier constant-folds such subgraphs, which the comment at `:749-751` about a zero-initialised parameter being "optimized away" corroborates).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** learned static 3D points, zero content | DETR3D (Wang et al., CoRL 2021); PETR (Liu et al., ECCV 2022); StreamPETR (Wang et al., ICCV 2023) | Input-independent, constant-foldable, static shapes, robust to any single-sensor dropout, no extra head | Recall bounded by point coverage and the ±10 m reach; points can drift/cluster (F-14, F-27); queries start "blind" (zero content), so layer 1 is spent localising |
| Two-stage / encoder top-k proposals | Two-stage Deformable DETR (Zhu et al., ICLR 2021); DINO mixed query selection (Zhang et al., ICLR 2023) | Queries start on objects; content from encoder features | Needs a dense proposal head; data-dependent selection; top-k under quantisation |
| BEV heatmap top-k (lidar) | TransFusion (Bai et al., CVPR 2022); CenterPoint as proposal source (Yin et al., CVPR 2021) | Lidar BEV already exists in GT; peaks within one cell of the object; content from BEV feature | Dense head + NMS cost; degrades under lidar dropout; heatmap top-k static size is fine for ONNX |
| Anchor / grid queries | Anchor DETR (Wang et al., AAAI 2022); DAB-DETR (Liu et al., ICLR 2022) | Guaranteed uniform coverage; interpretable | No adaptation to object distribution (road vs off-road) |
| Mixed: learned + data-dependent | Far3D (Jiang et al., AAAI 2024, 2D-detection-derived 3D queries + learned); DINO (positional from top-k, content learned) | Keeps the robustness of learned queries and the precision of proposals | Two query families to balance in matching; more tokens |

### Likely motivation (inference)
The design is inherited from the deployable release family (StreamPETR-style head, `SD/memory_manager.py:364-366` cites StreamPETR). For an online, quantised model, input-independent queries are attractive: they are constant tensors, avoid a dense proposal head and its NMS on HTP (the radar-head comment at `TC/:289-295` shows HTP cost of MaxPool/heatmap ops is a real concern), and they make sensor dropout harmless for query placement. GT then scaled `Q` from 256 to 896 to buy recall with compute rather than changing the mechanism (`GT/:222`, "higher head params require using the jumbo hungarian", `GT/:226-228`).

### Verdict
- **GT (offline):** **change.** GT has a dense lidar BEV at 0.5 m and no latency budget, so the strongest lever is data-dependent initialisation (ROADMAP P1-1): K lidar-heatmap peaks with BEV-feature content, while keeping a few hundred learned queries for lidar dropout and lidar-sparse far range. The static design also interacts badly with F-13 (no refinement) and F-14 (unconstrained points): coverage gaps cannot be corrected inside a frame.
- **1v5r (online):** **revisit.** Static queries are the right default for QNN, but 256 points at ~10.4 m spacing with ±10 m reach leave ~3.7 candidate queries per location; radar queries (DC-Q-03) are the only data-dependent rescue. Measure recall by distance before deciding; the cheap change is a fixed anchor grid prior (or clamp/sigmoid on `r_i`) rather than a new proposal head.

### Improvement options
1. **GT: lidar BEV heatmap queries + learned remainder** (P1-1). Hypothesis: recall +, mATE −, especially far/small; fewer learned queries needed. Cost: a heatmap head with focal loss, top-K gather; training-only matching cost unchanged in order. Risk: lidar dropout; keep ≥ 256 learned queries. Experiment: recall per 5 m bin and per class on `alliance_manual_labels`, ablate K ∈ {256, 512} with Q_learned ∈ {256, 640}.
2. **Both: bounded reference points** (`sigmoid` parametrisation or clamp of `r_i`, F-14). Hypothesis: removes out-of-range queries and weight-decay drift; neutral to positive. Cost: none at inference (constant-folded). Experiment: histogram of `r_i` before/after training; coverage map vs GT density.
3. **1v5r: anchor-grid initialisation** of `r_i` (uniform BEV grid with z at road height) instead of `U[0,1]^3`. Hypothesis: better coverage early in training, faster convergence. Cost: zero. Experiment: recall curve over epochs.
4. **GT: content initialisation from sampled features** (one cross-attention "pre-layer" whose output becomes content). Hypothesis: layer 1 no longer wasted. Cost: +1 layer compute. Lower priority than 1.

### How to observe it in the workbench
**Queries** tab: learned reference points in BEV and "learned point coverage vs GT density" (capture level `standard`, `q.slot_type/ref_point`). **Learned vs Tracked** tab: per-slot-type recall and score statistics. **FP / FN Investigation**: "query origin" card shows whether an FN had any learned query within ±10 m. Not observable: 1v5r runs (the capture adapter assumes N = 1152, `adapters/capture/README.md`), and the training-time trajectory of `r_i`.

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-01` and `SD/fusion_head.py:715-929`, design a TransFusion-style lidar BEV heatmap query initialiser for the GT model that keeps 256 learned queries; list every tensor shape change, the matching and DN implications, and an ablation plan."
- "From a workbench capture, compute for every FN the number of learned reference points within ±10 m per axis (`SD/fusion_head.py:1468`) and report the FN rate as a function of that count."

---

## DC-Q-02: Query positional embedding and query-type embeddings

**Code:** `SD/fusion_head.py:715-720` (`_query_embedder`), `:745-752` (type embeddings), `:929` (learned), `:939` (radar), `:974` (DN), `:1322-1323` (memory, no type embedding, no clamp), `:781-782` (radar clamp) · **Config:** `embed_dim` (GT 512 / 1v5r 256)

### What is implemented
One shared embedder for every query family:

$$ \phi(\hat r) = \mathrm{LN}\big(W_2\,\mathrm{ReLU6}(W_1 \hat r + b_1) + b_2\big),\quad W_1\in\mathbb{R}^{C\times3} $$

applied to the normalised position `r̂ ∈ [0,1]^3` (nominally). Additive type embeddings on the positional term only:

| Family | Positional term | Content | Clamp |
|---|---|---|---|
| Learned | `φ(r_i) + e_learned` (`e_learned` zero-init) | 0 | no |
| DN | `φ(ĉ) + e_learned` ("treated as learned", `:973-974`) | 0 | yes (`SD/denoising.py:295-296`) |
| Radar (1v5r) | `φ(clamp(r̂)) + e_radar` (`e_radar` = 1e-6·randn, `:752`) | 0 (ROI pooling off) | yes (`:782`) |
| Memory | `φ(r̂_pred)` (no type term) | previous last-layer embedding | **no** (`:1322`) |

The embedding encodes the 3-D centre only; size, yaw and velocity of a memory query are not in its positional term. The positional term is added to Q and K of self-attention (`SD/transformer.py:163-179`) and to the input of the sampling-offset predictor (`h + pos`, `04` §9).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** MLP on raw normalised xyz, additive type embedding, none for memory | Close to DETR3D/StreamPETR query-pos MLP (which, however, apply sinusoidal features first) | Cheap, QNN-friendly (2 linear + LN), shared across families | Low-frequency: an MLP on raw coordinates has spectral bias, so nearby points get near-identical embeddings (Tancik et al., NeurIPS 2020, "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains"); 1 normalised unit = 288 m in x |
| Sinusoidal (Fourier) features then MLP | PETR (ECCV 2022), StreamPETR (ICCV 2023), DAB-DETR (ICLR 2022) | Finer spatial discrimination; standard | sin/cos on device for memory queries (likely supported on HTP; verify); quantisation of high-frequency features |
| Full box/anchor encoding (centre, size, yaw, velocity) | Sparse4D v1-v3 (Lin et al., 2022-2023) anchor embedding | Memory queries carry their full state into attention; better duplicate suppression between overlapping but differently-sized objects | Learned queries have no size/yaw (would need learned anchors) |
| Explicit type embedding for every family (incl. memory), or per-family embedders | DINO separates content/positional; MOTR distinguishes track vs detect queries by construction | Self-attention can trivially condition on "am I a track?" | One more parameter per family; negligible |
| Embed tracker state (age, misses, score) into memory queries | MeMOTR (Gao and Wang, ICCV 2023) long-term memory with state; PF-Track (Pang et al., CVPR 2023) | Lets the network learn coasting/occlusion behaviour | Train/test mismatch if tracker state statistics differ (training sequences are 10 frames) |

### Likely motivation (inference)
The memory family has implicitly the "zero" type embedding; since memory content is non-zero after the first frame, the network can already distinguish it from zero-content learned queries via content, so adding `e_memory` probably seemed unnecessary. The radar embedding initialisation explicitly works around an export/quantisation artefact (`:749-752`), which shows type embeddings were added late and incrementally for the 1v5r radar path. The missing clamp for memory (vs the documented reason for the radar clamp, `:779-780`) looks like an omission rather than a choice.

### Verdict
- **GT (offline):** **revisit.** Sinusoidal features and box-aware embeddings for memory queries are cheap and standard; the missing memory type embedding (F-46) matters most on the first frame (DC-Q-12), where memory content is zero and the only difference from a learned slot is `e_learned`.
- **1v5r (online):** **revisit.** Cost is negligible; the unclamped memory input is a quantisation risk as well as an OOD risk (16-bit float range for `_query_embedder`, `QD/:68`). Adding a clamp and `e_memory` is QNN-trivial. Sinusoidal features need an on-target check.

### Improvement options
1. **Clamp memory positions before the embedder** (`:1322`, same as `:782`). Hypothesis: removes OOD embeddings for tracks leaving the range; neutral elsewhere. Cost: one Clip op. Risk: none. Experiment: count memory tokens outside `[0,1]^3` per frame; FP rate near range borders.
2. **Add `e_memory`** (zero-init) to memory positional terms (F-46). Hypothesis: small gain in duplicate suppression between learned and memory copies (D-2). Cost: one Add. Experiment: duplicate rate (pairs within 1 m, same class, both ≥ 0.3).
3. **Sinusoidal 3-D features (e.g. 64 frequencies/axis) before the MLP.** Hypothesis: better localisation and fewer near-duplicates. Cost: GT none; 1v5r one Sin/Cos per token (480 tokens). Experiment: mATE, duplicate rate; QNN op support and quantisation error.
4. **Box-aware memory embedding**: `φ_box([r̂, log size, sin/cos yaw, v])` for memory queries (Sparse4D-style). Hypothesis: better track-to-object binding, fewer ID switches. Cost: one more small MLP. Experiment: AssA/IDF1.

### How to observe it in the workbench
**Queries** tab (`standard`): reference points and slot type; out-of-range memory positions are visible as points outside the BEV canvas. **Self-attention** tab (`detailed`): whether memory queries attend to learned queries at the same location (duplicate suppression). Not observable: the positional vectors themselves (not captured; only `q.layer.embedding` at `full`, which is the content stream).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-02` and `SD/fusion_head.py:745-1323`, add a zero-initialised memory type embedding and a clamp on memory positions, keep ONNX export unchanged in shape, and write a unit test that checks the clamp and that learned/DN/radar paths are bit-identical."

---

## DC-Q-03: Radar dynamic queries (Far3D-like)

**Code:** `SD/head.py:184-185` (flags), `:241-307` (`_extract_radar_queries`), `:440-480` (radar head, dropout guard), `SD/fusion_head.py:754-845` (embedding, prepend), `:931-943` · **Config:** `use_radar_queries` (GT True but inert / 1v5r True), `num_radar_queries` 32, `radar_query_score_threshold` 0.01, `radar_query_roi_pooling` False (`SD/sparse_detection_parameters.py:211-214`); radar head `enabled_radar_head` (GT False `GT/:301` / 1v5r True via default `TC/:179`), NMS `min_l1_distance_meters=8.0` on a 2 m grid (`TC/:289-295,396-405`)

### What is implemented
**When active:** only if the auxiliary radar BEV head exists (`enabled_radar_head`), radar features are present, `use_radar_queries` is true, and radar is not dropped for the *whole* batch (`SD/head.py:446,451`; `SD/fusion_head.py:933`). GT: never (no radar head; default modalities have no radar). 1v5r: always at inference; in training unless the full batch drops radar (see candidate finding CF-1, which shows this practically never happens for B ≥ 2).

**What they are:** the radar head is decoded under `no_grad` in training (`SD/head.py:455-461`) and HeatmapNms keeps peaks ≥ 8 m apart; the top `K = 32` by objectness become proposals (`:283-285`). Proposals below 0.01 and padding go to the metric origin (`:287-303`). Embedding: `p = φ(clamp(r̂, 0, 1)) + e_radar`, content 0 (`SD/fusion_head.py:781-791,939`). They are prepended: layout `[DN | R | Q | TR]`; inference tokens 1v5r = 32 + 256 + 192 = 480. They are matched by Hungarian like learned queries (no special target) and can enter memory via the top-k like any token.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** radar heatmap top-K centres as positional-only queries | Far3D (Jiang et al., AAAI 2024) uses 2D detections + depth for 3D adaptive queries; radar analogue in RaCFormer (CVPR 2025, query-based radar-camera fusion) and RCTrans (AAAI 2025) (to our knowledge) | Data-dependent queries exactly where radar sees objects, incl. outside the single camera FOV; static K; no gradient path to the radar head through queries | Content zero (radar evidence must be re-sampled by cross-attention); radar false alarms (guard rails, bridges) become queries; K = 32 caps dense scenes; origin-padding creates identical queries at ego |
| ROI-pooled content (`radar_query_roi_pooling=True`) | Two-stage detectors; TransFusion content from BEV | Queries start with evidence | Needs bilinear sampling on device; already implemented but off |
| Radar-guided learned queries (shift learned points toward radar peaks) | — (inference) | No extra tokens | Data-dependent but harder to train |
| No radar queries (radar only via cross-attention) | 1v5r ablation baseline | Simpler | Far range and camera-blind regions rely on sparse learned queries (~10.4 m spacing) |
| Gradient through proposal positions / propose-and-refine with box size | Sparse4D-like anchors | Radar proposals with size/yaw priors | More complex, QNN cost |

### Likely motivation (inference)
1v5r has one camera with ±55.8° FOV (`R1/:372-375`) and a 288 m x 96 m range, so most of the BEV is radar-only ("radar-only" FOV metric, `R1/:374`). With only 256 learned queries, radar-derived queries place capacity where radar sees reflections. The extensive QNN overrides for the radar head and HeatmapNms (`QD/:106-128`) and the HTP-cost comment (`TC/:289-295`) show the cost was engineered for target. The `no_grad` decode keeps the aux head's own loss as its only training signal.

### Verdict
- **GT (offline):** **change (add the lidar analogue).** Radar queries are irrelevant (no radar), but the same mechanism with a lidar BEV heatmap is the DC-Q-01 improvement. Meanwhile the GT builds dead radar parameters (F-15).
- **1v5r (online):** **keep, fix the dropout path.** The mechanism suits the sensor set. However the batch-level guard does not protect dropped samples (CF-1), so training sees radar queries generated from zeroed radar features in ~10% of samples, a distribution never seen at inference. Measure K (32 vs 64) and ROI-pooled content.

### Improvement options
1. **Per-sample radar-query masking under dropout** (CF-1): for dropped samples, replace proposals by origin padding (or mask them in attention). Hypothesis: cleaner classification training; better camera-only behaviour under real radar outages. Cost: one `where`, training-only. Experiment: 1v5r F1 and FP rate with radar dropped at eval (`drop_radar_in_inference`).
2. **ROI-pooled content** (already implemented, `SD/head.py:305+`). Hypothesis: faster convergence and better far-range recall. Cost: K bilinear samples + one linear on HTP. Experiment: recall in "radar-only" FOV bins.
3. **K = 64 and threshold sweep** (0.01 → 0.05). Hypothesis: recall in dense scenes vs FP from clutter. Cost: +32 tokens (~14% more self-attention). Experiment: recall/FP vs K.
4. **Distinct handling of padded radar queries** (masking instead of origin placement). Hypothesis: removes identical-token stacks at ego (like DC-Q-12). Cost: attention mask on target (not free); alternatively place padding at the range corner.

### How to observe it in the workbench
Not observable yet: the workbench captures the GT layout (N = 1152, no radar slots). For GT, the dead radar parameters are visible only in checkpoint inspection. A 1v5r capture would need a slot-type extension (`R` block at `[0, 32)`).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-03`, `SD/head.py:440-480` and `SD/head.py:927-945`, write a fix so that radar queries for samples whose radar is dropped are replaced by padding, keep shapes static for ONNX, and add a unit test with a batch where only one sample is dropped."

---

## DC-Q-04: Temporal memory as propagated top-k queries (StreamPETR-like)

**Code:** `SD/memory_manager.py:361-496` (`MemoryManager`, cites StreamPETR at `:364-366`), `SD/fusion_head.py:1086-1125` (update), `:1243-1362` (`_temporal_alignment`) · **Config:** `temporal_mode=True`, `memory_num_tokens` (GT 256 / 1v5r 192), `memory_num_frames` 1

### What is implemented
Object-centric recurrence: after the last layer of frame t-1, `TR` tokens are selected and stored with their predicted centre and velocity; at frame t they re-enter as queries with content = stored embedding and position = propagated centre (DC-Q-06):

$$ \mathcal{M}_t = \operatorname{TopK}_{TR}\big(\{(h^{(L)}_j, c^{(L)}_j, v^{(L)}_j, \mathrm{id}_j, m_j)\}_{j=1}^{N}\ \text{by}\ s_j\big),\quad s_j=\sigma(\max_k z^{(L)}_{jk}) $$

(`SD/memory_manager.py:462-478`). The state is six tensors (`SD/memory_manager.py:63-110`): GT `[B,256,512]` embeddings, 1v5r `[B,192,256]`. It is an explicit graph input/output on ONNX/QNN (`SD/memory_manager.py:90-141`). No dense BEV history is kept by this head (`enable_bev_temporal_aggregation=False` in the SD config, `MM/configs/model/sparse_detection_temporal/model.py:212`).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** propagated top-k object queries, 1 frame | StreamPETR (Wang et al., ICCV 2023); Sparse4D v2/v3 instance bank (Lin et al., 2023) | O(TR·C) state; constant cost per frame; tracking falls out of query persistence; QNN-friendly | Only what survived top-k is remembered; no evidence from before t-1 except through the recurrent embedding; no future |
| Dense BEV temporal fusion | BEVFormer (Li et al., ECCV 2022); BEVDet4D (Huang and Huang, 2022); SOLOFusion "Time Will Tell" (Park et al., ICLR 2023) | Captures context incl. undetected objects; well studied | Large state (BEV grid), warping cost; sparse head has no BEV |
| Long memory bank (queue of N frames as K/V) | StreamPETR queue; QTNet (Hou et al., NeurIPS 2023) | Longer context for occlusion | Memory and attention grow with N; here blocked by ONNX (DC-Q-08) |
| Per-track latent with gated update | MeMOTR (ICCV 2023); PF-Track (CVPR 2023) | Identity-stable long-term memory; explicit occlusion state | ID-indexed storage, variable track count; harder to export |
| Offline bidirectional / track-level refinement | Offboard 3D detection (Qi et al., CVPR 2021); DetZero (Ma et al., ICCV 2023); CTRL (Fan et al., ICCV 2023); MoDAR (Li et al., CVPR 2023) | Uses past and future; large gains in auto-labelling | Offline only; second stage |

### Likely motivation (inference)
StreamPETR showed object-centric propagation gives most of the temporal gain at near-zero cost, which fits a deployable QNN model; the state is small enough to round-trip through the runtime each frame. GT inherited the mechanism unchanged.

### Verdict
- **GT (offline):** **keep as the base, add an offline stage.** The online recurrence is a good first pass, but GT can see the future: a track-level second stage (P1-4A) or a backward pass (P1-4B) is a larger lever than any change to the recurrent memory itself.
- **1v5r (online):** **keep.** It is the right family for QNN. Improvements belong to selection (DC-Q-05), propagation (DC-Q-06/07) and supervision (DC-Q-10).

### Improvement options
1. **GT: offline track refinement on captured outputs** (P1-4A; RTS smoothing of centre/yaw, per-track size consensus). Hypothesis: size consistency and yaw stability up, ID switches down. Cost: post-processing only, can be built in the workspace. Experiment: per-track size std, yaw flips, label-acceptance rate.
2. **GT: forward + time-reversed inference with track fusion** (P1-4B). Hypothesis: recall of objects that appear from occlusion (backward pass sees them first). Cost: 2x inference; requires reversing ego poses and dt (dt positive by contract, `SD/fusion_head.py:1544`). Experiment: recall at track starts.
3. **1v5r: none structural**; see DC-Q-05..07.

### How to observe it in the workbench
**Tracking** tab (births/deaths/evictions, per-track history) and **Learned vs Tracked** tab (slots `[896,1152)` at `standard`). Memory embeddings require `full` (`q.layer.embedding`). Propagated positions before/after motion compensation are emitted by TRACE (`SD/fusion_head.py:1309-1319`, tag `tracking`) and captured with `--attention trace` (`+no_tags,tracking,attention`).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-04` and a workbench capture, implement an offline per-track RTS smoother (constant-velocity in x/y, constant size) in `experiments/`, and report size-std and yaw-flip reductions on `alliance_manual_labels`."

---

## DC-Q-05: Memory size and score-based selection

**Code:** `SD/memory_manager.py:462-478` (top-k), `:260-337` (`reorder_topk_indices_keep_slots`), `SD/fusion_head.py:1222-1230` (`prioritise_tracks` boost), `:126-178` (decoder top-k, keep-slot) · **Config:** `memory_num_tokens` (GT 256 / 1v5r 192 / default 64 `TC/:419`), `prioritise_tracks` False (`TC/:415`), `reorder_topk` False (`TC/:420`), head `max_detections` 256 (`TC/:454`)

### What is implemented
Selection is purely by last-layer confidence over all `N` tokens (learned, radar, memory mixed): `idx = topk(s, TR)` (`SD/memory_manager.py:463`), sorted, so memory slot j holds the j-th best token (slot order not stable). Track status plays no role, so an active track whose score falls below the TR-th best score is evicted with its ID (F-32). With `prioritise_tracks=True`:

$$ \tilde s_j = s_j + \mathbb{1}[\mathrm{id}_j\neq-1 \wedge j\in\text{memory block}]\cdot\max(s) $$

then `topk(s̃, TR, sorted=False)` (`SD/fusion_head.py:1226-1230`). `reorder_topk` keeps old memory tokens in their previous slot index (visualisation aid; only applied when the memory manager computes the top-k itself, `SD/memory_manager.py:462-469`).

Consumer-specific consequence: GT decodes 256 and stores 256, and the ranking is identical, so **decoded set = memory set** (`04` §5). **1v5r decodes 256 but stores only 192**, so up to 64 decoded boxes per frame are never propagated (CF-2).

Occupancy (inference): GT scenes rarely exceed ~100 objects in 288 m x 96 m, so 256 slots mostly hold objects plus background tokens; eviction of real tracks happens mainly in dense scenes or when many duplicates/ghosts score high. 1v5r with 192 slots has less headroom.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** global score top-k, no track priority | StreamPETR top-k propagation (ICCV 2023) | Simple, static shape, ONNX/QNN TopK | Implicit death by eviction (F-32); background tokens fill memory; slot order unstable |
| Track-prioritised top-k (`prioritise_tracks=True`, exists) | MOTR keeps all active track queries (ECCV 2022) | Death only via the miss counter; short occlusions survive | Stale tracks occupy slots; train/test mismatch if enabled only at inference |
| Threshold-based keep + fill | Sparse4D v3 (keeps instances above a confidence threshold, 2023) | Memory holds objects, not background | Variable count needs padding/masking for static shapes |
| Larger memory | — | Fewer evictions | Self-attention cost ∝ N^2 (1v5r: 192 → 256 is +31% tokens in that block) |
| Diversity-aware selection (NMS-like before top-k) | — (inference) | Removes duplicate tracks from memory | Extra op; hard to quantise |

### Likely motivation (inference)
Top-k by score is the StreamPETR recipe and maps to a single QNN TopK (16-bit override on `_memory_manager/TopK_output_0`, `QD/:84`). `prioritise_tracks` and `reorder_topk` exist and are documented ("useful for visu", `TC/:420`), so they were tried; leaving them off keeps training and inference identical and avoids stale-track FPs (inference). 192 for 1v5r is likely a latency compromise (480 vs 544 tokens).

### Verdict
- **GT (offline):** **change.** Enable `prioritise_tracks` (P0-5) first at inference (config only), then train with it so the network learns to suppress stale tracks itself. GT has no latency budget, so `TR` can also grow (e.g. 384).
- **1v5r (online):** **revisit.** The 256/192 mismatch (CF-2) should be resolved one way or the other: decode at most `TR` tracked-plus-new boxes, or raise `TR` to 256 if latency allows. `prioritise_tracks` is QNN-cheap (one Add and Mul) and should be evaluated with QNN-matched training.

### Improvement options
1. **`prioritise_tracks=True`, inference-only, GT** (P0-5). Hypothesis: fewer fragmentations/ID switches; possible FP increase from coasting ghosts. Cost: zero. Experiment: terminations split into explicit death vs eviction; HOTA/AssA/IDF1; FP within 5 frames after object disappearance.
2. **Train with `prioritise_tracks=True`** (both). Hypothesis: consistent train/test memory distribution; the memory bias then supervises persistent tracks. Cost: retrain. Note that with the flag on, the decoded set is no longer the memory set (coasting tracks may be stored but not output), and `reorder_topk` is bypassed (selection indices provided, `SD/memory_manager.py:462`).
3. **1v5r: align `TR` and decoder k** (CF-2). Either `max_detections = TR = 192` (saves decode work) or `TR = 256`. Hypothesis: no one-frame IDs; tracking metrics consistent. Experiment: count decoded boxes with `track_id ≠ -1` that are absent from the next frame's memory.
4. **GT: `TR` sweep (256, 384, 512).** Hypothesis: evictions → 0 in dense scenes. Cost: self-attention N^2. Experiment: eviction count vs `TR`.

### How to observe it in the workbench
**Tracking** tab: births/deaths/**evictions** (eviction = active ID absent next frame with `num_misses ≤ 4`); `minimal` level captures `memory_selected_slots`, recomputed and verified (`adapters/capture/README.md`). **Learned vs Tracked**: fraction of memory slots holding background (score < 0.1). Not observable: 1v5r's decoded-but-not-stored boxes (no 1v5r capture).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-05` and two workbench captures (prioritise_tracks off/on), compute track terminations split into explicit death (`num_misses > 4`) and eviction, plus FP rate in the 5 frames after GT disappearance, per distance bin."

---

## DC-Q-06: Ego-motion and constant-velocity propagation

**Code:** `SD/fusion_head.py:1525-1588` (`TemporalPrediction`), `:1314` · **Config:** none (fixed); uses `rel_odometry.relative_ego_poses` `[B,4,4]` and `relative_ego_pose_timestamps_s` `[B,1]`

### What is implemented
With `T = [R | t]` (last → current ego frame), stored centre `p`, stored over-ground velocity `v = (v_x, v_y)` (ego axes of t-1), and `Δt > 0`:

$$ p_{\text{ego}} = R\,p + t\ (\text{or } 0 \text{ if } p=\mathbf 0),\qquad v' = R_{[:,0:2]}\,v\in\mathbb R^3,\qquad p_{\text{pred}} = p_{\text{ego}} + v'\,\Delta t $$

(`:1561-1563,1581-1587`). Acceleration and yaw rate are predicted every layer (`:1472-1474`) but unused here. The rotated velocity is not stored (memory keeps the new prediction, `SD/memory_manager.py:476,489`). The z component also moves by `(R_{20}v_x + R_{21}v_y)Δt` (F-47). No uncertainty is propagated; the reference point is a single point estimate. On target all of `_temp_prediction` runs in 16-bit float (`QD/:52,98`).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** ego-motion + constant velocity (CV) | StreamPETR (ICCV 2023); Sparse4D v2 (2023); CenterPoint velocity back-projection (CVPR 2021) | Trivial on device; uses network-predicted velocity | CV error grows as ½aΔt^2 and with turning; velocity of a just-born track is poorly estimated |
| Constant acceleration / CTRV using predicted `a`, yaw rate | Classical MOT models (e.g. CTRV in Kalman tracking) | Uses heads that already exist | Noisy second-order estimates may amplify error; needs clipping |
| Learned motion (residual MLP on token + ego pose) | StreamPETR MLN conditions content, not position; QTNet explicit motion (NeurIPS 2023) | Can learn class-specific dynamics | Training signal only one frame deep (no BPTT, DC-Q-11) |
| Uncertainty-aware propagation (Kalman covariance, multiple hypotheses) | AB3DMOT (Weng et al., IROS 2020); Chiu et al. 2020 probabilistic 3D MOT | Gating and coasting become principled | Covariance state per token; more QNN ops |
| No propagation (ego only) | — | Simplest | Fast objects drift out of the ±10 m reach |

### Likely motivation (inference)
CV with the network's own velocity is the StreamPETR/Sparse4D convention and costs a handful of 16-bit ops. The `== 0.0` check is explicitly an ONNX workaround (`:1585`). Δt at 10-20 Hz is small (0.05-0.1 s), so CV error is centimetres for most objects; the ±10 m residual absorbs the rest.

### Verdict
- **GT (offline):** **revisit.** At inference frame rate CV is adequate; the real offline gain is bidirectional smoothing (DC-Q-04). However propagated positions also drive self-attention duplicate suppression, so for long coasting (occlusion, up to 5 low frames) a better motion model helps. Low priority vs DC-Q-05/10.
- **1v5r (online):** **keep, with cheap upgrades.** CV is right for QNN; using the existing acceleration head (clipped) and fixing the z leak (F-47) are near-free.

### Improvement options
1. **Use only `R_{[0:2,0:2]}` for velocity and keep z from ego transform** (F-47). Hypothesis: removes small z drift. Cost: zero. Experiment: z error of memory queries over track age.
2. **Clipped constant acceleration**: `p += ½ clip(a) Δt^2`. Hypothesis: lower propagation error for accelerating/braking vehicles. Cost: 3 ops. Experiment: distance between propagated memory centre and the matched GT at t, by speed bin.
3. **Coasting-aware propagation**: scale Δt by `(1 + num_misses)` is not needed (state is re-predicted every frame), but propagate with the *stored* velocity when the token's score is low (prediction from a token without evidence may be degenerate) (inference). Experiment: per-track position error during low-score runs.
4. **GT: Kalman smoother in the offline stage** (DC-Q-04 option 1) rather than inside the network.

### How to observe it in the workbench
TRACE pair `memory_ref_points3d_before/after_motion_compensation` (`SD/fusion_head.py:1309-1319`) via `--attention trace`; **Tracking** tab per-track history shows centre trajectories. Not captured by hooks: stored velocities (state dump `save_temporal_data`, `MM/modules/training.py:667-691`, could be loaded instead).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-06` and `SD/fusion_head.py:1525-1588`, implement an optional clipped constant-acceleration term and the 2x2 velocity rotation, gated by a new FusionHeadParams flag defaulting to current behaviour, with a unit test for zero-motion invariance and ONNX exportability."

---

## DC-Q-07: Memory content is the raw last-layer embedding (no motion or time conditioning)

**Code:** `SD/fusion_head.py:1089,1114` (stored embedding = last layer output after LN3), `:1324` (reused as content), `SD/memory_manager.py:474,490` · **Config:** none

### What is implemented
`q^{(0)}_{\text{mem}, t} = h^{(L)}_{t-1}` unchanged: no transformation by ego pose, Δt, velocity or track age. Only the positional term is updated (DC-Q-06). The embedding was produced in the ego frame of t-1, so any orientation information encoded in it (e.g. yaw relative to ego) is stale by the ego rotation (inference).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** raw embedding | Simplest recurrent query propagation | Zero cost | Content does not know Δt or ego motion; yaw/velocity features become stale under ego rotation |
| Motion-aware LayerNorm (MLN): affine params from `[R, t, v, Δt]` | StreamPETR (ICCV 2023) | Cheap (a few linear layers per token); reported gain in StreamPETR's ablations | Extra params; must be quantised |
| Gated/recurrent update (GRU-like) between old and new content | MeMOTR (ICCV 2023); MOTR's query interaction module (ECCV 2022) | Long-term stable identity features | More compute; needs multi-frame gradients to learn the gate (DC-Q-11) |
| Re-encode state into content (box → MLP) | Sparse4D anchor re-encoding (2023) | Content consistent with explicit box | Loses latent evidence |

### Likely motivation (inference)
Kept minimal for export. With Δt nearly constant at a fixed frame rate, conditioning on Δt brings little; ego rotation between frames is small at highway speed. Robustness to dropped frames (Δt doubling) would be the main argument for MLN.

### Verdict
- **GT (offline):** **revisit.** MLN is cheap and addresses yaw staleness; GT also evaluates on whole recordings where frame gaps may occur.
- **1v5r (online):** **revisit.** MLN is a few `Linear` ops on 192 tokens; on target, frame drops and jitter in Δt are realistic. Test with QNN quantisation.

### Improvement options
1. **MLN on memory content** (StreamPETR). Hypothesis: better velocity/yaw for tracked objects, robustness to Δt jitter. Cost: ~2·C·(feature dim) params, negligible latency. Experiment: mAVE/mAOE of tracked vs new detections; robustness test with every 2nd frame dropped.
2. **Embed track age / miss count** (also DC-Q-02 option). Hypothesis: better coasting decisions. Experiment: FP after disappearance.

### How to observe it in the workbench
Content stream at `full` (`q.layer.embedding`); comparing a memory slot's input content with its source token's last-layer output in the previous frame is possible offline. Not observable: effect of ego rotation on yaw prediction of tracked objects is only visible statistically (Compare tab, mAOE of tracked vs learned slots).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-07` and StreamPETR's motion-aware layer norm idea, add an MLN block applied to memory content in `SD/fusion_head.py:_temporal_alignment`, conditioned on the 3x4 relative pose, rotated velocity and Δt; show the QNN quantisation overrides it needs."

---

## DC-Q-08: `memory_num_frames = 1` (ONNX constraint)

**Code:** `SD/fusion_head.py:1334-1339` (no extra K/V with one frame), `SD/memory_manager.py:480-487` (queue path), `SD/transformer.py:152-159` (temp K/V concat), `SD/fusion_head.py:741-742` (`num_temporal_kv` passed to the DN mask builder) · **Config:** `memory_num_frames` (GT 1, "NOTE: setting to a higher value breaks onnx", `GT/:220`; 1v5r 1, `TC/:418`)

### What is implemented
Only the previous frame's top-TR tokens exist. With `F > 1` the code would store `F·TR` tokens, use the newest `TR` as queries and the older `(F-1)·TR` as extra keys/values of self-attention (StreamPETR's memory queue). The ONNX breakage is asserted but not explained (inference candidates: `track_indices`/`num_misses` are sized `[B, TR]` while embeddings are `[B, F·TR]`, `SD/memory_manager.py:407-411`, and slicing with `:-num_tokens` produces data-dependent-looking shapes in tracing; not verified).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** 1 frame | StreamPETR with queue length 1 is its "w/o long memory" ablation | Minimal state | Context of older frames only through the recurrent embedding |
| F frames as K/V (queue) | StreamPETR default; QTNet (NeurIPS 2023) | Longer occlusion memory; more evidence | +((F-1)·TR) keys; export issue |
| Long-term per-track memory | MeMOTR (ICCV 2023) | Long occlusions | ID-indexed storage |
| Offline: full-sequence attention / bidirectional | DetZero (ICCV 2023), CTRL (ICCV 2023) | Uses all frames | Offline only |

### Likely motivation (inference)
The GT config copied the release head params including the ONNX constraint; GT also exports ONNX for evaluation (`GT/:435-442`) although "ONNX conversion is disabled" in its docstring (F-08), so the constraint was kept to preserve that path.

### Verdict
- **GT (offline):** **change.** An offline labeller need not be ONNX-bound; either fix the export or evaluate GT with torch. Better still, put longer context into an offline second stage (DC-Q-04), which is cheaper to iterate than re-training with F > 1. Note that training sequences are 10 frames (`GT/:337`), so F much larger than ~4 has few training examples (inference).
- **1v5r (online):** **keep, but measure F = 2.** Each extra frame adds 192 keys (480 → 672 keys, +40% self-attention K/V); only worthwhile if occlusion recovery improves. Needs the ONNX issue understood first.

### Improvement options
1. **Diagnose the ONNX failure** with a minimal export of `MemoryManager` + `_temporal_alignment` at F = 2 (workspace experiment, no reference change). Hypothesis: a shape issue in state tensors that is fixable. Cost: small.
2. **GT torch-only F ∈ {2, 4}.** Hypothesis: fewer fragmentations after short occlusions. Cost: retrain; self-attention keys 1152 + (F-1)·256. Experiment: AssA, track recovery after 1-4 frame occlusions.

### How to observe it in the workbench
Not observable (single-frame state). The **Tracking** tab's "ID changes after occlusion" view is the metric that would justify F > 1.

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-08`, `SD/memory_manager.py:404-496` and `SD/fusion_head.py:1243-1362`, reason about why `memory_num_frames=2` might fail ONNX export (state shapes, slicing, dynamic dims) and write a minimal export script for the workspace `experiments/` folder that would confirm it, without touching the reference project."

---

## DC-Q-09: Track ID management (MOTR-style thresholds on query scores)

**Code:** `TIM:21-101` (`TrackIdManager`), `SD/fusion_head.py:694-699` (construction, `in_place=False`), `:1175-1241` (`_update_tracking_state`), `:847-867` (16-bit score) · **Config:** high 0.35, low 0.25, miss tolerance 4 (`TC/:421-423`) for both consumers

### What is implemented
Identity is a property of the *token*, not of an association step. Per slot, with `s` = 16-bit `σ(max_k z_k)` of the last layer (`SD/fusion_head.py:859-867`):

$$ m \leftarrow \begin{cases}0 & s\ge 0.35\\ m+1 & \mathrm{id}\neq-1 \wedge s<0.25\\ m & \text{otherwise}\end{cases},\quad \mathrm{id}\leftarrow\begin{cases}\mathrm{max\_id}+\text{rank} & \mathrm{id}=-1\wedge s\ge0.35\\ -1 & m>4\\ \mathrm{id}&\text{otherwise}\end{cases} $$

(`TIM:76-100`). Learned (and radar) slots always start inactive (`SD/fusion_head.py:1205-1213`); a re-detection by a learned query always gets a new ID. There is no spatial gating, no association between a dying track and a newborn at the same place, no ID resurrection, and no duplicate check (D-2 in `07`). Death paths: 5 consecutive low frames, or eviction (DC-Q-05). The per-batch Python loop (`TIM:86-94`) is unrolled at export with static batch. `@torch.no_grad` (`TIM:59`); it also runs in training but only affects `max_track_id` (hence `is_first_frame`, DC-Q-12).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** token-bound IDs, birth/miss thresholds with hysteresis | MOTR inference (ECCV 2022); Sparse4D v3 assigns IDs to instances above a threshold without tracking-specific training (2023) | Zero association cost, fully on-device, static shapes; tracking "for free" from the detector | No re-identification; duplicates become two tracks; ID switches when a token drifts to a neighbour; thresholds tied to classifier calibration |
| Tracking-by-detection: Kalman + Hungarian on IoU/centre distance | AB3DMOT (IROS 2020); SimpleTrack (Pang et al., ECCV Workshops 2022); Immortal Tracker (Wang et al., 2021) | Mature, debuggable, re-identification via coasting tracks; independent of query internals | Extra stage; thresholds and gating to tune; ignores learned token identity |
| CenterPoint greedy with predicted velocity | CenterPoint (CVPR 2021) | Very cheap; uses the velocity head | Greedy errors in dense scenes |
| Two-threshold association (high-first, then low) | ByteTrack (Zhang et al., ECCV 2022) | Recovers low-score occluded objects | Needs association stage |
| ID-supervised track queries | MOTR TALA (ECCV 2022); MUTR3D (Zhang et al., CVPR Workshops 2022); PF-Track (CVPR 2023); MOTRv2 (Zhang et al., CVPR 2023) | Network directly optimises identity persistence | Needs GT track IDs, longer clips and usually BPTT; known detection-tracking conflict (MOTRv2 motivation) |

### Likely motivation (inference)
For an online QNN model, token-bound IDs remove the association stage from the target entirely; the 16-bit overrides on ReduceMax/Sigmoid (`QD/:82-83`; also the decorators at `SD/fusion_head.py:859-865`) exist precisely so that threshold comparisons at 0.25/0.35 are stable after quantisation. The low thresholds (vs class defaults 0.7/0.6) reflect the classifier's low score scale under focal loss (inference).

### Verdict
- **GT (offline):** **change.** Offline labels should come from an association stage that can bridge occlusions and merge duplicates, using the network's tokens/IDs as strong cues (e.g. Kalman + Hungarian over the 256 outputs, with "same token ID" as a prior), followed by track-level refinement (DC-Q-04). The current IDs are a useful first pass but not the final GT identity.
- **1v5r (online):** **keep, tune.** It is the cheapest viable design on target. Tune thresholds against tracking metrics with QNN scores, and add a minimal duplicate guard (newborn within d metres of an active track of the same class stays inactive) if D-2 is frequent; that guard is a masked pairwise-distance op, feasible on 480 tokens (inference).

### Improvement options
1. **GT: offline association on top of token IDs** (Kalman/RTS + Hungarian with token-ID prior; ImmortalTracker-style long coasting). Hypothesis: IDF1/AssA up, fragmentation down. Cost: post-processing. Experiment: HOTA family on manual labels; compare token IDs vs re-associated IDs.
2. **Both: threshold sweep** (birth 0.3-0.5, low 0.2-0.3, tolerance 2-8) on captured scores (no retraining, can replay the rule offline from captured per-slot scores). Hypothesis: better FP/fragmentation trade-off. Experiment: grid search on HOTA.
3. **1v5r: spatial duplicate guard at birth.** Hypothesis: fewer duplicate tracks (D-2). Cost: N_new x TR distances. Experiment: duplicate-track rate.
4. **Both: ID handover** — when a track dies by eviction and a newborn appears within gating distance in the same frame, inherit the ID. Hypothesis: fewer ID switches from F-32. Cost: small.

### How to observe it in the workbench
**Tracking** tab (timeline, births/deaths/evictions, ID switches) at `minimal`/`standard` (`q.track_id`, `num_misses`, `max_track_id`). The rule is deterministic, so threshold sweeps can be replayed offline from captured per-slot scores — but only if the score of *every* slot (not only top-256) is captured (`standard` has `q.layer.score` for all 1152 slots).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-09`, `TIM:76-100` and `standard`-level captures, write a replay of TrackIdManager + top-k memory selection in numpy that reproduces captured IDs exactly, then sweep birth/low thresholds and miss tolerance and report HOTA/IDF1."

---

## DC-Q-10: Memory cost bias in matching as implicit track supervision

**Code:** `SD/fusion_head_loss.py:366-388` (`_build_memory_query_cost_bias`), `:443` (applied to all layers), `SD/head.py:605` (`is_first_frame` captured before forward), `SD/memory_manager.py:158-165` · **Config:** `memory_query_cost_bias=-1.25` (`TC/:500`), both consumers

### What is implemented
Hungarian cost per prediction i, GT j (full form in `04` §7.1):

$$ C_{ij} = 2\,[\mathrm{FC}^+_{ij}-\mathrm{FC}^-_{ij}] + \textstyle\sum_k w_k|b_{ik}-g_{jk}| + \beta_i,\qquad \beta_i = -1.25\cdot\mathbb 1[i \in \text{last } TR \text{ slots}]\cdot\mathbb 1[\neg\,\text{first frame}] $$

With `w_x = w_y = 0.5`, the bias equals 2.5 m of xy error (derivation). It applies to every memory slot, active track or background token (F-29), and in every decoder layer. A memory query competing with a learned query for the same GT wins unless it is ≥ 2.5 m (xy-equivalent) worse; the loser becomes a negative and is pushed to background. This trains "the track owns its object, new queries stay silent", which is the only mechanism against duplicate tracks. There is no identity constraint: a memory query may be matched to a *different* GT than its track had last frame.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** additive bias on memory slots, no ID | (to our knowledge) a soft variant of MOTR's tracklet-aware assignment; StreamPETR and Sparse4D v3 use plain joint Hungarian | No GT track IDs needed; works with noisy auto labels; one-line | Does not enforce identity; bias also favours background memory tokens; first-frame rule is "no track born yet" |
| Tracklet-aware label assignment (TALA): track query → its previous GT; Hungarian only for the rest | MOTR (ECCV 2022); MUTR3D (CVPR Workshops 2022) | Directly supervises identity persistence | Needs consistent GT IDs; with detached state (DC-Q-11) the benefit is only one frame deep |
| Bias only on active tracks | — | Removes F-29 semantics issue | Needs track status in the loss (available in state) |
| Distance-gated bias (bias only if memory pred is within d of GT) | — (inference) | Avoids rewarding drifting tokens | One more hyper-parameter |
| Separate track-query loss terms (e.g. consistency of box across frames) | PF-Track (CVPR 2023) | Smooth trajectories | Multi-frame loss |

### Likely motivation (inference)
Auto labels (95% of GT data, ROADMAP P1-5) have unreliable cross-frame IDs, so a soft, ID-free preference was a pragmatic way to stop learned queries from re-detecting tracked objects. The value 1.25 matches the box-cost scale (comment `TC/:500`).

### Verdict
- **GT (offline):** **change.** Use ID-aware assignment where GT IDs exist (`per_sequence_track_id`, ROADMAP P1-5), at least for the manual-label subset, and restrict the bias to active tracks. Combine with a distance gate so that drift is not rewarded.
- **1v5r (online):** **revisit.** Same arguments; training labels are similar. A cheap first step is limiting the bias to active-track slots (training-only change, no inference cost).

### Improvement options
1. **Bias only on active memory slots** (`track_indices ≠ -1` from the input state). Hypothesis: background memory tokens no longer get an advantage; cleaner negatives. Cost: training-only. Experiment: duplicate rate, FP from memory slots.
2. **TALA where IDs are reliable** (manual labels) and bias elsewhere. Hypothesis: AssA/IDF1 up; fewer ID switches by drift. Cost: needs GT IDs threaded to the loss; medium. Experiment: ID switches per 100 tracks.
3. **Bias sweep** {0, -0.5, -1.25, -2.5}. Hypothesis: trade-off between duplicate suppression and stale-track persistence. Experiment: duplicate rate vs FP after disappearance.

### How to observe it in the workbench
Training-time only; not observable in inference captures. Indirect: **Learned vs Tracked** tab (do learned queries stay low on tracked objects?), **FP / FN Investigation** for duplicates (learned + memory copy).

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-10` and `SD/fusion_head_loss.py:366-483`, propose a change that applies `memory_query_cost_bias` only to memory slots whose input track id is active and only when the predicted centre is within 4 m of the GT, including how to pass the track ids into the loss and a unit test on a 3-query toy cost matrix."

---

## DC-Q-11: No BPTT, detached temporal state

**Code:** `SD/memory_manager.py:489-496` (all six fields `.detach()`), `TTM:166-200` (TBPTT logic), `TTM:84-93` (automatic optimisation requires 1/1) · **Config:** `update_every_n_steps=1`, `backprop_for_n_states=1`, `automatic_optimization=True` (`GT/:396-399`; `R1/:569-572`)

### What is implemented
Every training step processes one frame of B parallel sequences, computes the loss, steps the optimiser, and carries the detached state into the next step. Gradients never cross frames: the loss at t cannot change how the network wrote the memory at t-1. The network learns to *read* memory (memory content enters layer 1 at t) but learns to *write* it only indirectly through weight sharing (the same layers produce the embedding that is stored). The TBPTT machinery in `TTM` cannot change this because the memory manager detaches anyway (F-28).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** streaming training, detached state | StreamPETR (ICCV 2023) streaming video training (to our knowledge memory is detached); Sparse4D v2 recurrent training | Memory cost of one frame; long effective horizons over a sequence; same graph as inference | No gradient for "what to write"; memory embedding statistics are a by-product |
| Clip training with BPTT (3-5 frames) | MOTR (ECCV 2022); MUTR3D; PF-Track | Learns to write useful memory, enables ID supervision across frames | K-fold activation memory; slower; GT at C=512 and 1152+P tokens is already large |
| Truncated BPTT k=2 | `TTM` supports it if the memory manager stops detaching | Moderate cost | Requires code change in `MemoryManager`; manual optimisation path |
| Auxiliary consistency losses (no BPTT) | e.g. temporal box consistency (PF-Track style) | Cheap | Weaker signal |

### Likely motivation (inference)
Memory and throughput: GT trains with batch 6 at C=512; activation checkpointing is always on (F-40), signalling memory pressure. Streaming training also mirrors deployment exactly.

### Verdict
- **GT (offline):** **revisit.** With no deployment constraint, k=2 BPTT is affordable on H200 (batch can drop); it is the prerequisite for ID-supervised assignment (DC-Q-10) to have more than a one-frame effect. Expect modest gains; do it after DC-Q-05/10.
- **1v5r (online):** **keep.** Batch 16 x QAT training cost is high; gains are uncertain.

### Improvement options
1. **GT: k=2 TBPTT** (remove the unconditional detach, let `TTM` detach every 2 steps; manual optimisation). Hypothesis: better occlusion coasting and ID persistence. Cost: ~2x activation memory. Experiment: AssA, FP after disappearance, recovery after occlusion.
2. **Both: cheap "write" supervision without BPTT**: an auxiliary head predicting next-frame box from the stored token (supervised by next-frame GT when the GT ID is known). Hypothesis: memory content becomes predictive. Cost: training-only head.

### How to observe it in the workbench
Not observable at inference. Indirect: per-track quality vs track age (Tracking tab) shows whether memory helps or decays.

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-11`, `SD/memory_manager.py:489-496` and `xtorch/src/xtorch/training/temporal_training_module.py:166-200`, describe the minimal change to allow 2-step TBPTT in the GT config, including the optimisation-mode constraints at `TTM:84-99` and the expected GPU memory increase."

---

## DC-Q-12: First-frame handling

**Code:** `SD/memory_manager.py:404-413` (initial state), `:158-165` (`is_first_frame = max_track_id == -1`), `SD/fusion_head.py:1584-1587` (zero points not moved), `SD/head.py:605`, reset `XT/inference/backend.py:102-110`, `TTM:257-265` · **Config:** none

### What is implemented
On a new sequence the state is zeros, IDs -1, `max_track_id = -1`. The TR memory slots still enter the decoder: identical zero content, identical position `φ(0.333, 0.5, 0.5)` (ego origin), no type embedding. They are indistinguishable from each other, produce identical predictions, and are matched in Hungarian without the bias (`04` §4.4). "First frame" for the loss means "no track born yet in this sequence", which can last several frames early in training or in empty scenes (F-29). Training sequences are 10 frames, so ~10% of training frames are true first frames (derivation).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** zero memory at origin, participates fully | Common in StreamPETR-style code (zero-initialised memory) | No special-casing, static graph | TR identical tokens: wasted compute, duplicate stack risk (FP-4/D-4), attention dilution for learned queries |
| Mask empty memory slots in attention and loss | StreamPETR uses a validity factor on memory (to our knowledge) | Clean semantics | Attention mask on target (the inference path currently has no mask) |
| Learned "empty" embedding + distinct positions | — (inference) | No mask; network can learn to ignore | Still costs tokens |
| Warm start: run frame 0 twice (second pass with memory from first) | — (inference) | Memory valid from frame 0 | 2x compute on first frame only (offline: free) |
| Offline: initialise from a backward pass | Bidirectional offline labelling (DC-Q-04) | Best for GT | Offline only |

### Likely motivation (inference)
Static shapes on ONNX/QNN: an always-present memory block avoids a mask and a second graph. The `== 0.0` check in propagation shows the zero state was considered only for positions, not for attention.

### Verdict
- **GT (offline):** **change.** Offline, run the first frame twice (or initialise from the backward pass), and define `is_first_frame` by sequence index rather than `max_track_id`.
- **1v5r (online):** **change (cheap).** Give empty slots a distinct, spread-out position (e.g. range corner or learned constants) and a learned empty content, or score-suppress them; measure FP-4/D-4 first — if the network already suppresses them, keep.

### Improvement options
1. **Measure first:** FP rate in frame 0 vs frames ≥ 1 within 10 m of ego; count identical boxes. Cost: none (captures exist).
2. **`is_first_frame` from the sequence index** (`TTM` already tracks `_sequence_index`). Hypothesis: bias semantics stable through training. Cost: small.
3. **Learned empty-slot embedding** (content + position) used in the initial state. Hypothesis: removes stacks at ego. Cost: zero at inference.
4. **GT: double pass on frame 0.** Hypothesis: recall/ID quality of the first frames. Cost: one extra forward per sequence.

### How to observe it in the workbench
**Detections** tab at frame 0 of a sequence (boxes near ego), **Learned vs Tracked** tab for slots `[896,1152)` at frame 0 (`standard`). Training-time `is_first_frame` semantics are not observable.

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-12` and a workbench capture, compare frame-0 vs later-frame detections from memory slots within 10 m of the ego and report whether the 256 identical first-frame tokens produce visible boxes above score 0.3."

---

## DC-Q-13: Hybrid self-attention over `[DN | R | Q | TR]` and its mask

**Code:** `SD/denoising.py:364-459` (`_build_attention_masks`), `:180-188` (call; `num_clean_queries = R + Q`), `SD/fusion_head.py:741-742` (`num_temporal_q/kv`), `:946` (no mask at inference), `SD/transformer.py:152-179` · **Config:** DN groups 10, 8 heads (`hybrid_attn_num_heads`), `num_temporal_kv = F·TR`

### What is implemented
One self-attention over all tokens (memory K/V concatenated only when F > 1). Mask, `True` = blocked:

| Row \ Col | DN same group | DN other group | R + Q | TR |
|---|---|---|---|---|
| DN | allow | block | allow | allow |
| R + Q | block | block | allow | allow |
| TR | block | block | allow | allow |

Padded DN rows/cols blocked per sample (`:444-456`). At inference no mask (`SD/fusion_head.py:946`), which equals the non-DN part of the training mask. The mask is materialised as `[B·8, P+N, P+N]` bool via `repeat_interleave` (`:457`): GT worst case (B=6, P=2500, N=1152) ≈ 640 MB (derivation; candidate CF-4). DN queries see memory, so DN learns denoising *in the presence of tracks*, but DN is never propagated to the next frame.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** joint attention, DN isolated by groups, memory fully visible | DN-DETR (Li et al., CVPR 2022); DINO (ICLR 2023); StreamPETR hybrid attention | Duplicate suppression between tracks and new queries is learned; inference needs no mask | Duplicate suppression is the only de-dup mechanism (no NMS); O(N^2) |
| Temporal DN (propagate noised GT through time) | Sparse4D v3 temporal instance denoising (2023) | Trains the memory path with clean targets | More DN tokens; needs GT IDs |
| Decoupled attention (separate pos/content concatenation) | Sparse4D v3 decoupled attention (2023) | Reported gains, avoids pos/content interference | Different attention block on target |
| Track queries attend only to tracks (MOTR-style separation) | — | Stable identity | Loses cross-family de-duplication |
| Group-wise one-to-many | Group DETR (Chen et al., ICCV 2023) | Faster convergence | Training-only cost |

### Likely motivation (inference)
StreamPETR/DINO standard; the absence of an inference mask is what makes it export-friendly. Allowing DN → memory keeps DN queries' context closer to that of real queries.

### Verdict
- **GT (offline):** **keep, extend.** Add temporal DN (Sparse4D v3) once GT IDs are threaded (shares plumbing with DC-Q-10), and fix the mask memory (CF-4).
- **1v5r (online):** **keep.** The inference graph is mask-free and cheap at N = 480.

### Improvement options
1. **Broadcast the mask over heads** instead of `repeat_interleave` (attention API permitting) (CF-4). Hypothesis: GPU memory down, larger batch. Cost: small code change; verify SDPA mask broadcasting.
2. **Temporal DN.** Hypothesis: better memory-query regression and track persistence. Cost: training-only; medium.
3. **Decoupled attention.** Hypothesis: localisation gain. Cost: changes the deployed block; ablate on GT first.

### How to observe it in the workbench
**Self-attention** tab at `detailed` (head-averaged top-8): whether learned queries attend to memory copies of the same object (de-duplication). DN is training-only and not observable.

### Ask an assistant
- "Using `docs/design_study/queries_temporal/README.md#dc-q-13` and `SD/denoising.py:364-459`, check whether the attention implementation in `xtorch/nn/blocks/sliced_multihead_attention.py` accepts a `[B, 1, Tq, Tk]` mask, and if so propose the change that avoids materialising `[B*8, Tq, Tk]`, with a test that the outputs are identical."

---

## Summary: ranked opportunities and candidate findings

### Top opportunities (hypotheses; ordered by expected value / cost)

| Rank | Opportunity | Records | GT | 1v5r | Cost |
|---|---|---|---|---|---|
| 1 | Offline association + track-level refinement on top of token IDs (bidirectional) | DC-Q-04, 09 | high | — | post-processing |
| 2 | Track-prioritised memory (`prioritise_tracks`), inference first, then trained; resolve 1v5r decode-k vs memory-size mismatch | DC-Q-05 | high | medium | config / retrain |
| 3 | Data-dependent query init (lidar heatmap for GT; radar queries fixed under dropout + ROI content for 1v5r) | DC-Q-01, 03 | high | medium | medium |
| 4 | Identity-aware matching: bias only on active tracks, TALA where IDs are reliable, temporal DN | DC-Q-10, 13 | medium-high | medium | medium |
| 5 | Cheap memory-query hygiene: clamp + type embedding, MLN conditioning, fixed z leak, learned empty-slot state, `is_first_frame` from sequence index | DC-Q-02, 06, 07, 12 | medium | medium | small |

### Candidate findings (not assigned F-numbers)

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| CF-1 → F-56 | BUG (1v5r training) | Radar-dropout guard is unreachable for B ≥ 2: `radar_is_dropped = radar_dropout.all()` (`SD/head.py:446`) but ModalityDropout always keeps the minimum-draw sample (`values != values.min()`, `SD/head.py:930`). Dropped samples therefore get radar queries from zeroed radar features, the case the comment at `SD/head.py:443-445` says "pollute[s] the fusion head's query pool". | `SD/head.py:440-451,927-941` | Mechanism confirmed by reading; effect unmeasured |
| CF-2 → F-61 | CFG (1v5r) | Decoder emits 256 boxes (`TC/:454`) but memory keeps 192 (`R1/:359`, `S1/:387`): decoded set ≠ memory set, so IDs born on decoded tokens ranked 193-256 are output once and never propagated; the "decoded = memory" invariant documented for GT (`04` §5, `07` §3) does not hold for 1v5r. | `SD/memory_manager.py:462-463`; `SD/fusion_head.py:160-161` | Confirmed by reading; frequency depends on scene density |
| CF-3 → F-66 | ARCH (latent) | With `prioritise_tracks=True`, memory uses `topk(..., sorted=False)` on boosted scores and passes `selection_indices`, which silently bypasses `reorder_topk` (`SD/memory_manager.py:462-469`), and the decoder's top-k (raw scores) no longer equals the memory set. Not a bug today (flag off), but P0-5 changes analysis assumptions. | `SD/fusion_head.py:1226-1230` | Confirmed by reading |
| CF-4 → F-76 | PERF | Hybrid attention mask materialised as `[B·8, P+N, P+N]` bool via `repeat_interleave` (`SD/denoising.py:457`); GT worst case ≈ 640 MB per step (B=6, P=2500, N=1152). | `SD/denoising.py:398-459` | Derivation; peak depends on max GT per batch |
| CF-5 → F-77 | ARCH | Predicted acceleration and yaw rate are trained and exported but unused for memory propagation; memory content is not conditioned on ego motion or Δt. | `SD/fusion_head.py:1472-1474,1554-1565,1324` | Design observation |
| CF-6 → F-65 | CFG (1v5r) | `steady_dropout_iterations=11` (`TC/:444`) vs 10-frame training sequences: the radar-dropout pattern is tied to batch slot and step count, not to sequences, so it switches mid-sequence and carries across sequence boundaries. Possibly intended as robustness to mid-sequence radar loss; undocumented. | `SD/head.py:927-941` | Confirmed by reading; intent unknown |

Related existing findings referenced above: F-08, F-13, F-14, F-15, F-27, F-28, F-29, F-32, F-40, F-46, F-47.

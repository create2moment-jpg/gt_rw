# Design study: feature fusion, sampling, decoder and prediction head (DC-F)

Part of `../README.md` (template and rules). Scope: how the sparse-detection head turns sensor feature maps into per-query evidence (embedding, projection, deformable sampling, aggregation), the decoder layer around it, and the prediction head that turns tokens into boxes. Queries/memory/tracking are in `../queries_temporal/` (DC-Q), losses and matching in `../training/` (DC-T), the 1v5r radar path and quantisation details in `../1v5r/` (DC-R).

Static analysis of the read-only reference project (nothing was executed there). Every `path:line` is relative to the reference root. **(inference)** marks anything not directly verified in code, including all stated motivations. Effects of proposed changes are **hypotheses** until an experiment shows them. Descriptive detail lives in `../../ground_truth/03_module_reference.md` (module tables), `05_feature_extraction_and_sampling.md` (projection maths, failure modes) and `08_tensor_reference.md` (shapes); this file adds the design reasoning.

## Aliases

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `DCA` | `SD/deformable_cross_attention.py` |
| `FH` | `SD/fusion_head.py` |
| `XT/` | `xtorch/src/xtorch/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `SDT/` | `MM/configs/model/sparse_detection_temporal/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `R1/` | `MM/configs/model/release_temporal_1v5r/` |
| `S1/` | `MM/configs/model/sparse_detection_temporal_1v5r/` |

## The two consumers in numbers

| Quantity | GT offline (`GT/model.py` `get_run_config_loomy_temporal_gt`) | 1v5r online (`R1/model.py`, `S1/model.py`) | Source |
|---|---|---|---|
| Embed dim C | 512 | 256 (task default) | `GT/model.py:218-219`; `TC:333` |
| Learned queries | 896 | 256 + 32 radar proposals | `GT/model.py:222`; `TC:329`; `SD/sparse_detection_parameters.py:211`; `R1/model.py:352` |
| Memory tokens | 256 (1 frame) | 192 (1 frame) | `GT/model.py:220-221`; `R1/model.py:359`; `S1/model.py:387` |
| Tokens per frame at inference N | 1152 | 480 | sum of the above |
| Decoder layers L | 4 | 4 | `GT/model.py:223`; `TC:425` |
| Cameras (sampled) | 5: TV x4 at stride 16, FC1 at stride 8, 64 ch | 1: FC1 at stride 32 (trifocal, ref view FAR_CROP), 64 ch | `GT/model.py:266-282`; `R1/model.py:342-343,358,367,573-576` |
| Camera projection | cylinder (TV deformed cylinder mapped to plain cylinder) | cylinder (FC1 wide, FOV ±55.8°) | `SD/head.py:214,374-375`; `R1/model.py:369-374` |
| Lidar levels | 2: stride 4 (0.5 m) and stride 32 (4 m) | 0 | `GT/model.py:408`; `TC:336` |
| Radar levels | 0 (1 in `_5v5r1l`) | 1: `RADAR_HALF_RES`, 1.0 m cells (inference: [B,64,288,96]) | `GT/model.py:213-215`; `S1/model.py:238`; `R1/model.py:345` |
| Sampled maps M | 7 | 2 | `DCA:529-531` |
| Points per query P | 1 | 1 | `SD/sparse_detection_parameters.py:55` |
| Aggregation | fixed sum (`compute_weights=False`) | fixed sum | `TC:338,431` |
| FFN width | 2048 (4x C) | 2048 (8x C) | `SD/sparse_detection_parameters.py:57` |
| Radar pre-sampling width | (512, unused) | 64, expanded 64->256 after sampling | `SD/head.py:169-176`; `R1/model.py:354` |
| Detection range | x [-96,192], y [-48,48], z [-5,5] m | same (`FAR_RANGE_EXTENDED_BEV_LAYOUT`) | `TC:376-383`; `MM/configs/geometry.py:49-56` |
| Modality dropout | p 0.1, steady 11 iters, camera or lidar | p 0.1, radar only, GT filtered to FC1 FOV on radar drop | `TC:443-445`; `R1/model.py:355-357` |
| Quantisation | none (torch only, overrides cleared) | QNN; decoder activations 16 bit | `GT/model.py:230`; `SDT/definitions.py:54` |
| Auxiliary heads | camera focal heads off, radar head off | FC1 focal head on, radar BEV head on (feeds radar queries) | `GT/model.py:299-301`; `TC:179`; `R1/model.py:352` |

The lidar-only DLE variant (`SDT/model.py:381-402,405-526`, FRONT_LIDAR, strides (2, 8), deployed as `dyo_sparse_query_lidar_encoder`) is the **only** config in the repository that sets `cross_attn_compute_weights=True` (`SDT/model.py:392`); it is neither GT nor 1v5r but is the one deployed precedent for learned weights (DC-F-06).

## Pipeline (one decoder layer)

```mermaid
flowchart LR
  Q["q (B,N,C)"] --> SA["self-attn 8 heads + res"] --> N1[LN1]
  N1 --> PP["PositionPredictor<br/>x = r + W_p(q+pos) + b_p"]
  PP --> CAM["per camera: R^T(x-t), cylinder,<br/>grid_sample 64ch -> CameraEmbedder<br/>ReLU6(W_c f + e_cam)"]
  PP --> BEV["BEV: affine (y,x) grid,<br/>grid_sample pre-embedded map"]
  CAM --> AGG["sum over M maps<br/>(or weighted, compute_weights)"]
  BEV --> AGG
  AGG --> OP["W_o + dropout + res"] --> N2[LN2] --> FFN["FFN Linear-BN-ReLU6-Linear + res"] --> N3[LN3]
  N3 --> PH["shared PredictionHead<br/>p = r + clip(delta, ±10 m)"]
```

## Decision index

| ID | Decision | GT verdict | 1v5r verdict |
|---|---|---|---|
| DC-F-01 | Sparse query fusion vs BEV vs hybrid | keep, add BEV aux later | keep; consider reusing the occupancy BEV |
| DC-F-02 | Embedding placement per sensor; out-of-view leak (F-10) | change (mask) | change (mask) |
| DC-F-03 | Calibration embedding as learned conditioning | revisit | keep, revisit inputs |
| DC-F-04 | Camera models (cylinder, deformed cylinder, pinhole) | change (F-11) | keep |
| DC-F-05 | One sampling point, metric offsets from a Linear | change | revisit |
| DC-F-06 | Aggregation: fixed sum vs learned weights vs softmax; heads | change | revisit (ReLU6 gating) |
| DC-F-07 | BEV levels for lidar and radar | revisit | keep |
| DC-F-08 | Decoder layer: post-norm, LN/DyT, dropout | keep | keep, test DyT |
| DC-F-09 | FFN with BatchNorm, width 2048 (F-18) | change | revisit (width) |
| DC-F-10 | Activation checkpointing of decoder layers (F-40, F-50) | change (make configurable) | keep for training |
| DC-F-11 | Number of decoder layers | revisit (6) | keep |
| DC-F-12 | No iterative reference refinement, ±10 m clip (F-13) | change | revisit |
| DC-F-13 | Prediction head shared across layers | revisit | keep |
| DC-F-14 | Box parameterisation | keep, add uncertainty | keep |
| DC-F-15 | Quality head (present, off) | change (enable for calibration) | revisit |
| DC-F-16 | Token halting (present, off) | keep off | revisit only with real pruning |
| DC-F-17 | Modality dropout as fusion regulariser | revisit | keep, fix radar-head guard |

---

## DC-F-01: Sparse query-based fusion instead of BEV fusion

**Code:** `SD/head.py:526-610` (`SparseDetectionHead.forward`), `DCA:469-614` (`MultiModalAndLevelDeformableAttention`) · **Config:** `enable_multimodal_bev_fusion` (sparse-detection models `False`, `SDT/model.py:201`; release 1v5r `True` for occupancy only, `R1/model.py:586`), `camera_encoder_split_config = MultiviewSplit.CAM` (`SDT/model.py:203`)

### What is implemented
There is no fused BEV tensor for detection. Each sensor keeps its native representation (camera image planes, lidar/radar BEV grids), and fusion happens per query: a 3-D point $x$ per query and layer is projected into every sensor, one bilinear sample is taken per map, and the samples are added:

$$f(x) = \sum_{m=1}^{M} s_m(x),\qquad q \leftarrow q + \mathrm{Drop}(W_o f + b_o)$$

GT fuses M = 7 maps for N = 1152 queries (4 layers, 32,256 samples per frame); 1v5r fuses M = 2 maps (FC1 + radar) for N = 480 (3,840 samples per frame). The class docstring credits Far3D (`DCA:470`); the structure is DETR3D/Sparse4D-like with lidar and radar added as extra "views" in the FUTR3D style. In the deployed release 1v5r graph a camera-radar BEV **does** exist (`CameraRadarBevAggregator`, `MM/components/multimodal_encoder.py:148,853-890`) for the occupancy task on `MID_RANGE_FRONT80_BEV_LAYOUT` (x [-16, 80], y [-16, 16] m, 0.5 m; `MM/configs/geometry.py:94-101`; `R1/model.py:411`), but the DYO head does not consume it.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** sparse query sampling of native sensor maps | DETR3D (Wang et al., CoRL 2021); FUTR3D (Chen et al., CVPR Workshops 2023); Sparse4D (Lin et al., 2022-2023 tech reports); Far3D (Jiang et al., AAAI 2024); SparseLIF (Zhang et al., ECCV 2024) | Cost scales with N·M·P, not with grid area; long range (288 m x range) is free; no depth estimation; trivially adds/removes sensors; small export graph | Evidence limited to sampled points; no dense context; quality depends on query placement and projection exactness |
| Dense BEV fusion (lift cameras, concat with lidar/radar BEV, detect on BEV) | BEVFusion (Liu et al., ICRA 2023); BEVFusion (Liang et al., NeurIPS 2022); BEVFormer (Li et al., ECCV 2022); CRN (Kim et al., ICCV 2023), RCBEVDet (Lin et al., CVPR 2024) for camera-radar | Dense context; mature heads (CenterPoint); BEV shared with other tasks | Camera lift needs depth and is the main cost; BEV area at 0.5 m over 288x96 m = 110k cells; long range expensive; resolution trade-off for small objects |
| Hybrid: dense lidar BEV (or heatmap) for proposals + sparse multi-sensor query refinement | TransFusion (Bai et al., CVPR 2022); CMT (Yan et al., ICCV 2023); IS-Fusion (Yin et al., CVPR 2024) | Data-dependent query init; sparse camera sampling where it matters | Two paths to train and export |
| Hybrid: sparse queries additionally sample a fused BEV as one more "level" | (design option; resembles BEVFormer-style BEV sampling) | Reuses an existing BEV at one extra `grid_sample` per layer | Needs a per-level detection range (not supported: lidar and radar share the head range, `SD/head.py:483,522`) |

### Likely motivation (inference)
The head was designed for the deployed online stack: `MultiviewSplit.CAM` keeps camera features in image space (`SDT/model.py:203`), the deformable attention carries Qualcomm-specific layout tricks (`DCA:646-649`) and quantisation comments (`DCA:270-272`), and the far-range layout (x up to 192 m) would make a dense camera BEV expensive. GT inherited it because it starts from the sparse temporal Loomy config (`GT/model.py:262`) and adds lidar as two extra BEV levels.

### Verdict
- **GT (offline):** keep the sparse core (it gives long range and multi-camera fusion cheaply), but its weaknesses are all "where/what to sample" issues (DC-F-05, DC-F-12, F-13, query init P1-1). A lidar BEV heatmap for query initialisation (TransFusion-style hybrid) is the most promising structural addition; see ROADMAP P1-1.
- **1v5r (online):** keep. Camera + radar with a single camera and QNN latency strongly favours sparse sampling. Revisit only the cheap hybrid: in the release graph the mid-range camera-radar BEV is already computed for occupancy, so sampling it costs one `grid_sample` per layer (but it covers only x [-16, 80] m and needs a per-level range).

### Improvement options
1. **GT: lidar BEV heatmap proposals as extra queries** (ROADMAP P1-1). Effect: recall for small/far objects and fewer learned queries for equal recall (hypothesis). Cost: a heatmap head on the stride-4 map + top-K; no export cost. Risk: behaviour under lidar dropout. Experiment: recall by distance bin and class vs baseline, same checkpoint budget.
2. **1v5r (release graph): sample `MULTIMODAL_BEV_MID_RANGE` as an extra BEV level.** Effect: dense camera-radar context for near-range objects (hypothesis). Cost: one `grid_sample` per layer + a per-level `DetectionRange` in `DefAtt*Input`; export of a cross-task dependency. Risk: couples DYO and occupancy training. Experiment: near-range (< 40 m) AP and FP rate, QNN latency delta.
3. **GT: dense BEV fusion baseline** (BEVFusion) as a research control, not a replacement. Cost: large. Value: tells whether remaining errors are sampling-limited.

### How to observe it in the workbench
Sampling Microscope (`detailed` capture): sample point per layer, per-camera validity and per-sensor contribution norms (`_reducer` pre-hook, `adapters/capture/README.md`). Queries tab: learned-anchor coverage vs GT density shows whether sparse placement limits recall. 1v5r: not observable yet (the capture adapter is built for the GT head, N = 1152, M = 7).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-01` and `SD/head.py`, `DCA`, sketch how a per-level `DetectionRange` could be added to `DefAttRadarInput`/`DefAttLidarInput` so a mid-range BEV can be sampled as an extra level; list every call site that assumes one shared range."

---

## DC-F-02: Where each sensor is embedded, and the out-of-view leak (F-10)

**Code:** `SD/head.py:167-177` (embedder construction), `:384-400` (camera), `:481-485` (radar), `:515-524` (lidar), `:773-792` (`CameraEmbedder`); `DCA:687-701` (`_sample_features`) · **Config:** `camera_in_channels`/`lidar_in_channels`/`radar_in_channels` = 64 (`TC:330-332`), `radar_embed_dim` (GT None / 1v5r 64, `R1/model.py:354`)

### What is implemented
Per sensor, the 64-channel encoder map is lifted to C channels by a 1x1 conv with ReLU6, but at different points relative to `grid_sample` $\mathcal{B}$:

$$s^{cam}_m = \mathrm{ReLU6}\big(W_c\,\mathcal{B}(F^{cam}_m, \bar u_m) + e_m\big),\qquad s^{lid}_l = \mathcal{B}\big(\mathrm{ReLU6}(\mathrm{BN}(W_l F^{lid}_l)),\bar x\big),$$
$$s^{rad} = W_{r2}\,\mathcal{B}\big(\mathrm{ReLU6}(\mathrm{BN}(W_{r1} F^{rad})),\bar x\big) + b_{r2}\quad(\text{1v5r: } W_{r1}\in\mathbb{R}^{64\times64},\ W_{r2}\in\mathbb{R}^{256\times64})$$

- Camera: after sampling, on [B, 64, 1, N] per camera, with the calibration embedding $e_m$ added before ReLU6 (`SD/head.py:790-791`). One `CameraEmbedder` is shared by all cameras; identity comes from $e_m$ only.
- Lidar: before sampling, on the full maps (GT s4 [B,64,576,192] -> [B,512,576,192], 3.62 GMAC per frame, doc 05 §2), one module and one BN shared by both strides (`SD/head.py:177,521`).
- Radar: before sampling; with `radar_embed_dim=64` (1v5r) the pre-sampling conv stays 64 -> 64 and a plain `Conv2d(64, 256)` with bias expands only the sampled points (`SD/head.py:169-176`). Cost (derived, 1v5r, 288x96 map): 113 MMAC pre-sampling instead of 453 MMAC for 64 -> 256, plus 480 x 64 x 256 x 4 layers = 31 MMAC after sampling.

Because the conv and bilinear interpolation are both linear, the ordering only matters for where the non-linearity, the additive $e_m$ and the zero padding sit. For cameras, a zero sample (point behind the camera, outside the image, camera dropped, invalid sample) gives $s_m = \mathrm{ReLU6}(e_m) \neq 0$, which the fixed sum adds for every camera that cannot see the point (F-10, confirmed mechanism; doc 05 §7.1). A GT query typically sees 1-2 of 5 cameras (inference), so 3-4 leak terms enter $f$. For lidar and radar, the out-of-range sample is a true 0, but a **dropped** lidar/radar map is zeroed *before* the BN embedder and becomes the spatially constant $\mathrm{ReLU6}(\beta - \gamma\mu/\sigma)$ (`SD/head.py:516-521`; radar `:440-441,482`), and the 1v5r radar expander adds its bias $b_{r2}$ to every zero sample (candidate finding C-3 below).

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** camera after sampling (+ calib add), BEV before sampling | (project-specific) | Camera conv runs on N·M samples instead of full-resolution maps; BEV maps embedded once and reused by 4 layers; radar width trick saves 4x pre-sampling MACs | Leak: zero sample != zero feature (F-10); BN of lidar shared across strides; GT lidar s4 pre-embedding dominates cost (F-17) |
| Embed everything before sampling | DETR3D, Sparse4D (FPN outputs already at C) | One code path; zero padding is a true zero | Camera maps at C = 512 are large (GT TV x4 + FC1) |
| Embed everything after sampling | DETR3D-like with low-dim maps | Cheapest for large BEV maps (GT lidar: 1152·4·2 samples vs 110k cells) | Embedding recomputed per layer; BN on sampled points mixes queries |
| **Validity-masked contributions** $s_m := v_m \odot s_m$ | Sparse4D/DETR3D implicitly (mask invalid projections); BEVFormer (masks per view) | Removes F-10 structurally; "cannot see" becomes explicit; QNN-cheap (one multiply) | Needs a validity tensor per map; changes learned constant (retrain) |
| Explicit visibility token: add a learned "not visible" embedding $\nu_m$ instead of $\mathrm{ReLU6}(e_m)$ | (design option) | Keeps a distinguishable signal for "camera m cannot see" | Still adds a term per invisible camera to the sum |

### Likely motivation (inference)
Camera maps are high-resolution image planes, so lifting 64 -> 512 before sampling would materialise 5 large 512-channel maps; lifting after sampling is cheaper. Adding $e_m$ inside the embedder is a cheap way to give the shared conv a per-camera bias without per-camera weights. The leak looks unintended: nothing in the code distinguishes valid from invalid samples after `grid_sample` (`DCA:687-701`), and the projection already marks invalid points by pushing $\bar u$ to 1.1 (`DCA:289`), i.e. it relies on zero padding alone. For 1v5r, `radar_embed_dim=64` with the comment "only runs on the sampled points" (`SD/head.py:171`) is an explicit latency optimisation.

### Verdict
- **GT (offline):** change. Mask camera contributions by validity (and consider per-level lidar BN). GT has 5 cameras with partial overlap, so the leak is large and query-dependent.
- **1v5r (online):** change, for a different reason: with one camera, every query outside the ±55.8° FC1 FOV (the whole rear "radar-only" sector, `R1/model.py:369-374`) receives a constant $\mathrm{ReLU6}(e_{FC1})$ instead of zero. The model can learn this as a bias, but under radar dropout (training) and in the FOV border region the camera term is indistinguishable from "camera sees empty road". The mask is one elementwise multiply, QNN-friendly.

### Improvement options
1. **Validity mask after the camera embedder** (ROADMAP P0-3): $v_m = [z_c > 0.5]\cdot[|\bar u|\le 1]\cdot[|\bar v| \le 1]$ computed in `CameraToImageCoordinates` (`DCA:274-290`) and passed with the grid; $s_m \leftarrow v_m s_m$. Effect: fewer border FPs/FNs, cleaner dropout behaviour (hypothesis). Cost: negligible; 1v5r needs one 16-bit multiply per sample. Risk: retraining; under fixed sum the feature scale changes with the number of visible sensors (consider dividing by $\max(1,\sum_m v_m)$). Experiment: FP rate stratified by number of cameras seeing the box and distance to FOV border (doc 05 §7.1 measurement 2); 1v5r: AP in the FOV-border band 45-65° azimuth.
2. **Per-level lidar embedder BN** (GT): two `ConvBnAct2d` instead of one. Cost: 33,792 params. Experiment: compare per-level batch statistics vs running stats (doc 05 §7.7), then AP.
3. **GT: embed lidar after sampling** to remove the 3.62 GMAC full-map conv (F-17). Cost: 1152·4·2 sampled vectors per frame; BN must move to a token-wise norm. Pure throughput gain for training.
4. **1v5r: drop the bias of the radar expander** (or mask by in-range) so out-of-range samples stay zero. Small.

### How to observe it in the workbench
Sampling Microscope at `detailed`: `cam_valid` per camera and `sensor_norm` per map; a leak shows as non-zero norm on invalid cameras. FP/FN Investigation "sensor contributions" card. `full` capture adds feature-map thumbnails to check dropped-lidar constants. 1v5r: not observable yet.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-02` and `DCA:233-361,651-701`, propose a minimal change that returns a validity mask from `CameraToImageCoordinates` and applies it after `CameraEmbedder`, keeping the ONNX graph static; include a unit test that a camera with all points behind it contributes exactly zero."

---

## DC-F-03: Calibration embedding as learned per-camera conditioning

**Code:** `SD/head.py:384-391` (14-d vector), `:748-770` (`CalibEmbedder`), `:790` (add); `DCA:437-457` (camera embedding in the weight predictor) · **Config:** none (always on when cameras are used)

### What is implemented
Per camera: $c = [f_u/1000,\ f_v/1000,\ \mathrm{vec}(T_{cam\to veh})] \in \mathbb{R}^{14}$; $e = \mathrm{LN}(\mathrm{ReLU}(W_2\,\mathrm{ReLU}(W_1 c + b_1) + b_2))$, $W_1 \in \mathbb{R}^{C/2\times14}$, $W_2\in\mathbb{R}^{C\times C/2}$; one MLP shared by all cameras (GT 136,448 params, C = 512; 1v5r C = 256: 36,224 + 512). $e$ enters (a) `CameraEmbedder` as an additive pre-activation bias and (b) the learned-weight path as $q + e$ (`DCA:455`), unused in GT/1v5r (fixed sum). Not included: $u_0, v_0$, the deformed-cylinder cut angle (`intrinsic_params[...,4]`, doc 08 §1), image size; translations are raw metres next to focal/1000.

### Options
| Option | Used by (papers/systems) | Pros | Cons |
|---|---|---|---|
| **Implemented:** MLP of raw calibration, added to sampled features | (project-specific; similar spirit to camera-aware embeddings) | Cheap; lets one shared conv specialise per camera; robust to small calibration drift (inference) | With a fixed rig it degenerates to a learned per-camera constant (inference); feeds the F-10 leak; incomplete intrinsics |
| Learned per-camera ID embedding | many multi-view detectors (camera index embeddings) | Simple, honest about the fixed rig | No generalisation across rigs/vehicles |
| Ray / camera-frame positional encoding of the sample | PETR (Liu et al., ECCV 2022); CAPE (Xiong et al., CVPR 2023) | Encodes geometry per sample (viewing direction, depth), not per camera | More compute per sample; needs design for sparse sampling |
| No calibration input (geometry only via projection) | DETR3D | Fewer parameters | Shared conv cannot specialise per camera |

### Likely motivation (inference)
Calibration conditioning was added so one network generalises across vehicles of a fleet with different mounting (the vector is the raw calibration, not a camera index). Normalising focal by 1000 suggests it was tuned for typical pixel focal lengths, translations were left raw.

### Verdict
- **GT (offline):** revisit. GT data comes from the same rig family; the embedding acts mainly as a per-camera bias plus the source of the leak. Keep it only as additive conditioning **after** masking (DC-F-02); add the missing intrinsics if calibrations vary in the data.
- **1v5r (online):** keep (one camera; QNN overrides already pin the embedder to 16 bit, `SDT/definitions.py:168`), but normalise inputs (translations to O(1)) and include $u_0, v_0$ if fleet calibrations differ.

### Improvement options
1. **Measure first:** variance of $e$ across the validation set per camera (cheap forward hook). If near-constant, the MLP is a bias; replace by an ID embedding + (optional) small calibration-delta MLP. Cost: none for the measurement.
2. **Per-sample viewing-direction encoding** (PETR/CAPE-style): add $\phi(\text{ray}(u,v), z_c)$ to the sampled camera feature. Effect: lets the decoder weight evidence by viewing angle and depth (hypothesis); GT only. Cost: one small MLP per sample per layer.
3. **Complete and normalise the vector** ($u_0/W$, $v_0/H$, cut angle, translations / 2 m). Low risk.

### How to observe it in the workbench
Not directly: capture does not record `e_cam` yet. A `full` capture plus a hook on `_cam_calib_embedder` would be needed (candidate capture addition).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-03` and `SD/head.py:384-398,748-792`, write a read-only analysis script (workspace `experiments/`) that hooks `_cam_calib_embedder` over N validation frames and reports per-camera mean/variance of the embedding and of `ReLU6(e)`."

---

## DC-F-04: Camera projection models (cylinder only; deformed cylinder mapped to cylinder; no pinhole)

**Code:** `SD/head.py:214,365-382` (`_map_deformed_cylinder_to_cylinder = True`); `DCA:233-295` (`CameraToImageCoordinates`); `XT/camera_models/deformed_cylinder.py:183-270`; `MM/utils/camera_model.py:21` (`SupportedCameraModel`) · **Config:** hard-coded attribute, no config key

### What is implemented
Only the cylindrical model is implemented in the head:

$$u = u_0 + f_u \arctan\frac{x_c}{\max(z_c,0.5)},\quad v = v_0 + f_v\frac{y_c}{\sqrt{x_c^2+\max(z_c,0.5)^2}},\quad \text{valid} \iff z_c > 0.5\ \mathrm{m}$$

(`DCA:273-290`; validity and clamping in doc 05 §5.1). TV cameras are produced by the encoder as `DeformedCylindricalCameraModel` but rebuilt as `CylindricalCameraModel` for sampling (`SD/head.py:374-375`); the two agree for elevation $|\alpha| \le \alpha_{cut}$ and differ above/below, where the deformed model switches to shifted spherical projections using `atan2`, `asin` and two extra projections (`XT/camera_models/deformed_cylinder.py:219-260`; QNN workaround note at `:260-264`). `PinholeCameraModel` is in `SupportedCameraModel` but raises `NotImplementedError` (`DCA:294-295`). An optional `x_cam_clamp` exists but is never set (`DCA:236-243,276-279,304`).

GT: 4 TV (affected, F-11) + FC1 (cylinder, exact). 1v5r: FC1 only (cylinder, exact; F-11 does not apply).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** cylinder for all, deformed -> cylinder | (project-specific) | One cheap projection; QNN-friendly (one `atan`, one division, 16-bit `Div`, `SDT/definitions.py:145-149,166`) | Systematic vertical offset in the spherical parts of TV images (F-11) |
| Exact per-camera model (deformed cylinder for TV) | generic camera-model libraries | Correct sampling for near/tall objects in TV | `asin`/`atan2`/`where` cost; QNN conversion issues noted in the model code |
| Precomputed lookup (3-D direction -> pixel) per camera | LUT-based remapping (the release 1v5r graph already uses `input_lut_*` for BEV, `S1/model.py:107-114`) | Any camera model at constant cost | Needs a 3-D parameterisation (azimuth, elevation) LUT and a second `grid_sample` |
| Pinhole support | DETR3D, PETR (nuScenes) | Needed for other sensor sets | Not needed by GT or 1v5r today |

### Likely motivation (inference)
The head was written for the deployed FC1 (cylinder) and the export path; the deformed model's spherical branches are expensive and were problematic for QNN (comment in `deformed_cylinder.py`). Mapping to a cylinder keeps one projection code path and is exact near the horizon, which is where most far-range objects are.

### Verdict
- **GT (offline):** change. GT is torch-only (`GT/model.py:230`), so the QNN argument does not hold, and near-range objects in TV views (where elevation is large) are exactly what an offline labeller must get right. Verify the size of the offset first (doc 05 §7.2 measurement).
- **1v5r (online):** keep. FC1 is cylindrical, so the mapping never triggers.

### Improvement options
1. **Quantify F-11** with real TV calibrations: pixel error -> feature cells (divide by 16) for a 3-D grid near the vehicle and for captured sampling points. Cost: script only. Decision gate for option 2.
2. **Implement the deformed cylinder in `CameraToImageCoordinates`** behind a flag and set `_map_deformed_cylinder_to_cylinder = False` for GT. Effect: better near-range TV evidence (hypothesis). Cost: a few ops per sample; torch only. Experiment: AP and centre error for objects < 15 m that are visible only in TV.
3. **Make validity explicit for $v$** (currently only clamped, doc 05 §5.1) as part of DC-F-02's mask.

### How to observe it in the workbench
Sampling Microscope: projected sample per camera over the image (`cam_uv`), compared with projected GT box centre; capture records the camera models actually used for sampling (`_cross_attn` kwargs hook, `minimal`). A deformed-cylinder reprojection overlay is not implemented yet.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-04`, `DCA:233-295` and `XT/camera_models/deformed_cylinder.py:183-270`, add a deformed-cylinder branch to `CameraToImageCoordinates` that reuses the cylinder result for |alpha| <= cut angle; write a test that it matches `get_deformed_cylinder_projection` to 1e-4 px."

---

## DC-F-05: One sampling point per query and layer; metric offsets from a Linear

**Code:** `DCA:165-200` (`PositionPredictor`), `SD/transformer.py:65-77` (`bias=2.0`) · **Config:** `cross_attn_num_points` (GT 1 / 1v5r 1 / default 1, `SD/sparse_detection_parameters.py:55`; module default 13, `DCA:482`)

### What is implemented
$$x^{(\ell)} = r + W^{(\ell)}_p (q^{(\ell)}_1 + \mathrm{pos}) + b^{(\ell)}_p \in \mathbb{R}^{3P},\quad P = 1,\quad b_p \sim U(-2, 2)\ \mathrm{m}$$

Offsets are unbounded metres in the vehicle frame (no tanh, no scaling by box size), one Linear(C -> 3) per layer (GT 1,539 params, 1v5r 771). The same 3-D point is projected to every sensor; its $z$ matters only for cameras (`DCA:356`). The anchor $r$ is fixed across layers (DC-F-12), but each layer predicts a new offset from its updated query, so the sampling point does move per layer (doc 05 corrections). The docstring says "single coordinates are computed to allow separate quantization ranges" (`DCA:168`), but the code uses one Linear for all three coordinates and splits only afterwards (`DCA:181,196,334-336`) (candidate C-6).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** P = 1 learned metric offset | (Far3D-inspired, `DCA:470`) | Minimal sampling cost (GT 7 samples per query-layer); simple export | One location must represent the whole object; large/long objects (trucks) and yaw/extent rely on a single point and the 4 m lidar level (F-12, doc 05 §7.3) |
| Learned offsets, P = 4-13 points | Deformable DETR (Zhu et al., ICLR 2021); DETR3D-like; module default 13 | Covers extent; robustness to small projection errors | Cost x P; needs weighting (DC-F-06) |
| Fixed keypoints from the current box (corners, face centres) + learned keypoints | Sparse4D (Lin et al.), SparseBEV (Liu et al., ICCV 2023) | Geometry-aware sampling that scales with predicted size and yaw | Needs a box estimate per layer (DC-F-12) |
| Offsets scaled by predicted box size and rotated by yaw | Sparse4D keypoint generation | Size-invariant offsets, easier to learn | Couples sampling to regression quality |

### Likely motivation (inference)
P = 1 minimises the number of `grid_sample` calls and gathers, which dominate latency on HTP-type accelerators (inference). The default 13 in the module and the weighted path's Qualcomm-specific layout (`DCA:646-649`) suggest multi-point weighted sampling was the original design, then reduced for latency. GT copied the reduced setting.

### Verdict
- **GT (offline):** change. Sampling cost is tiny relative to the lidar pre-embedding (GT: 1152 x 7 x P samples vs 3.62 GMAC), so P = 8 with Sparse4D-style keypoints is affordable. Requires DC-F-06 (weights) and F-16 fix.
- **1v5r (online):** revisit. P = 2-4 doubles/quadruples sampling (still 7.7k-15k samples per frame) and post-sampling embedder MACs (camera 64 -> 256 and radar 64 -> 256 run per sample: 2 x 31 MMAC per P at N = 480, 4 layers). Measure QNN latency of `grid_sample` with P before deciding.

### Improvement options
1. **GT: P = 8 keypoints = 7 box-derived (centre, 4 bottom-face edge midpoints, top centre, front) + learned**, offsets rotated by predicted yaw and scaled by predicted size, with learned softmax weights (DC-F-06). Effect: lower size/yaw error for long objects; addresses the owner's large-vehicle issue (hypothesis). Cost: x8 samples; memory x8 on sampled tensors. Experiment: mASE/mAOE by GT length bin; FP at FOV borders.
2. **1v5r: P = 2 (centre + learned)**, ReLU6 gating. Experiment: QNN profile and AP by range.
3. **Bound offsets** (tanh x 10 m or size-relative) so the point cannot leave every sensor's support. Low cost; check histogram of $|x - r|$ first (Sampling Microscope).

### How to observe it in the workbench
Sampling Microscope (`detailed`): `sample_point` per layer vs GT box; distance from sample to GT centre and inside-box flag. FP/FN card "sampling points per layer".

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-05`, `DCA:165-200` and the predicted boxes from `FH:1464-1474`, design a `KeypointPositionPredictor` (fixed box keypoints + learned offsets, yaw-rotated, size-scaled) with the same output shape [B,1,L*P,3]; list the changes needed in `MultiModalAndLevelDeformableAttention.forward` to pass the previous layer's box."

---

## DC-F-06: Aggregation over sensors: fixed sum vs learned weights vs softmax; heads

**Code:** `DCA:601-614` (branch), `:616-649` (`_weight_and_sum_up_features`), `:364-466` (`Relu6WeightActivation`, `AttentionPredictor`); `XT/nn/blocks/reduce_conv.py:27-90` · **Config:** `cross_attn_compute_weights` (GT False / 1v5r False / layer-params default True; only `SDT/model.py:392` sets True), `avoid_softmax` (not set anywhere; layer-params default True, `SD/sparse_detection_parameters.py:64`; module default False, `DCA:490`), `cross_attn_num_heads` 8

### What is implemented
**Fixed sum (GT, 1v5r):** a frozen `ReduceConv1x1(SUM)` adds the M (x P) sampled C-vectors: $f = \sum_{m,p} s_{m,p}$ (`DCA:607-610`; `reduce_conv.py:59-71`). No query, sensor or level dependence; `cross_attn_num_heads` is unused. The 1x1 conv weight (GT 512 x 3584 = 1.84 M frozen) is dead weight (F-48).

**Weighted path (only lidar-only DLE):** per head $h$ and sampled feature $k = (m, p)$:

$$w_{k,h} = \mathrm{act}\big(a^{(m)}_{k,h}\big),\quad a^{cam}=W_{cam}(q+\mathrm{pos}+e_m),\ a^{bev}=W_{bev}(q+\mathrm{pos}),\qquad f^{(c)} = \sum_k w_{k,h(c)}\, s^{(c)}_k,\ \ h(c) = c \bmod H$$

with $\mathrm{act} = \mathrm{softmax}_k$ or, with `avoid_softmax`, $\mathrm{ReLU6}(a)/K$ where K = M·P (`DCA:364-380,416-421`). Weight matrices are zero-initialised with bias 1 (ReLU6) or 0 (softmax), so training starts from the **mean** over maps (`DCA:423-436`), while the fixed path is a **sum**: switching the flag changes the feature scale by K (derived). The channel-to-head assignment is strided ($c \bmod H$) because of the reshape for Qualcomm (`DCA:646-649`); equivalent to contiguous heads up to a channel permutation (derived). With P > 1 the feature axis is point-major (`DCA:601-604`) while weights are map-major (`DCA:451-465`), so weights would multiply the wrong samples (F-16, verified in this study at the cited lines; latent because P = 1 everywhere). `ReduceConv1x1` also supports `AVG` and a learnable static mixing (`reduce_conv.py:24,59-64`), unused.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** fixed sum | (project-specific; cheapest possible) | No softmax, no extra MatMul; exact under quantisation; deterministic | Cannot down-weight an irrelevant/occluded/noisy sensor; scale grows with number of non-zero maps (worse with the F-10 leak); no level selection |
| Static learned mixing (ReduceConv `LEARNABLE` or `AVG`) | (available, unused) | Learned per-map/per-channel weights, query-independent, folds into one 1x1 conv | No per-query adaptivity |
| Query-dependent weights, softmax over maps x points per head | Deformable DETR; DETR3D; Sparse4D (Lin et al.) | Standard; competition between sensors; interpretable | Softmax on a short axis is awkward in integer arithmetic (I-BERT, Kim et al., ICML 2021, motivates integer approximations); F-16 must be fixed |
| Query-dependent gating, ReLU6/K (`avoid_softmax`) | project-specific QNN variant | No exp/normalisation; quantises cleanly in [0, 6]; independent gates allow "use both" | Not normalised (sum of weights in [0, 6]); no competition, so suppressing a sensor needs its gate to reach 0 |
| Adaptive mixing of sampled features (channel/point MLP mixing) | SparseBEV (Liu et al., ICCV 2023) | Richer than scalar weights | More MACs per sample |

### Likely motivation (inference)
The weighted design (heads, camera-embedding-aware weights, Qualcomm reshape, softmax-avoidance) was built for deployment and is in use on the lidar-only DLE model (2 lidar levels). Camera-radar models were left on the fixed sum, possibly because with P = 1 and M = 2 the gain looked small, or because of F-16-like issues found when P > 1. That `avoid_softmax=True` is the layer-params default indicates the team's preferred activation for QNN.

### Verdict
- **GT (offline):** change: softmax weights (quantisation irrelevant) with multi-point sampling (DC-F-05), after fixing F-16 and masking invalid samples (DC-F-02: give invalid samples $-\infty$ logits rather than relying on the leak).
- **1v5r (online):** revisit with `avoid_softmax=True` gating. Camera + radar is exactly the case where per-query sensor reliability matters (radar is unreliable in elevation and for stationary clutter; the camera is blind outside ±55.8°). Cost at M = 2, P = 1, H = 8: one Linear(256 -> 8) per sensor and an 8-way multiply per sample, negligible MACs; check QNN accuracy of the strided reshape path, which the DLE model already exports.

### Improvement options
1. **Fix F-16** (make feature order map-major or reorder weights), with a test that a one-hot weight selects exactly one (map, point). Prerequisite for any P > 1 experiment.
2. **GT: softmax weights, P = 8, invalid samples masked in the logits.** Experiment as DC-F-05 option 1; ablate weights alone at P = 1 to separate effects.
3. **1v5r: `compute_weights=True`, `avoid_softmax=True`, P = 1.** Scale note: rescale the initial bias so the start matches the trained fixed-sum scale (bias 1 x K instead of 1), or fine-tune from the fixed-sum checkpoint with bias such that $\mathrm{ReLU6}(b)/K = 1$, i.e. $b = K$ (= 2). Experiment: AP in the FOV-border band and radar-only sector; QNN latency.
4. **Cheapest step: `ReduceConv1x1(LEARNABLE)`** (static mixing, folds to one conv). Gives per-sensor/per-channel weights without query dependence; zero export risk.

### How to observe it in the workbench
Sampling Microscope "per-sensor contribution bars" (`sensor_norm` from the `_reducer` pre-hook) show how much each map contributes to $f$; with weights enabled the capture would also need the `AttentionPredictor` output (`layer{i}_attn_weights` TRACE name, `SD/transformer.py:195-199`, tag `attention`). Not observable for 1v5r yet.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-06` and `DCA:383-466,601-649`, fix the point-major vs map-major mismatch (F-16) so that `_weight_and_sum_up_features` is correct for P>1 and multiple camera levels; write a test with one-hot weights that checks exactly one sampled feature survives."

---

## DC-F-07: BEV sampling levels for lidar and radar

**Code:** `SD/head.py:481-485,501-524`; `DCA:345-359` (one BEV grid for all BEV levels), `:697-701` · **Config:** GT lidar `output_strides=(4, 32)` (`GT/model.py:408,413`), lightweight `(4,)` (`GT/model.py:725-732`); 1v5r radar `RADAR_HALF_RES` (`S1/model.py:238`; `R1/model.py:345`); `cross_attn_num_lidar_levels`/`radar_levels`

### What is implemented
GT samples lidar at stride 4 (0.5 m, [576, 192]) and stride 32 (4 m, [72, 24]); the UNet also computes strides 2, 8, 16 which are discarded (F-17). Both levels use the same normalised grid $(\bar y, \bar x)$ and the same embedder/BN. 1v5r samples one radar level at half resolution (1.0 m, inference [288, 96]) over the full detection range; GT `_5v5r1l` samples radar quarter-res. No level weighting (fixed sum, DC-F-06).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented (GT):** fine (0.5 m) + very coarse (4 m) lidar | (project-specific) | Fine localisation + large receptive field for big objects/context | Missing middle scale (1-2 m) where most cars' extent lives; shared BN |
| All FPN levels (4, 8, 16, 32) | Deformable DETR multi-scale; Sparse4D multi-level | Scale coverage | Linear cost in levels (cheap: it is sampling) and embedding cost (expensive if embedded before sampling) |
| Single level (lightweight GT) | lightweight variant | Simple | Loses context |
| **Implemented (1v5r):** one radar level at 1 m | (deployment choice) | Radar is sparse; one level keeps latency low | Radar returns are spatially sparse; a single bilinear sample at 1 m often hits empty cells (inference) |

### Likely motivation (inference)
Stride 4 matches the 0.5 m GT layout (`GT/model.py:406-419`); stride 32 gives a cheap context level. The 1v5r single half-res level matches the radar encoder output already exported for the release graph.

### Verdict
- **GT:** revisit: add stride 8 or 16 (already computed by the UNet, so only an extra `grid_sample` and embedder cost; embed after sampling to keep cost low, DC-F-02 option 3); split the BN.
- **1v5r:** keep; with P > 1 (DC-F-05) sparse radar coverage improves more than with an extra level.

### Improvement options
1. **GT: levels (4, 8, 32) or (4, 16).** Experiment: AP by class and range; especially cars/trucks at 30-100 m.
2. **1v5r: add the quarter-res radar map as a second level** only if a QNN profile shows headroom. Experiment: AP by range in the radar-only sector.

### How to observe it in the workbench
Sampling Microscope "lidar level comparison" (`sensor_norm` for s4 vs s32 per query). `full` capture stores downsampled feature maps.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-07`, list the config and code changes to sample lidar strides (4, 8, 32) in the GT config, and estimate the extra MACs if the lidar embedder is moved after sampling."

---

## DC-F-08: Decoder layer structure: post-norm, LayerNorm or DyT, dropout

**Code:** `SD/transformer.py:38-228` (`TransformerDecoderLayer`), `:87-94` (LN vs `DynamicTanh`), `:188,202` (norm order), `:237` (final decoder norm Identity) · **Config:** `dynamic_tanh_init_alpha` (None everywhere), dropouts 0.1 (`SD/sparse_detection_parameters.py:48,50,58`), `use_norm_layer=False` (`:82`)

### What is implemented
Post-norm (DETR order):

$$q_1 = \mathrm{LN}_1(q + \mathrm{Drop}(\mathrm{SA}(q+\mathrm{pos}, q+\mathrm{pos}, q))),\ q_2 = q_1 + \mathrm{Drop}(W_o f + b_o),\ q_3 = \mathrm{LN}_3(\mathrm{LN}_2(q_2) + \mathrm{FFN}(\mathrm{LN}_2(q_2)))$$

Position is added to queries and keys of self-attention and to the offset predictor input, not to values. No final norm. Each layer output is already normalised by LN3, which is what the prediction head sees. A `DynamicTanh` replacement for all three LNs exists but is unused.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** post-norm | DETR (Carion et al., ECCV 2020); Deformable DETR | Layer outputs normalised for a shared head; strong final quality with few layers | Harder optimisation for deep stacks (Xiong et al., ICML 2020) |
| Pre-norm + final LN | many modern transformers (Xiong et al., ICML 2020) | Stable with depth/high LR | Per-layer outputs not normalised unless an extra LN per output |
| DyT instead of LN | "Transformers without Normalization" (Zhu et al., CVPR 2025) | Elementwise tanh, no reductions: attractive for QNN | New; behaviour with 16-bit activations and post-norm unknown |

### Likely motivation (inference)
Post-norm with 4 layers is the DETR/Sparse4D default and works with a shared per-layer prediction head. The DyT option was added as a QNN experiment (reductions are costly on accelerators).

### Verdict
- **GT:** keep (4-6 layers is shallow; post-norm is fine).
- **1v5r:** keep; test DyT for latency (removes 12 LN reductions over 480 x 256 per frame) only with QNN accuracy checks.

### Improvement options
1. **1v5r: DyT ablation** (`dynamic_tanh_init_alpha` around 0.5-1.0). Experiment: QNN latency and AP vs LN; check calibration of 16-bit ranges.
2. **GT: none** beyond DC-F-09.

### How to observe it in the workbench
Per-layer embeddings at `full` capture; norms per layer would show post-norm behaviour. Not otherwise visible.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-08` and `SD/transformer.py:38-228`, list every LayerNorm in the 1v5r sparse head graph and estimate their share of QNN ops; propose a DyT ablation plan."

---

## DC-F-09: FFN with BatchNorm (F-18), width 2048

**Code:** `SD/transformer.py:79-86`; `XT/nn/blocks/ffnn.py:21-87`; `XT/nn/blocks/linear_norm.py:28-112` (`LinearNormAct`, BN folding in `infer()`) · **Config:** `ffnn_intermediate_dims` 2048 (GT / 1v5r / default, `SD/sparse_detection_parameters.py:57`), `norm="bn"` hard-coded

### What is implemented
$$\mathrm{FFN}(x) = x + \mathrm{Drop}\big(W_b\,\mathrm{ReLU6}(\mathrm{Drop}(\mathrm{BN}(W_a x + b_a))) + b_b\big)$$

BN1d normalises over all B·N_t tokens (`linear_norm.py:75-80`). In training N_t includes the DN block (up to P_dn = 10·max_gt) and padded DN slots; at eval N = 1152 (GT) / 480 (1v5r) clean tokens, using running statistics (F-18). For export, BN is folded into $W_a$ (`linear_norm.py:88-112`); the folded parameters are dead during training (F-48). Width 2048 is 4x C in GT and **8x C in 1v5r**. Derived MACs per layer: GT FFN 1152·512·2048·2 = 2.42 G of ~5.5 G per layer; 1v5r FFN 480·256·2048·2 = 0.50 G of ~0.80 G per layer (self-attention ~0.24 G, cross-attention ~0.05 G), i.e. ~63% of decoder MACs.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** Linear-BN-ReLU6 | (project-specific, export-driven) | BN folds into the Linear: zero inference cost; ReLU6 bounds activations for quantisation | Statistics depend on token composition (DN share, padding, NaN rows before `nan_to_num`, F-18); running stats may be updated twice per step under checkpointing (F-50) |
| LayerNorm-free FFN (Linear-ReLU-Linear) | DETR, Deformable DETR | No train/eval mismatch | Slightly harder to quantise without BN (inference) |
| BN with masked statistics (exclude DN/padded tokens) | (design option) | Keeps folding; removes mismatch | Custom BN; DN tokens still shift statistics unless excluded |
| Narrower FFN (1024 for C = 256) | most DETR variants use 4x or less | 1v5r: -0.25 G MAC per layer (~31% of decoder MACs) | Capacity |

### Likely motivation (inference)
Folding BN is free at inference and ReLU6 is quantisation-friendly; this is a deployment-driven choice reused in GT. The width 2048 is the dataclass default and was not adjusted when 1v5r used C = 256.

### Verdict
- **GT:** change: remove BN from the FFN or compute statistics on clean, non-padded tokens only (ROADMAP P2-5). GT has no folding benefit.
- **1v5r:** revisit: keep BN (folding is free) but mask DN/padded tokens from the statistics; test width 1024 to buy latency for DC-F-05/06.

### Improvement options
1. **GT: `norm=None`** (or LN) in the FFN. Experiment: AP, and train-vs-eval gap of FFN pre-activation statistics.
2. **Both: masked BN** (statistics over valid clean tokens). Experiment: compare BN batch mean/var with running stats on a validation pass before/after.
3. **1v5r: FFN width 1024.** Experiment: QNN latency and AP; pair with P = 2 to keep a constant budget.

### How to observe it in the workbench
Not observable: capture has no FFN hooks. Candidate addition: hook `_ffnn._layers[0]._norm` input statistics per frame (`full` level).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-09`, `XT/nn/blocks/linear_norm.py` and `SD/transformer.py:79-86`, propose a `LinearNormAct` variant that computes BN statistics only over a token mask (clean, non-padded queries) while keeping `infer()` folding; include the mask plumbing from `FusionHead.forward`."

---

## DC-F-10: Activation checkpointing of every decoder layer (F-40, F-50)

**Code:** `SD/transformer.py:98,215-228` (`cp.checkpoint(..., use_reentrant=False)` when `use_checkpoint and training`) · **Config:** `use_checkpoint` (True / True / default True, `SD/sparse_detection_parameters.py:60`); GT backbones use `get_gpu_specific_setting(default=True, h200=False)` (`GT/model.py:257-258`) but the decoder does not

### What is implemented
Every decoder layer is recomputed in backward. Memory per layer would otherwise hold self-attention over P_dn + 1152 tokens (up to ~3.6k tokens, doc 03 §12) and the sampled maps. Recomputation re-runs FFN BN in training mode, so running statistics are likely updated twice per step (F-50, inference; PyTorch does not special-case BN in non-reentrant checkpointing). Dropout masks are reproduced by RNG-state preservation.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** always on | "Training Deep Nets with Sublinear Memory Cost" (Chen et al., 2016 tech report) | Fits large DN blocks in memory | ~30% extra decoder compute (inference); BN stats double update |
| Configurable per GPU (as for backbones) | GT backbones already do this | Speed on H200 | One more setting |
| Selective checkpointing (only self-attention) | common practice | Saves most memory (the N² part) without recomputing BN | Code change |

### Verdict
- **GT:** change: make it configurable and turn it off on H200 (F-40); if kept, checkpoint only self-attention to avoid the BN double update.
- **1v5r:** keep for training (training-only; no inference effect).

### Improvement options
1. Wire `use_checkpoint` to `get_gpu_specific_setting` in GT. Experiment: step time and peak memory; check BN running stats with and without (F-50 verification).

### How to observe it in the workbench
Not applicable (training-only).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-10` and `SD/transformer.py:215-228`, write a CPU test that counts BatchNorm `num_batches_tracked` increments per training step with `use_checkpoint=True` vs False."

---

## DC-F-11: Number of decoder layers

**Code:** `SD/transformer.py:231-320`; `drop_last_decoder_layers` (`:262,300-301`) · **Config:** `num_layers` (GT 4 / 1v5r 4 / dataclass default 6, `SD/sparse_detection_parameters.py:80`), `uw_fusion_head_loss_weight=1.5` "compensate for using 4 layers instead of the original 6" (`TC:456`)

### What is implemented
Four layers, all supervised (per-layer losses, shared head). The comment at `TC:456` records that 6 was the original design. `drop_last_decoder_layers` allows training L layers and deploying fewer.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** 4 | (latency-driven) | -33% decoder cost vs 6 | Fewer refinement steps (matters more once refinement exists, DC-F-12) |
| 6 | DETR, Deformable DETR, Sparse4D (6 typical) | Standard | +50% decoder cost |
| Train 6, deploy 4 (`drop_last_decoder_layers`) | (available) | Deep supervision benefit, deploy cost of 4 | Last layers' weights unused at inference |

### Verdict
- **GT:** revisit: 6 layers are affordable offline; most useful together with iterative refinement and multi-point sampling.
- **1v5r:** keep 4 (latency).

### Improvement options
1. **GT: 6 layers with refinement** (after DC-F-12). Experiment: per-layer error curve; if layers 5-6 do not reduce error, refinement is the bottleneck, not depth.

### How to observe it in the workbench
FP/FN card "decoder evolution" (per-layer score/centre/size/yaw, `standard` capture).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-11` and a captured run, compute per-layer centre error for matched queries split into learned vs memory slots."

---

## DC-F-12: No iterative reference refinement, and the ±10 m residual clip (F-13)

**Code:** `FH:991,1001` (same `rescaled_positions` to all layers), `FH:1464-1468` (`reference_points + clip(Δ, -10, 10)`), `SD/transformer.py:305-314` · **Config:** none

### What is implemented
$$p_\ell = r + \mathrm{clip}(W_{pos} h_\ell, -10, 10)\ \mathrm{m},\qquad \ell = 0..3,\quad r \text{ identical for all layers}$$

The anchor is never updated within a frame; sampling moves only through per-layer offsets (DC-F-05). Across frames, tracked queries are refined because memory stores the last-layer centre (`FH:1096`). The clip zeroes the gradient of $W_{pos}$ once $|\Delta| > 10$ on an axis, so a learned anchor more than 10 m (per axis) from every object can never reach it in its first frame; only the anchor parameter itself is pulled toward the GT through the residual (doc 06 §"reference points").

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** fixed anchor, clipped residual per layer | (project-specific) | Simple; per-layer outputs independent; export-friendly | Later layers cannot centre sampling on the previous estimate; dead gradient beyond 10 m |
| Iterative refinement, detached ($r_{\ell+1} = \mathrm{sg}(p_\ell)$) | Deformable DETR (Zhu et al., ICLR 2021); DAB-DETR (Liu et al., ICLR 2022); Sparse4D | Sampling converges onto the object; standard gain in localisation | Per-layer reference must be re-embedded (positional MLP per layer) |
| Look-forward-twice (gradient through one step) | DINO (Zhang et al., ICLR 2023) | Better than detached in DETR literature | Slightly more complex |
| Data-dependent anchors (no large residual needed) | TransFusion; CenterPoint-style proposals | Removes the reach problem | DC-F-01 option 1 |

### Likely motivation (inference)
Keeping one metric reference tensor for all layers simplifies export (no per-layer positional re-embedding, no feedback loop) and the QNN quantisation of positions (positions are pinned to 16 bit, `SDT/definitions.py:53,65`). The ±10 m clip bounds the residual's quantisation range.

### Verdict
- **GT:** change (ROADMAP P1-2): detached refinement of the centre (and, with DC-F-05, size/yaw for keypoints); re-embed the positional encoding per layer.
- **1v5r:** revisit: refinement adds a `_query_embedder` call per layer (two small Linears over 480 tokens, cheap) and a dependency chain; measure the gain on GT first, then port if > 1 AP.

### Improvement options
1. **GT detached centre refinement.** Effect: lower mATE, especially for learned (non-tracked) slots (hypothesis). Experiment: per-layer centre error and the fraction of matched predictions at the clip (doc 05 §7.4).
2. **Replace hard clip by a smooth bound** (e.g. $10\tanh(\Delta/10)$) to keep gradients. Tiny change; QNN supports tanh (inference).

### How to observe it in the workbench
Queries tab and "decoder evolution" card: per-layer centres; reference points from the `_position_rescaler` hook (identical across layers, `standard`). Fraction of $|\Delta|$ at 10 m is computable from captured centres and references.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-12`, `FH:991-1018,1464-1468` and `SD/transformer.py:305-314`, implement detached iterative centre refinement behind a flag: pass per-layer reference points to the decoder and re-embed `query_pos` each layer; keep the inference graph static."

---

## DC-F-13: One prediction head shared across decoder layers

**Code:** `FH:706-710,1018`; `FH:1365-1485` (`PredictionHead`, docstring "the same head is used for all decoder layers", `:1368`) · **Config:** `num_head_internal_layers` 2 (`SD/sparse_detection_parameters.py:204`)

### What is implemented
One classification branch (2 x [Linear-LN-ReLU6] + Linear, prior 0.01) and one regression trunk (2 x [Linear-ReLU6]) with 7 output Linears are applied to every layer's tokens. All layers are supervised (deep supervision); inference decodes only the last layer (`FH:448`, `layer_index=-1`).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** shared | DETR; Deformable DETR without refinement | Fewer params (GT ~1.07 M once instead of 4x); regularises layers to a common token space | Early layers forced into the same output mapping; with refinement, per-layer heads are standard |
| Per-layer heads | Deformable DETR with refinement; Sparse4D (per-layer refinement modules) | Each layer specialises | +3 x head params; no inference cost if only the last is exported |

### Verdict
- **GT:** revisit together with DC-F-12 (per-layer heads are the usual companion of refinement).
- **1v5r:** keep (no inference difference if earlier layers' heads are pruned from the export; inference: unused outputs are dropped by the graph since only decoded last-layer boxes are returned, `SD/head.py:635-659`).

### Improvement options
1. **GT: per-layer regression heads with refinement.** Experiment: per-layer error curve vs shared.

### How to observe it in the workbench
"Decoder evolution" card.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-13` and `FH:1365-1485`, make `PredictionHead` optionally per-layer (ModuleList) while keeping checkpoint compatibility for the shared variant."

---

## DC-F-14: Box parameterisation

**Code:** `FH:1464-1474` (outputs), `FH:465-468` (decode: `exp`, quaternion), `XT/geometry/transformation/quaternion.py:72-103`; targets `MM/utils/bbox.py:366-379` (doc 06) · **Config:** `num_classes` (4 parent classes, `TC:328`)

### What is implemented
Per token and layer: centre $r + \mathrm{clip}(\Delta,\pm10)$ m; log size (targets $[\log l, \log w, \log h]$, doc 06 line 19; the head docstring says "(log(w), log(l), log(h))", `FH:1445`, candidate C-7); $(\sin\psi, \cos\psi)$ unnormalised, regressed independently with L1 (doc 06), normalised only at decode via a half-angle quaternion formula chosen for Qualcomm (`quaternion.py:74-96`); velocity $(v_x, v_y)$, acceleration $(a_x, a_y)$, yaw rate; 3 vehicle lights x 3 states (loss weight 0, doc 06). No velocity $z$, no per-box uncertainty.

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** residual centre, log size, (sin, cos), motion | CenterPoint (Yin et al., CVPR 2021); DETR3D/Sparse4D-style heads | Standard; smooth; motion directly usable by tracking | (sin, cos) not tied to unit circle; no uncertainty; no IoU-type loss |
| Bin + residual yaw | PointRCNN-style | Robust to flips | More outputs/loss terms |
| Add aleatoric uncertainty (Laplace scale per coordinate) | "Multi-Task Learning Using Uncertainty..." style per-box NLL; many offboard labellers | Review triage, calibrated GT acceptance | Extra outputs and NLL tuning |

### Verdict
- **GT:** keep, and add per-box uncertainty for label triage (ROADMAP P2-2).
- **1v5r:** keep; the decode path is already QNN-optimised.

### Improvement options
1. **GT: Laplace NLL heads** on centre/size/yaw. Experiment: correlation of predicted scale with actual error on manual labels.

### How to observe it in the workbench
Detections tab and FP/FN cards show size/yaw (`standard` capture computes yaw = atan2(sin, cos)). The norm of (sin, cos) is not captured (candidate: it may carry confidence information).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-14`, propose a Laplace-NLL uncertainty extension of `PredictionHead` and the matching loss in `SD/fusion_head_loss.py`, keeping the existing L1 terms."

---

## DC-F-15: Quality head (implemented, off)

**Code:** `FH:712,1019,1488-1522` (`QualityHead`); `SD/fusion_head_loss.py:842-917` (`_compute_quality_losses`) · **Config:** `predict_quality` (GT False / 1v5r False / default False, `SD/sparse_detection_parameters.py:207`); enabled only in tests

### What is implemented
Sparse4D-v3-style auxiliary head: per layer, centerness and yawness logits from the tokens. Targets (no-grad): $c^* = \exp\!\big(-\|\hat p - p\| / (\sigma_0 + \sigma_r\|p\|)\big)$ (range-relative scale, a deliberate deviation from Sparse4D v3, `:857-858`) and $y^* = [\cos\angle(\hat\psi,\psi) > 0]$; BCE and Gaussian focal loss on matched predictions only (`:888-910`). The logits are trained but do not influence decoded scores (`SD/sparse_detection_parameters.py:169-170`). The head receives the non-detached decoder outputs (`FH:1019`), so although the targets are detached, the quality loss back-propagates into the decoder, contrary to the docstring "the quality losses only train the quality head" (`SD/fusion_head_loss.py:856`) (candidate C-4). Enabling it reportedly KeyErrors in UW loss weighting (F-22).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented (off):** centerness + yawness, positives only | Sparse4D v3 (Lin et al., 2023 tech report) | Localisation-aware confidence; cheap | Unused at decode; positives-only training gives unconstrained values on negatives |
| IoU/quality-aware classification targets | VarifocalNet (Zhang et al., CVPR 2021); IoU-Net (Jiang et al., ECCV 2018) | One score that is both classification and localisation | Changes the classification loss |
| Score = cls x quality at decode | Sparse4D v3 | Better ranking for NMS-free top-k | Needs calibration |

### Verdict
- **GT:** change: enable (after F-22) and use $s = \sigma(\ell)\cdot\sigma(c)^{\alpha}$ for ranking and acceptance thresholds; GT acceptance depends on confidence being tied to localisation (ROADMAP P2-1).
- **1v5r:** revisit: two outputs per token on the last layer is cheap; the benefit is better top-k ranking and tracker birth decisions, but the tracker thresholds (0.35/0.25) would need retuning.

### Improvement options
1. Fix F-22, enable `predict_quality`, decide whether to detach the head input (documented intent) or keep joint training. Experiment: ECE of the score vs TP rate; AP with combined score.

### How to observe it in the workbench
Not captured (quality logits are not part of capture). Overview tab calibration plot would show the effect.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-15`, `FH:1019,1488-1522` and `SD/fusion_head_loss.py:842-917`, find why enabling `predict_quality` fails in UW loss weighting (F-22) and propose the fix plus a decode-time combined score behind a flag."

---

## DC-F-16: Token halting (implemented, off)

**Code:** `SD/transformer.py:53-63,99,150,204-211,289-320`; `XT/nn/blocks/token_halting.py:19-117`; `XT/nn/blocks/skip_attention.py:77-80,153-176`; `XT/nn/blocks/sliced_multihead_attention.py:246-252,424-445` (`log_score` bias) · **Config:** `num_surviving_queries_per_layer` (None everywhere, `SD/sparse_detection_parameters.py:84`)

### What is implemented
Per layer, a small MLP on the first 32 channels scores tokens; a straight-through top-k mask keeps `num_surviving_queries`; halted tokens are down-weighted as keys through $\log(\text{score} + 10^{-6})$ added to attention logits, and their output is replaced by the layer input (`SD/transformer.py:207`). DN queries are never halted. Halting requires `temp_memory is None` (true with 1 memory frame, `SD/transformer.py:289-292`). All tensors keep full size: cross-attention, FFN and the prediction head still run on every token, so there is no FLOP saving in this code path (derived from the code). Halting losses reportedly KeyError in UW weighting (F-22).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented (off):** soft masking, full tensors | A-ViT (Yin et al., CVPR 2022) style halting | Export-static shapes; differentiable | No compute saving without gather/scatter |
| Hard pruning (gather top-k tokens) | Sparse DETR (Roh et al., ICLR 2022) encoder sparsification | Real savings | Dynamic gather; scatter back for memory/tracking |
| Fewer queries | (config) | Simplest | Recall |

### Verdict
- **GT:** keep off (no latency budget; risk of losing recall).
- **1v5r:** revisit only with real pruning (static-k gather after layer 1-2); otherwise the soft version only adds ops.

### Improvement options
1. **1v5r: static top-k gather** (k fixed, e.g. 320 of 480) after layer 1; scatter back last-layer tokens for memory. Experiment: QNN latency vs AP and track continuity.

### How to observe it in the workbench
Not captured (no halting in GT).

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-16` and `XT/nn/blocks/token_halting.py`, sketch a static-k token gather after decoder layer 1 for the 1v5r head that keeps all memory slots and returns full-size outputs for tracking."

---

## DC-F-17: Modality dropout as fusion regulariser

**Code:** `SD/head.py:829-1006` (`ModalityDropout`), `:558-566` (call and GT FOV filter), `:392,440-441,516-519` (zeroing), `:446-451` (radar-head guard), `:795-826` (`filter_fusion_gt_to_camera_fov`) · **Config:** `ModalityDropoutParams` (GT p 0.1, steady 11, droppable all active = camera or lidar, `TC:443-445`; 1v5r p 0.1, `droppable_modality_indices=(1,)` radar only, `filter_gt_to_camera_fov_on_radar_dropout=True`, `R1/model.py:355-357`, `S1/model.py:380-385`)

### What is implemented
Every 11 calls (per process): draw $u_b \sim U(0,1)$, drop sample b iff $u_b \ge 1 - p$ and $u_b \ne \min_b u$; choose one droppable modality uniformly for the whole batch (`SD/head.py:927-946`). Dropped features are zeroed **before** the head embedders, so dropped lidar/radar become constant BN-bias maps and dropped cameras give $\mathrm{ReLU6}(e_m)$ (DC-F-02). In 1v5r, when radar is dropped the fusion GT of that sample is restricted to camera-visible boxes (FC1 FOV), so the camera-only model is not asked to detect objects it cannot see. The radar auxiliary head is skipped only if radar is dropped for **all** samples (`SD/head.py:446-451`); since training always keeps the minimum-$u$ sample (`:930`), this guard never triggers in training, so per-sample-dropped radar still produces radar-head proposals from zeroed features that enter the 1v5r query pool (32 radar queries) (candidate C-1). With batch size 1 nothing is ever dropped (`values != values.min()` is always False) (candidate C-2, minor).

### Options
| Option | Used by | Pros | Cons |
|---|---|---|---|
| **Implemented:** whole-modality dropout, p 0.1, per batch | ModDrop (Neverova et al., TPAMI 2016); robustness training in TransFusion/BEVFusion (Liang et al., NeurIPS 2022); MetaBEV (Ge et al., ICCV 2023) | Prevents reliance on one sensor; trains degraded modes | Zero input != absent input (DC-F-02); one modality per batch; per-process schedule |
| Per-sensor / per-region dropout (single camera, sector of radar) | robustness benchmarks; ROADMAP P3 "counterfactual robustness" | Matches real failures (one camera blinded) | More configuration |
| Learned "missing modality" tokens instead of zeros | MetaBEV-style handling | Explicit absent state | Extra parameters |

### Likely motivation (inference)
For 1v5r the deployed system must survive radar outages and the rear sector is radar-only; dropping radar (not the single camera) with GT restricted to the camera FOV is a deliberate, sensible design. GT inherited the generic setting; offline GT always has lidar, so lidar dropout there regularises against lidar dominance rather than modelling failures.

### Verdict
- **GT:** revisit: lidar dropout at 10% spends training on a lidar-less regime the labeller never sees; per-camera dropout (blind single cameras) is more relevant to label quality. Keep a small rate so camera features keep learning (camera focal heads are off, `GT/model.py:299`, so cameras get gradient only via fusion).
- **1v5r:** keep, but fix the radar-head guard (per-sample) so dropped samples do not contribute degenerate radar proposals, and make "dropped" an explicit zero after embedding (DC-F-02).

### Improvement options
1. **1v5r: per-sample radar-query masking** when radar is dropped (set proposals to the origin/zero score for dropped samples, as done for below-threshold proposals at `SD/head.py:299-304`). Effect: cleaner query pool during dropout (hypothesis). Experiment: radar-query recall vs proposals on dropped samples; AP under simulated radar outage.
2. **GT: replace lidar dropout by per-camera dropout** (p 0.1 per camera). Experiment: AP with one camera masked at test time; FP at FOV borders.
3. **Both: zero after embedding** (mask) instead of before. Ties to DC-F-02.

### How to observe it in the workbench
Not directly (dropout is training-only). Test-time ablations (masking one modality at inference via `drop_*_in_inference`) can be compared in the Compare tab.

### Ask an assistant
- "Using `docs/design_study/fusion_decoder/README.md#dc-f-17` and `SD/head.py:423-499,892-946`, propose a per-sample fix so that radar queries for samples with radar dropped are neutralised (zero score, origin position) without changing ONNX shapes; add a unit test with a batch where only one sample is dropped."

---

## Ranked improvement opportunities (this area)

| Rank | Item | Consumer | Records | Cost | Expected effect (hypothesis) |
|---|---|---|---|---|---|
| 1 | Validity-mask camera contributions after the embedder (F-10), zero-after-embedding for dropped modalities | both | DC-F-02, DC-F-17 | small, retrain | fewer FOV-border FPs/FNs; cleaner degraded modes |
| 2 | Multi-point (keypoint) sampling with learned softmax weights after fixing F-16, plus detached iterative refinement | GT | DC-F-05, DC-F-06, DC-F-12 | medium | better size/yaw for long objects, lower mATE |
| 3 | Per-query sensor gating (`compute_weights`, `avoid_softmax`) with correct initial scale; FFN 2048 -> 1024 to pay for P = 2 | 1v5r | DC-F-06, DC-F-09, DC-F-05 | small-medium, QNN check | better camera/radar arbitration at FOV borders at equal latency |
| 4 | Remove/mask FFN BatchNorm statistics (F-18); make decoder checkpointing configurable (F-40/F-50) | GT (1v5r: masked BN) | DC-F-09, DC-F-10 | small | train/eval consistency; faster GT training |
| 5 | Exact deformed-cylinder projection for TV (F-11), gated by a measurement | GT | DC-F-04 | small-medium | better near-range TV evidence |

Further: lidar BEV heatmap proposals (DC-F-01, ROADMAP P1-1), a middle lidar level (DC-F-07), quality head for calibrated GT acceptance (DC-F-15), radar-query neutralisation under dropout (DC-F-17).

## Candidate findings (new in this study; not yet in `11_findings.md`)

Status: code read at the cited lines; impact not measured. To be assigned F-numbers by the findings register owner.

| ID | Cat | Finding | Evidence |
|---|---|---|---|
| C-1 → F-56 | BUG | Radar-head skip guard `radar_dropout.all()` can never be True in training because `ModalityDropout` always keeps the min-$u$ sample; per-sample-dropped radar still produces radar-head proposals from zeroed features that enter the 1v5r query pool | `SD/head.py:446-451,473`; `SD/head.py:930` |
| C-2 → F-57 | BUG (minor) | `ModalityDropout` never drops anything at batch size 1 (`values != values.min()` is False for the only sample) | `SD/head.py:929-930` |
| C-3 → F-63 | ARCH | Radar analogue of F-10: dropped radar is zeroed before the BN embedder (constant map), and the 1v5r post-sampling expander `Conv2d(64, 256)` has a bias, so zero (out-of-range) samples contribute $b_{r2}$ | `SD/head.py:169-176,440-441,481-485` |
| C-4 → F-78 | DOC/ARCH | Quality-loss docstring says the losses "only train the quality head", but `QualityHead` gets non-detached decoder outputs, so quality gradients reach all decoder layers | `SD/fusion_head_loss.py:853-856`; `FH:1019` |
| C-5 → F-79 | CFG | Inconsistent defaults for the weighted path: layer params `cross_attn_compute_weights=True`, `avoid_softmax=True` vs module defaults `compute_weights=True`, `avoid_softmax=False`, `num_deformed_points=13`, `bias=1.0`; switching `compute_weights` changes the aggregate scale from sum to mean (factor M·P) | `SD/sparse_detection_parameters.py:55-56,64`; `DCA:482-490,395,416-436,607-610` |
| C-6 → F-80 | DOC | `PositionPredictor` docstring "single coordinates are computed to allow separate quantization ranges" does not match the single `Linear(C, 3P)` | `DCA:165-182,196` |
| C-7 → F-80 | DOC | `PredictionHead` docstring gives size order (log w, log l, log h); targets are (log l, log w, log h) | `FH:1445`; `MM/utils/bbox.py:366-379` (doc 06) |
| C-8 → F-81 | PERF | 1v5r FFN width 2048 is 8x C = 256 (dataclass default never adapted); ~63% of decoder MACs (derived) | `SD/sparse_detection_parameters.py:57`; `TC:333` |
| C-9 → F-82 | ARCH | Token halting saves no compute: halted tokens are only masked as keys and their outputs restored; cross-attention, FFN and heads still run on all tokens | `SD/transformer.py:150,204-207`; `XT/nn/blocks/skip_attention.py:153-165` |

Already-registered findings confirmed or refined here: F-10 (also triggers outside the single-camera FOV for every 1v5r rear query), F-12, F-13 (plus: the hard clip removes the gradient of $W_{pos}$ beyond ±10 m), F-16 (verified at `DCA:601-604` vs `:451-465`), F-18, F-40, F-48, F-50.

## Open questions
- Real TV image sizes and focal lengths (needed for F-11 pixel-error and small-object cell estimates).
- Whether earlier-layer prediction-head ops survive in the exported 1v5r graph (the base quant overrides list `_reg_*(_[2-5])?` variants, `SDT/definitions.py:59`).
- QNN latency of `grid_sample` vs MatMul on the target SoC: decides whether P or FFN width is the better place to spend budget in 1v5r.
- Exact 1v5r radar half-res grid size (derived [288, 96] at 1.0 m; confirm from the DRO_RELEASE encoder).

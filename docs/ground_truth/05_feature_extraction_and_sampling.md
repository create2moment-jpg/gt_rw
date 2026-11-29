# 05 Feature extraction and sampling

How sensor features are produced, embedded and sampled by the GT fusion head (`sparse_detection_temporal_ground_truth_loomy`), and where this design can fail. Static analysis of the read-only reference project; `path:line` relative to the reference root; **(inference)** = not directly verified. Impact statements in section 7 are **hypotheses**, each with a proposed measurement.

Aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `XT/` = `xtorch/src/xtorch/`, `DCA` = `SD/deformable_cross_attention.py`.

GT values: C = 512, N_tok = 1152 at eval (P_dn + 1152 in training), 4 decoder layers, P = 1 point, M = 7 sampled maps (5 cameras + 2 lidar levels). Module details are in `03_module_reference.md`.

---

## 1. Feature levels

| Map | Sensor | Stride | Cell size | Channels at encoder output | Shape | Frame / axes | Source |
|---|---|---|---|---|---|---|---|
| TV_0..TV_3 | 4 TV cameras | 16 px | 16 px | 64 | [B, 64, H_TV/16, W_TV/16] each | image (v, u) | `GT/model.py:266-275`; `MM/components/camera/vision_multiview_camera_backbone.py:78-88,160-161` |
| FC1 | front camera | 8 px | 8 px | 64 | [B, 64, H_FC1/8, W_FC1/8] | image (v, u) | `GT/model.py:276-282` |
| LID_s4 | REF_LIDAR | 4 pillars | 0.5 m | 64 | [B, 64, 576, 192] | BEV (x, y) | `GT/model.py:406-419`; `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:388-396` |
| LID_s32 | REF_LIDAR | 32 pillars | 4 m | 64 | [B, 64, 72, 24] | BEV (x, y) | same |
| RAD_q (5v5r1l) | radar | quarter-res | 1.0 m (inference) | 64 | [B, 64, 288, 96] (inference) | BEV (x, y) | `GT/model.py:294,421-430`; `MM/components/radar/deep_radar_encoder.py:138-141,155,170-172` |

- Camera image sizes H, W are taken at runtime from the reference view (`MM/components/camera/vision_multiview_network.py:265,287-292`) and are not in the config files read so far (open question). The cylindrical camera model receives the same `image_size`, so normalization stays consistent with the feature map as long as H and W are divisible by the stride (inference).
- Pillar grid: 2304 x 768 cells at 0.125 m over x [-96, 192], y [-48, 48] (`MM/configs/geometry.py:124-131`; `MM/components/lidar/definitions.py:102-109`). 2304 and 768 are divisible by 32, so all levels align exactly with the detection range.
- Lidar UNet computes stride heads 2, 4, 8, 16, 32; only 4 and 32 are returned (`MM/components/lidar/lidar_encoder.py:77-86,156-160`).
- Lidar stride-head activation is `hard_swish` (`MM/components/lidar/lidar_unet.py:136-141`); camera final conv activation is ReLU (`GT/model.py:270,277`).

## 2. Projection layers and where they run

| Sensor | Projection | Applied | Shape before -> after | Source |
|---|---|---|---|---|
| Camera | `CameraEmbedder`: 1x1 conv 64->512 (no bias) + `CalibEmbedder` vector, ReLU6 | **after** sampling, on [B,64,1,N_tok] | [B,64,1,N_tok] -> [B,512,1,N_tok] | `SD/head.py:398,773-792`; `DCA:687-701` |
| Lidar | `ConvBnAct2d` 64->512, ReLU6 (one module for both strides) | **before** sampling, on full maps | [B,64,576,192] -> [B,512,576,192]; [B,64,72,24] -> [B,512,72,24] | `SD/head.py:177,515-524` |
| Radar | `ConvBnAct2d` 64->512, ReLU6; post-sampling Identity | before sampling | [B,64,288,96] -> [B,512,288,96] (inference) | `SD/head.py:169-176,481-485` |

Consequences:
- The 1x1 conv is linear and bilinear interpolation is linear, so for cameras $W_c\,\mathrm{bilinear}(F,\bar u,\bar v) = \mathrm{bilinear}(W_cF,\bar u,\bar v)$. What changes with the order is where the non-linearity, the calibration add and the zero padding happen: for cameras ReLU6 and $e_{cam}$ are applied to the interpolated (possibly zero-padded) value; for lidar the zero padding is applied to already-activated features. This is the root of the out-of-view leak (section 7.1).
- Cost (derived): lidar s4 embedding = 110,592 cells x 64 x 512 = 3.62 GMAC per sample per frame; s32 = 56.6 MMAC; camera post-sampling embedding = 1152 x 64 x 512 x 5 cameras x 4 layers = 0.75 GMAC (training adds P_dn tokens). The lidar pre-embedding dominates (F-17).

## 3. Reference points: normalization and denormalization

Detection range (box space): $r_{min}=(-96,-48,-5)$, $r_{max}=(192,48,5)$, $r_{range}=(288,96,10)$ m (`TC:376-383`; `SD/fusion_head.py:723-730`).

| Query type | Normalized reference $\rho\in\mathbb{R}^3$ | Constraint | Source |
|---|---|---|---|
| Learned (896) | `nn.Parameter(torch.rand(896,3))` | init U[0,1)^3, then unconstrained | `SD/fusion_head.py:721,922` |
| DN (P_dn, train) | $(\tilde c - r_{min})/r_{range}$ | clamped to [0,1] | `SD/denoising.py:295-296` |
| Memory (256) | $(\hat p - r_{min})\odot r_{range}^{-1}$ | **no clamp** | `SD/fusion_head.py:1322` |
| Radar proposals (off) | same, clamped [0,1] | clamp | `SD/fusion_head.py:781-782` |

- Positional embedding uses the normalized $\rho$ (`SD/fusion_head.py:923-925,971,1323`).
- Denormalization, once per frame: $r = \rho\odot r_{range} + r_{min}$ (`PositionRescaler`, `SD/fusion_head.py:84-100,991`). The same metric $r$ [B, N_tok, 3] is passed to all 4 layers (`SD/fusion_head.py:1001`; `SD/transformer.py:311`) and to the prediction head (`SD/fusion_head.py:1018`).
- Box centre per layer: $p_\ell = r + \mathrm{clip}(\Delta_\ell, -10, 10)$ m (`SD/fusion_head.py:1468`).

## 4. Sampling offsets

$$x^{(\ell)}_{samp} = r + W^{(\ell)}_p\,(q^{(\ell)}_1 + \mathrm{pos}) + b^{(\ell)}_p \in \mathbb{R}^3\ \text{(metres, vehicle frame)}$$

- $q^{(\ell)}_1$ is the query after self-attention and LayerNorm1 of layer $\ell$ (`SD/transformer.py:188-193`); pos is the fixed positional embedding.
- One `Linear(512 -> 3)` per layer (P = 1), bias init $U(-2,2)$ m per axis (`DCA:171-200`; `SD/transformer.py:74`). Weight init is PyTorch default (inference: kaiming-uniform, bound $1/\sqrt{512}$).
- No bound, no tanh: the offset can move the point anywhere, including outside every sensor's support.
- The same 3-D point is used for all sensors; z matters only for cameras (BEV projection drops z, `DCA:356`).

## 5. Projection to each sensor

### 5.1 Cameras (cylindrical)

Extrinsics are camera -> vehicle (3x4); the inverse is applied element-wise (`DCA:203-230`):

$$\begin{pmatrix}x_c\\y_c\\z_c\end{pmatrix} = R^\top\left(\begin{pmatrix}x_v\\y_v\\z_v\end{pmatrix} - t\right)$$

Projection with $z'_c=\max(z_c, 0.5)$ (`DCA:273-284`):

$$u = u_0 + f_u\arctan\frac{x_c}{z'_c},\qquad v = v_0 + f_v\frac{y_c}{\sqrt{x_c^2+z'^2_c}}$$

Normalization and validity (`DCA:287-290`):

$$\bar u = \frac{u}{W/2}-1,\quad \bar v = \frac{v}{H/2}-1,\quad \bar u \leftarrow \begin{cases}\mathrm{clamp}(\bar u,-1.1,1.1) & z_c > 0.5\\ 1.1 & \text{otherwise}\end{cases},\quad \bar v\leftarrow\mathrm{clamp}(\bar v,-1.1,1.1)$$

Validity rule: the only explicit check is $z_c > 0.5$ m. Points outside the image horizontally or vertically are not flagged; they land in [1, 1.1] or are clamped there and `grid_sample` zero padding returns (partly) zero. With `align_corners=False` the continuous feature index is $i_u = u/s - 0.5$, so $\bar u = 1.1$ maps to $1.05\,W_f - 0.5$, which is fully outside for $W_f \ge 10$ cells (derived).

Geometric reach (derived): for a point at horizontal distance $\rho$ and azimuth $\theta$ from the optical axis, $z_c \approx \rho\cos\theta$ (ignoring pitch), so it is sampleable only if $|\theta| < \arccos(0.5/\rho)$: 60° at 1 m, 75.5° at 2 m, 87.1° at 10 m. Image regions beyond ±90° azimuth can never be sampled (inference: relevant if TV lenses exceed 180° FOV).

TV cameras: the encoder's model is `DeformedCylindricalCameraModel` (`MM/components/camera/definitions.py:26`), but the head rebuilds it as `CylindricalCameraModel` (`SD/head.py:214,374-382`). The deformed model equals the cylinder for elevation $|\alpha| \le \alpha_{cut}$ and switches to shifted spherical projections above and below (`XT/camera_models/deformed_cylinder.py:219-260`), $\alpha = \operatorname{atan2}(y_c, \sqrt{x_c^2+z_c^2})$.

Shapes: points [B,1,N_tok,3] -> per camera $(\bar u,\bar v)$ [B,1,N_tok,2] (`DCA:333-342`). Intrinsics/extrinsics are per camera [B,1,1,·] slices (`SD/head.py:377-382`; `DCA:41-78`).

### 5.2 BEV (lidar, radar)

$$\bar x = \frac{2(x-x_{min})}{x_{max}-x_{min}}-1 = \frac{x+96}{144}-1,\qquad \bar y = \frac{2(y-y_{min})}{y_{max}-y_{min}}-1 = \frac{y+48}{48}-1$$

implemented with folded constants (`DCA:348-356`). The grid is stacked as $(\bar y, \bar x)$ (`DCA:358`) because `grid_sample` reads `grid[...,0]` as the W (last) axis and `grid[...,1]` as the H axis, and the BEV maps are [B, C, X, Y] (`XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:395-396`). With `align_corners=False`, the continuous cell index is $i_x = (x - x_{min})/\mathrm{res} - 0.5$, i.e. cell centres at $x_{min} + (i+0.5)\,\mathrm{res}$ (derived), with res = 0.5 m (s4) and 4 m (s32). Both lidar levels reuse one grid (`DCA:697-701`). Radar uses the same detection range (`SD/head.py:483`) and the same transform. Outside the range: zero padding gives 0 (no leak, because lidar/radar embedding happened before sampling).

## 6. Sampling and aggregation

Per query and layer: 1 3-D point -> 7 bilinear samples (5 camera, 2 lidar); per frame at eval 1152 x 4 x 7 = 32,256 samples.

```mermaid
flowchart LR
  Q["q1 + pos [B,N,512]"] --> PP["PositionPredictor<br/>r + Linear(512->3)"]
  R["r metres [B,N,3]"] --> PP
  PP --> X["x_samp [B,1,N,3]"]
  X --> C5["5 x camera: R^T(x - t), cylinder,<br/>u,v normalize, z>0.5 rule"]
  X --> BEV["BEV: affine normalize, swap to (y,x)"]
  C5 --> GS1["grid_sample 64ch -> [B,64,1,N]"] --> CE["CameraEmbedder<br/>ReLU6(Wc f + e_cam) -> [B,512,1,N]"]
  BEV --> GS2["grid_sample s4, s32 (pre-embedded 512ch)"]
  CE --> CAT["concat 7 x 512 -> [B,3584,1,N]"]
  GS2 --> CAT
  CAT --> RC["ReduceConv1x1 SUM (frozen)"] --> OP["output_proj + dropout + residual"]
```

Fixed-sum path used by GT (`compute_weights=False`, `TC:338`; `DCA:603-610`; `XT/nn/blocks/reduce_conv.py:59-71`):

$$f = \sum_{m=1}^{5}\mathrm{ReLU6}\big(W_c\,\mathcal{B}(F^{cam}_m,\bar u_m,\bar v_m) + e_m\big) + \sum_{l\in\{4,32\}}\mathcal{B}\big(\mathrm{ReLU6}(\mathrm{BN}(W_l F^{lid}_l)),\bar y,\bar x\big),\qquad q_2 = q_1 + \mathrm{Drop}(W_o f + b_o)$$

Weighted path (not used in GT, `DCA:383-466,616-649`): an `AttentionPredictor` would produce per-head weights from `query` (+ camera embedding for camera maps), activated by ReLU6/count (`avoid_softmax=True` default, `SD/sparse_detection_parameters.py:64`) or softmax, then a per-head weighted sum. With P > 1 the feature order (point-major, `DCA:601-604`) and the weight order (map-major, `DCA:455-465`) differ (F-16).

Head count: `cross_attn_num_heads = 8` is stored (`DCA:511`) but unused on the fixed-sum path.

---

## 7. Failure-mode analysis

Each item: mechanism (verified code), hypothesis (impact, not verified), measurement.

### 7.1 Out-of-view camera leak (F-10)

Mechanism: when a camera cannot see the sampling point ($z_c \le 0.5$, outside the image, camera dropped by `ModalityDropout` at `SD/head.py:392`, or sample marked invalid at `MM/components/camera/vision_multiview_network.py:361-367`), `grid_sample` returns 0 (`DCA:687-695`) and `CameraEmbedder` returns $\mathrm{ReLU6}(e_m) \neq 0$ (`SD/head.py:790-791`). The fixed sum adds this vector for every such camera. A typical query is visible in 1-2 of the 5 cameras (inference), so 3-4 leak terms enter $f$.

Hypotheses:
- H-10a: the leak acts as a visibility-dependent bias that the model partly absorbs (it is constant per camera for a fixed rig), but it varies with which cameras see the query, so features near FOV boundaries and overlaps are shifted, which could raise FP/FN rates there.
- H-10b: under camera dropout or a failed camera at inference, all queries receive $\sum_m \mathrm{ReLU6}(e_m)$, a state seen in training only ~10% x share-of-camera-drops of the time.

Measurements:
1. Forward hook on each camera embedder output and on `grid_sample` inputs/outputs; per query and layer log $\|s_m\|$, a validity flag ($f_m = 0$) and the share $\|s_m\| / \|f\|$. Report the share of leak terms in $\|f\|$ by number of visible cameras.
2. Stratify TP/FP/FN (evil matching) by number of cameras that see the box centre and by distance to the nearest FOV border.
3. Controlled fix test: fine-tune with $s_m := 0$ when invalid (mask after embedding) and compare mAP overall and in boundary strata.

### 7.2 Deformed cylinder vs cylinder for TV (F-11)

Mechanism: TV features come from deformed-cylinder images, but sampling uses the plain cylinder (`SD/head.py:214,374-375`). The two agree for $|\alpha| \le \alpha_{cut}$ and differ beyond (`XT/camera_models/deformed_cylinder.py:228-260`). The error therefore grows with elevation angle, i.e. for points close to the camera and well above or below its height (inference).

Hypothesis H-11: near-range objects in TV views (tens of centimetres to a few metres from the vehicle, or tall objects close by) are sampled at a vertically displaced location, so TV contributes wrong features to near-range queries; far-range points are unaffected.

Measurement: with real TV calibrations, project a 3-D grid (x, y over the BEV range near the vehicle, z in [-1, 3] m) with both `get_cylindrical_projection` (`XT/camera_models/cylinder.py:74-122`) and `get_deformed_cylinder_projection`; map pixel error to feature cells (divide by 16) and report the fraction of GT box centres and of captured sampling points with error > 0.5 cell, by range. Then compare near-range AP between the current setting and `_map_deformed_cylinder_to_cylinder = False` (requires implementing the deformed model in `CameraToImageCoordinates`, currently only cylinder at `DCA:268-295`).

### 7.3 Single sampling point, unweighted (F-12)

Mechanism: P = 1 (`SD/sparse_detection_parameters.py:55`), so each query gets 1 point per layer, 4 per frame, each giving one bilinear sample per map. No learned per-map weights (`compute_weights=False`).

Hypothesis H-12: extent and orientation of large objects (trucks, buses, trailers) are estimated from features around one location; dimension and yaw errors should grow with object length, and lidar s32 (4 m cells) has to carry the extent information.

Measurement: from evil matches, regress dimension and yaw error on GT length and range; capture sampling points and report the distance from each sampling point to the GT centre and whether it lies inside the GT box. Experiment: P = 4 with `compute_weights=True` after fixing F-16.

### 7.4 No iterative refinement (F-13)

Mechanism: the anchor $r$ is fixed for all layers (`SD/fusion_head.py:991,1001`; `SD/transformer.py:311`); each layer's box is $r + \mathrm{clip}(\Delta_\ell,\pm10)$ (`SD/fusion_head.py:1468`) and is never fed back. Sampling points do differ per layer, because every layer predicts its own offset from the updated query (section 4); tracked queries are refined across time through memory (`SD/fusion_head.py:1096,1322`).

Hypothesis H-13: when the anchor is far from the object, later layers cannot centre their sampling on the previous estimate, limiting localization accuracy for new (not yet tracked) objects; objects farther than 10 m per axis from every anchor cannot be reached by learned queries in their first frame.

Measurement: per-layer centre error of matched queries (all 4 layers are in `FusionHeadOutput`, `SD/fusion_head.py:1144-1162`), split into learned vs memory slots ([0, 896) vs [896, 1152)); fraction of matched predictions with any $|\Delta|$ at the ±10 m clip; distance between layer-$\ell$ sampling point and layer-$(\ell-1)$ predicted centre.

### 7.5 Unconstrained reference points (F-14)

Mechanism: learned $\rho$ has no sigmoid or clamp (`SD/fusion_head.py:721`); memory $\rho$ is not clamped (`:1322`); the query embedder was only trained on whatever values appear.

Hypothesis H-14: some learned anchors drift outside [0,1]^3 (dead or out-of-range queries), and memory tokens for objects that left the range get OOD positional embeddings.

Measurement: from a checkpoint, histogram of the 896 learned anchors per axis, fraction outside [0,1], anchor density over (x, y); coverage test: for each GT centre in the val set, whether some anchor lies within ±10 m per axis; at runtime, fraction of memory tokens with $\rho \notin [0,1]^3$ and their scores.

### 7.6 Small-object resolution limits

Mechanism (derived numbers):
- TV stride 16: one feature cell spans $\Delta\theta = 16/f_u$ rad. An object of width $w$ at range $d$ covers $w f_u/(16 d)$ cells. Example with an assumed $f_u = 500$ px/rad (real TV value unknown): a 0.6 m pedestrian at 30 m covers 0.63 cell. FC1 has stride 8 (half the cell angle at equal $f_u$).
- Lidar s4: 0.5 m cells; a pedestrian footprint (~0.6 x 0.6 m) is about one cell, and a bilinear sample mixes a 2x2 cell (1 m) neighbourhood. Lidar s32: 4 m cells, a car is about one cell.
- Single point (7.3): there is no multi-point averaging that could compensate.

Hypothesis H-SO (small objects): recall for pedestrians and two-wheelers drops faster with range than for cars, and centre errors for small objects are bounded below by roughly half a lidar s4 cell when the camera is not informative.

Measurement: recall and centre error by class x range bin (evil distance bins, 5 m); compare with the `_lidar_only` and `_camera_only` variants to see which sensor limits small-object recall; repeat on night or rain subsets if tagged.

### 7.7 Other observations

- Shared lidar embedder BN across s4 and s32 (`SD/head.py:521`): hypothesis of train/eval statistic mismatch; measure per-level batch mean/var vs `running_mean/var` on a validation pass.
- Camera z sensitivity: offsets in z change camera samples but not BEV samples; with bias init ±2 m in z (`DCA:182`), early training samples cameras at wrong heights (inference). Measure the distribution of $x_{samp,z} - z_{GT}$ for matched queries per layer.
- Possible half-pixel convention offset between intrinsics and `align_corners=False` (at most 1/(2s) cell; inference, negligible at stride 8/16).

## Corrections to discovery notes

| Discovery claim | Correction | Evidence |
|---|---|---|
| "z <= 0.5 -> u = 1.1" is the validity rule | It is the only explicit rule; horizontal/vertical out-of-image points are handled implicitly by clamping to ±1.1 and zero padding; `v` is never validity-masked | `DCA:274,289-290` |
| F-11 "systematic projection error" for TV | Error is zero for elevation within the cut angle and non-zero only above/below it (spherical parts) | `XT/camera_models/deformed_cylinder.py:219-260` |
| "No iterative box refinement" | Anchors and boxes are not fed back, but each layer predicts a new sampling offset from its updated query, so sampling locations change per layer; tracked queries are refined over time | `SD/transformer.py:191-193`; `DCA:181,196-199`; `SD/fusion_head.py:1096,1322` |
| Out-of-view leak limited to invalid projections | Also triggered by camera modality dropout and invalid-sample zeroing | `SD/head.py:392`; `MM/components/camera/vision_multiview_network.py:361-367` |
| Radar map "~[B,64,288,96]" | Consistent with derivation: radar voxel 0.25 m (grid 1152 x 384), quarter-res stride 4 -> 1.0 m; still (inference) | `MM/components/radar/deep_radar_encoder.py:138-141,155`; `xcontract/src/xcontract/data/definitions/inputs.py:157-161` |
| Lidar map orientation "(inference) H = x" | Verified for lidar: voxelizer returns [B, C, X, Y] | `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:388-396` |

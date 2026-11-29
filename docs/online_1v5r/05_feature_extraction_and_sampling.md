# 05 Feature extraction and sampling: online 1v5r model

How the FC1 camera features and the radar BEV features of `sparse_detection_temporal_1v5r_loomy[_trifocal]` are produced, embedded and sampled by the fusion head, and where this can fail. Static analysis of the read-only reference project; `path:line` is relative to the reference root; **(inference)** = not directly verified; **(derivation)** = arithmetic on verified values. The impact statements in section 8 are **hypotheses**, each with a proposed measurement.

Mirrors `../ground_truth/05_feature_extraction_and_sampling.md`. Shared mechanics (cylindrical projection, BEV normalisation, fixed-sum aggregation) are restated only as far as 1v5r values change them. Module details are in `03_module_reference.md`, design options in `../design_study/1v5r/README.md` (DC-R-01, -02, -05, -06) and `../design_study/encoders/README.md` (DC-E-02, -11, -12, -13). Radar physics background is in `../sensors/radar.md`.

Aliases: as in `03_module_reference.md` (`MM/`, `SD/`, `V5/`, `TC/`, `QD/`, `RT/`, `FH`, `DCA`, `MME/`, `DRE/`, `RPV/`, `PPV/`, `EPS/`, `FPN/`, `CAMN/`, `CAMB/`, `ICFG/`, `ADEF/`, `RFT/`, `INP/`).

1v5r values: C = 256, N = 480 tokens at inference (32 radar + 256 learned + 192 memory), N_t = P_dn + 480 in training, 4 decoder layers, P = 1 point, M = 2 sampled maps (FC1 + radar HALF).

---

## 1. Feature levels

| Map | Sensor | Stride / cell | Channels | Shape | Frame / axes | Source |
|---|---|---|---|---|---|---|
| FC1 (mono) | FC1 L1-wide image 1280 x 2304 | 32 px | 64 | [B, 64, 40, 72] | image (v, u) | `TC:163-164`; `ICFG:23`; `RT/:1674-1677` |
| FC1 (trifocal) | fused far/mid/wide views; geometry of the wide-L2 view 640 x 1152 | 8 px of L2 (= "stride 32" of L0) | 64 | [B, 64, 80, 144] | image (v, u) of the wide-L2 view | `SDT:305`; `CAMN:68-75`; `ICFG:25-32` (inference on fused-map geometry, `03` §1) |
| Radar HALF | 5 radars, fused | 2 pillars = 1.0 m | 64 | [B, 64, 288, 96] | BEV [X, Y] over x [-96, 192], y [-48, 48] | `V5/model.py:238`; `INP:157-162`; `DRE:138-155,170-172`; `MME:336-341` |
| (Radar aux head grid) | from HALF | 2.0 m | 64 | [B, 64, 144, 48] after resize | BEV [X, Y] | `SD/task.py:551-555`; `SD/bev_auxiliary_head.py:57-61` |

### 1.1 Angular resolution of the FC1 map (derivation)

The metric FOV is ±55.8°, "computed with: fov = width / focal_length (cylinder)" (`V5/model.py:397-403`). Hence $f_u = W/\mathrm{FOV}$:

| | Image width W | $f_u$ (px/rad) | Feature cell | Cell angle | 0.6 m pedestrian at 50 m |
|---|---|---|---|---|---|
| Mono | 2304 (L1) | 2304 / 1.948 = 1,183 | 32 px | 1.55° | 0.44 cell |
| Trifocal | 1152 (L2) | 1152 / 1.948 = 591 | 8 px | 0.78° | 0.89 cell |

This assumes $u_0 = W/2$ and the cylinder model (inference). The trifocal map samples FC1 with twice the angular resolution of the mono map, at 4x the cells. Inside the far crop the content comes from the higher-resolution far view, but the sampling grid is still uniform at 0.78° (inference).

### 1.2 Camera encoder output values

ReLU6 at the final 1x1 conv (`CBK:45,84-94`; `CAMB:78-88`): range [0, 6], about 8-bit friendly. The exported camera graph output is the `Clip` node of `STRIDE_32/_net/_net.2` (`MM/configs/model/layer_name_sub_mappings.py:149-153`). Trifocal binds it to QNN key `vision_image_space_feats_2` (`:160-164`).

## 2. Projection layers and where they run

| Sensor | Projection | Applied | Shape before -> after | Source |
|---|---|---|---|---|
| FC1 | `CameraEmbedder`: 1x1 conv 64 -> 256 (no bias) + `e_cam`, ReLU6 | **after** sampling | [B,64,1,N_t] -> [B,256,1,N_t] | `SD/head.py:398,773-792`; `DCA:687-701` |
| Radar | (a) `ConvBnAct2d` 64 -> 64 ReLU6 on the full map | **before** sampling | [B,64,288,96] -> [B,64,288,96] | `SD/head.py:170,482` |
| Radar | (b) `Conv2d` 64 -> 256 with bias | **after** sampling | [B,64,1,N_t] -> [B,256,1,N_t] | `SD/head.py:172-176,484`; `DCA:687-701` |

Consequences:
- The radar path is "narrow non-linearity on the map, linear lift on the samples" (DC-R-02). Bilinear interpolation and the 1x1 conv are both linear, so the projector equals a 64 -> 256 conv on the embedded map followed by sampling. The design saves 4x map bandwidth and about 340 MMAC per frame compared with embedding the map at 256 channels (derivation: 288·96·64·(256-64)).
- Cameras: as in GT, ReLU6 and $e_{cam}$ act on the possibly zero-padded sample, which is the root of F-10 (section 6.1).
- Radar: zero padding outside the map gives $s_r = b_2$, the projector bias, not 0 (section 6.3).

## 3. Reference points: normalisation and denormalisation

Range: $r_{min} = (-96,-48,-5)$, $r_{range} = (288, 96, 10)$ m (`TC:376-383`; `FH:723-730`).

| Query type | Slots (inference) | Normalised $\rho$ | Constraint | Source |
|---|---|---|---|---|
| Radar (32) | [0, 32) | $(p_{radar} - r_{min})\odot r_{range}^{-1}$ | **clamped** [0, 1] | `FH:781-782` |
| Learned (256) | [32, 288) | `nn.Parameter(rand(256,3))` | unconstrained (F-14) | `FH:721,922` |
| Memory (192) | [288, 480) | $(\hat p - r_{min})\odot r_{range}^{-1}$ | no clamp | `FH:1322` |
| DN (P_dn, train) | prefix | noisy GT centre, normalised | clamped | GT doc 05 §3 |

Denormalisation once per frame (`FH:991`); the same metric anchor goes to all 4 layers and the prediction head. Radar proposals below the 0.01 score are placed at the origin (`SD/head.py:299-304`): $\rho = (96/288, 48/96, 5/10) = (1/3, 1/2, 1/2)$ (derivation).

Learned-anchor density: 256 anchors over 288 m x 96 m = one per 108 m², about 10.4 m spacing (DC-R-04). With the ±10 m clip (F-13), objects up to about 10 m per axis from an anchor are reachable in their first frame; radar queries cover objects that radar sees.

## 4. Radar point features, voxelisation and multi-sweep handling

### 4.1 Pipeline

```mermaid
flowchart LR
  L["Loomy radar loader<br/>xyz + v_r_og, rcs, delta_t, sensor id, generation<br/>(ADEF:62-68), <= 100k points (F-59)"] --> F["RFT FixedRadarDropout(FC1_MRR_CRF_CRR)<br/>keep 5R ids; mask GT outside FC1 ±60° ∪ radar FOVs<br/>(RFT:298-314)"]
  F --> V["valid-point mask (RPV:161-256)<br/>no NaN; latency cut; 6 newest scans/sensor;<br/>|v_r_og| <= 50; dt in [-0.6, 0]"]
  V --> P["pillar index floor((xy - min)/0.5 m), xy in grid<br/>(PPV:426-441)"]
  P --> FE["10 features per point (PPV:364-392)"]
  FE --> S["rank by delta_t (newest first),<br/><= 10 pts/pillar, <= 10,000 pillars (PPV:42-149)"]
  S --> N["min-max to [0,1], clip (RPV:258-296)"]
  N --> T["[B,100,100,100] + coords [B,10000,2]<br/>= QNN inputs radar_voxel_feat_enc / _coords"]
```

### 4.2 Feature table

| # | Feature (`DroGridFeatureIndex`, `RPV:41-58`) | Computed | Normalisation range (-> [0, 1], clipped) | Source |
|---|---|---|---|---|
| 0, 1 | `x_rel`, `y_rel` | pillar centre - point (`PPV:374-375`) | [-0.25, 0.25] m | `RPV:122-123` |
| 2, 3 | `x`, `y` | vehicle frame | x [-96, 192], y [-48, 48] | `RPV:124-125` |
| 4 | `z` | vehicle frame | [-15, 15] m (3x the radar volume z ±5, "range seems to not fit well for z yet") | `RPV:126-128`; `MM/configs/geometry.py:219-222` |
| 5 | `r` | $\sqrt{x^2+y^2}$ from the **ego origin**, not the sensor (`PPV:378`) | [0, hypot(192, 48)] = [0, 197.9] m | `RPV:129-130` |
| 6 | `n_points` | all valid points in the pillar (before the 10-point cap) | [0, 70] | `PPV:349-362`; `ADEF:87`; `RPV:131-133` |
| 7 | `v_r_og` | radial velocity over ground (ego-compensated Doppler) | [-50, 50] m/s | `ADEF:85`; `../sensors/radar.md` §3.6 |
| 8 | `rcs` | radar cross section | [-41.0, 35.2] dBsm | `ADEF:84` |
| 9 | `delta_t` | scan time relative to the reference | [-0.6, 0] s | `ADEF:78,86` |
| - | sensor id, generation | used only for filtering, sliced off (`RPV:150-152`) | - | `RPV:176-196` |

Not loaded: SNR, quality flags, raw radial velocity (F-60). The statistics "must match the values in PACE mono repo" (`ADEF:81-82`), so they are a deployment contract with the on-vehicle voxeliser.

Normalisation mask: a point slot is normalised only if not all of its 10 features are exactly 0 (`RPV:278`). Padding slots stay 0, which is also the encoding of "min value". A real point with, for example, `rcs = -41` and `v_r_og = -50` is indistinguishable per feature from padding, but not as a whole vector (inference: harmless).

### 4.3 Multi-sweep / `delta_t` handling

- Window [-0.6, 0] s (`ADEF:78`). Per sensor the 6 most recent distinct `delta_t` values are kept, after removing scans newer than the generation latency: Gen5 -0.08 s, Gen7 -0.01 s (`RPV:206-220`; `ADEF:79,93-96`). This "latency simulation" makes the evidence at least 80 ms old on Gen5 (`../sensors/radar.md` §2).
- Encoded value $\tilde t = (\Delta t + 0.6)/0.6$. Newest possible: Gen5 0.867, Gen7 0.983; oldest 0 (derivation). The same physical scan age thus has a different position in the generation mix of the training data, which the network can only learn implicitly (inference).
- Ego motion between scans is compensated upstream (inference, `../sensors/radar.md` §3.10). Object motion is not: a car at 20 m/s spreads over 0.5 s x 20 m/s = 10 m, about 10 HALF cells. `delta_t` per point (and its max inside a pillar through the max-pooled MLP) is the only cue to undo the smear.
- Pillar priority: `delta_t` descending (`RPV:154-158`). If more than 10,000 pillars are occupied, pillars whose newest point is oldest are dropped first; within a pillar the 10 newest points are kept.
- The latency filter and the fallback generation are in the host-side voxeliser. In QNN evaluation the voxels come from the same Python code before the graph (`RT/:1386`), so torch and QNN see identical inputs (inference).

### 4.4 From voxels to the HALF map

Scatter MLP 10 -> 32 -> 32 (ReLU6, max over points) onto 576 x 192 at 0.5 m (`EPS:270-281,472,483-508`); LH5ResNet (stem + 4 stages, maxpool downsampling) and a top-down FPN; fpn_2 = HALF at 1 m, 64 channels, ReLU6 output [0, 6] (`FPN:218-227,374-390`). `crop_feature_map_from_level=1` keeps HALF uncropped (`FPN:337-356`; `V5/model.py:239`). Top-down upsampling is bilinear with `align_corners=True` (`FPN:127-135`), which aligns corner cells rather than cell centres between levels. This causes a sub-cell misalignment, up to half a fine cell at the map borders (derivation, inference on effect).

## 5. Projection to each sensor

### 5.1 FC1 (cylindrical)

Same equations as GT (`../ground_truth/05` §5.1; `DCA:203-230,268-292`):

$$u = u_0 + f_u\arctan\frac{x_c}{z'_c},\quad v = v_0 + f_v\frac{y_c}{\sqrt{x_c^2+z'^2_c}},\quad z'_c=\max(z_c,0.5)$$

$$\bar u = \frac{u}{W/2}-1,\ \bar v = \frac{v}{H/2}-1;\quad \bar u \leftarrow \begin{cases}\mathrm{clamp}(\bar u,\pm1.1) & z_c>0.5\\ 1.1 & \text{otherwise}\end{cases};\quad \bar v\leftarrow\mathrm{clamp}(\bar v,\pm1.1)$$

1v5r specifics:
- **W, H**: mono 2304 x 1280; trifocal 1152 x 640 of the wide-L2 reference view (`CAMN:156,264-292`). Intrinsics/extrinsics come from the same view: trifocal "FC1 BEV projection is computed only based on FC1 wide view parameters" (`V5/model.py:133-136`; QNN slot 2, `MM/configs/model/layer_name_sub_mappings.py:199-202`).
- **Horizontal validity.** $|\bar u|\le1$ iff $|\arctan(x_c/z_c)| \le (W/2)/f_u = 55.8°$ (derivation). Points at azimuth 55.8°-61.4° from the optical axis give $\bar u\in(1, 1.1]$, which is a partly zero-padded bilinear sample. Beyond that the value is clamped to 1.1 and the sample is fully outside for map widths ≥ 10 cells (72 and 144 here). The 61.4° edge is derivation: $1.1 \cdot 55.8°$.
- **Behind / beside the camera.** $z_c \le 0.5$ m gives $\bar u = 1.1$ (invalid). For $\rho$ the horizontal distance, a point is sampleable only if $|\theta| < \arccos(0.5/\rho)$ (GT doc 05 §5.1), which is never binding inside ±55.8° beyond 0.9 m.
- **Vertical.** $\bar v$ is clamped, never masked. Points above or below the image rows are zero-padded like horizontal ones; near the vehicle, tall objects can be partially cut (inference).
- **Pinhole vs cylinder.** FC1 is cylindrical (`MM/components/camera/definitions.py:25`). The pinhole formula in the S1 comment (`V5/model.py:399`) is documentation only.

### 5.2 Radar BEV

$$\bar x = \frac{x+96}{144}-1,\quad \bar y = \frac{y+48}{48}-1,\quad \text{grid} = (\bar y,\bar x)$$

with folded constants (`DCA:345-359`), against the head `detection_range` (`SD/head.py:483`). The radar encoder layout is the same `FAR_RANGE_EXTENDED_BEV_LAYOUT` (`RT/:1384`; `MM/configs/geometry.py:49-56`), so the map extent and the normalisation agree. No assertion ties the two (the F-33 failure pattern applies if either is changed). With `align_corners=False` the HALF cell centres are at $x_{min} + (i+0.5)\cdot1$ m (derivation). The pillar grid assigns cell $i$ to $[x_{min} + 0.5i, x_{min} + 0.5(i+1))$ (`PPV:428-431`) and stride-2 maxpool keeps that alignment (inference). z is ignored for radar; it matters only for the FC1 sample.

## 6. Sampling and aggregation

Per query and layer: one 3-D point -> 2 bilinear samples (FC1, radar). Per frame at inference: 480 x 4 x 2 = 3,840 samples (GT: 32,256).

```mermaid
flowchart LR
  Q["q1 + pos [B,N,256]"] --> PP["PositionPredictor<br/>r + Linear(256->3), bias U(-2,2) m"]
  R["r metres [B,N,3]"] --> PP
  PP --> X["x_samp [B,1,N,3]"]
  X --> C1["FC1: R^T(x - t), cylinder,<br/>normalise by wide-view W,H; z>0.5 rule"]
  X --> BEV["BEV: affine normalise, swap to (y,x)"]
  C1 --> GS1["grid_sample 64ch -> [B,64,1,N]"] --> CE["CameraEmbedder<br/>ReLU6(Wc f + e_cam) -> [B,256,1,N]"]
  BEV --> GS2["grid_sample radar F' 64ch -> [B,64,1,N]"] --> RP["projector 1x1 64->256 (+bias)"]
  CE --> CAT["concat [B,512,1,N]"]
  RP --> CAT
  CAT --> RC["ReduceConv1x1 SUM (frozen)"] --> OP["output_proj + dropout + residual"]
```

Fixed sum (`TC:338`; `DCA:603-610`):

$$f = \underbrace{\mathrm{ReLU6}\big(W_c\,\mathcal{B}(F^{FC1},\bar u,\bar v)+e_{cam}\big)}_{s_c} + \underbrace{W_2\,\mathcal{B}\big(\mathrm{ReLU6}(\mathrm{BN}(W_1F^{rad})),\bar y,\bar x\big) + b_2}_{s_r},\qquad q_2 = q_1 + \mathrm{Drop}(W_o f + b_o)$$

### 6.1 Queries outside the FC1 FOV (F-10 for 1v5r)

For a sampling point outside the FOV (or behind the camera, or on a frame where the FC1 sample was invalidated), $\mathcal{B}(F^{FC1}) = 0$ and

$$f = \mathrm{ReLU6}(e_{cam}) + s_r .$$

How often (derivation, ego origin = camera position, flat BEV, ±55.8°):
- Azimuth: 248.4° of 360° (69%) is outside the camera sector.
- BEV area of the 288 m x 96 m range inside the sector: for $0 < x < 48/\tan 55.8° = 32.6$ m the strip is $|y|\le1.47x$ (1,563 m²), and beyond it is the full 96 m width up to 192 m (15,302 m²). That is 16,865 m² of 27,648 m², i.e. **61% inside, 39% outside**. The whole rear half (x < 0, 9,216 m²) is outside.
- With uniform learned anchors about 39% of the 256 learned queries sit outside the sector at any time (inference: anchors are learned and may cluster). Radar and memory queries follow the data.
- The 32 "origin" radar queries (section 3) are always outside (the origin is behind the camera, inference on mounting).

Differences to GT:
- In GT a query typically leaks 3-4 constant camera terms into a 7-term sum. In 1v5r the sum has only 2 terms, so an out-of-FOV query is "radar + one constant", about half of $f$ by term count. The constant is identical for all out-of-FOV queries of a sample, so after $W_o$ it acts as a learned bias for the radar-only regime and an implicit "camera does not see me" flag (inference).
- The leak is not constant across the FOV border: in the 55.8°-61.4° band $\bar u$ in (1, 1.1] blends real features with zero padding before the ReLU6, so $s_c$ moves continuously from feature-driven to $\mathrm{ReLU6}(e_{cam})$ over about 5.6° (derivation).
- On a camera-invalid frame (`CAMN:355-367`) every query gets the constant. FC1 is never dropped by modality dropout (radar only, `V5/model.py:381`), so this state is rarely seen in training (inference).

### 6.2 Radar dropout path (F-56, F-57)

Training only (`SD/head.py:558`, `:927-946`):

| Step | Dropped sample $b$ | Code |
|---|---|---|
| Radar map | zeroed | `SD/head.py:439-441` |
| Radar embedder | $F' = \mathrm{ReLU6}(\beta - \gamma\mu/\sigma)$ per channel, spatially constant (inference) | `SD/head.py:482` |
| Radar sample | $s_r = W_2 F'_{const} + b_2$, identical for all queries | `SD/head.py:172-176` |
| Aux radar head | runs on the zero map, because the guard `radar_dropout.all()` is false for B ≥ 2 (F-56) | `SD/head.py:446-452` |
| Radar queries | top-32 of a nearly constant heatmap: positions decided by border effects of the 3x3 convs and ties, scores constant, kept if ≥ 0.01 (inference) | `SD/head.py:283-304` |
| Aux head loss | trained to predict all BEV GT from the zero map (CF-R-4) | `SD/loss.py:146-152` |
| Fusion GT, DN | filtered to FC1-visible boxes | `SD/head.py:560-566`; `SD/loss.py:86-94` |

F-57: at B = 1 the only sample is the minimum draw and is never dropped (`SD/head.py:930`). The steady period of 11 calls means one sample's radar stays off for about one 10-frame training sequence (inference, CF-6).

### 6.3 Radar sampling edge cases

- A sampling point outside the BEV range (anchor near the edge plus offset, or memory queries that left the range, which have no clamp) gives a zero sample and $s_r = b_2$ (bias), not 0.
- `ReLU6` in the radar embedder bounds $F'$ to [0, 6]; the sum $s_c + s_r$ is unbounded through $W_2$.

## 7. Camera and radar coverage vs GT masking and metrics

| Quantity | Definition | Source |
|---|---|---|
| Projection FOV | from the camera position and orientation (extrinsics), ±55.8° from the optical axis (derivation) | `DCA:222-229,282-289` |
| Loader GT mask (`FixedRadarDropout`) | box-centre azimuth `atan2(y, x)` from the **ego origin** inside FC1 ±60° ∪ active radar FOVs | `RFT/:129-131,171-194,304-314` |
| Radar-dropout GT filter | `camera_visibility_mask` from projecting the GT box into FC1 (with occlusion handling) | `SD/data_converter.py:118-150`; `SD/head.py:795-826` |
| Metric sectors | `fc1` [-55.8, 55.8], `radar-only` [55.8, -55.8], azimuth from the ego origin | `V5/model.py:400-403`; `SD/metrics/detection_metric.py:460-464` |

Three different "camera FOV" definitions coexist: projected, ±60° from the ego origin, and ±55.8° from the ego origin. The CF-R-9 mismatch (60 vs 55.8) is one part. The other part is the origin: near the vehicle, an azimuth measured from the ego origin differs from the camera azimuth. Example (inference: ego origin about 2 m behind the camera, which is not verified): a box at 10 m and 55° from the origin is at about 66° from the camera, so it is outside the image but counted in the `fc1` sector (candidate **1V-C3**).

---

## 8. Failure-mode analysis

Each item: mechanism (verified code), hypothesis (impact, not verified), measurement.

### 8.1 Out-of-FOV camera constant (F-10, 1v5r form)

Mechanism: section 6.1.

Hypotheses:
- H-1V-10a: in the radar-only sector the model learns to treat $\mathrm{ReLU6}(e_{cam})$ as a regime flag. Scores there are therefore calibrated differently, and FPs and FNs cluster in the 55.8°-61.4° blend band.
- H-1V-10b: an FC1 outage at inference (blocked or invalid camera) moves every query into the radar-only regime at once, a state that never occurs in training because the camera is not droppable.

Measurements:
1. Forward hooks on the camera embedder: per query and layer log $\|s_c\|$, the flag $\mathcal{B}=0$, $\bar u$, and $\|s_c\|/\|f\|$. Histogram by azimuth from the camera.
2. Stratify evil TP/FP/FN and score calibration (reliability diagrams) by camera azimuth bins of 2°, with a fine band at 50°-65°.
3. Controlled test: zero $s_c$ where invalid (the validity mask from `DCA:274` and $|\bar u|\le1$), fine-tune, and compare `radar-only` sector mAP and FP rate (DC-R-05 option 1).
4. Robustness test: evaluate with FC1 features forced to 0 (or `drop_camera_in_inference=True`, `PAR:138`) and report the drop per sector.

### 8.2 Radar dropout pollution (F-56, CF-R-4)

Mechanism: section 6.2.

Hypothesis H-1V-56: on dropped samples, 32 arbitrary radar queries enter the pool. Matching assigns some to GT or to background, and the aux head learns a non-zero prior on a zero input. Both raise FPs at the positions favoured by the zero-input heatmap.

Measurement: in a training-mode forward with forced radar dropout for one sample, record radar query positions and scores for dropped vs kept samples; count matches of radar slots [0, 32) to GT in dropped samples. Fix test: mask the proposals (set to origin) and the aux loss per dropped sample; compare the camera-only (radar dropped) validation mAP and the aux-head AP.

### 8.3 FC1 resolution and stride choice

Mechanism: mono samples FC1 at 32 px (1.55° per cell), trifocal at an effective 8 px of L2 (0.78°) (section 1.1). One point per layer (F-12).

Hypothesis H-1V-RES: small and far objects in the FC1 sector (pedestrians, two-wheelers beyond 40 m) are under-resolved in mono; trifocal should show a clearly better far-range recall. Stride 16 (DC-E-02) would help mono but needs padding in trifocal (1V-C4).

Measurement: recall and lateral error by class x range in the `fc1` sector, mono vs trifocal checkpoints on the same split; project GT widths into feature cells and report recall vs cells-per-object.

### 8.4 Radar map resolution and smearing

Mechanism: HALF map at 1 m; 0.5 m pillars; accumulation over 0.52-0.59 s; object motion not compensated (section 4.3).

Hypothesis H-1V-SMEAR: for fast movers in the radar-only sector the sampled radar feature is shifted backwards along the track, so centre errors grow with speed outside the camera sector but not inside it.

Measurement: centre error vs GT speed in the `radar-only` and `fc1` sectors; with the voxel inputs captured, plot per moving GT box the point positions vs `delta_t` (`../sensors/radar.md` §3.10 check). A/B test: HALF vs QUARTER (DC-R-01) and the R-3 radial de-smearing.

### 8.5 Sensor coverage and metric definitions

Mechanism: section 7 (three FOV definitions).

Hypothesis H-1V-FOV: near-range boxes in the `fc1` sector that the camera cannot see inflate the FN rate of the `fc1` sector KPI; boxes between 55.8° and 60° are camera-masked GT in the loader but counted as `radar-only` in the metric.

Measurement: for the val split, compute for every GT box the camera-projected visibility, the origin-based sector and the loader mask; report the share of disagreement by range bin.

### 8.6 Quantisation of the sampled features

Mechanism: the radar map and the radar embedder carry no 16-bit override (`QD:172-185`), while the decoder (and, by call-site scoping, the camera embedder and the radar projector, inference) runs at 16 bit (`QD:54,155`).

Hypothesis H-1V-Q: 8-bit quantisation of the [0, 6] radar map (step about 0.024) is adequate, but low-amplitude radar features (weak returns, single points) may quantise to 0, affecting far-range radar-only recall.

Measurement: torch vs QNN tensor comparison (`callbacks_comparison.py`, `../ground_truth/12`) at the head input `radar_encoder_output` and after `_radar_embedder`; KPI delta torch vs QNN per sector (exclude the CF-R-3 filtering difference first).

## Candidate findings

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| F-73 (1V-C3) | EVAL | Camera visibility is defined three ways: projected from the camera pose (model), azimuth ±60° from the ego origin (loader GT mask) and ±55.8° from the ego origin (metric sectors). Near-range boxes in the `fc1` sector can be invisible to the camera | `DCA:222-229,282-289`; `RFT/:129-131,304-314`; `V5/model.py:400-403` | Mechanism confirmed; the size of the near-range effect depends on the camera mounting (not verified) |
| F-141 (1V-C5) | CFG (minor) | The trifocal convert crops/shapes come from `fc1_yuv444_trifocal_input_config`, while the trained backbone uses `fc1_rgb_trifocal_input_config`. Sizes and crops are identical today, so there is no effect, but the two can drift | `V5/model.py:287-291`; `CBK:110-119`; `RT/:703`; `ICFG:96-159,164-226` | Confirmed by reading |
| F-142 (1V-C6) | ARCH (minor) | Radar FPN top-down upsampling uses bilinear `align_corners=True`, which aligns corners instead of cell centres between levels (sub-cell shift in the HALF map) | `FPN:127-135` | Mechanism by reading; effect unmeasured |

Related existing items: F-10, F-12, F-13, F-14, F-56, F-57, F-59, F-60, CF-R-4, CF-R-5, CF-R-9 (`../design_study/1v5r/README.md` §6), CF-6 (`../design_study/queries_temporal/README.md`).

## Corrections and refinements to earlier notes

| Earlier claim | Correction | Evidence |
|---|---|---|
| "For 1v5r this is the majority of the azimuth (248.4° of 360°)" (DC-R-05) | Correct for azimuth, but by BEV **area** only about 39% of the detection range is outside the FC1 sector (derivation, section 6.1). The rear half dominates | `TC:376-383`; derivation |
| Radar point features "x_rel, y_rel ... range" (DC-E-11) | `x_rel/y_rel` are pillar centre minus point (sign convention), and range is measured from the ego origin, not from the sensor | `PPV:374-378` |
| `delta_t` window [-0.6, 0] | The effective newest scan is -0.08 s (Gen5) / -0.01 s (Gen7), so the normalised `delta_t` tops out at 0.867 / 0.983 | `RPV:206-220`; `ADEF:93-96`; derivation |
| Trifocal FC1 map size | 80 x 144 (not 40 x 72) | `CAMN:68-75`; derivation |

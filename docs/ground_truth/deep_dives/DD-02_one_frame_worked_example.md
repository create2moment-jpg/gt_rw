# DD-02 One GT frame, worked end to end

One evaluation frame of `sparse_detection_temporal_ground_truth_loomy` (B = 1, steady state, memory full) traced from sensor tensors to the next `MemoryState`, with every shape, dtype, value range and frame. Static reading of the read-only reference; nothing was executed. Numbers marked **(illustrative)** are plausible values chosen for the example (calibration, scores, offsets); every other number is read from code or config or derived from them by arithmetic (marked **(derivation)**). **(inference)** marks behaviour the code implies but that was not observed.

This document adds concrete numbers to `../03_module_reference.md` (modules), `../05_feature_extraction_and_sampling.md` (sampling maths), `../04_query_lifecycle.md` (queries) and `../08_tensor_reference.md` (tensor tables). It does not repeat their failure-mode discussion. Compute and memory are in `DD-05_compute_memory_budget.md`.

## Aliases

As in `../09_code_navigation.md`, plus:

| Alias | Path (reference root) |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `FH` | `SD/fusion_head.py` |
| `DCA` | `SD/deformable_cross_attention.py` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/model.py` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `XT/` | `xtorch/src/xtorch/` |
| `YOLO/` | `XT/nn/backbones/image/yolo_v4_tiny/yolo_v4_tiny.py` |
| `YBLK/` | `XT/nn/backbones/image/yolo_v4_tiny/yolo_v4_tiny_block.py` |
| `MFY/` | `xtorch_common/src/xtorch_common/training/multifocal_yolo_v4_tiny_network.py` |
| `BIFPN/` | `XT/nn/necks/bifpn/modified_bifpn.py` (base loop `XT/nn/necks/bifpn/bifpn.py`) |
| `CAMB/` | `MM/components/camera/vision_multiview_camera_backbone.py` |
| `CBC/` | `xtorch_common/src/xtorch_common/config/camera_backbone_config.py` |
| `ICFG/` | `xtorch_common/src/xtorch_common/config/input_configs.py` |
| `LCFG/` | `xtorch_common/src/xtorch_common/datasets/loomy/config/input.py` |
| `PPV/` | `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py` |
| `LENC/` | `MM/components/lidar/lidar_encoder.py` |
| `LUNET/` | `MM/components/lidar/lidar_unet.py` |
| `UNET/` | `XT/nn/backbones/unet.py`; blocks `XT/nn/blocks/unet/unet_up_conv_2d.py`, `XT/nn/blocks/resnet/resnet_stage.py` |

## 0. The frame

- Pipeline step `evaluate_onnx`/PyTorch eval, B = 1 (`GT/:329-332`). Modalities: 4 TV cameras, FC1, REF_LIDAR, REL_ODOM, TEMPORAL_STATE (`MM/configs/model/sparse_detection_temporal_ground_truth/definitions.py:56-62`). No radar.
- Steady state: frame t ≥ 2 of a sequence, so the incoming `MemoryState` holds 256 slots from frame t-1, some with active track ids. The first frame is covered at the end of section 5.
- Eval mode: no DN, no modality dropout (all `drop_*_in_inference` False, `SD/head.py:948-981`), no attention mask, BN uses running statistics, dropout off.
- K = 4 foreground classes (inference, as in `../02_configuration_reference.md`).

```mermaid
flowchart LR
  IMG["TV x4 1536x1536<br/>FC1 1280x2304"] --> YOLO["YOLOv4-tiny + BiFPN 192ch"] --> CF["TV s16 4x[1,64,96,96]<br/>FC1 s8 [1,64,160,288]"]
  PTS["points [1,460800,5]"] --> VOX["PointPillars<br/>[1,64,2304,768]"] --> UNET["UNet s1..s64..s2"] --> LF["s4 [1,64,576,192]<br/>s32 [1,64,72,24]"]
  LF --> EMB["1x1 64->512 BN ReLU6<br/>[1,512,576,192], [1,512,72,24]"]
  MEM["MemoryState t-1<br/>256 tokens"] --> Q["1152 queries<br/>896 learned + 256 memory"]
  CF --> DEC["4 decoder layers<br/>SA 1152x1152, 1 point, 7 samples, sum, FFN"]
  EMB --> DEC
  Q --> DEC --> HEAD["shared head x4"] --> OUT["top-256 boxes"]
  HEAD --> TRK["TrackIdManager"] --> MEMN["MemoryState t"]
```

---

## 1. Inputs

| Tensor | Shape (B = 1) | Dtype | Range / units | Source |
|---|---|---|---|---|
| TV images (front, left, right, rear) | [1, 4, 3, 1536, 1536] | float (inference: values 0-255 from uint8 RGB) | RGB | loader resize to `TV_IMAGE_SIZE = HW(1536, 1536)`, offsets 0, i.e. no crop (`ICFG/:34`; `LCFG/:66-86`); RGB stored and loaded (`LCFG/:47-51`) |
| FC1 image | [1, 1, 3, 1280, 2304] | as above | RGB | `FC1_MONOFOCAL_IMAGE_SIZE = HW(1280, 2304)` (`ICFG/:23`; `LCFG/:99-115`) |
| Camera downsampling | none | - | - | `image_downsampling_factor=None` for TV and FC1 (`GT/:266-283`); `CBC/:55` default None |
| Camera `intrinsic_params` | [1, 5, 1, 1, 5] | f32 | [f_u, f_v, u_0, v_0, cut angle], pixels, in the 1536 / 1280x2304 input image | `../08_tensor_reference.md` §1 |
| Camera `extrinsics` | [1, 5, 1, 3, 4] | f32 | camera -> vehicle, metres | same |
| REF_LIDAR points | [1, 460800, 5] (x, y, z, intensity, Δt); padding rows NaN (DD-01) | f32 | vehicle frame m; intensity 0-255; Δt s | cap `ALLIANCE_MAX_NUM_LIDAR_POINTS = 460_800`, depth 300 m (`xtorch_common/src/xtorch_common/datasets/alliance/definitions.py:32-33`; `LCFG/:474-484`) |
| `relative_ego_poses` | [1, 4, 4] | f32 | veh(t-1) -> veh(t) | `FH:1555` |
| `relative_ego_pose_timestamps_s` | [1, 1] | f32 | s | `FH:1558` |
| `MemoryState` | emb [1,256,512], refs [1,256,3] m, vel [1,256,2] m/s, track ids [1,256] int32, misses [1,256] int32, `max_track_id` [1] | f32 / int32 | veh(t-1) | `SD/memory_manager.py:489-495` |

Image normalisation is off (`use_image_normalization = False`, `CBC/:59`), so the YUV values enter the stem unscaled (inference: 0-255 range).

## 2. Camera encoders (YOLOv4-tiny + modified BiFPN)

One encoder instance per camera type: TV (shared by its 4 views, which are flattened into the batch, `CAMB/:121-161`) and FC1. Both use `MONOFOCAL_BACKBONE_PARAMETERS` (`CBC/:54`; `YOLO/:121-129`), `MODIFIED_BIFPN_WITH_ALIGNED_INPUTS` with 192 channels (`CBC/:57-58`), ReLU.

Stages (derivation from `YOLO/:282-325,370-412` and `YBLK/:89-264`; every block max-pools by 2 first, `YBLK/:158`):

| Stage | Operation | Channels out | TV map (each of 4) | FC1 map |
|---|---|---|---|---|
| YUV adapter + space-to-depth | Y block 4 -> 16 ch, UV block 2 -> 8 ch, concat (`YOLO/:382-385`; `MFY/` `Yuv420Adapter`) | 24 | 384 x 384 (s4) | 320 x 576 (s4) |
| Stem | 1x1 24->64, two 3x3 32->32 on channel halves, 3x3 64->96 (`YOLO/:295-298`) | 96 | 384 x 384 | 320 x 576 |
| Block 0 | pool, 3x3 96->96, 3x3 96->96, 1x1 160->96, 3x3 160->128 | 128 | 192 x 192 (s8) | 160 x 288 (s8) |
| Block 1 | pool, 128->160 ..., 3x3 224->192 | 192 | 96 x 96 (s16) | 80 x 144 (s16) |
| Block 2 | pool, 192->256 ..., 3x3 384->384 | 384 | 48 x 48 (s32) | 40 x 72 (s32) |
| Block 3 | pool, 384->320 ..., 3x3 576->448 | 448 | 24 x 24 (s64) | 20 x 36 (s64) |
| Block 4 | pool, 448->384 ..., 3x3 704->640 | 640 | 12 x 12 (s128) | 10 x 18 (s128) |
| BiFPN align | 1x1 conv per level -> 192 (`BIFPN/:423,433`) | 192 x 5 | s8..s128 | s8..s128 |
| BiFPN top-down | s128 -> s8: transpose-conv x2 + fusion + 3x3 group conv (last: 1x1 + 3x3) (`BIFPN/:196-240,347`) | 192 | output s8 = neck level 0 | same |
| BiFPN bottom-up | s8 -> s128: maxpool + 3-input fusion + 1x1, 3x3, 3x3 (`BIFPN/:107-165`) | 192 | neck levels s16..s128 | same |
| Final encoding | `ConvBnAct2d(192 -> 64, 1x1, ReLU)` on the requested stride only (`CAMB/:78-88,148-161`) | 64 | **TV s16: [1·4, 64, 96, 96]** | **FC1 s8: [1, 64, 160, 288]** |

- Requested strides: TV `{STRIDE_16: 64}`, FC1 `{STRIDE_8: 64}` (`GT/:266-283`). The neck returns `[s8 top-down, s16..s128 bottom-up]` (`MFY/:187-207`; `XT/nn/necks/bifpn/bifpn.py:143-157`), so TV samples a bottom-up map and FC1 the last top-down map.
- Values: ReLU output, ≥ 0, unbounded above. Cell footprint: TV 16 px, FC1 8 px.
- The camera model handed to the head is built with `image_size` = network input size, 1536 x 1536 or 1280 x 2304 (`MM/components/camera/vision_multiview_network.py:265,287-292`). The TV deformed cylinder is replaced by a plain cylinder in the head (`SD/head.py:214,374-375`, F-11).

## 3. Lidar encoder

### 3.1 PointPillars voxeliser

Grid: x [-96, 192], y [-48, 48] at 0.125 m, one z layer [-5, 5] m, i.e. **2304 x 768 x 1** pillars (`MM/configs/geometry.py:124-131`; `MM/components/lidar/definitions.py:61-62,102-109`; assertion `PPV/:250`).

1. Range cut: points outside `[min + 1e-3, max - 1e-3]` per axis become NaN (`PPV/:208-227`). NaN points get voxel id 0 and zero features (`PPV/:132,359-361,371-373`).
2. Per-point feature, 10-d: (x, y, z, i, Δt) + offset to pillar mean (3) + offset to pillar centre (2) (`PPV/:283`), normalised to [-1, 1] by `(2f - (max+min))/(max-min)` with bounds: range for xyz, [0, 255] intensity, [-0.1, 0.1] s for Δt, ±(0.125, 0.125, 10) m for mean offsets, ±0.0625 m for centre offsets (`PPV/:145-192`). Δt is not clamped, so values can leave [-1, 1] (`PPV/:27-31`).
3. VFE: `ReLU(Linear(10 -> 64))` -> [1, 460800, 64]; MAPE: `softmax(Linear(10 -> 64))` over the **channel** axis; attention feature = VFE ⊙ softmax (`PPV/:363-368`).
4. Scatter into a dense [1, 1,769,472, 64] tensor: per pillar `max` of VFE, then `+ sum` of attention features, then `/2` (`PPV/:375-386`). Empty pillars stay 0.
5. Reshape and permute to **[1, 64, 2304, 768]**, axis 2 = vehicle x, axis 3 = vehicle y (`PPV/:388-396`). Dtype f32 (cast back to the points dtype, `PPV/:364,369`).

Range of a pillar value: VFE ∈ [0, ∞), the attention term is a convex share of VFE per point summed over points, so value ≥ 0 (derivation).

### 3.2 UNet (`LidarUNet`, hard_swish)

The encoder always builds decoder and heads down to stride 2 (`backbone_strides = [2, 4, 8, 16, 32]`, `LENC/:77-86`), independent of `output_strides = (4, 32)` (`GT/:406-419`).

| Level | Block (`LUNET/:48-125`) | Channels | Map [X x Y] | Cell |
|---|---|---|---|---|
| Stem s1 | 3 x (3x3 conv BN hard_swish), stride 1 | 64 | 2304 x 768 | 0.125 m |
| Enc s2 | ResNet x3, first stride 2 | 128 | 1152 x 384 | 0.25 m |
| Enc s4 | ResNet x2 | 256 | 576 x 192 | 0.5 m |
| Enc s8 | ResNet x2 | 384 | 288 x 96 | 1 m |
| Enc s16 | ResNet x2 | 384 | 144 x 48 | 2 m |
| Enc s32 | ResNet x2 | 384 | 72 x 24 | 4 m |
| Enc s64 (bridge level) | ResNet x2 | 384 | 36 x 12 | 8 m |
| Dec s32 | nearest x2, 3x3 384->384, concat skip 384, ResNet x2 768->384 | 384 | 72 x 24 | 4 m |
| Dec s16 | same, skip 384 | 384 | 144 x 48 | 2 m |
| Dec s8 | up 384->256, concat skip 384, ResNet 640->256 | 256 | 288 x 96 | 1 m |
| Dec s4 | up 256->128, concat skip 256, ResNet 384->128 | 128 | 576 x 192 | 0.5 m |
| Dec s2 | up 128->64, concat skip 128, ResNet 192->64 | 64 | 1152 x 384 | 0.25 m |
| Heads | `ConvBnAct2d(f -> 64, 1x1, hard_swish)` at s2, s4, s8, s16, s32 (`LUNET/:134-144`) | 64 | - | - |

Decoder filters follow `encoder_params[max(0, 6-(i+2))].filters` (`LUNET/:117-124`), which is why the s8 decoder level has 256 channels although the s8 encoder level has 384 (derivation). Skip connections come from the encoder outputs in reverse order (`UNET/` `UNet.forward`, `skip_tensors = encoder_outputs[::-1][1:]`).

Returned: **s4 [1, 64, 576, 192]** and **s32 [1, 64, 72, 24]** (`LENC/:151-160`), hard_swish values ≥ -0.375. s2, s8 and s16 heads are computed and discarded (F-17).

## 4. Head preprocessing

| Step | Shape | Values | Source |
|---|---|---|---|
| Modality dropout (eval) | flags `None` | nothing dropped | `SD/head.py:948-981` |
| Calibration vector per camera | [1, 14] = [f_u/1000, f_v/1000, vec(T_cam->veh)] | e.g. FC1 (illustrative): [1.183, 1.183, 0, 0, 1, 2.0, -1, 0, 0, 0, 0, -1, 0, 1.3] | `SD/head.py:384-390` |
| `e_cam` = CalibEmbedder | [1, 512] per camera | LayerNorm output (zero mean, unit variance over channels, then affine) | `SD/head.py:751-757` |
| Camera inputs | 5 x `DefAttCameraInput(features [1,64,H_f,W_f], 12 extrinsic scalars, 4 intrinsic scalars, cylinder model)` | 64-ch ReLU maps, not lifted yet | `SD/head.py:367-400`; `DCA:41-116` |
| Lidar embedding | s4 [1, 512, 576, 192], s32 [1, 512, 72, 24] | `ReLU6(BN(W_l F))` ∈ [0, 6]; one BN for both levels | `SD/head.py:515-524` |
| `detection_range` | (-96, -48, -5, 192, 48, 5) m | - | `TC/:376-383` |

The calibration vector does not include u_0, v_0 or the cut angle (`../03_module_reference.md` §4).

## 5. Queries and memory

### 5.1 Learned queries (896)

- `ref_points3d = _reference_points.expand(1, -1, -1)`: [1, 896, 3] in box-norm; initialised U[0,1) and unconstrained afterwards (`FH:721,922`).
- `query_pos = LN(W_2 ReLU6(W_1 ρ + b_1) + b_2) + t_learned`, [1, 896, 512] (`FH:715-720,923-929`).
- Content: zeros [1, 896, 512] (`FH:926`).

Example (illustrative) learned query #417: ρ = (0.45, 0.52, 0.42). Metric anchor (derivation): r = ρ ⊙ (288, 96, 10) + (-96, -48, -5) = **(33.6, 1.92, -0.8) m**.

### 5.2 Memory queries (256): temporal prediction

For each slot: $p' = R p + t$, $v' = R_{:,0:2} v$, $\hat p = p' + v' \Delta t$; zero points stay zero (`FH:1555-1587`). Then $\rho^{mem} = (\hat p - r_{min})/r_{range}$, **not clamped** (`FH:1322`); positional embedding with the same MLP and **no** type embedding (`FH:1323`); content = stored last-layer token (`FH:1324`).

Example (illustrative) memory slot #3, a car tracked at t-1: p = (20.0, -3.5, -0.2) m, v = (8.0, 0.1) m/s; ego drove 1.0 m straight ahead (R = I, t = (-1.0, 0, 0)), Δt = 0.1 s:

| Quantity | Value |
|---|---|
| p' = p + t | (19.0, -3.5, -0.2) |
| v' Δt | (0.80, 0.01, 0.0) |
| $\hat p$ | (19.80, -3.49, -0.2) m |
| $\rho^{mem}$ | ((19.8+96)/288, (-3.49+48)/96, (-0.2+5)/10) = (0.4021, 0.4636, 0.4800) |

Sequence assembly (`FH:1327-1332`): content [1, 1152, 512] = [zeros x 896 | memory embeddings x 256]; pos [1, 1152, 512]; refs [1, 1152, 3] (box-norm). Slots [0, 896) learned, [896, 1152) memory. No separate K/V memory (`FH:1334-1339`).

`PositionRescaler` once per frame: r = ρ ⊙ r_range + r_min, [1, 1152, 3] metres, used unchanged by all 4 layers and by the prediction head (`FH:84-100,991,1001,1018`).

**First frame** (or after reset): all 256 memory slots are zero (`SD/memory_manager.py:404-413`), so $\hat p = 0$, ρ = (96/288, 48/96, 5/10) = (0.3333, 0.5, 0.5), content 0: 256 identical tokens at the ego origin (`../04_query_lifecycle.md` §4.4; `../07_inference_and_tracking.md` FP-4).

## 6. Decoder layer ℓ (ℓ = 0..3), N = 1152

Post-norm order (`SD/transformer.py:163-202`): self-attention + residual -> LN1 -> deformable cross-attention (internal residual) -> LN2 -> FFN (internal residual) -> LN3.

### 6.1 Self-attention (8 heads x 64)

| Item | Shape / value | Source |
|---|---|---|
| Q = K input | X + pos, [1, 1152, 512] | `XT/nn/blocks/skip_attention.py:146-151,179-183` |
| V input | X (no pos) | same |
| Per-head projections | 8 x Linear(512 -> 64, no bias) for q, k, v | `XT/nn/blocks/sliced_multihead_attention.py:87-112` |
| Scores | [1, 8, 1152, 1152] = 10.6 M logits, scale 1/√64 = 0.125 | same, `:393-475` (eval: explicit per-head path) |
| Mask | `None` at eval (full attention over learned + memory) | `../03_module_reference.md` §12 |
| Output | O = concat_h(A_h V_h) W_o + b_o, then X + O, LN1 | `SD/transformer.py:163-188` |

Layer 0 detail (derivation): learned content is 0, so their value vectors are $V = 0\cdot W_v = 0$. Every query's layer-0 self-attention output is therefore a weighted sum of **memory-token values only**, with weights that depend on positions (via Q, K) of all 1152 tokens. On the first frame all values are 0 and the layer-0 self-attention adds only $b_o$ (zero-initialised, `SD/transformer.py:103-109`); X + O = b_o is then identical for all 1152 tokens, so LN1 maps every token to the same vector (see DD02-C1).

### 6.2 Sampling point (one per query)

$x_{samp} = r + W_p^{(\ell)}(q_1 + pos) + b_p^{(\ell)}$, $W_p\in\mathbb{R}^{3\times512}$, bias initialised U(-2, 2) m (`DCA:165-200`; `SD/transformer.py:74`). Output [1, 1, 1152, 3] metres, unbounded.

Query #417, layer ℓ (illustrative offset Δ = (1.2, -0.3, 0.5) m): **x_samp = (34.8, 1.62, -0.3) m**.

### 6.3 Projection to each camera (cylindrical model)

Per camera (`DCA:203-292`): $x_c = R^\top(x_v - t)$ (code: `x_cam = r_xx·dx + r_yx·dy + r_zx·dz`, i.e. column 0 of R); $z' = \max(z_c, 0.5)$; $u = u_0 + f_u \arctan(x_c/z')$; $v = v_0 + f_v\, y_c/\sqrt{x_c^2+z'^2}$; $\bar u = u/(W/2) - 1$, $\bar v = v/(H/2) - 1$; valid iff $z_c > 0.5$, invalid $\bar u := 1.1$; both clamped to [-1.1, 1.1].

Illustrative rig (camera frame x right, y down, z forward; translations in vehicle frame; f_u = f_v; u_0, v_0 = image centre):

| Camera | t (m) | optical axis (veh) | f (px/rad) | Image W x H | Feature map |
|---|---|---|---|---|---|
| FC1 | (2.0, 0, 1.3) | +x | 1183 (= 2304 / (2·0.974 rad), FOV ±55.8° as in the design study) | 2304 x 1280 | 288 x 160 (s8) |
| TV front | (3.7, 0, 0.6) | +x | 489 (≈ 1536/π) | 1536 x 1536 | 96 x 96 (s16) |
| TV left | (2.0, 1.0, 0.9) | +y | 489 | 1536 x 1536 | 96 x 96 |
| TV right | (2.0, -1.0, 0.9) | -y | 489 | 1536 x 1536 | 96 x 96 |
| TV rear | (-1.0, 0, 0.9) | -x | 489 | 1536 x 1536 | 96 x 96 |

Projection of x_samp = (34.8, 1.62, -0.3) (derivation from the illustrative rig):

| Camera | x_v - t | (x_c, y_c, z_c) | valid | u (px) | v (px) | (ū, v̄) | feature index (i_u, i_v) = (u/s - 0.5, v/s - 0.5) |
|---|---|---|---|---|---|---|---|
| FC1 | (32.8, 1.62, -1.6) | (-1.62, 1.60, 32.80) | yes | 1152 + 1183·atan(-0.0494) = **1093.6** | 640 + 1183·(1.60/32.84) = **697.6** | (-0.0507, 0.0900) | (136.2, 86.7) of 288 x 160 |
| TV front | (31.1, 1.62, -0.9) | (-1.62, 0.90, 31.10) | yes | 768 - 25.5 = 742.6 | 768 + 14.1 = 782.1 | (-0.0331, 0.0184) | (45.9, 48.4) of 96 x 96 |
| TV left | (32.8, 0.62, -1.2) | (32.80, 1.20, 0.62) | **yes** (0.62 > 0.5) | 768 + 489·atan(52.9) = 768 + 489·1.552 = 1526.9 | 768 + 489·(1.20/32.81) = 785.9 | (0.988, 0.023) | (94.9, 48.6): last column, azimuth 88.9° |
| TV right | (32.8, 2.62, -1.2) | (-32.80, 1.20, -2.62) | no | - | - | (1.1, clamp(v̄)) | outside: grid_sample returns 0 |
| TV rear | (35.8, 1.62, -1.2) | (1.62, 1.20, -35.80) | no | - | v from z' = 0.5: 768 + 489·0.708 = 1114 | (1.1, 0.4505) | outside: 0 |

Normalised-to-index check (FC1): with `align_corners=False`, index = ((ū+1)·W_f - 1)/2 = (0.9493·288 - 1)/2 = 136.2, the same as u/8 - 0.5 (derivation). So the bilinear sample mixes cells (136, 137) x (86, 87) of the FC1 map.

Result for this query: FC1, TV front and TV left (at its extreme right edge, 88.9° off-axis) give real samples; TV right and TV rear give raw 0, which after `CameraEmbedder` become ReLU6(e_cam) (F-10, `../05_feature_extraction_and_sampling.md` §7.1).

### 6.4 BEV sampling coordinates (both lidar levels share one grid)

$\bar x = (x+96)/144 - 1$, $\bar y = (y+48)/48 - 1$, grid = $(\bar y, \bar x)$ (`DCA:345-359`).

| Quantity | Query #417 (derivation) |
|---|---|
| ($\bar y$, $\bar x$) | ((1.62+48)/48 - 1, (34.8+96)/144 - 1) = (0.0338, -0.0917) |
| s4 index (i_x, i_y) = ((x+96)/0.5 - 0.5, (y+48)/0.5 - 0.5) | (261.1, 98.7) of 576 x 192 |
| s32 index = ((x+96)/4 - 0.5, (y+48)/4 - 0.5) | (32.2, 11.9) of 72 x 24 |

z is ignored for BEV (`DCA:356`). Points outside the detection range sample 0 (lidar was embedded before sampling, so no leak).

### 6.5 Sampled features and aggregation

| Step | Shape | Values | Source |
|---|---|---|---|
| Camera grid_sample (per camera) | [1, 64, 1, 1152] | ≥ 0 or exactly 0 outside | `DCA:687-695` |
| `CameraEmbedder`: ReLU6(W_c f + e_cam) | [1, 512, 1, 1152] per camera | [0, 6] | `SD/head.py:776-791` |
| Lidar grid_sample s4, s32 | [1, 512, 1, 1152] each | [0, 6] | `DCA:697-701` |
| Concatenate 7 maps, permute | [1, 3584, 1, 1152] | map-major channels | `DCA:601-608` |
| `ReduceConv1x1` SUM (frozen 1x1 conv, 3584 -> 512) | [1, 512, 1, 1152] -> [1, 1152, 512] | per channel ∈ [0, 42] (7 maps x 6) | `DCA:609-610`; `XT/nn/blocks/reduce_conv.py:56-71` |
| `output_proj` Linear 512->512, dropout, + query | [1, 1152, 512] | residual | `DCA:612-613` |

Samples per frame: 1152 queries x 7 maps x 4 layers = 32,256 bilinear lookups (derivation).

### 6.6 FFN

$\tilde q = \mathrm{LN}_2(q_2)$; $y = \tilde q + W_b\,\mathrm{ReLU6}(\mathrm{BN}(W_a\tilde q + b_a)) + b_b$; output $\mathrm{LN}_3(y)$. Shapes [1,1152,512] -> [1,1152,2048] -> [1,1152,512]; BN over the 1152 tokens with running statistics at eval (`XT/nn/blocks/ffnn.py:79-87`; `XT/nn/blocks/linear_norm.py:75-86`). ReLU6 bounds the hidden activations to [0, 6].

### 6.7 What changes between layers

- r (anchor) and pos: identical in all 4 layers (`SD/transformer.py:305-314`).
- Sampling offset: new per layer (own `PositionPredictor`), from the updated query.
- The layer output (post-LN3) of layer ℓ is the input X of layer ℓ+1 and is fed to the shared prediction head.

## 7. Prediction head (shared, per layer)

| Output | Shape | Units / range | Source |
|---|---|---|---|
| `box_logits` | [1, 1152, 4] | logits; init bias -log(99) = -4.595 (σ = 0.01) | `FH:1391-1418,1465` |
| `box_position` | [1, 1152, 3] | r + clip(Δ, ±10) m | `FH:1468` |
| `box_dimension` | [1, 1152, 3] | log(l, w, h), m | `FH:1469` |
| `box_orientation` | [1, 1152, 2] | (sin ψ, cos ψ), unnormalised | `FH:1470` |
| lights / vel / acc / yaw rate | [1,1152,9] / [1,1152,2] / [1,1152,2] / [1,1152,1] | logits / m/s / m/s² / rad/s | `FH:1471-1474` |

Last layer, query #417 (illustrative): logits (-3.1, 1.4, -4.0, -5.2) -> class 1, score σ(1.4) = **0.802**; Δ = (1.0, -0.2, 0.1) -> centre (34.6, 1.72, -0.7) m; log dims (1.52, 0.65, 0.42) -> (4.57, 1.92, 1.52) m; (sin, cos) = (0.05, 0.98) -> ψ = atan2(0.05, 0.98) = 0.051 rad.

Memory slot #3 (index 899), last layer (illustrative): score 0.91, centre (19.9, -3.45, -0.2).

## 8. Tracking update (`TrackIdManager`)

Inputs: scores $s = \sigma(\max_k \ell_k)$ [1, 1152] of the last layer (`FH:847-867,1094`); track ids `[-1 x 896 ; memory ids]` and misses `[0 x 896 ; memory misses]` [1, 1152] (`FH:1205-1214`). Rules (`XT/nn/heads/object_detection/track_id_manager.py:76-100`): s ≥ 0.35 -> misses = 0; active and s < 0.25 -> misses += 1; inactive and s ≥ 0.35 -> new id = max_id + 1, +2, ... in slot order; misses > 4 -> id = -1.

| Slot (illustrative) | Before | s | After |
|---|---|---|---|
| 417 (learned) | id -1 | 0.802 | **born**: id = max_track_id + 1 (e.g. 57 -> 58) |
| 899 (memory #3) | id 12, misses 0 | 0.91 | id 12, misses 0 |
| 1001 (memory #105) | id 31, misses 4 | 0.20 | misses 5 > 4 -> id -1 (dies) |
| 1100 (memory #204) | id 40, misses 1 | 0.30 | unchanged (0.25 ≤ s < 0.35: neither reset nor counted) |

Note: if query #417 and memory slot #3 described the same car, both would carry ids (58 and 12): duplicate birth is suppressed only if self-attention lowers the learned query's score (inference; `../07_inference_and_tracking.md`).

## 9. Memory update (`MemoryManager`)

`prioritise_tracks = False` (`TC/:415`), so `selection = topk(s, 256)` over all 1152 slots (`SD/memory_manager.py:462-463`), no reorder. Gather, detach (`SD/memory_manager.py:472-496`):

| New field | Shape | Content |
|---|---|---|
| `token_embedding` | [1, 256, 512] | last-layer (post-LN3) tokens of the selected slots |
| `reference_points` | [1, 256, 3] | last-layer centres, metres, frame veh(t) |
| `velocities` | [1, 256, 2] | last-layer velocity |
| `track_indices`, `num_misses` | [1, 256] | after the update of section 8 |
| `max_track_id` | [1] | updated in place |

In the example, slots 417 (0.802) and 899 (0.91) are kept if they rank in the top 256; slot 1001 (0.20, now id -1) is kept or dropped purely by score. A track ranked 257th is dropped from memory regardless of its id (F-32).

## 10. Decoded output (`InferenceBoxDecoder`)

`max_num_detections = 256` (head setting `TC/:454`, not the task's 300, F-01); top-256 of 1152 by max logit (`FH:160-161`); no NMS, no threshold (`FH:559-560`).

| Output | Shape | Query #417 (illustrative) |
|---|---|---|
| center | [1, 256, 3] | (34.6, 1.72, -0.7) m |
| dimension = exp | [1, 256, 3] | (4.57, 1.92, 1.52) m |
| quaternion | [1, 256, 4] | from (cos, sin) via `Quaternion.from_rotation_vector_2d(orientation.flip(-1))` (`FH:468`); for ψ = 0.051 a yaw-only rotation |
| objectness | [1, 256, 1] | 0.802 |
| labels | [1, 256, 1] | class 1 after reverting the label offset (`FH:258-259`) |
| track_id | [1, 256, 1] | 58 |

## 11. Same frame in training (B = 6)

Differences only (`../04_query_lifecycle.md` §1, `../06_training_and_losses.md`):
- DN block P_dn = 10 · max_b(n_b) tokens is prepended: with max_b n_b = 100, N_t = 2152; mask [48, 2152, 2152] bool (`SD/denoising.py:452-457`).
- Modality dropout every 11 steps, BN in batch mode (FFN BN over 6 x 2152 tokens, F-18), dropout 0.1.
- All 4 layers are matched (Hungarian on [4·6] cost matrices of size n_b x 1152) and supervised.

## 12. Count summary for one eval frame (derivation)

| Item | Count |
|---|---|
| Camera feature cells sampled from | 4 x 96 x 96 + 160 x 288 = 36,864 + 46,080 = 82,944 cells (64 ch) |
| Lidar cells | s4 110,592 + s32 1,728 (512 ch after embedding) |
| Tokens | 1152 (896 + 256) |
| Self-attention logits | 4 layers x 8 heads x 1152² = 42.5 M |
| Bilinear samples | 32,256 |
| Head evaluations | 4 x 1152 |
| Decoded boxes | 256 |
| Memory slots carried | 256 |

---

## Candidate findings

| ID | Finding | Evidence | Confidence |
|---|---|---|---|
| F-112 (DD02-C1) | On the first frame of a sequence every learned query enters layer 0 with zero content and all 256 memory tokens also have zero content, so layer-0 self-attention returns only $b_o$ for every token and LN1 maps all 1152 tokens to the **same** vector; the only query-specific signal entering layer-0 cross-attention is `pos` through the offset predictor ($W_p(q_1+pos)$). In steady state, layer-0 self-attention of learned queries aggregates memory-token values only. Layer 0 therefore does no content-based interaction among learned queries in any frame | `FH:926,1324`; `SD/memory_manager.py:404-413`; V without pos `XT/nn/blocks/skip_attention.py:146-151`; zero-init bias `SD/transformer.py:103-109` | High for the mechanism (derivation); effect on accuracy not measured |
| F-115 (DD02-C2) | The validity rule $z_c > 0.5$ m accepts samples at ~89° off-axis for distant points (example: TV left at ū = 0.988 for a point 33 m ahead), i.e. at the extreme fisheye border where the plain-cylinder substitution (F-11) and lens model error are largest; there is no angular limit | `DCA:273-290`; example in §6.3 (illustrative rig) | Medium (geometry exact; real TV FOV and calibration unknown) |
| F-12 (DD02-C3) | Feature-map cell footprints differ by ~2x in angle between FC1 (s8 at f ≈ 1183 px/rad: 0.39°) and TV (s16 at f ≈ 489 px/rad: 1.9°), yet all 5 camera samples enter the same unweighted sum; the TV front sample for a far object averages ~5x more angle than FC1 (illustrative focal lengths) | `GT/:266-283`; fixed sum `DCA:609` | Medium (focal lengths illustrative) |
| F-93 (DD02-C4) | Point features use Δt bounds ±0.1 s without clamping and intensity bounds [0, 255]; if the lidar delivers Δt outside ±0.1 s (e.g. at sweep boundaries or with a different reference timestamp) the normalised feature leaves [-1, 1] with no guard | `PPV/:27-31,145-192` | Medium (data distribution not checked; see DD-01) |

# 03 Module reference: GT temporal multimodal sparse detection

Scope: the modules that `sparse_detection_temporal_ground_truth_loomy` builds (cameras TV x4 + FC1, REF_LIDAR, no radar), plus the radar path that only `_5v5r1l` enables. Static analysis of the read-only reference project. Every `path:line` is relative to the reference root. **(inference)** marks statements not directly verified in code (shapes that depend on runtime data, intent, numerical behaviour).

Path aliases:

| Alias | Path |
|---|---|
| `MM/` | `xtorch_usecases/src/xtorch_usecases/multimodal/` |
| `SD/` | `MM/tasks/sparse_detection/` |
| `GT/` | `MM/configs/model/sparse_detection_temporal_ground_truth/` |
| `TC/` | `MM/configs/model/sparse_detection_temporal/task_config.py` |
| `XT/` | `xtorch/src/xtorch/` |

GT symbols used throughout:

| Symbol | Value | Source |
|---|---|---|
| B | batch (6 train, 10 on H200, 8 val, 1 ONNX eval) | `GT/model.py:329-332` |
| C | 512 embed dim | `GT/model.py:218-219` |
| Q | 896 learned queries | `GT/model.py:222` |
| TR | 256 memory (tracked) queries, 1 memory frame | `GT/model.py:220-221` |
| L_dec | 4 decoder layers | `GT/model.py:223` |
| P_dn | G·max_i(num_gt_i), G = 10 (training only) | `SD/denoising.py:342-343`; `TC:436-442` |
| N_tok | Q+TR = 1152 (eval/inference), P_dn+1152 (training) | `SD/fusion_head.py:1327-1332` |
| K | len(classes)-1 foreground classes; 4 (inference: label set not in repo) | `TC:245` |
| M | 7 sampled feature maps: 5 cameras x 1 level + 2 lidar levels (8 with radar) | `GT/model.py:196-215`; `SD/deformable_cross_attention.py:529-531` |
| P | 1 sampling point per query per layer | `SD/sparse_detection_parameters.py:55` |
| Camera C_in | 64 | `GT/model.py:273,280`; `TC:330,409` |
| Lidar C_in | 64, strides (4, 32) | `GT/model.py:407-419` |
| BEV range | x [-96, 192] m, y [-48, 48] m, z [-5, 5] m | `MM/configs/geometry.py:124-131`; `TC:376-383` |

---

## 0. Module and data-flow diagram

```mermaid
flowchart TD
  subgraph ENC["MultimodalEncoder (MM/components/multimodal_encoder.py:620)"]
    TVimg["TV images x4"] --> TVenc["CameraMultiviewEncoder TV<br/>YOLOv4-tiny + BiFPN + ConvBnAct 1x1 -> 64ch<br/>stride 16"]
    FCimg["FC1 image"] --> FCenc["CameraMultiviewEncoder FC1<br/>stride 8, 64ch"]
    LIDpts["REF_LIDAR points"] --> LIDenc["LidarBevEncoder<br/>PointPillars 2304x768 + LidarUNet<br/>strides 4 and 32, 64ch"]
    RADpts["RADAR points (5v5r1l only)"] -.-> RADenc["RadarBevEncoder<br/>DeepRadarNet, quarter-res, 64ch"]
  end
  TVenc & FCenc --> HOOK["MultiModalDataHook<br/>CameraOrder TV, FC1"]
  LIDenc --> HOOK
  RADenc -.-> HOOK
  HOOK --> MD["ModalityDropout<br/>flags [B,1,1,1]"]
  MD --> CAMP["per camera: CylindricalCameraModel<br/>calib 14-d -> CalibEmbedder -> e_cam [B,512]<br/>features stay 64ch"]
  MD --> LIDP["lidar: ConvBnAct2d 64->512 ReLU6<br/>on full s4 and s32 maps (shared)"]
  MD -.-> RADP["radar: ConvBnAct2d 64->512 ReLU6"]
  subgraph FH["FusionHead (SD/fusion_head.py:662)"]
    REF["_reference_points [896,3] (normalized)"] --> QE["_query_embedder MLP 3->512 + type embed"]
    DN["QueryDenoising (train only)<br/>P_dn noisy centres + hybrid mask"] --> QE
    MEM["MemoryState (t-1)"] --> TP["TemporalPrediction<br/>ego-motion + const velocity"]
    TP --> TA["_temporal_alignment<br/>append 256 memory tokens"]
    QE --> TA
    TA --> RS["PositionRescaler<br/>normalized -> metres"]
    RS --> DEC["TransformerDecoder x4"]
    TA --> DEC
    subgraph LAYER["TransformerDecoderLayer (SD/transformer.py:38)"]
      SA["hybrid self-attn 8 heads<br/>+residual"] --> N1["LayerNorm1"]
      N1 --> CA["MultiModalAndLevelDeformableAttention<br/>PositionPredictor -> 1 point<br/>project to 5 cams + 2 BEV levels<br/>grid_sample -> CameraEmbedder (cams)<br/>ReduceConv1x1 fixed sum -> output_proj<br/>+residual"]
      CA --> N2["LayerNorm2"] --> FFN["FFNN 512-2048-512 BN ReLU6<br/>+residual"] --> N3["LayerNorm3"]
    end
    DEC --> PH["PredictionHead (shared, per layer)<br/>pos = ref + clip(delta, 10 m)"]
    PH --> SPLIT["split DN | Q+TR"]
    SPLIT --> TIM["TrackIdManager<br/>0.35 / 0.25 / miss tol 4"]
    SPLIT --> MM2["MemoryManager<br/>top-256 by max sigmoid, detach"]
    TIM --> MM2
  end
  CAMP --> CA
  LIDP --> CA
  RADP -.-> CA
  MM2 --> MEMn["MemoryState (t)"]
  SPLIT --> IBD["InferenceBoxDecoder<br/>max over class, top-256, exp, quaternion"]
  SPLIT --> LOSS["SD/loss.py:71-83 FusionHead loss (train)"]
```

Execution order per frame (code order): `MultiModalDataHook.forward` (`SD/head.py:704-745`) -> `ModalityDropout` (`SD/head.py:558`) -> camera inputs (`:571-576`) -> radar inputs (`:582-585`) -> lidar inputs (`:589-590`) -> `FusionHead.forward` (`:607-610`): query init (`SD/fusion_head.py:922-929`) -> DN (`:950-976`) -> temporal alignment (`:979-989`) -> rescale (`:991`) -> decoder (`:994-1003`) -> prediction head (`:1009-1018`) -> DN split (`:1023-1075`) -> tracking + memory (`:1086-1125`) -> `InferenceBoxDecoder` in inference mode only (`SD/head.py:635-642`).

---

## 1. Camera encoder (`CameraMultiviewEncoder` -> `YoloEncoder`)

| Item | Value |
|---|---|
| Purpose | Per-camera 2D image features for deformable sampling. No camera BEV in GT (`MultiviewSplit.CAM`, `GT/model.py:400`). |
| Location | Construction `MM/components/multimodal_encoder.py:704-725`; network `MM/components/camera/vision_multiview_network.py:287-353`; backbone `MM/components/camera/vision_multiview_camera_backbone.py:45-168` |
| Config | TV: YOLOV4TINY, `{STRIDE_16: 64}`, ReLU; FC1: YOLOV4TINY, `{STRIDE_8: 64}`, ReLU (`GT/model.py:266-283`); `num_cams = {FC1: 1, TV: 4}` (`MM/configs/model/release_temporal/model.py:1645-1648`) |
| Structure | `MultiFocalYoloV4Tiny` (backbone + neck, default `MODIFIED_BIFPN_WITH_ALIGNED_INPUTS`, 192 neck channels; `xtorch_common/src/xtorch_common/config/camera_backbone_config.py:57-58`) -> per-stride `ConvBnAct2d(192 -> 64, k=1, act=relu)` (`vision_multiview_camera_backbone.py:78-88,160-161`) |
| Output | `CameraBackboneOutput(image_features={stride: tuple_per_cam([B,64,H/s,W/s])}, camera_model=...)` (`vision_multiview_network.py:302-304,349-353,369-379`) |
| GT shapes | TV: 4 x [B, 64, H_TV/16, W_TV/16]; FC1: 1 x [B, 64, H_FC1/8, W_FC1/8]. H, W unknown (open question; image size is read at runtime from the reference view, `vision_multiview_network.py:265,287-292`) |
| Camera model | TV `DeformedCylindricalCameraModel`, FC1 `CylindricalCameraModel` (`MM/components/camera/definitions.py:25-26`); `image_size = HW(img_h, img_w)` of the network input (`vision_multiview_network.py:291`) |
| Invalid samples | If any view of a sample is invalid, that sample's features are zeroed (`vision_multiview_network.py:361-367`) |
| Params | Not derived here (YOLOv4-tiny + BiFPN; checkpoint dependent). Final 1x1 conv: 192·64 + 2·64 BN = 12,416 per stride head (inference: `bias=False`, `XT/nn/blocks/conv_norm_act_2d.py:207`) |
| Order in head | `CameraOrder.create_ordered_tuple`: TV then FC1 (`SD/definitions.py:585-594`; `SD/head.py:728`); strides zip `(16, 8)` (`GT/model.py:266`; `SD/head.py:365`) |

Failure modes:
- A zeroed (invalid or dropped) camera does not produce zero after the head's `CameraEmbedder`; see section 5 and doc 05 section 7.1.
- Camera head (FocalHead) is disabled (`GT/model.py:299`), so camera features receive gradient only through the fusion head's sampling.

## 2. Lidar encoder (`LidarBevEncoder` -> `LidarEncoder`)

| Item | Value |
|---|---|
| Purpose | BEV lidar features at two strides |
| Location | `MM/components/multimodal_encoder.py:456-533,778-784`; `MM/components/lidar/lidar_encoder.py:41-161`; `MM/components/lidar/lidar_unet.py:26-163` |
| Config | `UnetLidarEncoderParams(PointPillarsVoxelizer, GROUND_TRUTH_BEV_LAYOUT, 64 ch, strides (4, 32), hard_swish, no bridge, no BiFPN)` (`GT/model.py:406-419`); z in [-5, 5] m (`MM/components/lidar/definitions.py:61-62,102-104`) |
| Voxelizer | PointPillars with VFE + MAPE, 64 channels, one z layer; output permuted to `[B, C, X, Y]` (`XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:300-302,363-396`). Pillar grid 2304 (x) x 768 (y) at 0.125 m (`MM/configs/geometry.py:124-131`; `MM/components/lidar/definitions.py:106-109`) |
| UNet | Stem stride 1 (64 filters), 6 down blocks to stride 64, decoder up to stride 2; 1x1 `ConvBnAct2d -> 64` heads for strides 2, 4, 8, 16, 32 (`lidar_unet.py:48-144`; `lidar_encoder.py:77-86`) |
| Selection | Only strides in `output_strides` (4, 32) are returned (`lidar_encoder.py:151-160`); packed into `MultiStrideFeatures(stride_4, stride_32)` (`multimodal_encoder.py:525-531`) |
| GT shapes | s4: [B, 64, 576, 192] (0.5 m cells); s32: [B, 64, 72, 24] (4 m cells). Axis 2 = vehicle x, axis 3 = vehicle y (`pointpillars_voxelizer.py:388-396`); exact sizes (inference: 2304/4, 768/4, 2304/32, 768/32) |
| Activation | `hard_swish` at the stride heads (`lidar_unet.py:136-141`): outputs can be slightly negative (min -0.375) |

Failure modes: unused stride heads 2/8/16 still computed (F-17); stride-32 map is 4 m per cell (small objects occupy a fraction of one cell).

## 3. Radar encoder (`RadarBevEncoder`, 5v5r1l only)

| Item | Value |
|---|---|
| Enabled | Only when `InputDataId.RADAR` is in the modality set; default GT set has no radar (`GT/model.py:240,294`); `_5v5r1l` uses `LIDAR_RADAR_FC1_TV_INPUT_MODALITIES` (`GT/model.py:472-491`) |
| Location | `MM/components/multimodal_encoder.py:229-341,762-776`; `MM/components/radar/deep_radar_encoder.py:108-194` |
| Layout | Same range as lidar, cells 4x coarser: 0.5 m (`GT/model.py:421-430`) |
| Voxel grid | voxel = 0.5 m x `RADAR_FULL_RES` scale 0.5 = 0.25 m; grid = 2·num_cells = 1152 x 384 (`deep_radar_encoder.py:138-141,155`; `xcontract/src/xcontract/data/definitions/inputs.py:157-161`) |
| Output used | `RADAR_QUARTER_RES` = stride-4 FPN map (`GT/model.py:294`; `multimodal_encoder.py:336-341`) |
| GT shape | [B, 64, 288, 96] at 1.0 m, H = vehicle x (inference: derived from the grid, `deep_radar_encoder.py:170-172`). With the LOCAL environment override (radar layout = lidar layout, F-06) it would be [B, 64, 1152, 384] (inference) |
| Head use | `_radar_embedder` ConvBnAct2d 64->512 ReLU6 on the full map before sampling; `_radar_sampled_feature_projector` = Identity (`SD/head.py:169-176,481-485`) |
| Radar head / radar queries | Auxiliary radar head disabled (`GT/model.py:301`), so `radar_queries` stay `None` even though `use_radar_queries` defaults to True (`SD/sparse_detection_parameters.py:212`; `SD/head.py:451-473`) |

## 4. `CalibEmbedder`

| Item | Value |
|---|---|
| Purpose | Per-camera conditioning vector from calibration; added inside `CameraEmbedder` |
| Location | `SD/head.py:748-770`; instantiated once and shared by all 5 cameras (`SD/head.py:168`) |
| Input | `cone` [B, 14] = `[fu, fv]/1000` (2) + flattened 3x4 camera-to-vehicle extrinsics (12) (`SD/head.py:384-390`) |
| Output | `e_cam` [B, 512] |
| Math | $e = \mathrm{LN}\big(\mathrm{ReLU}(W_2\,\mathrm{ReLU}(W_1 c + b_1) + b_2)\big)$, $W_1\in\mathbb{R}^{256\times14}$, $W_2\in\mathbb{R}^{512\times256}$ (`SD/head.py:751-757`) |
| Params | 14·256+256 + 256·512+512 + 2·512 = **136,448** |
| Failure modes | Intrinsic principal point (u0, v0) not in the vector; translation in metres mixed with focal/1000 (no normalization). With fixed rig calibration `e_cam` is nearly constant per camera, i.e. it acts as a learned per-camera bias (inference). |

## 5. `CameraEmbedder`

| Item | Value |
|---|---|
| Purpose | Lift sampled 64-ch camera features to C = 512 and add camera identity |
| Location | `SD/head.py:773-792`; bound per camera with `partial(..., calibration_embed=e_cam)` (`SD/head.py:398`) |
| Applied | **After** `grid_sample`, on [B, 64, 1, N_tok·P] (`SD/deformable_cross_attention.py:687-701`) |
| Math | $s = \mathrm{ReLU6}\big(W_c\,f + e_{cam}\big)$, $W_c\in\mathbb{R}^{512\times64}$, no bias (`SD/head.py:776-777,790-791`) |
| Output | [B, 512, 1, N_tok] per camera |
| Params | 64·512 = **32,768** (shared by all cameras) |
| Failure modes | If $f = 0$ (projection invalid, outside image, camera dropped, invalid sample), $s = \mathrm{ReLU6}(e_{cam}) \neq 0$ (F-10). Since `e_cam` passed through LayerNorm, roughly half its channels are positive (inference), so the leak has substantial norm. |

## 6. Lidar and radar embedders

| Item | Lidar | Radar (5v5r1l) |
|---|---|---|
| Location | `SD/head.py:177,515-524` | `SD/head.py:170,481-485` |
| Op | `ConvBnAct2d(64 -> 512, k=1, ReLU6)` on full maps, **before** sampling; post-sampling embedder is identity (`SD/head.py:523`) | same op; post-sampling `nn.Identity` (`SD/head.py:172-176`) |
| Shapes | s4 [B,64,576,192] -> [B,512,576,192]; s32 [B,64,72,24] -> [B,512,72,24] | [B,64,288,96] -> [B,512,288,96] (inference) |
| Params | 64·512 + 2·512 = **33,792** (one module shared by both strides) | 33,792 (built also in the default config, unused: dead, F-15) |
| Math | $F' = \mathrm{ReLU6}(\mathrm{BN}(W_l F))$ | same |

Failure modes:
- One `BatchNorm2d` serves both lidar strides (`SD/head.py:521`): two forward calls per step with different statistics; running stats are an EMA over both levels, while training normalizes each call with its own batch stats (hypothesis: train/eval mismatch for the s4 vs s32 branch; measure by comparing per-level batch mean/var against `running_mean/var` in eval).
- Lidar dropout zeroes the 64-ch input, giving a spatially constant $\mathrm{ReLU6}(\beta - \gamma\mu/\sigma)$ map, not zero (`SD/head.py:516-519`) (inference).
- Embedding the full stride-4 map (576·192 = 110,592 cells x 512 ch) costs far more than embedding only the 1152 samples (F-17).

## 7. `ModalityDropout`

| Item | Value |
|---|---|
| Location | `SD/head.py:829-1006`; called at `SD/head.py:558` |
| Config | p = 0.1, steady for 11 iterations (`TC:443-445`); droppable = all active modalities (camera, lidar in default) |
| Training rule | Every 11 calls: $u_b\sim U(0,1)$, drop sample b iff $u_b \ge 1-p$ and $u_b \ne \min u$ (keeps at least one full sample); one modality chosen uniformly (`SD/head.py:927-946`) |
| Inference | Drops only modalities configured `drop_*_in_inference` (all False) (`SD/head.py:948-981`) |
| Output | `(camera, radar, lidar)` flags, each `None` or bool [B,1,1,1] |
| Effect | Features zeroed by `torch.where` before embedding: camera (`SD/head.py:392`), radar (`:440-441`), lidar (`:516-519`) |
| Params | 0 |
| Failure modes | Python-side counter state (`_steady_dropout_counter`) is per process, not per sequence; the same drop pattern spans sequence boundaries (inference). Camera drop yields `ReLU6(e_cam)` for every query and camera (section 5). |

## 8. `FusionHead`

| Item | Value |
|---|---|
| Location | `SD/fusion_head.py:662-1362` |
| Inputs | `FusionHeadInput(cross_attn_input=DefAttInput, rel_odometry, gt, radar_queries)` (`SD/fusion_head.py:103-123`); `MemoryState` (`SD/memory_manager.py:62-88`) |
| Outputs | `FusionHeadOutput` (4-tuples per layer of logits/boxes, `track_indices` [B,1152]) (`SD/fusion_head.py:275-314`), `DenoisingOutputs` (train), new `MemoryState`, `TokenHaltingOutput=None` |
| Sub-modules | `MemoryManager` (`:687-693`), `TrackIdManager(0.35, 0.25, 4, in_place=False)` (`:694-699`; `TC:421-423`), `TransformerDecoder` (`:703`), `PredictionHead` (`:706-710`), `TemporalPrediction` (`:711`), `_query_embedder` (`:715-720`), `_reference_points` (`:721`), `PositionRescaler` (`:730`), `QueryDenoising` (`:733-743`), `_query_type_embed_learned` (`:746`), radar projector + type embed (`:747-752`, dead) |
| Batch size source | lidar features first (JIT tracing reasons) (`:913-919`) |
| Precondition | `memory_state` must be non-None in temporal mode (`:904`) |

## 9. Query embedder and learned reference points

| Item | Value |
|---|---|
| Location | `SD/fusion_head.py:715-721,922-929` |
| Reference points | `nn.Parameter(torch.rand(896, 3))`: initialized U[0,1)^3 in normalized box space; **no** sigmoid/clamp afterwards (`:721,922`) |
| Positional embedding | $\mathrm{pos} = \mathrm{LN}(W_2\,\mathrm{ReLU6}(W_1 r + b_1) + b_2) + t_{learned}$, $W_1\in\mathbb{R}^{512\times3}$ (`:715-720,923-929`). Code comment "3 * C // 2" at `:925` is wrong; the hidden width is C |
| Content | zeros [B, 896, 512] (`:926`) |
| Type embedding | `_query_type_embed_learned` [512], zero-init, added to learned and DN positions (`:746,929,974`); **not** added to memory positions (`:1323`) |
| Shapes | `ref_points3d` [B,896,3]; `query_pos` [B,896,512]; `input_queries` [B,896,512] |
| Params | 3·512+512 + 512·512+512 + 2·512 = 265,728 (embedder) + 2,688 (refs) + 512 (type) = **268,928** |
| Failure modes | Unconstrained learned refs may drift outside [0,1] (F-14); no data-dependent query selection: the 896 anchors are static across scenes. |

## 10. `TemporalPrediction` and `_temporal_alignment`

| Item | Value |
|---|---|
| Location | `TemporalPrediction` `SD/fusion_head.py:1525-1588`; `_temporal_alignment` `:1243-1362` |
| Inputs | `MemoryState.reference_points` [B,256,3] metres (previous ego frame), `velocities` [B,256,2], `token_embedding` [B,256,512]; `rel_odometry.relative_ego_poses` [B,4,4] (last -> current), `relative_ego_pose_timestamps_s` [B,1] |
| Math | With $T=[R\,|\,t]$ the top 3x4 of the pose (`:1555`): $p' = R p + t$ (`:1581-1582`); if $p=(0,0,0)$ then $p'=0$ (`:1586-1587`); $v' = R_{:,0:2}\,v\in\mathbb{R}^3$ (`:1562`); $\hat p = p' + v'\,\Delta t$ (`:1563`); returns $\hat p$ and $v'_{0:2}$ (`:1565`) |
| Re-embedding | $r^{mem} = (\hat p - r_{min})\odot r_{range}^{-1}$, no clamp (`:1322`); $\mathrm{pos}^{mem}$ = same `_query_embedder` (`:1323`); content = stored last-layer embedding (`:1324`) |
| Concatenation | queries, pos, refs become [B, (P_dn+)896+256, ·] (`:1327-1332`); memory tokens are appended **after** learned (and DN-prefixed) tokens |
| Separate K/V memory | None when `memory_num_frames == 1` (`:1334-1339`) |
| Params | 0 (shares `_query_embedder`) |
| Failure modes | First frame: all 256 memory slots are zeros -> 256 identical tokens at the ego origin (normalized (1/3, 1/2, 1/2)) with zero content (inference); out-of-range tracked refs give OOD embedder inputs (no clamp, unlike radar proposals at `:781-782`); constant-velocity model only; $v'_z$ shifts $\hat p_z$ by $(R_{20}v_x+R_{21}v_y)\Delta t$. |

## 11. `TransformerDecoderLayer` and `TransformerDecoder`

| Item | Value |
|---|---|
| Location | `SD/transformer.py:38-228` (layer), `:231-320` (decoder) |
| Params source | `TransformerDecoderLayerParams` defaults: 8 hybrid heads, groups 0 (= 8, MHA), dropouts 0.1, FFN 2048, `use_checkpoint=True` (`SD/sparse_detection_parameters.py:45-64`); C = 512, cameras 5, camera levels 1, lidar levels 2, radar levels 0 (`GT/model.py:194-219`); `cross_attn_compute_weights=False` (`TC:338,431`) |
| Input | `query` [B,N_tok,512], `query_pos` [B,N_tok,512], `reference_points` [B,N_tok,3] metres, `cross_attn_input`, `attn_mask` [B·8,N_tok,N_tok] bool or None, `temp_memory=None` |
| Order (post-norm) | (1) hybrid self-attn + residual (`:163-179`) -> (2) `_norm1` LayerNorm (`:188`) -> (3) deformable cross-attn with internal residual (`:191-194`) -> (4) `_norm3(_ffnn(_norm2(q)))`, FFNN has its own residual (`:202`) |
| Math | $q_1=\mathrm{LN}_1(q+\mathrm{Drop}(\mathrm{MHA}(q+\mathrm{pos},q+\mathrm{pos},q)))$; $q_2=q_1+\mathrm{Drop}(W_o\,\textstyle\sum_m s_m+b_o)$; $\tilde q=\mathrm{LN}_2(q_2)$; $q_3=\mathrm{LN}_3(\tilde q+\mathrm{Drop}(W_b\,\mathrm{ReLU6}(\mathrm{Drop}(\mathrm{BN}(W_a\tilde q+b_a)))+b_b))$ |
| Decoder | Runs 4 layers, `_norm` = Identity (`use_norm_layer=False`), collects per-layer outputs; same `reference_points` passed to every layer (`:305-314`) |
| Checkpointing | Activation checkpointing of each layer in training (`:223-227`) |
| Params per layer (trainable) | hybrid attn 1,049,088 (inference: projections are linear, `XT/nn/blocks/sliced_multihead_attention.py:87-112`) + PositionPredictor 1,539 + output_proj 262,656 + FFN 2,103,808 (incl. BN 4,096) + 3 LN 3,072 = **~3.42 M**; x4 = ~13.7 M |
| Frozen/dead per layer | ReduceConv1x1 weight 512·3584 = 1,835,008 (`requires_grad=False`); FFN `_w_folded/_b_folded` 1,050,624 (`nn.Parameter`, used only after `infer()`, `XT/nn/blocks/linear_norm.py:61-62,82`); `TransformerDecoder._alphas` 1 param (`SD/transformer.py:259`, unused: UNet skips off) |
| Failure modes | BatchNorm1d in FFN normalizes over all tokens incl. DN and padded DN slots during training, but over 1152 tokens in eval (F-18); masked padded DN rows produce NaN, replaced by `nan_to_num` after the decoder (`SD/fusion_head.py:1005-1006`) but NaNs pass through each layer's BN batch statistics first (inference: verify with a capture). |

## 12. Hybrid self-attention (`MultiheadAttentionWithSkipConnection` + `SlicedMultiheadAttention`)

| Item | Value |
|---|---|
| Location | Wrapper `XT/nn/blocks/skip_attention.py:48-184`; core `XT/nn/blocks/sliced_multihead_attention.py:29-475`; built at `SD/transformer.py:53-63` with `is_attention_mask_batched=True` |
| Projections | 8 x q, 8 x k, 8 x v `Projection(512 -> 64, bias=False)`, out `Projection(512 -> 512)` (`sliced_multihead_attention.py:87-112`); Xavier init, zero bias (`SD/transformer.py:103-109`) |
| Math | per head $h$: $A_h=\mathrm{softmax}\!\big(\tfrac{(X+P)W_q^h\,((X+P)W_k^h)^\top}{\sqrt{64}} + \mathcal{M}\big)$, $O=[A_1XW_v^1,\dots,A_8XW_v^8]W_o+b_o$, output $X+\mathrm{Drop}(O)$. Position added to Q and K, not V (`skip_attention.py:146-151,179-183`) |
| Keys | the same token set: [DN \| Q \| TR] (`SD/transformer.py:158-160`) |
| Mask $\mathcal{M}$ | Training: DN<->DN only within group; every row sees clean Q; clean and TR rows see TR; DN rows see TR; clean/TR rows do **not** see DN; padded DN rows and columns blocked (`SD/denoising.py:412-457`). Eval/inference: `None` (full attention over 1152) |
| Paths | Training without tracer: fused SDPA with attention dropout 0.1 (`sliced_multihead_attention.py:289-372`); tracer active or eval: explicit per-head loop returning weights (`:393-475`; `SD/transformer.py:174`) |
| Params | 3·8·512·64 + 512·512 + 512 = **1,049,088** per layer (inference: out bias) |
| Failure modes | O(N_tok^2) memory: with P_dn up to 2500 (250 GT x 10) the sequence reaches 3652 (inference); fully masked rows -> NaN. |

## 13. `MultiModalAndLevelDeformableAttention`

| Item | Value |
|---|---|
| Location | `SD/deformable_cross_attention.py:469-614` |
| Constructor (GT) | `embed_dim=512, num_heads=8 (unused), dropout=0.1, num_deformed_points=1, bias=2.0, num_cameras=5, num_cam_levels=1, num_radar_levels=0, num_lidar_levels=2, compute_weights=False` (`SD/transformer.py:65-77`) |
| Sub-modules | `PositionPredictor` (`:525-527`), `PositionProjector` (`:528`), `ReduceConv1x1(512, 7)` (`:529-532`), `output_proj` Linear 512->512 Xavier, zero bias (`:534-536`), dropout (`:538`). `AttentionPredictor` not built (`:540-550`) |
| Forward | `q+pos` -> positions [B,1,N_tok,3] (`:580-581`) -> 7 sampling grids [B,1,N_tok,2] (`:582-587`) -> 7 sampled maps [B,512,1,N_tok] (`:588-599`) -> concat/permute [B,7·512,1,N_tok] (`:601-608`) -> fixed sum [B,512,1,N_tok] (`:609`) -> [B,N_tok,512] (`:610`) -> `output_proj`, dropout, + `query` (`:612-613`) |
| Returns | `(output, inputs.attention)`; `inputs.attention` is `None` in GT (`:614`) |

### 13.1 `PositionPredictor`

| Item | Value |
|---|---|
| Location | `SD/deformable_cross_attention.py:165-200` |
| Math | $x_{samp} = r + W_p(q+\mathrm{pos}) + b_p$, $W_p\in\mathbb{R}^{3\times512}$ (P = 1), $b_p\sim U(-2,2)$ m at init (`:181-182`; bias 2.0 from `SD/transformer.py:74`) |
| In/out | `query` [B,N_tok,512], `reference_points` [B,N_tok,3] m -> [B,1,N_tok,3] m, vehicle frame (`:195-200`) |
| Params | 1,539 per layer |
| Notes | Offsets are unbounded metres; each layer has its own predictor, so the sampling point moves per layer even though `r` does not. |

### 13.2 Camera projection (`VehicleToCameraCoordinates`, `CameraToImageCoordinates`)

| Item | Value |
|---|---|
| Location | `SD/deformable_cross_attention.py:203-230,233-295,333-342` |
| Extrinsics | camera -> vehicle 3x4, inverted on the fly: $x_c = R^\top (x_v - t)$ (`:222-229`) |
| Projection | Cylindrical only: $u = u_0 + f_u\arctan(x_c/z_c)$, $v = v_0 + f_v\,y_c/\sqrt{x_c^2+z_c^2}$ with $z_c \leftarrow \max(z_c, 0.5)$ (`:273-284`) |
| Normalization | $\bar u = u/(W/2)-1$, $\bar v = v/(H/2)-1$ (`:287-288`) |
| Validity | valid iff $z_c > 0.5$ m; invalid -> $\bar u = 1.1$; valid $\bar u$ and all $\bar v$ clamped to [-1.1, 1.1] (`:274,289-290`); no `x_cam_clamp` (`:304`) |
| TV model | plain cylinder replaces deformed cylinder (`SD/head.py:214,374-375`) |
| Pinhole | `NotImplementedError` (`:294-295`) |

### 13.3 BEV projection

$\bar x = 2(x-x_{min})/(x_{max}-x_{min})-1$, $\bar y$ likewise, grid = $(\bar y, \bar x)$ because `grid_sample` indexes (W, H) and the BEV maps are [X, Y] (`SD/deformable_cross_attention.py:345-359`). One grid serves both lidar levels (`:697-701`). Details in doc 05 section 5.

### 13.4 Sampling

`F.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False)` per feature map, then the sensor's embedder: `CameraEmbedder` for cameras, identity for lidar/radar (`SD/deformable_cross_attention.py:687-701`; `SD/head.py:398,484,523`).

Failure modes (detail in doc 05 section 7): out-of-view leak (F-10), deformed-cylinder mismatch for TV (F-11), single point and unweighted sum (F-12), no learned per-sensor weighting so a query cannot suppress an irrelevant camera except through `W_o` on the sum. Latent: with `compute_weights=True` and P > 1 the feature order (point-major) and weight order (map-major) differ (`:601-605` vs `:455-465`) (F-16, inactive in GT).

## 14. `ReduceConv1x1`

| Item | Value |
|---|---|
| Location | `XT/nn/blocks/reduce_conv.py:27-90`; built at `SD/deformable_cross_attention.py:532` |
| Math | $\mathrm{out}_c = \sum_{m=0}^{6} x_{m\cdot512+c}$, i.e. $\sum_m s_m$ (`reduce_conv.py:59-71`, reduction `SUM`, const 1.0) |
| In/out | [B, 3584, 1, N_tok] -> [B, 512, 1, N_tok] |
| Params | 1,835,008 frozen (`requires_grad=False`, `:71`), 0 trainable |
| Failure modes | Sum, not mean: the scale of the aggregated feature grows with the number of maps that return non-zero values (with the F-10 leak, all 5 cameras always contribute). |

## 15. `FFNN`

| Item | Value |
|---|---|
| Location | `XT/nn/blocks/ffnn.py:21-87`; `XT/nn/blocks/linear_norm.py:21-112`; built at `SD/transformer.py:79-86` |
| Math | $y = x + \mathrm{Drop}\big(W_b\,\mathrm{ReLU6}(\mathrm{Drop}(\mathrm{BN}(W_a x + b_a))) + b_b\big)$; BN over the token axis via transpose (`linear_norm.py:75-86`; `ffnn.py:79-87`) |
| Shapes | [B,N_tok,512] -> [B,N_tok,2048] -> [B,N_tok,512] |
| Params | 512·2048+2048 + 2·2048 + 2048·512+512 = **2,103,808** trainable + 1,050,624 dead folded params |
| Failure modes | F-18 (token-composition-dependent BN statistics). |

## 16. `PredictionHead`

| Item | Value |
|---|---|
| Location | `SD/fusion_head.py:1365-1485`; shared across the 4 layers (`:706-710,1018`) |
| Classification | $\ell = W_K\,\phi(\phi(q))$, $\phi(x)=\mathrm{ReLU6}(\mathrm{LN}(Wx+b))$, bias of last layer $= -\log((1-0.01)/0.01)$ (`:1391-1397,1418`) |
| Regression trunk | $h = \mathrm{ReLU6}(W_2\,\mathrm{ReLU6}(W_1 q+b_1)+b_2)$ (`:1400-1404`) |
| Outputs per layer | logits [B,N,K]; position $= r + \mathrm{clip}(W_{pos}h, -10, 10)$ m [B,N,3] (`:1468`); log dims [B,N,3]; (sin, cos) yaw unnormalized [B,N,2]; vehicle lights [B,N,9]; velocity [B,N,2]; acceleration [B,N,2]; yaw rate [B,N,1] (`:1465-1474`) |
| Params | cls 2·(262,656+1,024) + 513K; reg trunk 525,312; heads 513·(3+3+2+9+2+2+1) = 11,286; total **1,066,010** for K = 4 |
| Failure modes | Box centre is limited to ±10 m per axis around the fixed anchor `r` (F-13); orientation not normalized before decoding. |

## 17. `InferenceBoxDecoder`

| Item | Value |
|---|---|
| Location | `SD/fusion_head.py:545-659`; helpers `:126-272,411-486`; built at `SD/head.py:208-213` |
| Config | `max_num_detections = 256` (head `max_detections`, `TC:454`; not the task's 300, F-01), `reorder_topk=False`, `num_memory_tokens=256` |
| Math | $s_i = \sigma(\max_k \ell_{ik})$, class $=\arg\max_k \ell_{ik}$ (`:160`); top-256 over 1152 by $\max_k\ell$ (`:161`); gather boxes (`:223-256`); dims $=\exp$ (`:467`); quaternion from (cos, sin) (`:468`); lights softmax per 3 (`:244-247`); label offset reverted (`:258-259`) |
| Output | `TrackedBox3dInferenceDecoding`: center [B,256,3], dimension [B,256,3], quaternion [B,256,4], objectness [B,256,1], labels [B,256,1], light probs [B,256,9], velocity [B,256,2], acceleration [B,256,2], yaw rate [B,256,1], track_id [B,256,1] (`:465-485`) |
| Params | 0 |
| Failure modes | No NMS, no score threshold in `forward` (`:559-560`); duplicates from neighbouring anchors survive unless self-attention suppresses them. |

## 18. `MemoryManager`

| Item | Value |
|---|---|
| Location | `SD/memory_manager.py:361-496`; called at `SD/fusion_head.py:1109-1125` |
| Init state | zeros emb [B,256,512], refs [B,256,3], vel [B,256,2]; track ids -1 [B,256]; misses 0; `max_track_id` -1 [B] (`:404-413`) |
| Update | `selection = topk(scores [B,1152], 256)` (`:462-463`), no reorder (`:465`); gather emb/refs/vel/track/miss (`:472-478`); single frame so no concatenation (`:481-487`); all fields `.detach()` (`:489-496`) |
| Stored values | emb = last-layer output tokens; refs = last-layer predicted centres in metres (current ego frame); vel = last-layer predicted velocity (`SD/fusion_head.py:1089,1096,1116`) |
| Params | 0 |
| Failure modes | A track whose query falls out of the top-256 is dropped from memory regardless of its track state (implicit death, F-32); no gradient through time. |

## 19. `TrackIdManager`

| Item | Value |
|---|---|
| Location | `XT/nn/heads/object_detection/track_id_manager.py:21-101`; called at `SD/fusion_head.py:1213-1220` |
| Inputs | scores [B,1152] (sigmoid of max parent-class logit, `SD/fusion_head.py:1094,847-867`), track ids `[−1 x 896 ; mem.track_indices]` [B,1152], misses [B,1152], `max_track_id` [B] |
| Rules | high: $s \ge 0.35$ -> misses = 0; active and $s < 0.25$ -> misses += 1; inactive and high -> new id = max_id+1, +2, ... in slot order (`:76-94`); misses > 4 -> id = -1 (`:96-100`) |
| Output | track ids [B,1152] int32 (also `FusionHeadOutput.track_indices`), misses, `max_track_id` |
| Params | 0 (`@torch.no_grad`, `:59`) |
| Failure modes | Death needs 5 consecutive low frames (misses > 4); `max_track_id` and `num_misses` are modified in place even with `in_place=False` (`:82-83,94`); a killed slot whose token stays in the top-256 can be re-born with a new id (inference). |

## 20. `QueryDenoising`

| Item | Value |
|---|---|
| Location | `SD/denoising.py:46-459`; called at `SD/fusion_head.py:950-976` (training only: `SD/head.py:552-555`) |
| Config | G = 10, noise scale 1.0, noise trans 0.0, threshold 0.7, background id = K (`TC:436-442`; `SD/fusion_head.py:733-743`) |
| Noise | per-axis $u\sim U(-1,1)^3$; extents $e_x=\sqrt{(l\cos\psi)^2+(w\sin\psi)^2}$, $e_y=\sqrt{(l\sin\psi)^2+(w\cos\psi)^2}$, $e_z=h$; $\tilde c = c + u\odot e/2$; normalized $(\tilde c - r_{min})/r_{range}$ clamped to [0,1]; label := background iff $\max_i|u_i| > 0.7$ (`:276-304`), so $P(\text{positive}) = 0.7^3 = 0.343$ |
| Layout | [B, P_dn, 3] padded block, P_dn = 10·max_gt; group g occupies slots [g·max_gt, (g+1)·max_gt) (`:341-361`) |
| Mask | [B·8, P_dn+896+256, P_dn+896+256] bool, True = blocked (`:399-457`) |
| Outputs | combined refs [B,P_dn+896,3], mask, P_dn, `DenoiseTargetData` (`:191-199`) |
| Params | 0 |
| Failure modes | ~66% DN negatives (F-30); padded DN slots sit at normalized (0,0,0) = metric corner (-96,-48,-5) and still pass cross-attention and FFN BN (inference). |

---

## 21. Parameter summary (fusion side, trainable unless stated)

| Block | Params |
|---|---|
| CalibEmbedder | 136,448 |
| CameraEmbedder | 32,768 |
| Lidar embedder | 33,792 |
| Radar embedder (dead in default) | 33,792 |
| Query embedder + refs + type embed | 268,928 |
| Radar feature projector + radar type embed (dead) | 33,280 + 512 |
| 4 x decoder layer | ~13.68 M (+7.34 M frozen ReduceConv, +4.20 M dead folded FFN params) |
| PredictionHead (K = 4) | 1,066,010 |
| **Fusion side total (trainable, live)** | **~15.2 M** |

Encoder parameter counts are not derived here.

---

## Corrections to discovery notes

| Discovery claim (02/01) | Correction | Evidence |
|---|---|---|
| FFN = "Linear-BatchNorm-ReLU6 512->2048->512" | Linear -> BN -> Dropout -> ReLU6 -> Linear -> Dropout, **plus an identity residual** inside `FFNN`; BN only after the first Linear | `XT/nn/blocks/ffnn.py:79-87`; `XT/nn/blocks/linear_norm.py:75-86` |
| Tracking "death after 4 misses" | Death when `num_misses > 4`, i.e. on the 5th consecutive frame with score < 0.25 | `XT/nn/heads/object_detection/track_id_manager.py:96` |
| `v_curr = R[:, :2]·v` | Uses the first two columns of all three rows of the 3x4 pose: 3-D $v'$ that also shifts $\hat p_z$; only xy are returned | `SD/fusion_head.py:1562-1565` |
| Sampled features "-> per-sensor embedder" | Only cameras have a post-sampling embedder; lidar/radar post-sampling embedders are identity (their 1x1 conv runs before sampling) | `SD/head.py:398,484,523` |
| "sampled feature per map [B,512,1,L]" | Camera `grid_sample` output is [B,64,1,L]; becomes [B,512,1,L] after `CameraEmbedder` | `SD/deformable_cross_attention.py:687-701`; `SD/head.py:776` |
| Memory queries "re-embedded with the same `_query_embedder`" (complete) | Correct, and they get **no** query-type embedding (learned and DN do) | `SD/fusion_head.py:929,974,1323` |
| Lidar s4 shape "(inference)" | Axis order confirmed as [B, C, X, Y] by the voxelizer; [B,64,576,192] follows from the layout | `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:388-396` |
| Lidar embedder (implicitly one per level) | One `ConvBnAct2d` (one BN) is shared by both lidar strides | `SD/head.py:177,521` |
| Dead params list F-15 | Add FFN `_w_folded/_b_folded` (~1.05 M per layer, unused in training) and frozen `ReduceConv1x1` weights (1.84 M per layer) | `XT/nn/blocks/linear_norm.py:61-62`; `XT/nn/blocks/reduce_conv.py:71` |
| Query embedder (code comment) | `SD/fusion_head.py:925` comment "3 * C // 2" is wrong; hidden width is C | `SD/fusion_head.py:715-720` |
| Zero-sample leak only via invalid projection | Same leak for dropped cameras (ModalityDropout) and invalid samples zeroed by the camera network | `SD/head.py:392`; `MM/components/camera/vision_multiview_network.py:361-367` |

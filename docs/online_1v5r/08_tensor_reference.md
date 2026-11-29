# 08 Tensor reference: online 1v5r model

The important tensors of `sparse_detection_temporal_1v5r_loomy` (mono) and `_trifocal` per stage, in execution order, with the QNN-relevant precision. Static analysis; `path:line` is relative to the reference root; **(inference)** = not directly verified (mostly runtime sizes and AMP dtypes); **(derivation)** = arithmetic on verified values. Mirrors `../ground_truth/08_tensor_reference.md`.

Aliases: as in `03_module_reference.md` (`MM/`, `SD/`, `V5/`, `TC/`, `QD/`, `RT/`, `FH`, `DCA`, `MME/`, `DRE/`, `RPV/`, `PPV/`, `EPS/`, `DPE/`, `LH5/`, `FPN/`, `CAMN/`, `CAMB/`, `ICFG/`, `ADEF/`, `INP/`, `XT/`). `LNM/` = `MM/configs/model/layer_name_sub_mappings.py`; `RTD/` = `MM/configs/model/release_temporal/definitions.py`.

Symbols: B batch; C = 256; R = 32 radar queries; Q = 256 learned queries; TR = 192 memory tokens; N = R+Q+TR = 480 (eval/inference); P_dn = 10·max_i(num_gt_i) (training only); N_t = P_dn + N; K = 11 classes (inference), K_p = 4 parent classes; L = 4 layers. FC1 map H_f x W_f = 40 x 72 (mono) / 80 x 144 (trifocal) (derivation, `03` §1). Slot layout at inference: radar [0, 32), learned [32, 288), memory [288, 480).

Frames: **veh** = current ego frame (m); **veh(t-1)** = previous ego frame; **cam** = FC1 camera frame (z forward); **img** = pixels of the mono L1-wide image or the trifocal wide-L2 reference view; **norm-img** = grid_sample coordinates in [-1.1, 1.1]; **box-norm** = $(p-r_{min})/r_{range}$ with $r_{min}=(-96,-48,-5)$, $r_{range}=(288,96,10)$; **BEV** = [X, Y] grid over x [-96, 192], y [-48, 48]; **pillar** = 0.5 m pillar grid 576 x 192.

Dtypes: torch training uses `bf16-mixed`, inherited from the release trainer (inference: S1 does not override the precision; see `../ground_truth/08`). "f32*" = float32 storage, bf16 activations under autocast. **QNN column**: "8" = default 8-bit activations (inference: QNN default for unlisted tensors), "16" = 16-bit fixed point via an override, "16f" = `{"dtype": "float", "bitwidth": 16}`, "-" = not in the QNN graph (host side or training only). The overrides are `QUANT_OVERRIDES_BASE` + `_CAMERA_FC1` + `_RADAR` (empty) + `_RADAR_QUERIES` (`V5/model.py:388-393`; `QD:28-185`); trifocal renames `input_*_0` to `input_*_2` (`V5/model.py:310`; `RT/:1306-1320`). Node-name keys based on op counters (for example `Concat_3`, `Slice_1`) are fragile (DC-R-08).

---

## 1. Inputs and state

| Name (QNN input) | Shape | Dtype | Frame | Normalisation / range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| FC1 image, mono (`input_0`) | [B, 1, 3, 1280, 2304] (inference: channel layout per loader image type) | f32 | img | backbone-specific | 8 | L1-wide FC1 image | loader (`ICFG:23`) | `CAMN:286-301` |
| FC1 far / mid / wide, trifocal (`input_0/1/2`) | [B,1,3,640,1152], [B,1,3,512,1408], [B,1,3,640,1152] | f32 | img per view | RGB (`ICFG:96-119`) | 8 | trifocal crops | loader; QC steps crop inside the model (`ICFG:121-147`; `INP:121-126`) | `CAMB:121-138`; `MFY:153-195` |
| FC1 `intrinsic_params` (`input_intrinsic_params_0` mono, `_2` trifocal) | [B, 1, 1, 1, 5] (inference, GT layout) | f32 | - | pixels: fu, fv, u0, v0, cut | **16** | intrinsics of the reference view | `CAMN:286-292` | `SD/head.py:378,386`; `DCA:116` |
| FC1 `extrinsics` (`input_extrinsics_0` / `_2`) | [B, 1, 1, 3, 4] | f32 | cam -> veh | metres | **16** | camera-to-vehicle pose | same | `SD/head.py:379,387`; `DCA:115,222-229` |
| Radar points (torch only) | `RadarPointCloudData`: xyz [B, N_pts, 3] + features [B, N_pts, 5] (v_r_og, rcs, delta_t, sensor id, generation), N_pts ≤ 100,000 (inference: fixed-size NaN padding) | f32 | veh | raw (`ADEF:62-68,35`) | - | accumulated 5-radar cloud | Loomy loader; `RFT/:298-303` filter | `MME:273-305,370-376` |
| `radar_voxel_feat_enc` | [B, 100, 100, 100] = 10,000 voxels x (10 points x 10 features) | f32 | pillar | each feature min-max -> [0, 1] (`RPV:258-296`); padding 0 | 8 (16-bit [0,1] override commented out, `QD:172-185`) | voxel features | `PPV:535-541` (host, `use_voxelizer=False` for convert/QNN `RT/:1386`) | `EPS:552-569` |
| `radar_voxel_coords` | [B, 10000, 2] | int32 | pillar | [x_idx, y_idx]; unused slots (0, 0) | int | voxel pillar indices | `PPV:80-81,535` | `EPS:483-508` |
| `rel_odometry.relative_ego_poses` | [B, 4, 4] | f32 | veh(t-1) -> veh | metres | **16f** (`QD:47`) | ego motion | data `REL_ODOM` | `FH:1555` |
| `rel_odometry.relative_ego_pose_timestamps_s` | [B, 1] | f32 | - | seconds | **16f** (`QD:48`) | Δt | same | `FH:1558` |
| `MemoryState.token_embedding` | [B, 192, 256] | f32 | - | post-LN3 tokens | **16** (`QD:50,91`) | memory content | `SD/memory_manager.py:489-490` | `FH:1324` |
| `MemoryState.reference_points` | [B, 192, 3] | f32 | veh(t-1) | metres, zeros = empty | **16f** (`QD:49,90`) | memory centres | `SD/memory_manager.py:491` | `FH:1556` |
| `MemoryState.velocities` | [B, 192, 2] | f32 | veh(t-1) | m/s | **16f** (`QD:51,89`) | memory velocity | `SD/memory_manager.py:492` | `FH:1557` |
| `MemoryState.track_indices` | [B, 192] | int32 | - | -1 = inactive | int | ids | `SD/memory_manager.py:493` | `FH:1213` |
| `MemoryState.num_misses` | [B, 192] | int32 | - | count | int | misses | `SD/memory_manager.py:494` | `FH:1214` |
| `MemoryState.max_track_id` | [B] | int32 | - | -1 = first frame | int | largest id | `SD/memory_manager.py:495` | `FH:1217` |
| `inputs.gt.fusion` (train) | ragged boxes [n_i, 16], labels [n_i] (subclass ids), motion masks, `camera_visibility_mask` [B, K_gt] | f32 / int / bool | veh | as GT doc §1; visibility = FC1 projection with occlusion | - | GT for DN and losses | `SD/data_converter.py:118-150` | `SD/head.py:552-566`; `FH:950-967` |

Initial state: zeros, ids -1, misses 0, `max_track_id` -1 (`SD/memory_manager.py:404-413`).

## 2. Encoder internals and outputs

### 2.1 FC1 camera

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| BiFPN level at "stride 32" | [B, 192, H_f, W_f] | f32* | img | - | 8 | neck features | `MFY:183-195` | `CAMB:149-161` |
| `image_features[STRIDE_32]` (QNN `vision_image_space_feats_4` mono / `_2` trifocal) | tuple of 1 x [B, 64, 40, 72] mono / [B, 64, 80, 144] trifocal | f32* | img (stride 32 L1 / 8 L2) | ReLU6 [0, 6] (`Clip` node) | 8 | FC1 map sampled by the head and the focal head | `CAMB:160-161`; `CAMN:306-379` | `SD/head.py:370,408` |
| STRIDE_16 encoding | pruned (not requested by SD) | - | - | - | - | - | `CBK:218-257` | - |
| `camera_model` | `CylindricalCameraModel`, `image_size` 1280 x 2304 (mono) / 640 x 1152 (trifocal) | f32 | - | - | - | projection parameters | `CAMN:287-292` | `SD/head.py:367-382` |
| Camera concat (`/model/_backbone/CameraFC1Encoder/_camera_encoder/Concat_output_0`) | (inference: stacked calibration) | f32 | - | - | **16** (`QD:165`) | camera-parameter stack | `CAMN:98-110` | head |

### 2.2 Radar

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| Point features (valid points) | [N_valid, 10] | f32 | veh | raw before normalisation | - | x_rel, y_rel, x, y, z, r, n, v_r_og, rcs, dt | `PPV:364-392` | `PPV:42-149` |
| Point-MLP output | [B, 100, 100, 32] per point slot (eval: 10 slots) | f32* | - | ReLU6 [0, 6] | 8 (QAT quint8) | encoded points | `EPS:270-281,397-438` | `EPS:472` |
| Pillar feature | [B, 100, 100, 32] -> [B, 10000, 32] | f32* | - | max over 10 points | 8 | pillar code | `EPS:472,571-575` | `EPS:577-582` |
| Scatter canvas | [B, 576, 192, 32] -> [B, 32, 576, 192] | f32* | pillar [X, Y] | 0 in empty cells; MLP(0) in cell (0,0) (1V-C1) | 8 | pseudo image | `EPS:483-508`; `DPE:182` | `DPE:183` |
| ResNet outputs | [B,32,576,192], [B,128,288,96], [B,128,144,48], [B,256,72,24], [B,512,36,12] | f32* | pillar, strides 1..16 | ReLU6 | 8 (QAT) | backbone levels | `LH5:210-217` | `FPN:393-457` |
| `RADAR_FULL_RES` (fpn_1) | [B, 32, ·, ·] cropped to the occupancy layout | f32* | 0.5 m | ReLU6 | not exported in S1 | unused by SD | `FPN:439-449`; `MME:337` | - |
| **`RADAR_HALF_RES` (fpn_2), QNN `radar_encoder_output`** | **[B, 64, 288, 96]** | f32* | BEV 1.0 m [X, Y] | ReLU6 [0, 6] | **8** (no override; candidate 1V-C10) | radar map for the head | `FPN:445-449`; `MME:338`; `LNM:339-341` | `SD/head.py:439` |
| `RADAR_QUARTER_RES`, `RADAR_EIGHTH_RES` | [B, 64, 144, 48], [B, 32, 72, 24] | f32* | 2 m, 4 m | ReLU6 | not exported in S1 | unused | `MME:339-340` | - |
| Radar validity | [B] bool | bool | - | - | - | invalid samples zero all maps | data `ValueKey.VALID` | `MME:343-362,385-392` |

## 3. Head preprocessing

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `radar_dropout` (train) | [B, 1, 1, 1] or None | bool | - | True = dropped | - | radar-only modality dropout | `SD/head.py:558,927-946` | `SD/head.py:440-441,566`; `SD/loss.py:92` |
| `camera_dropout` | None (camera not droppable) | - | - | - | - | - | `V5/model.py:381` | - |
| `calibration` | [B, 14] | f32 | cam -> veh | [fu, fv]/1000 + raw 3x4 | 16 (input overrides) | calibration vector | `SD/head.py:384-390` | `SD/head.py:391` |
| `e_cam` | [B, 256] | f32* | - | LayerNorm output | **16** (`_cam_calib_embedder.*`, `QD:168`) | FC1 conditioning | `SD/head.py:391,751-757` | `SD/head.py:790` |
| `DefAttCameraInput.features` | list of 1 x [B, 64, H_f, W_f] | f32* | img | [0, 6] | 8 | FC1 map to sample | `SD/head.py:392-400` | `DCA:590,677-679` |
| Radar map after dropout | [B, 64, 288, 96] | f32* | BEV | [0, 6]; dropped samples 0 | 8 | | `SD/head.py:439-441` | `SD/head.py:452,482` |
| Embedded radar map F' | [B, 64, 288, 96] | f32* | BEV | ReLU6(BN(·)) [0, 6] | 8 (inference: head scope, no override) | sampled by every layer | `SD/head.py:482` | `DCA:593,680-682` |
| `detection_range` | 6 floats | - | veh | (-96, -48, -5, 192, 48, 5) | 16 (`_det_range*` params, `QD:94-96`) | normalisation | `TC:376-383` | `DCA:348`; `FH:723-730` |

## 4. Radar auxiliary head and radar queries

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| Upsampler output | [B, 64, 144, 48] | f32* | BEV 2 m | ReLU then bilinear resize | **16** (`_radar_head/.*`, `QD:108`) | head input (2x downsample for 1v5r) | `SD/bev_auxiliary_head.py:57-61,102` | `MM/tasks/box3d/head.py:180` |
| `SimpleBevBox3d` maps | objectness [B,1,144,48], Δcentre [B,2,·], Δfront [B,2,·], z [B,1,·], width [B,1,·], height [B,1,·], labels [B,11,·] | f32* | BEV | logits / metres | 16 | training output (aux loss) | `MM/tasks/box3d/head.py:183-189,234` | `SD/loss.py:149` (train/eval only) |
| Objectness sigmoid / MaxPool | [B, 1, 144, 48] | f32* | BEV | [0, 1] | **16, pinned min 0 max 1** (`QD:110-115`) | NMS heatmap, 9x9 kernel | `MM/tasks/box3d/head.py:94-95` | HeatmapNms |
| Decoded radar centres | [B, 32, 3] | f32* | veh | metres (normalise/denormalise per axis) | 16 | proposals | `MM/tasks/box3d/head.py:97-113` | `SD/head.py:277` |
| Decoded objectness | [B, 32, 1] | f32* | - | [0, 1] | 16 | proposal scores | `MM/tasks/box3d/head.py:139` | `SD/head.py:278` |
| `_radar_query_score_threshold` | [] buffer = 0.01 | f32 | - | - | **16 param** (`QD:125-127`) | proposal threshold | `SD/head.py:186-188` | `SD/head.py:300` |
| `RadarQueryProposals.ref_points` | [B, 32, 3] | f32* | veh | metres; < 0.01 -> (0,0,0) | 16 | radar anchors | `SD/head.py:283-304` | `FH:781` |
| `RadarQueryProposals.scores` / `.features` | [B, 32] / [B, 32, 0] | f32* | - | [0, 1] / empty | - | not used by the fusion head (no ROI pooling) | `SD/head.py:304,317` | - |
| Radar head output at inference | None | - | - | - | - | suppressed to avoid ONNX outputs | `SD/head.py:489-490` | - |

## 5. Query initialisation

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `_reference_points` | [256, 3] | f32 param | box-norm | init U[0,1), unconstrained | - | learned anchors | `FH:721` | `FH:922` |
| learned `query_pos` | [B, 256, 256] | f32* | - | LN + `_query_type_embed_learned` | **16f** (`_query_embedder/.*`, `QD:68`) | learned positional embedding | `FH:923-929` | `FH:941-943` |
| radar `ref_points_normalized` | [B, 32, 3] | f32* | box-norm | **clamped [0, 1]** | 16 (`Sub_1`, `Mul_2`, `Clip`, `QD:116-119`; inference on node mapping) | radar anchors | `FH:781-782` | `FH:785,842` |
| radar `query_pos` | [B, 32, 256] | f32* | - | LN + `_query_type_embed_radar` (16-bit param `QD:122-124`) | 16 (`Add_1`, `QD:116`) | radar positional embedding | `FH:785,939` | `FH:843` |
| radar content | [B, 32, 256] | f32* | - | zeros | - | no ROI pooling | `FH:787-791` | `FH:844` |
| `ref_points3d` after prepend | [B, 288, 3] | f32 | box-norm | [radar | learned] | 16 | | `FH:841-845` | DN, `FH:988` |
| `query_pos`, `input_queries` after prepend | [B, 288, 256] | f32* | - | - | 16 | | `FH:843-844` | `FH:975-976,988` |

## 6. Denoising (training only)

As GT (`../ground_truth/08` §5) with the following differences: the DN block is prepended before the radar block, giving combined refs [B, P_dn + 288, 3] (inference: `QueryDenoising` takes the radar + learned refs as its "query" block). The hybrid mask is [B·8, P_dn + 480, P_dn + 480]. Labels are subclass-aware (K = 11, background id 11) (`FH:739`). For radar-dropped samples DN is drawn from the camera-filtered GT (`SD/head.py:561-566`).

## 7. Temporal alignment

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `curr_T_last` | [B, 192, 3, 4] | f32 | veh(t-1) -> veh | metres | **16f** (`_temp_prediction/.*`) | expanded pose | `FH:1555` | `FH:1561-1562` |
| `memory_ref_points3d` | [B, 192, 3] | f32 | veh | $\hat p = p' + v'\Delta t$; zeros kept | 16f | propagated centres | `FH:1314,1563` | `FH:1322` |
| `memory_ref_points3d_norm` | [B, 192, 3] | f32 | box-norm | **no clamp** | 16 (inference: `Sub`/`Mul_1`, `QD:75-76`) | memory anchors | `FH:1322` | `FH:1323,1329-1332` |
| `memory_query_pos` | [B, 192, 256] | f32* | - | LN output, no type embed | 16f | memory positional embedding | `FH:1323` | `FH:1328` |
| `input_queries` (all) | [B, N_t, 256] | f32* | - | [DN 0 | radar 0 | learned 0 | memory emb] | 16 (`Concat*`, `QD:67,74,77`; inference on mapping) | decoder content | `FH:1327` | `FH:995` |
| `query_pos` (all) | [B, N_t, 256] | f32* | - | - | 16 | decoder positional input | `FH:1328` | `FH:996` |
| `ref_points3d` (all) | [B, N_t, 3] | f32 | box-norm | - | 16 (`Slice_1/2` 16f, `QD:72-73`) | all anchors | `FH:1329-1332` | `FH:991` |

## 8. Decoder (per layer ℓ = 0..3)

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `rescaled_positions` r | [B, N_t, 3] | f32 | veh | metres | **16** (`_position_rescaler/.*`, `QD:53`) | fixed anchors | `FH:991` | `FH:1001,1018`; `DCA:581` |
| layer input `query` | [B, N_t, 256] | f32* | - | - | **16** (`_transformer_decoder/.*`, `QD:54`) | token state | `SD/transformer.py:305-314` | `SD/transformer.py:163` |
| self-attn (8 heads x 32) | per head [B, N_t, 32] | f32* | - | softmax | 16 | hybrid attention | `XT/nn/blocks/sliced_multihead_attention.py:87-112` | |
| `offsets` | [B, N_t, 1, 3] | f32* | veh | metres, unbounded | 16 | learned offset | `DCA:196-197` | `DCA:199` |
| `positions` x_samp | [B, 1, N_t, 3] | f32* | veh | metres | 16 | sampling point | `DCA:199-200` | `DCA:582-587` |
| `x_cam, y_cam, z_cam` | [B, 1, N_t] each | f32* | cam | metres | 16 | point in the FC1 frame | `DCA:222-230` | `DCA:340` |
| FC1 sampling grid | [B, 1, N_t, 2] | f32* | norm-img | [-1.1, 1.1]; invalid u = 1.1; |ū| > 1 beyond ±55.8° | 16 | (ū, v̄) | `DCA:282-292,341-342` | `DCA:689-695` |
| BEV sampling grid | [B, 1, N_t, 2] | f32* | BEV norm | (ȳ, x̄), unclamped | 16 | radar grid | `DCA:348-359` | `DCA:689-695` |
| sampled FC1 raw | [B, 64, 1, N_t] | f32* | - | [0, 6], 0 outside | 16 | bilinear sample | `DCA:689-695` | `SD/head.py:790` |
| sampled FC1 embedded $s_c$ | [B, 256, 1, N_t] | f32* | - | ReLU6 [0, 6]; = ReLU6(e_cam) if raw = 0 | 16 (both the decoder regex and `_cam_embedder` regex, `QD:155`; inference on scoping) | camera contribution | `SD/head.py:790-791` | `DCA:601` |
| sampled radar raw | [B, 64, 1, N_t] | f32* | - | [0, 6], 0 outside | 16 | bilinear sample of F' | `DCA:689-695` | `SD/head.py:172-176` |
| sampled radar projected $s_r$ | [B, 256, 1, N_t] | f32* | - | unbounded; = b_2 outside range | 16 (inference: call-site scope under `_transformer_decoder`) | radar contribution | `SD/head.py:175`; `DCA:688` | `DCA:601` |
| `features` (concat) | [B, 512, 1, N_t] -> [B, 1, N_t, 512] -> [B, 512, 1, N_t] | f32* | - | map-major | 16 | 2 x 256 stacked | `DCA:601-608` | `DCA:609` |
| reduced f | [B, N_t, 256] | f32* | - | $s_c + s_r$ | 16 | aggregated sensor feature | `DCA:609-610` | `DCA:612` |
| cross-attn output | [B, N_t, 256] | f32* | - | residual | 16 | q + Drop(W_o f + b_o) | `DCA:612-613` | `SD/transformer.py:202` |
| layer output | [B, N_t, 256] | f32* | - | LN3 | 16 | token after FFN | `SD/transformer.py:202` | next layer |
| `output_queries` | 4 x [B, N_t, 256] | f32* | - | NaN -> 0 in train/eval only | 16 | all layer outputs | `FH:994-1006` | `FH:1018,1089` |

## 9. Prediction head outputs (per layer, before the DN split)

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `box_logits` | 4 x [B, N_t, 11] | f32* | - | logits, prior 0.01; [:4] parents, [4:] subclasses | **16** (`_cls_head/.*`, `_cls_head.6/Add`, `QD:55,66`) | class scores | `FH:1465` | `FH:1094`; decoder `FH:148-161`; loss |
| `box_position` | 4 x [B, N_t, 3] | f32* | veh | r + clip(Δ, ±10) | **16f** (`_reg_position` MatMul, `_prediction_head/Add`, `QD:59-65`) | centre | `FH:1468` | `FH:1096`; decoder |
| `box_dimension` | 4 x [B, N_t, 3] | f32* | - | log(l, w, h) | 16f | size | `FH:1469` | decoder `FH:467` |
| `box_orientation` | 4 x [B, N_t, 2] | f32* | veh | (sin, cos), unnormalised | 16f | heading | `FH:1470` | decoder `FH:468` |
| `box_vehicle_light_logits` | 4 x [B, N_t, 9] | f32* | - | logits | 16f | lights | `FH:1471` | decoder `FH:241-247` |
| `box_velocity` | 4 x [B, N_t, 2] | f32* | veh | m/s | 16f | velocity | `FH:1472` | `FH:1116`; decoder |
| `box_acceleration` | 4 x [B, N_t, 2] | f32* | veh | m/s² | 16f | acceleration | `FH:1473` | decoder |
| `box_yaw_rate` | 4 x [B, N_t, 1] | f32* | - | rad/s (inference) | 16f | yaw rate | `FH:1474` | decoder `FH:252` |

After the DN split (`FH:1049-1062`) all of the above are 4 x [B, 480, ·]: [0, 32) radar, [32, 288) learned, [288, 480) memory.

## 10. Auxiliary camera head (training/eval only)

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `class_logits` | [B, 1, H_f, W_f, 11] | f32* | img grid | logits | - | 2D class per cell | `SD/camera_head.py:119-139` | camera head loss (stride 32 mono / 16 trifocal, `TC:226-233`) |
| `centerness_logits` | [B, 1, H_f, W_f, 1] | f32* | img grid | logits | - | | `SD/camera_head.py:121,140` | same |
| `bboxes` | [B, 1, H_f, W_f, 4] | f32* | norm img | cxcywh in [0, 1] | - | 2D box | `SD/camera_head.py:135,141,146-159` | same |
| `centers` | [B, 1, H_f, W_f, 2] | f32* | norm img | (0, 1) | - | projected 3D centre | `SD/camera_head.py:136,142,162-173` | same |

## 11. Tracking and memory update

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `last_layer_box_max_scores` | [B, 480] | f32* | - | sigmoid(max over the 4 parent logits) | **16** (decorators `FH:859-865`; `ReduceMax`, `Sigmoid`, `QD:82-83`) | per-query score | `FH:1094` | tracker, memory |
| `init_track_indices` | [B, 288] | int32 | - | -1 | int | new radar + learned slots | `FH:1204-1210` | `FH:1213` |
| `all_track_indices` (out) = `track_indices` | [B, 480] | int32 | - | -1 = inactive | int (QNN tracking-state output, `V5/model.py:74-79`) | ids after birth/death | `XT/nn/heads/object_detection/track_id_manager.py:76-100` | `FH:1117,1154`; decoder |
| `max_track_id` | [B] | int32 | - | in place | int | | track_id_manager | memory |
| `selection_indices` | [B, 192] | int64 | - | indices into 480 | int (TopK values 16, `_memory_manager/TopK`, `QD:84`) | top-192 by score | `SD/memory_manager.py:463` | `SD/memory_manager.py:474-478` |
| new `MemoryState` | as section 1 | f32 / int32 | veh (-> veh(t-1)) | detached | 16 / 16f outputs (`QD:89-91`) | next-frame state | `SD/memory_manager.py:489-496` | next frame |

## 12. Decoded outputs (inference / QNN outputs)

| Name | Shape | Dtype | Frame | Range | QNN | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|---|
| `box_ids` | [B, 256] | int64 | - | indices into 480 | int (the float decoder tensors are 16f, `_decoder/.*`, `QD:78`) | top-256 by parent score | `FH:161` | `FH:223-256` |
| `objectness` | [B, 256, 1] | f32 | - | sigmoid | **16f** (`QD:86`) | score | `FH:178,469` | savers / evil |
| `center` | [B, 256, 3] | f32 | veh | metres | **16f** (`QD:81`) | centre | `FH:224-226,466` | savers / metrics |
| `dimension` | [B, 256, 3] | f32 | - | metres (exp) | **16f** (`QD:80`) | size | `FH:467` | same |
| `quaternion` | [B, 256, 4] | f32 | veh | from (cos, sin) | **16f** (`QD:79`) | heading | `FH:468` | same |
| `labels` | [B, 256, 1] | int64 (inference) | - | parent, or best subclass for LargeVehicle/RidableVehicle; offset reverted | int | class | `FH:148-158,177,258-259` | same |
| `vehicle_light_probs` | [B, 256, 9] | f32 | - | softmax per light | 16f | lights | `FH:244-247` | same |
| `velocity_xy`, `acceleration_xy`, `yaw_rate` | [B,256,2], [B,256,2], [B,256,1] | f32 | veh | - | 16f (velocity explicit, `QD:87`) | motion | `FH:233-238,252,479-484` | same |
| `track_id` | [B, 256, 1] | int32 | - | -1 = inactive | int | track id | `FH:256,484` | tracking metric |
| `al_sparse_detection_sum_hard_entropy` | [B] (inference) | f32 | - | entropy over parent logits [B, 480, 4] | - | active-learning score | `SD/head.py:344-347,640-642`; `FH:594-604` | export outputs (`V5/model.py:74-79`) |

Torch savers keep 100 of these 256 boxes (`TC:285`; CF-R-8). For metrics, predictions are filtered by score, BEV range and, in torch only, the `RadarDropoutInfo` FOV union (`FH:489-542`; CF-R-3).

## QNN precision summary

| Region | Precision | Evidence |
|---|---|---|
| FC1 encoder, radar encoder (QAT), radar map at the head input, radar embedder | 8-bit (default) | no override; `QD:172-185` all commented out |
| FC1 intrinsics/extrinsics inputs, camera concat, `Div` (inference: projection), calib embedder | 16 | `QD:162-170` |
| Odometry, memory-state inputs/outputs, temporal prediction, position rescaler, query embedder, slices/concats of the token assembly | 16 / 16f | `QD:47-77` |
| Whole transformer decoder (incl. camera embedder and, by call-site scoping, radar projector; inference) | 16 | `QD:54,155` |
| Prediction head, ReduceMax/Sigmoid scores, memory TopK, inference decoder, box outputs | 16 / 16f | `QD:55-91` |
| Radar aux head (exported part: up to proposals), NMS Sigmoid/MaxPool pinned [0, 1], radar-query arithmetic, radar type embed, threshold | 16 | `QD:106-128` |

## Candidate findings

| ID | Category | Title | Evidence | Status |
|---|---|---|---|---|
| F-75 (1V-C10) | QNN (to check) | The radar map entering the head graph (`radar_encoder_output`) and the pre-sampling `_radar_embedder` have no 16-bit override, while every consumer downstream of sampling runs at 16 bit. The planned 16-bit `[0, 1]` override for the voxel input is commented out. Refines CF-R-10: the camera embedder and the radar projector are probably covered by the decoder regex through call-site scoping, but the radar map itself is not | `QD:54,155-158,172-185`; `SD/head.py:172-176,482`; `LNM:339-341` | Unverified (needs an exported graph and a QNN-vs-torch tensor comparison) |

Other candidates referenced here are defined in `03_module_reference.md` (1V-C1, 1V-C9) and `05_feature_extraction_and_sampling.md`.

## Corrections and refinements to earlier notes

| Earlier claim | Correction | Evidence |
|---|---|---|
| Radar map "288 x 96 x 64" consumed directly | The head samples the **embedded** map F' (64 -> 64 + BN + ReLU6), and the 64 -> 256 lift happens per sample | `SD/head.py:170-176,482-484` |
| Tracking scores over all classes | With `predict_subclasses=True` scores and tracking use only the 4 parent logits; subclass logits only pick the label | `FH:1091-1094`; `FH:148-158` |
| GT layout reused for 1v5r tensor tables | Slot layout differs: radar [0, 32) is prepended before the learned block; memory is [288, 480) | `FH:841-845,1327-1332` |

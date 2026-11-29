# 08 Tensor reference

Important tensors of the GT model (`sparse_detection_temporal_ground_truth_loomy`) per stage, in execution order. Static analysis; `path:line` relative to the reference root; **(inference)** = not directly verified (mostly runtime sizes and AMP dtypes).

Aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `FH` = `SD/fusion_head.py`, `DCA` = `SD/deformable_cross_attention.py`, `XT/` = `xtorch/src/xtorch/`.

Symbols: B batch; C = 512; Q = 896; TR = 256; N = Q+TR = 1152 (eval/inference); P_dn = 10·max_i(num_gt_i) (training only, 0 otherwise); N_t = P_dn + N (training); K foreground classes (4, inference); L = 4 layers; H_TV, W_TV, H_FC1, W_FC1 camera input sizes (unknown).

Frames: **veh** = current ego vehicle frame, metres; **veh(t-1)** = previous frame's ego frame; **cam** = camera frame (z forward); **img** = pixels; **norm-img** = [-1, 1] grid_sample coordinates; **box-norm** = $(p - r_{min})/r_{range}$ with $r_{min} = (-96,-48,-5)$, $r_{range} = (288,96,10)$; **BEV** = [X, Y] grid over x [-96,192], y [-48,48].

Dtypes: parameters and stored states are float32; under `bf16-mixed` training (`MM/configs/model/release_temporal/model.py:1579`) matmul/conv outputs are bf16 (inference). "f32*" below means float32 storage, bf16 activations under autocast.

---

## 1. Inputs and state

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| TV images | [B, 4, 3, H_TV, W_TV] (inference) | f32 | img | backbone-specific | 4 TV camera images | data module | `MM/components/camera/vision_multiview_network.py:296-301` |
| FC1 image | [B, 1, 3, H_FC1, W_FC1] (inference) | f32 | img | backbone-specific | front camera | data module | same |
| Camera `intrinsic_params` | [B, N_cam, 1, 1, 5] | f32 | - | pixels; [fu, fv, u0, v0, cut_angle] | camera intrinsics | data / `vision_multiview_network.py:287-292` | `SD/head.py:378,386`; `DCA:78` |
| Camera `extrinsics` | [B, N_cam, 1, 3, 4] | f32 | cam -> veh | metres | camera-to-vehicle pose | same | `SD/head.py:379,387`; `DCA:50,222-229` |
| Lidar points | [B, N_pts, 4 or 5] (x, y, z, intensity, dt) | f32 | veh | raw | REF_LIDAR point cloud | data module | `MM/components/multimodal_encoder.py:516-522`; `MM/components/lidar/lidar_encoder.py:131-143` |
| `rel_odometry.relative_ego_poses` | [B, 4, 4] | f32 | veh(t-1) -> veh | metres | ego motion last -> current | data (`REL_ODOM`) via `SD/head.py:737` | `FH:1555` |
| `rel_odometry.relative_ego_pose_timestamps_s` | [B, 1] | f32 | - | seconds | Δt between frames | same | `FH:1558` |
| `MemoryState.token_embedding` | [B, 256, 512] | f32 | - | post-LN (layer output) | last-layer tokens of top-256 queries at t-1 | `SD/memory_manager.py:489-490` | `FH:1324` |
| `MemoryState.reference_points` | [B, 256, 3] | f32 | veh(t-1) | metres | predicted centres at t-1 (zeros = empty) | `SD/memory_manager.py:491` | `FH:1556` |
| `MemoryState.velocities` | [B, 256, 2] | f32 | veh(t-1) | m/s | predicted velocity at t-1 | `SD/memory_manager.py:492` | `FH:1557` |
| `MemoryState.track_indices` | [B, 256] | int32 | - | -1 = inactive | track ids of memory slots | `SD/memory_manager.py:493` | `FH:1213` |
| `MemoryState.num_misses` | [B, 256] | int32 | - | count | consecutive low-score frames | `SD/memory_manager.py:494` | `FH:1214` |
| `MemoryState.max_track_id` | [B] | int32 | - | -1 = first frame | largest id issued | `SD/memory_manager.py:495` | `FH:1217`; `SD/memory_manager.py:165` |
| `inputs.gt.fusion` (train) | ragged per frame: bboxes [n_i, 16], labels [n_i], motion masks [n_i] | f32 / int | veh | box: xyz m, log lwh, sin, cos, lights, motion | GT for DN | data converter | `SD/head.py:552-555`; `FH:952-967` |

Initial state (first frame / reset): zeros, track ids -1, misses 0, `max_track_id` -1 (`SD/memory_manager.py:404-413`; `SD/task.py:678`).

## 2. Encoder outputs

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| TV `image_features[STRIDE_16]` | tuple of 4 x [B, 64, H_TV/16, W_TV/16] | f32* | img (stride 16) | ReLU output | per-TV-camera features | `vision_multiview_camera_backbone.py:160-161`; `vision_multiview_network.py:369-379` | `SD/head.py:370-371` |
| FC1 `image_features[STRIDE_8]` | tuple of 1 x [B, 64, H_FC1/8, W_FC1/8] | f32* | img (stride 8) | ReLU output | FC1 features | same | same |
| `CameraBackboneOutput.camera_model` | object; params as in section 1 | f32 | - | - | TV deformed cylinder, FC1 cylinder | `vision_multiview_network.py:287-292,352` | `SD/head.py:367-382` |
| Pillar grid | [B, 64, 2304, 768] | f32* | BEV 0.125 m | VFE+MAPE average | PointPillars output | `XT/nn/encoders/voxelizers/pointpillars_voxelizer.py:375-396` | `MM/components/lidar/lidar_encoder.py:148` |
| Lidar `stride_4` | [B, 64, 576, 192] | f32* | BEV 0.5 m, [X, Y] | hard_swish | lidar features | `MM/components/lidar/lidar_unet.py:158-161`; `MM/components/multimodal_encoder.py:525-531` | `SD/head.py:515` |
| Lidar `stride_32` | [B, 64, 72, 24] | f32* | BEV 4 m, [X, Y] | hard_swish | lidar features | same | same |
| Radar `RADAR_QUARTER_RES` (5v5r1l) | [B, 64, 288, 96] (inference) | f32* | BEV 1.0 m, [X, Y] | encoder output | radar features | `MM/components/multimodal_encoder.py:336-341` | `SD/head.py:439` |

## 3. Head preprocessing

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `camera_dropout`, `lidar_dropout` (`radar_dropout`) | [B, 1, 1, 1] or None | bool | - | True = dropped | modality dropout flags | `SD/head.py:558,927-946` | `SD/head.py:392,516-519,440-441` |
| `calibration` (per camera) | [B, 14] | f32 | cam -> veh | [fu, fv]/1000, raw extrinsics | calibration vector | `SD/head.py:384-390` | `SD/head.py:391` |
| `camera_embedding` e_cam | [B, 512] | f32* | - | LayerNorm output | per-camera conditioning | `SD/head.py:391,751-757` | `SD/head.py:397-398`, `:790` |
| `DefAttCameraInput.features` | list of 1 x [B, 64, H/s, W/s] | f32* | img | zeroed if dropped | camera map to sample | `SD/head.py:392-400` | `DCA:590,677-679` |
| `DefAttCameraInput.extrinsics` | 12 x [B, 1, 1] | f32 | cam -> veh | metres | unpacked pose elements | `DCA:115,41-50` | `DCA:339` |
| `DefAttCameraInput.intrinsics` | 4 x [B, 1, 1] | f32 | - | pixels | fu, fv, u0, v0 | `DCA:116,69-78` | `DCA:340,282-284` |
| `DefAttLidarInput.features` | [B,512,576,192], [B,512,72,24] | f32* | BEV [X, Y] | ReLU6(BN(·)) | embedded lidar maps | `SD/head.py:520-524` | `DCA:596,683-685` |
| `DefAttRadarInput.features` (5v5r1l) | [B, 512, 288, 96] (inference) | f32* | BEV [X, Y] | ReLU6(BN(·)) | embedded radar map | `SD/head.py:481-485` | `DCA:593,680-682` |
| `detection_range` | 6 floats | - | veh | metres | (-96, -48, -5, 192, 48, 5) | `MM/configs/model/sparse_detection_temporal/task_config.py:376-383` | `DCA:348`; `FH:723-730` |

## 4. Query initialization

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `_reference_points` | [896, 3] | f32 param | box-norm | init U[0,1), unconstrained | learned anchors | `FH:721` | `FH:922` |
| `ref_points3d` (learned) | [B, 896, 3] | f32 | box-norm | as above | expanded anchors | `FH:922` | `FH:924,960-965,988` |
| `query_pos` (learned) | [B, 896, 512] | f32* | - | LN output + type embed | positional embedding | `FH:923-929` | `FH:975,988` |
| `input_queries` (learned) | [B, 896, 512] | f32* | - | zeros | content | `FH:926` | `FH:976,988` |
| `_query_type_embed_learned` | [512] | f32 param | - | zero init | learned/DN type code | `FH:746` | `FH:929,974` |

## 5. Denoising (training only)

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `label_targets` | [10·Σ n_i] | int64 (inference) | - | class id; K = background | DN class targets (66% background expected) | `SD/denoising.py:240,304` | `FH:1070`; `SD/loss.py:77` |
| `bbox_targets` | [10·Σ n_i, 16] | f32 | veh | clean GT box params | DN regression targets | `SD/denoising.py:241` | `FH:1071`; `SD/loss.py:78` |
| `noisy_bbox_centers` | [10·Σ n_i, 3] | f32 | box-norm | clamped [0,1] | noisy DN anchors | `SD/denoising.py:276-296` | `SD/denoising.py:358` |
| `adj_box_indices`, `batch_indices` | [10·Σ n_i] | int64 | - | slot / batch index | DN slot addresses | `SD/denoising.py:233-239,348-353` | `SD/denoising.py:358,407`; `FH:1065-1068` |
| combined `ref_points3d` | [B, P_dn+896, 3] | f32 | box-norm | padded slots = 0 | DN block + learned anchors | `SD/denoising.py:357-361` | `FH:971,988` |
| `query_pos_padding` | [B, P_dn, 512] | f32* | - | LN + type embed | DN positional embedding | `FH:970-974` | `FH:975` |
| `hybrid_mask` | [B·8, P_dn+1152, P_dn+1152] | bool | - | True = blocked | DN group / temporal / padding mask | `SD/denoising.py:452-457` | `FH:997`; `SD/transformer.py:172`; `XT/nn/blocks/sliced_multihead_attention.py:348-354` |
| `num_noisy_queries` | int P_dn | Python int | - | - | DN block length | `SD/denoising.py:343` | `FH:1000,1026-1062` |

## 6. Temporal alignment

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `curr_T_last` | [B, 256, 3, 4] | f32 | veh(t-1) -> veh | metres | expanded ego pose | `FH:1555` | `FH:1561-1562` |
| `points_curr` | [B, 256, 3] | f32 | veh | metres; zeros kept | ego-compensated memory centres | `FH:1581-1587` | `FH:1563` |
| `velocities_curr` | [B, 256, 3] -> returned [B, 256, 2] | f32 | veh | m/s | rotated velocity | `FH:1562,1565` | `FH:1563`; `SD/memory_manager.py:426` (unused for 1 frame) |
| `memory_ref_points3d` | [B, 256, 3] | f32 | veh | metres | $\hat p = p' + v'\Delta t$ | `FH:1563,1314` | `FH:1322` |
| `memory_ref_points3d_norm` | [B, 256, 3] | f32 | box-norm | **no clamp** | memory anchors | `FH:1322` | `FH:1323,1329-1332` |
| `memory_query_pos` | [B, 256, 512] | f32* | - | LN output (no type embed) | memory positional embedding | `FH:1323` | `FH:1328` |
| `input_queries` (all) | [B, N_t, 512] | f32* | - | [zeros DN \| zeros Q \| memory emb] | decoder input content | `FH:1327` | `FH:995` |
| `query_pos` (all) | [B, N_t, 512] | f32* | - | - | decoder positional input | `FH:1328` | `FH:996` |
| `ref_points3d` (all) | [B, N_t, 3] | f32 | box-norm | - | all anchors | `FH:1329-1332` | `FH:991,1062` |
| `memory_queries`, `memory_query_pos` | None | - | - | - | no separate K/V memory (1 frame) | `FH:1337-1339` | `FH:998-999` |

## 7. Decoder (per layer ℓ = 0..3)

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `rescaled_positions` r | [B, N_t, 3] | f32 | veh | metres | fixed anchors for all layers and heads | `FH:991,84-100` | `FH:1001,1018`; `DCA:581` |
| `query` (layer input) | [B, N_t, 512] | f32* | - | - | token state | `SD/transformer.py:305-314` | `SD/transformer.py:163-166` |
| self-attn weights (tracer only) | [B, 8, N_t, N_t] or head-averaged (inference) | f32* | - | softmax rows | hybrid attention matrix | `XT/nn/blocks/sliced_multihead_attention.py:466-475` | `SD/transformer.py:181-185` (TRACE) |
| q after self-attn + LN1 | [B, N_t, 512] | f32* | - | LayerNorm | input to cross-attn | `SD/transformer.py:163-188` | `SD/transformer.py:193` |
| `query_and_pos` | [B, N_t, 512] | f32* | - | - | offset predictor input | `DCA:580` | `DCA:581` |
| `offsets` | [B, N_t, 1, 3] | f32* | veh | metres | learned offset | `DCA:196-197` | `DCA:199` |
| `positions` x_samp | [B, 1, N_t, 3] | f32* | veh | metres | 3-D sampling point | `DCA:199-200,581` | `DCA:582-587` |
| `x_cam, y_cam, z_cam` (per camera) | [B, 1, N_t] each | f32* | cam | metres | point in camera frame | `DCA:222-230` | `DCA:340` |
| camera sampling grid | [B, 1, N_t, 2] per camera (x5) | f32* | norm-img | [-1.1, 1.1]; invalid u = 1.1 | (ū, v̄) | `DCA:282-292,341-342` | `DCA:689-695` |
| BEV sampling grid | [B, 1, N_t, 2] (one, reused for both lidar levels) | f32* | BEV norm | (ȳ, x̄), unclamped | lidar grid | `DCA:348-359` | `DCA:689-701` |
| sampled camera raw | [B, 64, 1, N_t] per camera | f32* | - | 0 if outside | bilinear sample | `DCA:689-695` | `SD/head.py:790` |
| sampled camera embedded s_m | [B, 512, 1, N_t] per camera | f32* | - | ReLU6, ≥ 0; = ReLU6(e_cam) if raw = 0 | camera contribution | `SD/head.py:790-791` | `DCA:601` |
| sampled lidar s_l | [B, 512, 1, N_t] per level (x2) | f32* | - | ReLU6 values, 0 outside range | lidar contribution | `DCA:689-701` | `DCA:601` |
| `features` (concat) | [B, 3584, 1, N_t] (after permutes) | f32* | - | map-major channels | 7 x 512 stacked | `DCA:601-608` | `DCA:609` |
| reduced f | [B, N_t, 512] | f32* | - | plain sum of 7 maps | aggregated sensor feature | `DCA:609-610`; `XT/nn/blocks/reduce_conv.py:90` | `DCA:612` |
| cross-attn output | [B, N_t, 512] | f32* | - | residual | q + Drop(W_o f + b_o) | `DCA:612-613` | `SD/transformer.py:202` |
| layer output | [B, N_t, 512] | f32* | - | LayerNorm3 | token after FFN | `SD/transformer.py:202` | `SD/transformer.py:313-314` |
| `output_queries` | 4 x [B, N_t, 512] | f32* | - | NaN -> 0 in train/eval | all layer outputs | `FH:994-1006` | `FH:1018,1089` |

## 8. Prediction head outputs (per layer, before DN split)

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `box_logits` | 4 x [B, N_t, K] | f32* | - | logits, prior 0.01 | class scores | `FH:1465` | `FH:1026,1049,1094`; `SD/loss.py:71` |
| `box_position` | 4 x [B, N_t, 3] | f32* | veh | metres; r + clip(Δ, ±10) | box centre | `FH:1468` | `FH:1027,1050,1096`; `SD/loss.py:72` |
| `box_dimension` | 4 x [B, N_t, 3] | f32* | - | log(l, w, h) | size | `FH:1469` | same pattern; decoder `FH:467` |
| `box_orientation` | 4 x [B, N_t, 2] | f32* | veh | (sin ψ, cos ψ), unnormalized | heading | `FH:1470` | decoder `FH:468` |
| `box_vehicle_light_logits` | 4 x [B, N_t, 9] | f32* | - | logits, 3 lights x 3 states | vehicle lights | `FH:1471` | decoder `FH:241-247` |
| `box_velocity` | 4 x [B, N_t, 2] | f32* | veh | m/s | velocity | `FH:1472` | `FH:1116`; decoder `FH:233-235` |
| `box_acceleration` | 4 x [B, N_t, 2] | f32* | veh | m/s² | acceleration | `FH:1473` | decoder `FH:236-238` |
| `box_yaw_rate` | 4 x [B, N_t, 1] | f32* | - | rad/s (inference) | yaw rate | `FH:1474` | decoder `FH:252` |

After the DN split (`FH:1049-1062`) all of the above become 4 x [B, 1152, ·]; slots [0, 896) are learned queries, [896, 1152) memory queries.

## 9. Denoising outputs (training)

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `denoised_coords` | [4, B, P_dn, 22] | f32* | veh | 3 pos + 3 logdim + 2 ori + 9 lights + 2 vel + 2 acc + 1 yaw rate | DN box predictions | `FH:1036-1047` | `FH:1073` |
| `DenoisingOutputs.pred_class_logits` | [4, 10·Σ n_i, K] | f32* | - | logits | valid DN slots only | `FH:1072` | `SD/loss.py:82` |
| `DenoisingOutputs.pred_bboxes` | [4, 10·Σ n_i, 22] | f32* | veh | as above | valid DN slots only | `FH:1073` | `SD/loss.py:83` |

## 10. Tracking and memory update

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `last_layer_box_max_scores` | [B, 1152] | f32* | - | sigmoid(max_k logit) | per-query score | `FH:1094,847-867` | `FH:1104,1113`; `XT/nn/heads/object_detection/track_id_manager.py:76-77` |
| `all_track_indices` (in) | [B, 1152] | int32 | - | [-1 x 896 ; memory ids] | ids before update | `FH:1205-1213` | `FH:1218-1220` |
| `all_num_misses` | [B, 1152] | int32 | - | count | misses before update | `FH:1211-1214` | `FH:1218-1220` |
| `all_track_indices` (out) = `track_indices` | [B, 1152] | int32 | - | -1 = inactive | ids after birth/death | `track_id_manager.py:93,100` | `FH:1117,1154`; decoder `FH:256` |
| `max_track_id` | [B] | int32 | - | - | updated (in place) | `track_id_manager.py:94` | `FH:1119` |
| `selection_indices` | [B, 256] | int64 | - | indices into 1152 | top-256 by score | `SD/memory_manager.py:463` | `SD/memory_manager.py:474-478` |
| new `MemoryState` | as section 1 | f32 / int32 | veh (becomes veh(t-1) next frame) | detached | next-frame state | `SD/memory_manager.py:489-496` | `SD/head.py:607-610` -> next frame |

## 11. Decoded outputs (inference)

| Name | Shape | Dtype | Frame | Normalization | Meaning | Produced at | Consumed at |
|---|---|---|---|---|---|---|---|
| `scores` / `objectness` | [B, 256] / [B, 256, 1] | f32 | - | sigmoid | top-256 scores | `FH:161,178,469` | savers / evil (doc 07) |
| `box_ids` | [B, 256] | int64 | - | indices into 1152 | selected queries | `FH:161` | `FH:223-256` |
| `center` | [B, 256, 3] | f32 | veh | metres | box centre | `FH:224-226,466` | savers / metrics |
| `dimension` | [B, 256, 3] | f32 | - | metres (exp) | size | `FH:467` | same |
| `quaternion` | [B, 256, 4] | f32 | veh | from (cos, sin) | heading | `FH:468` | same |
| `labels` | [B, 256, 1] | int64 (inference) | - | label offset reverted | class | `FH:177,258-259,470` | same |
| `vehicle_light_probs` | [B, 256, 9] | f32 | - | softmax per light | lights | `FH:244-247,471` | same |
| `velocity_xy`, `acceleration_xy`, `yaw_rate` | [B,256,2], [B,256,2], [B,256,1] | f32 | veh | - | motion | `FH:233-238,252,479-484` | same |
| `track_id` | [B, 256, 1] | int32 | - | -1 = inactive | track id | `FH:256,484` | tracking metric (doc 07) |
| `al_sparse_detection_sum_hard_entropy` | [B] (inference) | f32 | - | entropy over top-300 of 1152 | active-learning score | `SD/head.py:344-347,641-642` | export outputs |

## Corrections to discovery notes

| Discovery claim (note 02 section 7) | Correction | Evidence |
|---|---|---|
| "sampling points [B,1,L·1,3] -> per sensor [B,1,L,2]" | Correct, but one BEV grid is shared by both lidar levels: 6 grids for 7 maps | `DCA:345-359,697-701` |
| "sampled feature per map [B,512,1,L] -> sum -> [B,L,512]" | Camera samples are [B,64,1,L] before `CameraEmbedder`; the concatenation is [B,3584,1,L] before the fixed sum | `DCA:601-610`; `SD/head.py:790` |
| "per-layer outputs ... pos 3, dim 3, ori 2, lights 9, vel 2, acc 2, yaw rate 1" | Correct; DN box predictions concatenate these into 22 channels | `FH:1036-1047` |
| "MemoryState ... max_id [B]" | Also `max_track_id` is modified in place by `TrackIdManager` despite `in_place=False` | `XT/nn/heads/object_detection/track_id_manager.py:94` |
| `velocities_curr` [B,256,2] | Internally [B,256,3] (3x2 rotation block times 2-D velocity); truncated to 2 on return | `FH:1562,1565` |

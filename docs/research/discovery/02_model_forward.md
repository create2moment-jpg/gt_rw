# Discovery notes 02: Model construction and forward pass

Read-only static analysis. Paths relative to `xtorch_usecases/src/xtorch_usecases/multimodal/` unless prefixed `xtorch/`. `SD/` = `tasks/sparse_detection/`. "(inference)" = not directly read.

Default GT builder uses `LIDAR_FC1_TV_INPUT_MODALITIES` with **no radar** (`configs/model/sparse_detection_temporal_ground_truth/model.py:240`, `definitions.py:56-61`); radar only in 5v5r1l (`model.py:485`).

## 1. Module tree
- `Model.SPARSE_DETECTION_TEMPORAL` (`common/definitions.py:73`) only routes data conversion / convert / ONNX / QNN (`modules/data.py:49,96`; `convert.py:369,707,774,845`). Architecture comes from `TaskConfigs` + `training_config`.
- `MultiModalUseCaseTrainingModule(TemporalTrainingModule)` (`modules/training.py:174`) -> `build_model_from_config` (`:136-171`) -> `TemporalMultiTaskModel(MultimodalEncoder, tasks)` (`:169`; `xtorch/src/xtorch/nn/models/temporal_multi_task.py:56-83`).
- Non-temporal `forward` passes `None` state (`training.py:438`) which fails FusionHead assert (`SD/fusion_head.py:904`).
- `SparseDetectionTask._build_head` -> `SparseDetectionHead` + `MultiModalDataHook` (`SD/task.py:591-607`); initial state `MemoryManager.initialize_memory_state` (`task.py:672-678`).

```
TemporalMultiTaskModel
├─ MultimodalEncoder (components/multimodal_encoder.py:620)
│   ├─ CameraMultiviewEncoder[TV, FC1] -> YoloEncoder(MultiFocalYoloV4Tiny) (:713-725)
│   ├─ RadarBevEncoder -> DeepRadarNetEncoder (5v5r1l only) (:762-776)
│   └─ LidarBevEncoder -> PointPillars + LidarUNet (:778-784)
└─ SparseDetectionHead (SD/head.py:121)
    ├─ ModalityDropout (:829), CameraEmbedder (:773), CalibEmbedder (:748)
    ├─ _radar_embedder / _lidar_embedder ConvBnAct 1x1 (:170,177)
    ├─ FusionHead (SD/fusion_head.py:662)
    │   ├─ MemoryManager, TrackIdManager (:687-699)
    │   ├─ TransformerDecoder 4x TransformerDecoderLayer (SD/transformer.py:231)
    │   ├─ PredictionHead (:1365) shared across layers, TemporalPrediction (:1525)
    │   ├─ _query_embedder MLP, _reference_points Parameter (:715-721)
    │   └─ QueryDenoising (SD/denoising.py:46)
    └─ InferenceBoxDecoder (fusion_head.py:545)
```
Camera split `MultiviewSplit.CAM` (no camera BEV); BEV fusion and BEV temporal aggregation off (`configs/model/sparse_detection_temporal/model.py:201,212`).

## 2. Encoders
- **Camera**: YOLOv4-tiny; per-stride ConvBnAct2d -> 64 ch (`components/camera/vision_multiview_camera_backbone.py:72-88,148-161`). `num_cams={FC1:1, TV:4}` (`configs/model/release_temporal/model.py:1645-1648`). Order TV then FC1 -> strides (16,8). Output `CameraBackboneOutput(image_features={stride: per-cam [B,64,H/s,W/s]})`.
  - In head: TV DeformedCylindrical replaced by plain `CylindricalCameraModel` (`SD/head.py:214,374-382`). Calib vector 14-d ([fu,fv]/1000 + 3x4 extrinsics) -> `CalibEmbedder` (`head.py:384-391,748-770`).
  - **Projection 64->512 applied AFTER grid sampling** (`CameraEmbedder`, `head.py:398,776-792`; `SD/deformable_cross_attention.py:687-701`).
- **Lidar**: PointPillars 2304x768 pillars, z [-5,5] (`components/lidar/definitions.py:61-62,102-120`); UNet stem stride 1, decoder heads built for strides 2,4,8,16,32, only 4 and 32 returned (`components/lidar/lidar_encoder.py:77-86,156-160`). Shapes (inference): s4 [B,64,576,192] @0.5 m; s32 [B,64,72,24] @4 m. In head: ConvBnAct2d 64->512 on full maps before sampling (`head.py:515-524`).
- **Radar** (5v5r1l): DeepRadarNet, quarter-res FPN stride 4, ~[B,64,288,96] (inference); H = vehicle x. Embed 64->512 before sampling (`head.py:169-176,481-485`). Inherited crop does not affect the stride-4 map (`components/pointcloud/nn/encoders/lh5_fpn.py:341-356`).

## 3. Fusion head
Effective: embed 512, Q 896, 4 layers, memory 1 frame / 256 tokens, temporal_mode True, reorder_topk False, prioritise_tracks False, tracker 0.35/0.25/miss 4, DN on (10 groups, scale 1.0, trans 0, threshold 0.7), modality dropout 0.1/11 it, **cross_attn_compute_weights False**, **cross_attn_num_points 1**, heads 8/8, FFN 2048 (`configs/model/sparse_detection_temporal/task_config.py:338,414-445`; `SD/sparse_detection_parameters.py:46-57`).

- **Query init**: learned `nn.Parameter(torch.rand(Q,3))` in normalized [0,1]^3 (`fusion_head.py:721`), content zeros (`:926`), pos = MLP(Linear 3->C, ReLU6, Linear, LN) (`:715-720,923-925`) + learned type embedding (`:746,929`). No heatmap/top-k selection, no anchors. Radar dynamic queries exist (`:931-943`) but are off (no radar head).
- **Temporal alignment** (`_temporal_alignment`, `:1243-1362`): ego-motion `p_curr = T[:3]·[p;1]`, `v_curr = R[:, :2]·v`, constant-velocity `p_pred = p_curr + v·Δt` (`:1554-1587`). Memory queries normalized without clamp (`:1322`), re-embedded with the same `_query_embedder` (`:1323`), content = stored last-layer embedding (`:1324`). **Appended** to queries -> Q+TR = 1152 (`:1327-1332`). With 1 frame, no separate temporal K/V memory (`:1337-1339`).
- **Memory update** (`SD/memory_manager.py:416-496`): top-256 by max-sigmoid score over all 1152 (`:462-463`); stores last-layer embedding, `box_position[-1]` (metres), velocity, track ids, misses (`fusion_head.py:1109-1125`); all `.detach()` (`memory_manager.py:489-496`).
- **Tracking**: `TrackIdManager(scores, [INACTIVE x Q ; mem.track_indices])` (`fusion_head.py:1201-1220`); `track_indices` [B,1152] in output (`:1154`).

## 4. Decoder layer (`SD/transformer.py:111-213`, post-norm)
1. Hybrid self-attention over [DN | Q | TR], 8 heads, mask; pos added to Q,K not V (`:53-62,163-179`; `xtorch/.../skip_attention.py:146-183`).
2. norm1.
3. `MultiModalAndLevelDeformableAttention` (`SD/deformable_cross_attention.py:469-614`):
   - `PositionPredictor`: `Linear(C -> P·3)` metric offsets, bias U(-2,2) (`:171-200`), on query+pos; P=1.
   - Camera: vehicle->camera (`:203-230`), cylindrical `u = u0 + fu·atan(x/z)`, `v = v0 + fv·y/sqrt(x²+z²)`, normalized; z <= 0.5 -> u = 1.1 (zero padding) (`:268-292`). Pinhole NotImplemented (`:294`).
   - BEV (lidar/radar): affine-normalize xy, swap to (y,x) for grid_sample (`:345-359`); lidar levels share positions.
   - Bilinear grid_sample (zeros padding) -> per-sensor embedder (`:687-701`). 7 feature maps (5 cams + 2 lidar), 8 with radar.
   - **compute_weights False -> no learned attention weights**: fixed non-trainable sum `ReduceConv1x1` (`:532,606-610`; `xtorch/.../reduce_conv.py:59-71`) -> output_proj -> dropout -> residual.
4. norm2 -> FFNN (Linear-**BatchNorm**-ReLU6 512->2048->512) -> norm3 (`transformer.py:79-86,202`).
- **No iterative box refinement**: same reference points to every layer (`fusion_head.py:991,1001`; `transformer.py:311`; `:1464-1468`).

## 5. Prediction heads
`PredictionHead` (`fusion_head.py:1365-1485`), shared over layers (deep supervision): cls 2x(Linear,LN,ReLU6)->K, prior 0.01; reg trunk 2x(Linear,ReLU6) then position = ref + clip(Δ, ±10 m) (`:1468`), log dims, (sin,cos) unnormalized, velocity, acceleration, yaw_rate, lights 3x3.
Inference `InferenceBoxDecoder` (`:126-486`): max over classes -> top-k(max_detections=256) -> exp dims, quaternion, sigmoid objectness.
Exports: box (center, dimension, quaternion, objectness, labels, lights), motion (velocity, accel, yaw_rate, track_id), sum hard entropy (active learning, `head.py:85,343-347,639-642`), tracking state = MemoryState fields (`memory_manager.py:81-98`).

## 6. Denoising
Training only (`head.py:552-555`; `fusion_head.py:950-976`). 10 groups; per-axis uniform noise ±(rotated half-extent)·1.0 on centres only, normalized and clamped; background if any |u| > 0.7 (`SD/denoising.py:252-306`). Layout [DN (P=max_gt·10) | Q | TR]. Mask (`:364-459`): DN within group only; all see clean; clean/DN/TR see TR; clean/TR cannot see DN; padded masked. DN split off before memory (`fusion_head.py:1023-1075`).

## 7. Tensor shapes
| Tensor | Shape | Source |
|---|---|---|
| `_reference_points` | [896,3] normalized | `fusion_head.py:721` |
| queries/pos train | [B, P+896+256, 512] | `:975-976,1327-1328` |
| queries/pos infer | [B, 1152, 512] | |
| ref points metric | [B, P+1152, 3] | `:991` |
| hybrid mask | [B·8, P+1152, P+1152] bool | `denoising.py:452-457` |
| sampling points | [B,1,L·1,3] -> per sensor [B,1,L,2] | `deformable_cross_attention.py:200,326` |
| sampled feature per map | [B,512,1,L] -> sum -> [B,L,512] | `:599-610` |
| per-layer outputs x4 | logits [B,1152,K], pos 3, dim 3, ori 2, lights 9, vel 2, acc 2, yaw rate 1 | `fusion_head.py:1018` |
| track_indices | [B,1152] int32 | `:1154` |
| MemoryState | emb [B,256,512], ref [B,256,3], vel [B,256,2], track/miss [B,256], max_id [B] | `memory_manager.py:404-413` |
| decoded boxes | [B,256,·] | `head.py:209` |

## 8. Findings (forward)
- **F-01** head `max_detections=256` vs task 300 (`head.py:209`, `task_config.py:454`).
- **F-10 camera out-of-view leak**: embedder after sampling -> invalid/zero samples become `ReLU6(calib_embed)` not 0; with fixed-sum aggregation every camera that cannot see a query adds a constant vector (`head.py:790-791`; `deformable_cross_attention.py:289,687-701`) (inference; high priority to verify).
- **F-11 TV projected as plain cylinder**, not deformed cylinder (`head.py:214,374-375`) (inference: systematic projection error).
- **F-12 single point, unweighted sum**: P=1, compute_weights False; cross-attn head count unused.
- **F-13 no iterative refinement**; deltas clipped ±10 m around a static learned point.
- **F-14 unconstrained reference points** (`fusion_head.py:721,1322`).
- **F-15 dead modules/params** (`_radar_feature_projector`, `_query_type_embed_radar`, `TransformerDecoder._alphas`, `_radar_embedder` in default) (`fusion_head.py:747-752`; `transformer.py:259`).
- **F-16 latent weight/feature layout mismatch** if compute_weights=True and P>1 (`deformable_cross_attention.py:455-465` vs `:601-604`).
- **F-17 wasted compute**: unused UNet strides 2/8/16; 64->512 conv on full stride-4 lidar map (`head.py:521`).
- **F-18 BatchNorm in FFN over DN + padding tokens** -> train/infer statistic mismatch (`transformer.py:79-84`) (inference); NaN from fully masked DN rows hidden by `nan_to_num` (`fusion_head.py:1005-1006`).
- **F-19 token halting dead** (would use batch-0 refs, `fusion_head.py:1139`).
- **F-20 memory_num_frames forced to 1** ("breaks onnx", `model.py:220`).

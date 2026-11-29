# DD-03 Code walkthrough: `SD/` and the xtorch pieces it calls

This walkthrough goes function by function through the sparse-detection head and the xtorch / xtorch_extensions code it relies on. For each file it gives the purpose, the public and private symbols with line numbers, the call graph, inputs and outputs, invariants and assertions, side effects, the config keys read, and which code is dead for GT and for 1v5r. It adds depth to `../03_module_reference.md`, `../06_training_and_losses.md` and `../09_code_navigation.md` and does not repeat them. The maths is in `DD-04_math_appendix.md`.

**Path aliases** (as in `../09_code_navigation.md`): `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/model.py`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `RT/` = `MM/configs/model/release_temporal/model.py`, `XT/` = `xtorch/src/xtorch/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`, `XC/` = `xtorch_common/src/xtorch_common/`.

**GT values used throughout:**

| Quantity | Value | Source |
|---|---|---|
| Batch size | B = 6 (train), 1 (eval) | `GT/:329-336` |
| Learned queries | Q = 896 | `GT/:222` |
| Memory tokens | TR = 256 | `GT/:221` |
| Embedding width | C = 512 | `GT/:218-219` |
| Decoder layers | L = 4 | `GT/:223` |
| Classes | K = 4, no subclasses | `TC/:328,372`; `GT/:300` |
| Cameras | 5 (TV ×4 views + FC1), 1 level each | `GT/:204-209` |
| Lidar levels | 2 (s4, s32) | `GT/:197`; `../05_feature_extraction_and_sampling.md` |
| Radar | none | `GT/:294` (`LIDAR_FC1_TV` has no RADAR) |
| Sampling points per query | P = 1 | `SD/sparse_detection_parameters.py:55` |
| Cross-attention weights | `compute_weights=False` | `TC/:338` |
| Decoded boxes | top-K = 256 | `TC/:454`; F-01 |
| Detection range | x −96..192, y −48..48, z −5..5 m | `TC/:376-383`; `MM/.../geometry.py:124-131` |

Line numbers refer to the baseline manifest used by `../09_code_navigation.md`. Statements marked "(inv)" come from the inventory sub-reads (agent-verified, not hand-checked line by line). Statements marked "(inference)" are inferences.

---

## 0. File inventory

All 28 Python files under `SD/` (from Glob). The last column says whether the file runs for GT.

| # | File | Lines | Role | GT | 1v5r |
|---|---|---|---|---|---|
| 1 | `__init__.py` | 7 | copyright | – | – |
| 2 | `task.py` | 1494 | task config, head/loss/callback/metric builders, UW subloss configs, publishers | live | live |
| 3 | `head.py` | 1006 | `SparseDetectionHead`: sensor pre-processing, modality dropout, calibration embedding, decoding | live | live |
| 4 | `fusion_head.py` | 1588 | `FusionHead`: queries, DN, temporal alignment, decoder, prediction head, tracker, memory | live | live |
| 5 | `transformer.py` | 320 | decoder layer and stack | live | live |
| 6 | `deformable_cross_attention.py` | 701 | 3D-point sampling cross-attention | live | live |
| 7 | `denoising.py` | 459 | DN query generation and hybrid mask | live (train) | live (train) |
| 8 | `memory_manager.py` | 496 | `MemoryState`, top-k memory update | live | live |
| 9 | `fusion_head_loss.py` | 1220 | matching and losses for the fusion head | live (train) | live (train) |
| 10 | `loss.py` | 169 | wrapper over fusion/camera/radar losses | live | live |
| 11 | `definitions.py` | 838 | NamedTuples, packing helpers, loss config dataclasses | live | live |
| 12 | `sparse_detection_parameters.py` | 319 | head parameter dataclasses | live | live |
| 13 | `data_converter.py` | 254 | ADA GT → `SparseDetectionGT` | live | live |
| 14 | `gt_builder.py` | 327 | fusion/camera/BEV GT construction | live (fusion + camera-visibility) | live |
| 15 | `gt_filter.py` | 252 | removal of listed ghost GT boxes | live (all stages, F-26) | live |
| 16 | `bev_auxiliary_head.py` | 106 | radar BEV CenterPoint-style head | **dead** | live |
| 17 | `camera_head.py` | 173 | FocalPETR 2D head | **dead** | live (FC1) |
| 18 | `camera_head_loss.py` | 450 | camera-head loss | **dead** | live |
| 19 | `callbacks.py` | 795 | savers, image writer, worst-case visualiser, per-class combined metric | partly | partly |
| 20 | `metrics/__init__.py` | 7 | copyright | – | – |
| 21 | `metrics/access_functions.py` | 420 | prediction/GT adapters for metrics | live (eval) | live |
| 22 | `metrics/class_confusion_metric.py` | 738 | sub-class confusion | **dead** | live (`predict_subclasses=True`) |
| 23 | `metrics/detection_matcher.py` | 801 | nuScenes-style greedy matching and accumulation | live (eval) | live |
| 24 | `metrics/detection_metric.py` | 969 | torchmetrics `DetectionMetric` | live (eval) | live |
| 25 | `metrics/detection_metric_utils.py` | 571 | `EvalBoxes`, extended nuScenes data classes | live (eval) | live |
| 26 | `metrics/detection_plots.py` | 133 | bin-stat heatmaps | live (evaluate on AML only) | same |
| 27 | `visualization/__init__.py` | 7 | copyright | – | – |
| 28 | `visualization/visualize_worst_case_frames.py` | 704 | worst-FP frame renderer | live (evaluate steps) | same |

---

## 1. Call graphs

### 1.1 Forward (training step, one frame)

```mermaid
flowchart TD
  A["SparseDetectionHead.forward<br/>SD/head.py:527"] --> H["MultiModalDataHook.forward :704<br/>(backbone dict -> SparseDetectionHeadInput)"]
  A --> MD["ModalityDropout.forward :984<br/>-> _get_modality_dropout_flags_for_training :892"]
  A --> PC["_process_camera_inputs :354<br/>CalibEmbedder :760, CameraEmbedder (partial) :780<br/>DeformedCylinder -> Cylinder :374-375"]
  A --> PL["_process_lidar_inputs :501<br/>ConvBnAct2d 64->512 on full maps :521"]
  A -. "dead for GT" .-> PR["_process_radar_inputs :423"]
  A --> FH["FusionHead.forward<br/>SD/fusion_head.py:879"]
  FH --> QE["_query_embedder(_reference_points) :922-929<br/>+ _query_type_embed_learned"]
  FH --> DN["QueryDenoising.forward<br/>SD/denoising.py:122 (train only)"]
  DN --> DN1["_extract_bboxes_labels_indexes :201"]
  DN --> DN2["_generate_and_add_noise :252"]
  DN --> DN3["_combine_clean_and_noisy_references :308"]
  DN --> DN4["_build_attention_masks :364"]
  FH --> TA["_temporal_alignment :1243"]
  TA --> TP["TemporalPrediction.forward :1529<br/>points_to_current_frame :1568"]
  FH --> RS["PositionRescaler.forward :98"]
  FH --> TD["TransformerDecoder.forward<br/>SD/transformer.py:271"]
  TD --> TL["TransformerDecoderLayer.forward :216<br/>(checkpointed) -> _forward :111"]
  TL --> SA["MultiheadAttentionWithSkipConnection<br/>XT/nn/blocks/skip_attention.py:113<br/>-> SlicedMultiheadAttention :261"]
  TL --> CA["MultiModalAndLevelDeformableAttention.forward<br/>SD/deformable_cross_attention.py:553"]
  CA --> PP["PositionPredictor :185"]
  CA --> PJ["PositionProjector :307<br/>VehicleToCameraCoordinates :207<br/>CameraToImageCoordinates :246"]
  CA --> SF["_sample_features :652 (grid_sample + embedder)"]
  CA --> RC["ReduceConv1x1 (fixed sum)<br/>XT/nn/blocks/reduce_conv.py"]
  TL --> FF["FFNN (Linear-BN-ReLU6-Linear + id)<br/>XT/nn/blocks/ffnn.py:79"]
  FH --> PH["PredictionHead.forward :1421"]
  FH --> UT["_update_tracking_state :1175<br/>-> TrackIdManager.forward XT/.../track_id_manager.py:60"]
  FH --> MM["MemoryManager.forward<br/>SD/memory_manager.py:416"]
```

### 1.2 Inference decode

```mermaid
flowchart LR
  F["FusionHeadOutput"] --> D["InferenceBoxDecoder.forward<br/>SD/fusion_head.py:571"]
  D --> T["_to_box3d_inference_decoding :411"]
  T --> DB["_decode_box3d :181"]
  DB --> S["_compute_scores_indices_labels_keep_slot :126<br/>max over classes, topk(256), sigmoid"]
  T --> Q["Quaternion.from_rotation_vector_2d<br/>XT/geometry/transformation/quaternion.py:72"]
  D --> AL["get_active_learning_outputs :594"]
  F --> GF["get_filtered_boxes :606 -> _filter_boxes_for_metric :489"]
```

### 1.3 Loss path

```mermaid
flowchart TD
  L0["UncertaintyWeightedTaskLoss.forward<br/>XT/losses/multi_task/uncertainty_weighted_task_loss.py"] --> L1["SparseDetectionLoss.forward<br/>SD/loss.py:64"]
  L1 --> L2["FusionHeadLoss.forward<br/>SD/fusion_head_loss.py:1009"]
  L2 --> G["_prepare_gt_matching_context :282<br/>(.tolist() sync :335)"]
  L2 --> M["_project_and_match_decoder_layers :390"]
  M --> CB["_build_memory_query_cost_bias :366"]
  M --> MD["_match_decoder_layers :449"]
  MD --> HM["HungarianDetectionMatcher.forward_parallel_dense<br/>XE/matching/hungarian_matcher.py:133"]
  HM --> FC["focal_loss_cost :317 (alpha .25, gamma 2)"]
  HM --> BC["BoxCost.__call__ :95 (weighted L1, 8 coords)"]
  HM --> K["CUDA jumbo kernel :223-227<br/>stream sync :255"]
  L2 --> AG["_align_ground_truth :485 (per layer)"]
  L2 --> IM["_calculate_ignore_mask :554 (torch.compile)"]
  L2 --> CL["_compute_losses :673<br/>sigmoid_focal_loss, SmoothL1, L1, light CE"]
  CL --> PJ["_compute_projection_loss :919 (zeros for GT)"]
  L2 --> QL["_compute_quality_losses :842 (returns {} for GT)"]
  L2 --> DNL["_compute_losses for DN :1180<br/>(no batch_mask, factor 1.0)"]
  L0 --> UW["per subloss: L/(c e^{2s}) + s, normalised weight"]
```

---

## 2. `SD/head.py`

**Purpose:** the task head. It adapts the backbone outputs, applies modality dropout, embeds camera, lidar and radar features, calls `FusionHead`, and decodes at inference.

| Line | Symbol / signature | Responsibility; inputs → outputs | Asserts / raises | Side effects / state | Config read | GT status |
|---|---|---|---|---|---|---|
| 88 | `SparseDetectionHeadInput` (NamedTuple) | camera/radar/lidar backbone outputs, `rel_odometry`, `gt` | | | | live |
| 98 | `SparseDetectionInferenceOutput` | decoded boxes, active-learning entropy, latent outputs | | | | live (inference) |
| 111 | `SparseDetectionHeadOutput` | fusion, camera-head and radar-head outputs, DN data, `additional_output` | | | | live |
| 133 | `SparseDetectionHead.__init__(params, data_converter_prehook=None, volumetric_grid=None, id_=None, *, enable_active_learning_output=True)` | Builds `FusionHead`, camera heads (0 for GT), `CameraEmbedder`, `CalibEmbedder`, radar embedder + projector, lidar embedder, radar aux head, `InferenceBoxDecoder(max_detections=256)` :208-213, `ModalityDropout` :215 | | Sets `_map_deformed_cylinder_to_cylinder=True` :214 (F-11). Radar embedder is built though unused (F-15) | `fusion_head_params.*`, `max_detections`, `radar_head_params`, `modality_dropout_params` | live |
| 218 | `_build_auxiliary_radar_head(params, volumetric_grid, detection_range)` | `BevAuxiliaryHead` if `params.enabled` | assert grid :235 | | `radar_head_params.enabled` | returns None (GT) |
| 241 | `_extract_radar_queries(radar_decoding, radar_features=None)` | top-`num_radar_queries` proposals; below-threshold and padding proposals go to the origin :289-304; optional ROI pooling :307-315 | | | `num_radar_queries`, `radar_query_score_threshold`, `radar_query_roi_pooling` | dead GT; live 1v5r |
| 322 | `decoder` (property) | returns `_decoder` | | | | live |
| 328 / 333 | `subgraph_name`, `format_outputs(outputs)` | ONNX naming, prefixes `id_` | | | | export |
| 344 | `_compute_active_learning_score(output)` | `binary_sum_hard_entropy(sigmoid(logits), top_k)` | | | | inference |
| 350 | `is_temporal` | `fusion_head_params.temporal_mode` | | | | True |
| 354 | `_process_camera_inputs(camera_backbone_outputs, camera_strides, camera_dropout)` | Per camera view: rebuilds a `CylindricalCameraModel` for a deformed cylinder :374-382; calibration vector `[fu/1000, fv/1000, 12 extrinsics]` (B, 14) :384-390; `CalibEmbedder` :391; zeroes features for dropped samples :392; `DefAttCameraInput` with the embedder partial :393-399. Camera heads only when not in INFERENCE and heads exist :403 | asserts :366-367, :372, :409 | | `camera_strides` | live (heads part dead) |
| 423 | `_process_radar_inputs(radar_backbone_output, radar_dropout, model_inputs)` | Zeroes dropped samples :441; `radar_dropout.all()` guard :446 (F-56); radar head and queries :451-479; `DefAttRadarInput` :481-485 | `TypeError` :471 | | | dead GT; live 1v5r |
| 501 | `_process_lidar_inputs(lidar_backbone_output, lidar_dropout)` | Keeps non-None strides; zeroes dropped samples; **embeds full maps before sampling** :521 (F-17); post-sampling embedder is identity :523 | | | | live |
| 527 | `forward(inputs, model_inputs, temporal_state=None)` | See graph 1.1. DN GT only if `denoising_params.enabled and self.training` :553; captures `is_first_frame` before the state is overwritten :605; INFERENCE → decoder + active learning :635-661 | assert :550, :554, :637, :645-646 | Replaces the temporal state | `denoising_params.enabled`, `filter_gt_to_camera_fov_on_radar_dropout`, `has_latent_output`, `return_input_feature_maps` | live |
| 669 | `memory_manager` | returns `FusionHead.memory_manager` | assert :671 | | | live |
| 678 / 704 | `MultiModalDataHook.__init__(gt_data_key, camera_data_keys, radar_data_key, lidar_data_key, ego_motion_key)` / `forward(backbone_outputs, model_inputs)` | Selects tensors by key; orders cameras with `CameraOrder.create_ordered_tuple` :728; TRACE frame meta :718-721 | assert :720, :724 | TRACE side effect (introspection only) | | live |
| 749 / 760 | `CalibEmbedder.__init__(embed_dim)` / `forward(cone[B,14])` | `Linear(14,256)-ReLU-Linear(256,512)-ReLU-LayerNorm` → [B,512] | | `ReLU(inplace=True)` | | live |
| 774 / 780 | `CameraEmbedder.__init__(in_channels, embed_dim)` / `forward(camera_features, calibration_embed)` | `ReLU6(conv1x1(x) + calib)`; called **after** `grid_sample` on [B,64,1,L] → [B,512,1,L] | | `ReLU6(inplace=True)` | | live; F-10 |
| 795 | `filter_fusion_gt_to_camera_fov(fusion_gt, radar_dropout_mask)` | `keep = visible | ~dropped` → `DenseFusionGT.filter` | assert :817 | | | dead GT; live 1v5r (DC-R-06) |
| 832 | `ModalityDropout.__init__(params)` | Counter starts at `steady_dropout_iterations` so the first call draws | | Python-level state `_steady_dropout_counter`, `_steady_dropouts` | | live |
| 846 | `_get_active_modalities(inputs)` | (camera, radar, lidar flags, indices, B, device) | asserts :876-887 | | | live |
| 892 | `_get_modality_dropout_flags_for_training(inputs)` | p = 0.1; one modality per draw; the minimum-draw sample is always kept :930 (F-56, F-57); pattern held for 11 steps :927-945 | | `torch.rand`, `.item()` :935 (CPU sync) | `probability`, `steady_dropout_iterations`, `droppable_modality_indices` | live (camera or lidar dropped) |
| 948 | `_get_modality_dropout_flags_for_inference(inputs)` | Permanent drops per `drop_*_in_inference` (all False) | | | | returns Nones |
| 984 | `forward(inputs)` | train vs inference dispatch | | | | live |

**Invariants.**
- Camera order is TV, FC1, SCF, RCW (`SD/definitions.py:584-589`). GT has TV and FC1. TV has 4 views, so there are 5 camera inputs.
- A dropped modality is not silent. A dropped camera feeds `ReLU6(calib_embed)` (like F-10), and a dropped lidar feeds `ReLU6(BN(conv(0)))`, which is a constant vector (DD03-C6).

---

## 3. `SD/fusion_head.py`

**Purpose:** queries, DN, temporal alignment, the decoder call, the shared prediction head, tracking and memory, plus the decoding utilities.

### 3.1 Module-level and decoding

| Line | Symbol | Responsibility; I/O | Asserts / raises | Notes |
|---|---|---|---|---|
| 64-66 | `EGO_MOTION_NUM_FREQS=6`, `EGO_MOTION_INPUT_DIMS=15`, `DEFAULT_MAX_NUM_DETECTIONS=224` | constants | | First two are unused in this file (grep, inference: legacy) |
| 69 | `RadarQueryProposals(ref_points[B,K,3], features[B,K,C], scores[B,K])` | | | dead GT |
| 84 / 98 | `PositionRescaler(det_range_min, det_range)`; `forward(r)` = `r * range + min` | normalised → metres | | separate module for QAT overrides |
| 103 | `FusionHeadInput(cross_attn_input, rel_odometry, gt, radar_queries=None)` | | | |
| 126 | `_compute_scores_indices_labels_keep_slot(logits, max_num_detections, *, reorder_topk, num_memory_tokens, predict_subclasses=False)` | `max` over classes :160; `topk(256)` on **logits** :161; optional slot reorder :167-175; gather labels :177; returns `sigmoid(top logits)` | | Sigmoid after top-k is valid because it is monotone. GT: `reorder_topk=False`, so :167-175 is dead |
| 181 | `_decode_box3d(...)` | Gathers position, dims, orientation, velocity, acceleration, yaw rate, track ids; light logits are softmaxed per light :240-247; label offset revert :258-259 | `ValueError` :211-213 | Gathers squeeze the last dim for HTP :249-252 |
| 275 | `FusionHeadOutput` (NamedTuple): L-tuples of logits, position, dimension, orientation, light logits, velocity, acceleration, yaw rate; `track_indices[B,Q+TR]`; latent outputs; quality logits | | | Docstring :286 order `(log l, log w, log h)` is right; `PredictionHead` docstring :1445 says `(log w, log l, log h)` (doc bug, DD03-C9) |
| 317 | `box_coords` | concatenates per layer → 22-d pred layout (`PredNormSlices`, `XT/nn/heads/object_detection/box3d.py:41-55`) | | |
| 334 / 347 | `to_bev_box3d_inference_decoding`, `to_tracked_box3d_inference_decoding` | wrappers | | Savers call the second with `max_num_detections=300` (F-01) |
| 370 | `SparseDetectionActiveLearningLogits(logits)` | | | |
| 381-422 | overloads + `_to_box3d_inference_decoding(output, max_num_detections, background_id, *, reorder_topk, num_memory_tokens, layer_index=-1, decode_track_indices=False, revert_background_id_offset=True, predict_subclasses=False)` | dims `exp` :467; quaternion `from_rotation_vector_2d(orientation.flip(-1))` :468 | assert :475 | `layer_index=-1`: last layer only |
| 489 | `_filter_boxes_for_metric(decoded, bev_layout, score_threshold, *, filter_inactive_tracks=False, dropout_info=None)` | Per frame: BEV box filter :505-510, score `>=` :512, active-track filter :514-515, radar FOV :517-521 | | `.item()` :519 (radar FOV only) |
| 545-659 | `InferenceBoxDecoder.__init__`, `forward`, `get_active_learning_outputs`, `get_filtered_boxes` | as named | `TypeError` :649-651 | no filtering in `forward` |

### 3.2 `FusionHead`

| Line | Symbol / signature | Responsibility; I/O | Asserts | Side effects | Config read | GT status |
|---|---|---|---|---|---|---|
| 665 | `__init__(params)` | `MemoryManager` + `TrackIdManager(0.35, 0.25, 4, in_place=False)` :686-699; `TransformerDecoder` :703; `PredictionHead` :706; `TemporalPrediction` :711; `QualityHead` if `predict_quality` :712; `_query_embedder = Linear(3,C)-ReLU6-Linear(C,C)-LayerNorm` :715-720; `_reference_points = rand(Q,3)` :721 (F-14); range buffers :724-730; `QueryDenoising` :733-743; `_query_type_embed_learned = zeros(C)` :746; radar projector and radar type embed :747-752 | | TRACE :669 | all of `FusionHeadParams` | radar parts and quality head dead (F-15) |
| 754 | `_generate_dynamic_query_embeddings(ref_points, features=None, feature_projector=None)` | normalise and **clamp** to [0,1] :781-782; pos embed; content = projection or zeros | | | | dead GT |
| 795 | `_generate_radar_query_embeddings(radar_proposals)` | wrapper | | | `radar_query_roi_pooling` | dead GT |
| 819 | `_prepend_dynamic_queries(...)` (static) | `[R | Q]` concatenation | | | | dead GT |
| 847 | `_compute_max_scores(box_logits)` | `sigmoid(max_k logits)` with 16-bit QNN overrides | | | | live (tracking scores) |
| 879 | `forward(inputs, memory_state)` → `(FusionHeadOutput, DenoisingOutputs|None, MemoryState|None, TokenHaltingOutput|None)` | B from lidar, then radar, then camera (JIT-tracing order) :913-919. Learned queries: pos = `embed(r)` + type embed, content = 0 :922-929. DN prepends P noisy refs; DN pos = `embed(noisy)` + learned type embed; DN content = 0 :950-976. Temporal alignment appends TR memory tokens :979-989. Rescale :991; decoder :994-1003; `nan_to_num` when not inferencing :1005-1006 (F-18); prediction head :1009-1018; DN split and target alignment :1023-1080; tracking + memory on the **last layer** :1086-1125 | assert :904, :907, :1087-1088, :1133 | TRACE (tracking tags) | `temporal_mode`, `num_queries`, `use_radar_queries`, `has_latent_output` | live |
| 1168 | `memory_manager` | | | | | live |
| 1175 | `_update_tracking_state(scores, memory_state, num_radar_queries=0)` | `[INACTIVE × (Q+R) | memory ids]`, misses `[0 | memory misses]` :1205-1214; `TrackIdManager` :1218-1220; optional `prioritise_tracks` boost :1226-1230 | | **`memory_state.max_track_id` is passed by reference and mutated in place** (`XT/.../track_id_manager.py:94`; F-45) | `prioritise_tracks` (False, F-32) | live (boost dead) |
| 1243 | `_temporal_alignment(curr_input_queries, curr_query_pos, curr_ref_points3d, memory_state, rel_odometry)` | Motion-compensates memory :1314; normalises memory refs **without clamp** :1322; memory pos = `embed(norm)` with **no type embedding** :1323 (F-46); content = stored embedding :1324; appends the first TR tokens :1327-1332; for `memory_num_frames=1` there are no extra K/V tokens :1334-1339 | asserts :1303-1304 | TRACE | `memory_num_frames`, `memory_num_tokens` | live |

### 3.3 Heads and temporal prediction

| Line | Symbol | Responsibility | Notes |
|---|---|---|---|
| 1365 / 1371 | `PredictionHead.__init__(embedding_dimension, num_internal_layers=2, num_classes)` | cls: 2×(Linear-LN-ReLU6) + Linear(K), bias `bias_init_with_prob(0.01)` :1418; reg trunk: 2×(Linear-ReLU6); seven Linear outputs :1406-1412 | **one head shared by all layers** (DC-F-13) |
| 1421 | `forward(output_queries, reference_points)` | position = `ref_m + clip(Δ, ±10 m)` :1468 with the same reference for all layers (F-13); other outputs are raw | no sigmoid; log-dims and sin/cos are unconstrained |
| 1488-1522 | `QualityHead` | Linear-LN-ReLU6-Linear(2) | dead GT (`predict_quality=False`, DC-F-15) |
| 1525 / 1529 | `TemporalPrediction.forward(memory_state, rel_odometry)` → `(predicted_points, velocities_xy, points_curr)` | `curr_T_last[:, :3, :]` :1555; points :1561; velocity `curr_T_last[..., :2] @ v` uses a **3×2 block** :1562 (F-47); `p + v·dt` :1563 | the third return value is unused by the caller :1314 |
| 1568 | `points_to_current_frame(curr_T_last, points_last)` (static) | homogeneous transform; exact-zero points stay zero :1586-1587 | the zero check fires only on the initial state |

**Invariants.**
- The token order in the decoder is `[DN (P) | radar R (0) | learned Q | memory TR]` (DC-Q-13).
- `track_indices` has shape (B, Q+TR) after DN removal :1133.
- The memory stores the **predicted centre** of the last layer (`box_position[-1]`, metres) :1096, not the reference point.
- The memory stores `box_velocity[-1]` :1116.

**Dead for GT:**
- `reorder_topk` branches, radar queries, quality head, token-halting outputs :1076-1080, :1135-1142
- `_num_memory_frames > 1` branch :1334-1336
- the non-temporal branch :1126-1130
- `latent_output_*` (`has_latent_output=False`, inference)

---

## 4. `SD/transformer.py`

| Line | Symbol / signature | Responsibility | Asserts | Side effects | Config | GT |
|---|---|---|---|---|---|---|
| 44 | `TransformerDecoderLayer.__init__(params, layer_idx=None)` | Self-attention `MultiheadAttentionWithSkipConnection(mhsa=SlicedMultiheadAttention(is_attention_mask_batched=True))` :53-62; xavier init :63, :103-109; cross-attention with `bias=2.0` offset init :65-77; `FFNN(norm="bn", act="relu6", [2048])` :79-86; LayerNorm ×3 (DyT if `dynamic_tanh_init_alpha`) :87-94 | | | `layer_params.*` | live (DyT and token halting dead) |
| 111 | `_forward(query, *, query_pos, reference_points, cross_attn_input, temp_memory=None, temp_pos=None, attn_mask=None, query_key_padding_mask=None, active_token_mask_prev=None, **kwargs)` | Self-attention over `query` (K/V = query when `temp_memory` is None, the GT case) :153-160 → `norm1` :188 → cross-attention :191-194 → `norm3(ffnn(norm2(q)))` :202 | | `query.clone()` only with token halting :150 | | live |
| 216 | `forward(*args, **kwargs)` | `cp.checkpoint(..., use_reentrant=False)` when `use_checkpoint and training` :223-227 | | recompute ⇒ FFN BN sees the forward twice (F-50) | `use_checkpoint` (True) | live |
| 234 | `TransformerDecoder.__init__(params)` | layers; `_alphas` (U-Net skip) :259; `_norm` = Identity (`use_norm_layer=False`) :237 | assert :241-244 | | `num_layers`, `drop_last_decoder_layers` | `_alphas` dead (F-15) |
| 271 | `forward(query, *args, **kwargs)` → `(queries per layer, scores, masks)` | loop; token halting refuses `temp_memory` :289-292 | `ValueError` :291 | | | live |

**Notes.**
- `need_weights=is_tracer_active()` :174. With the tracer off and softmax attention, training goes through the SDPA path (`XT/nn/blocks/sliced_multihead_attention.py:289-297`).
- With the tracer on, it falls back to the explicit `_forward_inference` path. Tracing therefore changes the kernel used in training (DD03-C8).

---

## 5. `SD/deformable_cross_attention.py`

| Line | Symbol | Responsibility; I/O | Asserts / raises | GT |
|---|---|---|---|---|
| 24 / 41 | `Extrinsics.from_matrix(extr[B,N,1,3,4])` | 12 scalars `r_ij, t_i` (camera→vehicle) | | live |
| 53 / 69 | `Intrinsics.from_vector(intr[B,N,1,1,5])` | `fu, fv, u0, v0` | | live |
| 81 / 104 | `DefAttCameraInput.from_features_and_camera_model(features, camera_model, camera_embedding, feature_embedder)` | pre-splits the calibration once per frame | | live |
| 120 / 134 / 148 | `DefAttRadarInput`, `DefAttLidarInput`, `DefAttInput(attention=None, camera_inputs, radar_input, lidar_input)` | containers | | radar dead GT |
| 171 / 185 | `PositionPredictor(embed_dim, num_deformed_points, bias)`; `forward(query, reference_points[B,L,3] m)` → [B,1,L·P,3] | `Linear(C, 3P)`, bias `U(−2,2)` m; **no clip on offsets** | | live |
| 203 / 207 | `VehicleToCameraCoordinates.forward(x,y,z, extrinsics)` | `p_cam = Rᵀ(p_veh − t)` | | live |
| 236 / 246 | `CameraToImageCoordinates(x_cam_clamp=None)`; `forward(x,y,z, camera_model, intrinsics)` | Cylindrical only. `valid = z>0.5` :274; `u = u0 + fu·atan(x/z)`, `v = v0 + fv·y/√(x²+z²)` :282-284; normalise by `W/2`, `H/2` :287-288; invalid `u = 1.1`, clamp ±1.1 :289-290 | `NotImplementedError` :294-295 | `x_cam_clamp` branch dead |
| 298 / 307 | `PositionProjector.forward(points_xyz, *, camera_inputs, radar_det_range, lidar_det_range)` → tuple of [B,1,L·P,2] | one entry per camera view, then radar, then lidar; BEV affine normalisation and (y, x) swap :346-359 | | live |
| 364 / 378 | `Relu6WeightActivation(dim)` | `relu6(x)/x.shape[dim]` | | dead GT |
| 383 / 439 | `AttentionPredictor(...)`; `forward(query, camera_embeds)` | weight logits: zero weights, bias 1 (ReLU6) or 0 (softmax) | assert :454 | dead GT (`compute_weights=False`) |
| 477 | `MultiModalAndLevelDeformableAttention.__init__(embed_dim, num_heads, dropout, num_deformed_points, bias, *, num_cameras, num_cam_levels, num_radar_levels, num_lidar_levels, compute_weights, avoid_softmax)` | `_num_sampled_features = P(N·Lc + Lr + Ll)` = 1·(5+0+2) = 7 :529-531; `ReduceConv1x1(512, 7)` :532; `_output_proj` xavier :534-536 | `ValueError` :518-520; asserts :522-523 | live |
| 553 | `forward(query, query_pos, reference_points, inputs, **kwargs)` → `(output[B,L,C], inputs.attention)` | `q+pos` → positions → projection → sampling → concat [B,7C,1,L] → **fixed sum** :606-610 → Linear → dropout + residual :612-613 | XOR asserts :576-578 | live |
| 616 | `_weight_and_sum_up_features(query, inputs, features)` | weighted path, interleaved head channels :647-649 | `ValueError` :630-635; assert :642 | dead GT (F-16, see DD-04 §6) |
| 652 | `_sample_features(...)` (static) | `embedder(grid_sample(fm, pos, bilinear, zeros, align_corners=False))` for each sensor and level :687-701 | `zip(strict=True)` :697-699 | live |

**Ordering invariant.** `sampling_positions` (one per camera view, then lidar) must line up with `feature_maps_per_sensor`. Lidar has one position entry and two levels; the inner `for feature_map in feature_maps` loop reuses that position for both levels :697-701.

---

## 6. `SD/denoising.py`

| Line | Symbol | Responsibility | Side effects |
|---|---|---|---|
| 33 | `DenoiseTargetData(batch_indices, box_indices, label_targets, bbox_targets, motion_masks)` | | |
| 72 | `QueryDenoising.__init__(bbox_noise_scale=1.0, bbox_noise_trans=0.0, large_displacement_threshold=0.7, num_noise_groups=10, det_range, background_id=K=4, num_hybrid_attention_heads=8, num_temporal_q=TR, num_temporal_kv=TR)` | non-persistent range buffers :117-119 | |
| 122 | `forward(gt_bboxes_3d, gt_labels_3d, ref_points3d, motion_masks, *, device)` → `(refs[B,P+Q,3], hybrid_mask[B·H,Tq,Tkv], P, DenoiseTargetData)` | steps 1-5 :162-199 | |
| 201 | `_extract_bboxes_labels_indexes(...)` | concatenates the ragged GT; `repeat(G)` gives group-major order :238-242 | |
| 252 | `_generate_and_add_noise(bbox_targets, label_targets)` | oriented BEV extent :282-284; `u ~ U[−1,1]³` :291; normalise + clamp [0,1] :295-296; background if `max|u| > 0.7` :301-304 | **In-place mutation of `label_targets`** :304 (documented) |
| 308 | `_combine_clean_and_noisy_references(...)` | `P = max_gt·G` :343; group offsets :347-353; zero padding for padded slots :357-358 | |
| 364 | `_build_attention_masks(...)` | True = blocked. Rules :412-441: DN→own group; all rows→clean; clean→temporal; DN→temporal; temporal→temporal. DN padding masked as rows and columns :444-456; `repeat_interleave(H)` :457 | |

**Invariants.**
- Clean and memory rows can never see DN columns. This keeps DN from leaking GT into the matched queries.
- Padded DN rows are **fully masked**, so they are all-True rows.
- `motion_masks` are copied from the GT **before** the background relabel and are not cleared for negatives. That is the root cause of F-49 (confirmed in this read: `:242` and `SD/fusion_head_loss.py:820`).

---

## 7. `SD/memory_manager.py`

| Line | Symbol | Responsibility | Asserts / raises | Side effects |
|---|---|---|---|---|
| 32 / 43 | `MemoryStateType`, `get_memory_state_class(type)` | default vs camera-only prefix | `ValueError` :59 | |
| 63 | `MemoryState` (dataclass): `token_embedding[B,M,C]`, `reference_points[B,M,3]` (metres, current ego frame), `velocities[B,M,2]`, `track_indices[B,TR]`, `num_misses[B,TR]`, `max_track_id[B]` | | | |
| 91-141 | name helpers, `to_flat_tensor_dict`, `to_flat_numpy_dict`, `extract_from_flat_dict` | ONNX/QNN state round trip | | `extract_from_flat_dict` **deletes** keys from the caller's dict :141 |
| 143 / 148 / 153 | `clone`, `to`, `detach` | | | |
| 159 | `is_first_frame` → `max_track_id == -1` | | | true until the first birth, not just on frame 0 (F-29) |
| 167 | `reset(reset_mask, initial_state)` | masked copy on the batch dimension | asserts :180-181 | **in-place** :191 |
| 197 / 210 | `save_to_file`, `read_from_file` (classmethod) | QNN calibration I/O | `FileNotFoundError` :231 | file writes |
| 240 | `MemoryStateCameraOnly` | `fc1_` prefix | | |
| 260 | `reorder_topk_indices_keep_slots(topk_indices, number_init_tokens)` | slot-stable reorder | | dead GT |
| 340 | `topk_gather(features, topk_indices, ndim)` | `gather` on dim 1 | assert :353 | |
| 368 | `MemoryManager.__init__(*, num_frames=1, num_tokens=256, embed_dim=512, reorder_topk=False, memory_state_type)` | | | |
| 404 | `initialize_memory_state(batch_size, device)` | zeros; ids −1; `max_track_id = −1` | | |
| 416 | `forward(memory_state, scores[B,1152], token_embeddings, reference_points, velocities, track_indices, num_misses, max_track_id, memory_updated_ref_points3d, memory_updated_velocity, selection_indices=None, num_radar_queries=0)` | `topk(scores, 256)` over all queries :462-463 (F-32); gathers :472-478; **detaches all fields** :489-496 (DC-Q-11, F-28) | shape asserts :453-460 | `memory_updated_*` are unused for `num_frames=1` (dead) |

---

## 8. `SD/fusion_head_loss.py`

| Line | Symbol / signature | Responsibility | Asserts / raises | Side effects | GT |
|---|---|---|---|---|---|
| 38 | `_GtMatchContext` (frozen) | labels, boxes, `num_valid_per_frame`, `box_sizes` (Python ints) | | | live |
| 62 | `BoxCost.__init__(weights, p=1, num_coords=8, image_weight=5.0, num_cameras=1)` | weights[:8] = .5 .5 .25 .25 .25 .25 .25 .25 | `ValueError` :90-92 | | live; `image_weight=0` |
| 95 | `BoxCost.__call__(pr[T,L,B,M,D], gt[B,N,D])` → [T,L,B,M,N] | explicit broadcast L1 :115-117; image term :122-137 | | memory: T·L·B·M·N·8 floats ≈ 1·4·6·1152·N·8 | image part dead |
| 141 | `_extract_2d_bboxes` | | assert :157 | | dead |
| 165 | `FusionHeadLoss.__init__(...)` (keyword-only; defaults listed at :168-203) | matcher :247-255 with **focal cost defaults** (F-21); SmoothL1 β = 0.3 :276; light CE with smoothing 0.03 :280; `SparsityLoss` :259 | | | live |
| 282 | `_prepare_gt_matching_context(gt_labels, gt_bboxes, gt_valid_mask, camera_models=None)` | | `ValueError` :313-315 | `.tolist()` sync :335 | live |
| 338 | `_build_bbox_preds_for_matching` | | `ValueError` :358-360 | | identity for GT |
| 366 | `_build_memory_query_cost_bias(class_preds, is_first_frame)` | −1.25 on the last TR columns for non-first frames :387 | | in-place on a fresh tensor | live |
| 390 | `_project_and_match_decoder_layers(...)` | a single batched Hungarian call for all L layers | assert :423 | | live |
| 449 | `_match_decoder_layers(...)` | stacks to (1, L, B, Q, ·) → `forward_parallel_dense` | | | live |
| 485 | `_align_ground_truth(...)` | scatters matched GT into dense targets | assert :536 | | live |
| 553-554 | `@torch.compile(dynamic=True) _calculate_ignore_mask(bbox_preds, ignore_boxes, pred_2d, ignore_2d)` → keep-mask (True = keep) | r-φ match :604-622; BEV containment :629-648; 2D IoA :654-669 | `ValueError` :655-657 | compile on first call | live (2D dead) |
| 673 | `_compute_losses(class_preds[L,B,Q,K], bbox_preds[L,B,Q,22], class_targets, bbox_targets[L,B,Q,16], motion_masks, class_average_factor=1, ignore_mask=None, batch_mask=None, sample_weights=None, camera_models=None)` → `(cls[L], bbox[L], proj[L])` | see DD-04 §11-12 | assert :712 | `nan_to_num` :749, :836 | live |
| 842 | `_compute_quality_losses(...)` | returns `{}` when logits are None :877-878 | | | dead GT |
| 919 | `_compute_projection_loss(...)` | zeros unless image loss is on :945-946 | | | dead GT |
| 1009 | `forward(preds, targets, batch_mask=None, sample_weights=None, is_first_frame=None)` → `dict` | main losses per layer; sparsity :1152-1160 (dead); DN loss :1163-1196 **without** `batch_mask`/`sample_weights` (F-23), `class_average_factor=self._dn_class_average_factor` = 1.0 (F-02) | asserts :1061-1064; `ValueError` :1039-1044 | | live |
| 1201 | `_gaussian_focal_loss(logits, targets, alpha=2, gamma=4)` | CenterNet style | | | dead GT |

**Emitted sublosses for GT:** `d{0..3}_loss_cls`, `d{0..3}_loss_bbox`, `d{0..3}_dn_loss_cls`, `d{0..3}_dn_loss_bbox`. That is 16 sublosses. `loss_proj` is not emitted (`:1148`).

---

## 9. `SD/task.py`, `SD/loss.py` and the GT-preparation files

Condensed from the inventory read (inv). Mechanisms already covered in `../02`, `../06` and `../11` are linked rather than repeated.

| File:line | Symbol | Responsibility / note | GT |
|---|---|---|---|
| `task.py:170` | `SparseDetectionTaskConfig` | `gt_filter_path`, `max_num_detections`, `camera_filtering_data_ids=()` :210, `radar_head_grid_downsample_factor=1` :209 | live |
| `task.py:253` | `__post_init__` | FOV validation; `ValueError` :258 | live |
| `task.py:275-497` | publisher / extractor classes | visualisation and topic publishers; `.cpu()` :363 | tools only |
| `task.py:536` | `SparseDetectionTask.__init__` | disables worst-case visualisation without a Loomy config :563-566 | live |
| `task.py:591` | `_build_head` | `MultiModalDataHook` + `SparseDetectionHead` | live |
| `task.py:614` | `loss` (**property, rebuilds the loss on every access**) | omits `dn_class_average_factor`, `image_overlap_ignore_threshold`, `relative_r_ignore_tolerance`, `transverse_ignore_tolerance_m` :621-637 (F-02) | live |
| `task.py:671 / 680` | `initial_temporal_state`, `reset_temporal_state` | asserts :674-677, :688 | live |
| `task.py:691` | `callbacks` | only for TRAIN/QAT/EVALUATE_* :697-704; `get_default_azure_credential()` :760 | live |
| `task.py:819` | `onnx_inference_output_adapter` | `AttributeError` risk for non-`FusionOutputAdapter` values (inv) | export |
| `task.py:833` | `subloss_configs` | 5 per layer (incl. the never-emitted `loss_proj`) ×1.5, 5 per camera head ×0.5, 7 radar ×1.0, **always registered** :901-911 (F-36) | live |
| `task.py:915` | `topic_publishers` | ~13 publishers | tools |
| `task.py:1198 / 1270 / 1354` | metric registries | DetectionMetric (VALIDATE only) + tracking (temporal) | eval |
| `loss.py:38 / 64` | `SparseDetectionLoss.__init__/forward(preds, ground_truth, valid)` | builds `DenoisingGT/Preds`; radar-dropout GT filter :87-94; `total = sum` (ignored under UW); **re-assigns `self._fusion_head_loss = .to(device)` on every call** :122-124 | live |
| `data_converter.py:31 / 55 / 186 / 211` | `aggregate_camera_visibility`, `convert_ada_box3d_gt_to_sparse_detection_gt`, `ada_data_to_sparse_detection_converter`, camera-only converter | in-place on `sample` (F-26) | live / live / live / dead |
| `gt_builder.py:32 / 79 / 130 / 169 / 297` | `GroundTruthBuilder` (`__init__`, `from_bev_box3d_gt_tuple`, `build_fusion_gt`, `build_camera_head_gt`, `build_bev_gt`) | zeroes motion fields in the sample's tensors in place :109-111; camera GT is built for visibility masks (F-17); BEV GT only with RADAR :135-136 | live, `build_bev_gt` dead |
| `gt_filter.py:53 / 61 / 80 / 140 / 161 / 225` | `_CenterTarget`, `GroundTruthBoxFilter`, `from_json`, `filter_gt_data`, `_filter_gt_data_single_batch`, `_zero_box_data_row` | `abs(sum(diff))` :203 (F-25); in-place zeroing :245-250 | live |
| `definitions.py:153` | `left_pack_by_mask` | stable argsort, padding 0 | live |
| `definitions.py:196 / 235 / 265` | `DenseFusionGT`, `.to_ragged`, `.filter` | | live |
| `definitions.py:597` | `FusionHeadLossConfig` | defaults (cls 2.0, focal α .4 γ 1, DN factor 1.0) | live |
| `definitions.py:711 / 742` | `OptimizerConfig`, `LRSchedulerConfig` | legacy, unused (inference) | dead |
| `sparse_detection_parameters.py:307-319` | `SparseDetectionHeadParams.__post_init__` | asserts `Q + TR + R ≥ max_detections`; runs on the **TC defaults**, before the GT overrides | live |
| `bev_auxiliary_head.py:39 / 80 / 91` | `BevAuxiliaryHead` | | dead GT |
| `camera_head.py:62 / 92 / 146 / 162` | `FocalHead` | | dead GT |
| `camera_head_loss.py:41 / 80 / 161 / 263 / 358 / 378` | `BBoxCost`, `FocalHeadLoss` | hard-coded α .5 γ 2 :429 (inv) | dead GT |

---

## 10. Callbacks, metrics and visualisation (summary)

All of these run only in TRAIN (rank 0, end of validation, but `limit_val_batches=0`) or in EVALUATE steps. Full formulas and the TP/FP semantics are in `../12_evaluation_and_visualization_infra.md`; DD-07 will cover them in depth.

| File | Symbols (lines) | GT status | Notes (inv) |
|---|---|---|---|
| `callbacks.py` | `AirBevBox3DSaver` 78/85/149/185; `NumpyBevBox3DSaver` 223/233/252/268/331; `ImageWriterCallbackSparseDetection` 376/379/409/502; `WorstCaseFramesVisualizationCallback` 644/655; `PerClassCombinedMetricCallback` 662/707/713/719/748 | saver, worst-case visualiser (evaluate) and combined metric live; image writer dead | Saver GT filter fn is None for GT (`bev_layout=None`, no camera ids). Combined metric uses `1 − err` on unitful errors with no clip (`:780`) |
| `metrics/access_functions.py` | 43, 62, 71, 80, 137, 203, 240, 289, 341, 357, 392 | adapters live; camera models/filtering dead | GT dims `exp` in place on a local tensor :177 |
| `metrics/detection_matcher.py` | `BinConfig` 49; accumulator 90; `_calc_light_sub_error` 144; `compute_elliptic_distance` 188; `_match_boxes` (numba) 241; `_calculate_metrics` 297; `_accumulate_frames` 417; `_calculate_global_metrics` 502; per-sequence 575; binning 645; `accumulate` 739 | live except the elliptic distance | strict `<` threshold :282; Euclidean BEV centre distance :463 |
| `metrics/detection_metric.py` | `DetectionMetricGTBatch` 72; `DetectionEval` 104/127/164/226/262/295/324; `DetectionMetric` 380/420/505-590/592/699/757/840/882/922/930/945 | live; FOV, ignore and confusion paths dead | `reset` keeps `frame_token_to_sequence_hash` :922-927; plot-worker errors dropped :880; assert 21 columns :613 |
| `metrics/detection_metric_utils.py` | `EvalBoxes` 91/97/139-271; `EvalBoxesConcat` 295-419; `DetectionMetricDataExtended` 422; `DetectionMetricsExtended` 491/494/505/518 | live | `boxes[0]` IndexError on empty input :121 |
| `metrics/detection_plots.py` | `HeatmapColorConfig` 26; `plot_heatmap` 41; `plot_binned_stats` 116 | evaluate on AML | "fn"/"fp" substring heuristic :76 |
| `metrics/class_confusion_metric.py` | 46-734 | **dead GT** | live in 1v5r |
| `visualization/visualize_worst_case_frames.py` | 105, 161, 245, 279, 304, 334, 369, 399, 416, 455, 464, 473, 619 | evaluate | threshold overwritten per class :296; hard-coded iteration 0 and rank 0 :266-269, :403 |

---

## 11. xtorch / xtorch_extensions pieces

| File:line | Symbol / signature | Responsibility | Asserts / side effects | GT use |
|---|---|---|---|---|
| `XT/nn/heads/object_detection/track_id_manager.py:31` | `TrackIdManager(high=0.7, low=0.6, miss_tolerance=4, *, in_place=True)` | SD passes 0.35 / 0.25 / 4, `in_place=False` | assert high ≥ low :49 | live |
| `…:60` | `forward(scores[B,N], track_indices, num_misses, max_track_id[B])` (`@no_grad`) | high resets misses :82; active & low → +1 :83; birth: inactive & high, ids `max+1+cumsum` (Python loop over B) :85-94; death `misses > 4` :96-100 | **mutates `num_misses`, `track_indices` (births) and `max_track_id` in place regardless of `in_place`** (F-45) | live |
| `XE/matching/hungarian_matcher.py:34` | `HungarianDetectionMatcher(box_cost_functions, box_cost_weights, label_cost_functions, label_cost_weights, *, use_jumbo_hungarian=False)` | | assert equal lengths :64-66 | live, jumbo |
| `…:133` | `forward_parallel_dense(logits[T,L,B,Q,K], boxes[T,L,B,Q,D], target_ids[B,N], target_boxes[B,N,D], box_sizes, cost_bias[B,Q])` | cost = Σ w·class + Σ w·box (+bias) :173-188; `.detach()` :191; CUDA kernel with `end_indices` :216-239 | assert `box_size ≤ Q` :196; **`cuda.current_stream().synchronize()`** :255 | live |
| `…:260` | `forward(...)` (scipy) | CPU `linear_sum_assignment` per frame | `.cpu()` sync | dead |
| `…:317` | `focal_loss_cost(preds, target_ids, alpha=.25, gamma=2.)` | see DD-04 §10 | | live |
| `…:348` | `WeightedCDist` | | | dead |
| `XT/losses/multi_task/uncertainty_weighted_task_loss.py:69` | `UncertaintyWeightedTaskLoss(tasks, task_weights=None, *, normalize_post_uw_subloss_weights=True)` | `log_sigmas` ParameterDict :110-115 | `ValueError` :94, :102; `TypeError` :269 | live |
| `…:176-200` | per-subloss weighting | `L/(c·e^{2s}+1e-10) + s` | **one `.item()` per subloss** :181 (16 syncs per step; the second at :182 only on error); `KeyError` for unknown names :186 (F-22) | live |
| `…:280` | `_compute_normalized_post_uw_weights` | `w/Σw` over **registered** configs | assert Σ > 0 :299 | live (F-36) |
| `XT/nn/blocks/skip_attention.py:51 / 113` | `MultiheadAttentionWithSkipConnection.forward(query, key, value, *, identity=None, query_pos=None, key_pos=None, ...)` | pos added to q and k, not v; `out = dropout(attn) + identity` | buffer `_lower_score_bound` :76 | live |
| `XT/nn/blocks/sliced_multihead_attention.py:45` | `SlicedMultiheadAttention(embed_dim, num_heads, num_groups=0, dropout, *, ..., is_attention_mask_batched, attention_nonlinearity="softmax")` | per-head q/k/v Projections; `scale = 1/√d_h` | assert heads % groups :79 | live (softmax) |
| `…:211` | `_make_attention_bias` | bool mask inverted to "True = attend" for SDPA :240-241 | | live |
| `…:309` | `_forward_train` | SDPA with GQA flag | | live (train, tracer off) |
| `…:393` | `_forward_inference` | explicit softmax with `masked_softmax` :387 | | eval / tracer |
| `XT/nn/blocks/reduce_conv.py:40` | `ReduceConv1x1(num_channels, num_tensors, reduction=SUM)` | frozen 1×1 conv with `W[c, t·C+c] = 1` :56-71 | assert list length :85 | live (F-48) |
| `XT/nn/blocks/ffnn.py:24 / 79` | `FFNN(input_dim, intermediate_dims, output_dim, dropout, *, add_identity=True, norm, act)`; `forward(x, identity=None)` | `x + dropout(Linear(LinearNormAct(x)))` | assert :51 | live |
| `XT/nn/blocks/linear_norm.py:27` | `LinearNormAct` | Linear → BatchNorm1d over channels (statistics mix the B and token dims) → dropout → act; `infer()` folds BN :89-112 | folded params are always registered (F-48) | live (F-18) |
| `XT/training/temporal_training_module.py:33` | `TemporalTrainingModuleConfig` | GT / RT: `update_every_n_steps=1`, `backprop_for_n_states=1`, automatic optimisation (`RT/:1670-1673`, inv) | `ValueError` :84-99 | live |
| `…:167 / 244` | `training_step`, `_handle_state_and_forward_temporal` | detach state; reset on `is_new_sequence` | `is_new_sequence.any()` sync :263 | live (DC-T-14) |
| `XT/inference/temporal_inference_module.py:60` | `predict_step` | reset backends on new sequence | assert 1-D mask :68 | eval |
| `XT/inference/backend.py:76 / 204` | `TemporalInferenceBackend`, `TorchTemporalBackend.forward` | stores the returned state; no explicit detach | | eval |
| `XC/config/learning_rate_scheduler.py:51 / 70 / 124` | `LinearSchedulerConfig`, `CosineAnnealingSchedulerConfig`, `SequentialLRSchedulerConfig` | see DD-04 §15 | | live (F-04) |

---

## 12. Dead code summary

| Code | GT | 1v5r | Evidence |
|---|---|---|---|
| `bev_auxiliary_head.py`, `_extract_radar_queries`, radar query embedding/prepend, `_radar_feature_projector`, `_query_type_embed_radar`, `_radar_embedder` | dead (modules still built: F-15) | live | `GT/:294,301`; `SD/fusion_head.py:747-752`; `SD/head.py:170-176` |
| `camera_head.py`, `camera_head_loss.py`, camera-head UW configs | dead | live (FC1) | `GT/:299`; `TC/:374,503` |
| `AttentionPredictor`, `Relu6WeightActivation`, `_weight_and_sum_up_features` | dead | dead (`compute_weights=False` inherited, inference) | `TC/:338` |
| `QualityHead`, `_compute_quality_losses`, `_gaussian_focal_loss` | dead | dead | `predict_quality=False` |
| Token halting (`TokenHalting`, sparsity loss, `log_score` paths) | dead | dead | `num_surviving_queries=None` |
| `DynamicTanh` norms, U-Net skip `_alphas`, decoder `_norm` | dead | dead | `TC/:434`; defaults |
| `BoxCost` image term, ignore-mask 2D branch, `_compute_projection_loss`, `loss_proj` UW entries | dead (UW entries still counted) | dead | `image_cost_weight=0` |
| `reorder_topk_indices_keep_slots`, `prioritise_tracks` boost | dead | dead | `TC/:415,420` |
| `memory_num_frames > 1` branches, `memory_updated_*` in `MemoryManager` | dead | dead | `GT/:220` |
| `CameraToImageCoordinates.x_cam_clamp` | dead | dead | `:305` default |
| Class-confusion metric, FOV metric filters, elliptic distance, ignore-region metric filters, image writer | dead | confusion + FOV live | inventory §10 |
| `filter_fusion_gt_to_camera_fov` | dead | live | DC-R-06 |
| `HungarianDetectionMatcher.forward` (scipy), `WeightedCDist` | dead | dead | |

---

## 13. Side effects and synchronisations per training step

| Where | Effect |
|---|---|
| `TrackIdManager.forward` :82-94 | in-place on `num_misses`, `track_indices`, `memory_state.max_track_id` |
| `QueryDenoising._generate_and_add_noise` :304 | in-place relabel of a fresh tensor |
| `MemoryState.reset` :191 | in-place on the state |
| `GroundTruthBuilder.from_bev_box3d_gt_tuple` :109-111, `gt_filter._zero_box_data_row` :245-250 | in-place on the sample's GT, which is shared with the metrics (F-26) |
| `ModalityDropout` | Python state that persists across steps and is not checkpointed |
| `SparseDetectionLoss.forward` :122-124 | re-assigns a submodule attribute on every call |
| `FusionHeadLoss._prepare_gt_matching_context` :335 | `.tolist()` → host sync |
| `HungarianDetectionMatcher.forward_parallel_dense` :216-219, :255 | CPU tensor build + stream synchronize |
| UW loss :181 | 16 `.item()` (one per emitted subloss) |
| `ModalityDropout` :935 | `.item()` on a CPU tensor (no GPU sync) |
| `TemporalTrainingModule` :263 | `.any()` on `is_new_sequence` |
| `_calculate_ignore_mask` | `torch.compile(dynamic=True)` compiles on the first step and recompiles on new dynamic shapes (inference) |

---

## 14. Links to design decisions and findings

| Topic | DC | F |
|---|---|---|
| Learned static queries, zero content | DC-Q-01 | F-14 |
| Query pos / type embeddings | DC-Q-02 | F-46 |
| Memory and top-k | DC-Q-04, DC-Q-05 | F-32 |
| Ego and constant-velocity propagation | DC-Q-06 | F-47 |
| Track ids | DC-Q-09 | F-45 |
| Cost bias, first frame | DC-Q-10, DC-Q-12 | F-29 |
| No BPTT | DC-Q-11, DC-T-14 | F-28 |
| Hybrid mask | DC-Q-13 | F-30 |
| Embedding location, out-of-view leak | DC-F-02, DC-F-03 | F-10 |
| Camera models | DC-F-04 | F-11 |
| One point, offsets | DC-F-05 | F-12 |
| Fixed sum vs weights | DC-F-06 | F-12, F-16, F-48 |
| BEV levels | DC-F-07 | F-17 |
| FFN BN | DC-F-09 | F-18 |
| Checkpointing | DC-F-10 | F-40, F-50 |
| No refinement, ±10 m | DC-F-12 | F-13 |
| Shared head | DC-F-13 | |
| Box parameterisation | DC-F-14 | |
| Modality dropout | DC-F-17, DC-T-13 | F-56, F-57 |
| Targets, ignore | DC-T-01, DC-T-02 | F-24, F-25, F-26 |
| Matching | DC-T-03, DC-T-04, DC-T-05 | F-21, F-37 |
| Losses | DC-T-06, DC-T-07 | F-49 |
| DN | DC-T-09 | F-02, F-23, F-30 |
| UW | DC-T-10 | F-22, F-27, F-36 |
| Schedule | DC-T-16 | F-04, F-38 |
| Decoding | DC-T-18 | F-01 |

---

## Candidate findings

| ID | Cat | Title | Evidence | Status |
|---|---|---|---|---|
| F-18 (DD03-C1) | ARCH | Padded DN slots enter the decoder as fully masked self-attention rows. Their reference points sit at the range corner (normalised 0 → (−96, −48, −5) m), and they still run cross-attention and FFN BatchNorm, adding garbage tokens to the BN batch statistics. Training is finite, so the SDPA build must return finite values for fully masked rows (inference); `nan_to_num` :1006 is a last-stage net only. Extends F-18 | `SD/denoising.py:357-358,444-456`; `SD/fusion_head.py:991,1005-1006`; `XT/nn/blocks/linear_norm.py:76-80` | Code confirmed; effect hypothesis |
| F-85 (DD03-C2) | ARCH | Ignore-mask radial tolerance is `max(0.15·r, 1 m)`. At r = 100 m any prediction within ±15 m radially and ±1 m laterally of an ignore box is removed from the negative class loss. Long-range FPs near ignore boxes are therefore never penalised | `SD/fusion_head_loss.py:604-622` | Code confirmed |
| F-113 (DD03-C3) | ARCH | Memory reference points are normalised **without** clamping before the positional MLP (radar proposals are clamped, DN centres are clamped). Propagated tracks leaving the range feed out-of-distribution inputs to `_query_embedder` | `SD/fusion_head.py:1322-1323` vs `:781-782`, `SD/denoising.py:296` | Code confirmed |
| F-112 (DD03-C4) | ARCH | On the first frame (and until the first birth, F-29), all 256 memory slots have zero content and sit at the ego origin. They are 256 identical queries in matching (no cost bias on first frames), so they can be matched to GT near the ego vehicle | `SD/memory_manager.py:404-413`; `SD/fusion_head.py:1322-1328`; `SD/fusion_head_loss.py:386-387` | Mechanism confirmed; effect hypothesis |
| F-117 (DD03-C5) | PERF | `SparseDetectionTask.loss` is a property that builds a new `FusionHeadLoss` (including the matcher) on every access; `SparseDetectionLoss.forward` re-assigns `.to(device)` on every call | `SD/task.py:614`; `SD/loss.py:122-124` (inv) | Reported |
| F-114 (DD03-C6) | ARCH | Modality dropout is not "zero input". A dropped camera yields `ReLU6(calib_embed)`; a dropped lidar yields `ReLU6(BN(conv(0)))`, a learned constant at every BEV cell. The model sees a dropout signature rather than missing data, which weakens the regulariser | `SD/head.py:392,517-521,790-791` | Code confirmed |
| F-115 (DD03-C7) | ARCH | Camera validity is `z_cam > 0.5`, so the cylindrical projection only covers the front half-space. Wide TV views (deformed cylinder mapped to cylinder) with more than ~180° HFOV cannot sample their periphery (inference: TV FOV not checked). Related to F-11 | `SD/deformable_cross_attention.py:273-275,289`; `SD/head.py:374-375` | Hypothesis |
| F-116 (DD03-C8) | DEBUG | Enabling the introspection tracer switches training self-attention from SDPA to the explicit `_forward_inference` path (`need_weights=True`), so traced training runs use a different kernel and dropout path | `SD/transformer.py:174`; `XT/nn/blocks/sliced_multihead_attention.py:289-307` | Code confirmed |
| F-80 (DD03-C9) | DOC | `PredictionHead.forward` docstring says dims are `(log w, log l, log h)`; the real order is `(log l, log w, log h)` (`FusionHeadOutput` docstring and `GtNormSlices` are right). The comment `(B,Q,3)->(B,Q,3*C//2)` at :925 is also stale | `SD/fusion_head.py:925,1445`; `XT/nn/heads/object_detection/box3d.py:28,45` | Code confirmed |
| F-17 (DD03-C10) | PERF | 16 GPU→host syncs per step from the UW non-negativity check (one `.item()` per subloss; the second `.item()` runs only on error), plus the matcher sync and `.tolist()`. Extends F-17 | UW :181-182; matcher :255; FHL :335 | Code confirmed (cost not measured) |

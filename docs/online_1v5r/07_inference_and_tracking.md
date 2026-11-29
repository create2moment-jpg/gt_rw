# 07 Inference and tracking (online model `sparse_detection_temporal_1v5r`)

Scope: how the 1v5r head behaves at inference and evaluation (torch, ONNX, QNN), what state it carries, how outputs are decoded and capped, how tracks live and die, and which behaviour matters for latency. Query kinds, layout and the selection rules are specified in `04_query_lifecycle.md`; the GT counterpart is `../ground_truth/07_inference_and_tracking.md`, whose shared mechanics are not repeated.

Method: read-only static reading, 2026-11-29. Nothing was executed, converted or profiled. "(inference)" = derived from code, not observed. "(derivation)" = arithmetic on verified values.

Path aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `SDT/` = `MM/configs/model/sparse_detection_temporal/`, `V5/` = `MM/configs/model/sparse_detection_temporal_1v5r/`, `RT5/` = `MM/configs/model/release_temporal_1v5r/`, `RT/` = `MM/configs/model/release_temporal/`, `RFT/` = `xtorch_common/src/xtorch_common/datasets/common/augmenter/radar_fov_transformation.py`, `XT/` = `xtorch/src/xtorch/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`.

---

## 1. Inference pipeline

### 1.1 Per-frame path (ModuleState.INFERENCE, i.e. ONNX/QNN export and deployment)
1. Sequence-start check and per-slot state reset (§2).
2. Encoders: FC1 camera backbone (mono or trifocal) and the radar encoder; the head consumes the FC1 stride-32 map and `RADAR_HALF_RES` (`V5/model.py:238`; partition boundaries `V5/model.py:83-103`).
3. `SparseDetectionHead.forward` (`SD/head.py:526-666`):
   - No DN (`self.training` is False, `:552-555`).
   - Modality dropout in inference mode: no modality dropped unless `drop_radar_in_inference` is set (default False) (`SD/head.py:948-981`; `SD/sparse_detection_parameters.py:138-140`).
   - Camera: one FC1 input with calibration embedding (`:354-400`). The FC1 focal head is skipped (`:403`).
   - Radar: embedder 64 → 64 on the map, projector 64 → 256 after sampling (`:169-176,481-485`); the radar head returns `(decoding, topk_indices)` in inference mode and the 32 proposals become radar queries (`:451-473`); the radar head output itself is set to `None` so it does not become a graph output (`:487-490`).
4. `FusionHead`: 32 radar + 256 learned + 192 propagated queries, 4 decoder layers without attention mask (`SD/fusion_head.py:921-1003`), `nan_to_num` skipped (`:1005-1006`), TrackIdManager and memory update on the last layer (`:1086-1125`).
5. Decoding: `InferenceBoxDecoder` top-256 (`SD/head.py:635-637`) plus the active-learning sum-hard entropy over the top 300 parent scores (`:639-642`; `_ACTIVE_LEARNING_TOP_K = 300`, `:85`). Returns `SparseDetectionInferenceOutput` and the new state (`:650-661`).

In torch evaluation the head is not in `INFERENCE` state (inference: the saver and metrics only accept `SparseDetectionHeadOutput` or a `(None, decoding)` tuple, `SD/callbacks.py:199-214`; `SD/metrics/access_functions.py:43-59`), so the full per-layer output, the radar head output and `RadarDropoutInfo` are available and decoding happens in callbacks and metrics.

### 1.2 State carried between frames
`MemoryState` with six tensors (`SD/memory_manager.py:62-110`), shapes for 1v5r (`TR = 192`, `C = 256`, `memory_num_frames = 1`; `SD/memory_manager.py:404-413`):

| Field | Shape | dtype (torch) | QNN encoding | Evidence (QNN) |
|---|---|---|---|---|
| `token_embedding` | `[B, 192, 256]` | float32 | 16-bit fixed point (input and output) | `SDT/definitions.py:50,91` |
| `reference_points` | `[B, 192, 3]` m, previous ego frame | float32 | 16-bit float | `:49,90` |
| `velocities` | `[B, 192, 2]` | float32 | 16-bit float | `:51,89` |
| `track_indices` | `[B, 192]` | int32 | int32 | (no override) |
| `num_misses` | `[B, 192]` | int32 | int32 | (no override) |
| `max_track_id` | `[B]` | int32 | int32 | (no override) |

Size per sample (derivation): 192·256 + 192·3 + 192·2 = 50,112 floats (about 98 KB at 16 bit) plus 385 int32. The odometry inputs (relative ego pose and time difference) are 16-bit float (`SDT/definitions.py:47-48`).

### 1.3 Backends

| Backend | How the state is carried | Evidence |
|---|---|---|
| Torch | `model(batch, previous_state)`, returned state kept by the backend | `XT/inference/backend.py:203-210` (as GT) |
| ONNX | state flattened to inputs `temporal_state_sparse_detection_<field>`, outputs read back by bare field name and deleted from the output dict | `SD/memory_manager.py:28,90-141`; `XE/onnx/inference_backend.py:218-232` |
| QNN | same name contract; numpy flattening via `to_flat_numpy_dict`; outputs of the SD graph listed in `QNN_OUTPUTS` | `SD/memory_manager.py:131-133`; `V5/model.py:74-79,236` |

`QNN_OUTPUTS` = the 6 `BevBox3dInferenceDecoding` fields (`center, dimension, quaternion, objectness, labels, vehicle_light_probs`), the 4 motion fields (`velocity_xy, acceleration_xy, yaw_rate, track_id`), `active_learning_sparse_detection_sum_hard_entropy`, and the 6 state fields (`MM/configs/model/qnn_output_sub_lists.py:50-58`; `XT/nn/heads/object_detection/box3d.py:195-209,318-331`; `MM/common/definitions.py:111`). The graph is exported with a static batch axis (`onnx_export_dynamic_batch_axis = False`, `MM/configs/convert.py:38`; `MM/configs/export.py:27`).

For `EVALUATE_QNN` the loader converts inputs to QNN format in the data pipeline (`SDT/model.py:272-276`; `RT/model.py:1261-1303`).

```mermaid
sequenceDiagram
  autonumber
  participant Mod as TemporalInferenceModule
  participant BE as Backend (torch / ONNX / QNN)
  participant Net as Model or graph
  Mod->>Mod: is_new_sequence via first_frame_in_sequence
  alt slot starts a sequence
    Mod->>BE: reset_temporal_state(mask) -> ids -1, max_id -1, zeros
  end
  Mod->>BE: forward(batch)
  alt torch
    BE->>Net: model(batch, state t-1)
  else ONNX / QNN
    BE->>BE: inputs += temporal_state_sparse_detection_* (6 tensors)
    BE->>Net: run graph (radar head -> 32 proposals inside the graph)
    Net-->>BE: 256 boxes + AL entropy + 6 state tensors
    BE->>BE: state.extract_from_flat_dict(outputs)
  end
  BE-->>Mod: predictions (256 boxes with track_id)
```

---

## 2. Reset on new sequence

Identical to GT (`../ground_truth/07_inference_and_tracking.md` §2): `TemporalInferenceModule.predict_step` computes `is_new_sequence` and resets masked slots to a clone of the initial state (`XT/inference/temporal_inference_module.py:60-83`; `XT/inference/backend.py:102-110`; `SD/memory_manager.py:167-195`). After reset `max_track_id = -1`, so IDs restart at 0 per sequence and per batch slot.

---

## 3. Decoding and caps

`InferenceBoxDecoder(max_num_detections=256, reorder_topk=False, num_memory_tokens=192, predict_subclasses=True)` (`SD/head.py:208-213`; `TC/:420,454`; `V5/model.py:387`):
1. Score `max` over the 4 **parent** logits; label = parent argmax, resolved to the best child for parents with subclasses (`SD/fusion_head.py:148-158`).
2. `topk(256)` over 480 tokens, sorted by score (`:161`); `num_memory_tokens` is only used when `reorder_topk` is True (`:167`), which it is not.
3. Gather and decode: centre, `exp(log dims)`, quaternion from `(sin, cos)`, sigmoid objectness, label (offset reverted), light softmax, velocity, acceleration, yaw rate, `track_id` (`SD/fusion_head.py:223-272,465-486`).
4. No NMS and no score threshold (`SD/fusion_head.py:559-560`): every frame emits exactly 256 boxes per sample.

All caps and thresholds that touch 1v5r outputs:

| Quantity | Value | Used by | Evidence |
|---|---|---|---|
| Radar proposals | 32 of 6,912 heatmap cells | radar queries (inside the graph) | `SD/sparse_detection_parameters.py:268`; `XT/nn/heads/object_detection/heatmap_nms.py:67` |
| Memory | top-192 of 480 | next-frame state | `V5/model.py:387`; `SD/memory_manager.py:462-463` |
| Head decode | top-256 of 480 | ONNX/QNN outputs, detection metric, tracking metric | `TC/:454`; `SD/metrics/access_functions.py:106,228` |
| Task decode | top-100 | torch `NumpyBevBox3DSaver` (→ evil), publishers, prediction saver | `TC/:285`; `SD/task.py:722-740,952-976`; `SD/callbacks.py:199-207` |
| Active learning | top-300 parent probabilities | AL entropy output | `SD/head.py:85,344-347` |
| Detection metric / saver threshold | objectness ≥ 5e-5 | torchmetrics detection, NPZ for evil | `TC/:282`; `SD/task.py:729,1253` |
| Tracking metric | score ≥ 0.3 and active ID | torchmetrics tracking | `TC/:106`; `SD/metrics/access_functions.py:106-112` |
| Visualisation | 0.35 | image writer (disabled for 1v5r) | `TC/:266`; `V5/model.py:394` |

Consequences (derivation):
- **Decoded vs memory.** Memory = decoded ranks 1-192; ranks 193-256 are output but not propagated (F-61). In ordinary scenes these are low-score tokens; with more than 192 tokens above 0.35 some newly born IDs are emitted once and vanish.
- **Torch vs QNN evil inputs differ.** Torch evaluation re-decodes the full head output at 100 boxes for the NPZ saver (`SD/callbacks.py:199-207`), whereas ONNX/QNN outputs arrive as a `(None, decoding)` tuple of 256 boxes and are saved unchanged (`:208-211`). The torchmetrics path decodes 256 in both cases (`SD/metrics/access_functions.py:62-68,106,228`). So evil KPIs from torch and QNN differ by construction in the low-score tail (F-67).

---

## 4. Track lifecycle at inference

Parameters: birth ≥ 0.35, low < 0.25, death `num_misses > 4`, `prioritise_tracks = False` (`TC/:415,421-423`). Rule: `XT/nn/heads/object_detection/track_id_manager.py:76-101` (detailed in `../ground_truth/04_query_lifecycle.md` §6).

| Event | Condition (per token, per frame) | Effect | Evidence |
|---|---|---|---|
| Birth | inactive token (any of the 32 radar or 256 learned slots, or an inactive memory slot) with `s ≥ 0.35` | new ID `max_track_id + 1`, misses 0 | `track_id_manager.py:85-94`; `SD/fusion_head.py:1204-1213` |
| Keep | active, `s ≥ 0.35` | misses = 0 | `track_id_manager.py:82` |
| Coast | active, `0.25 ≤ s < 0.35` | misses unchanged | `track_id_manager.py:76-83` |
| Miss | active, `s < 0.25` | misses + 1 | `track_id_manager.py:83` |
| Death | misses > 4 | ID = -1 | `track_id_manager.py:96,100` |
| Implicit death | token not in top-192 of 480 | token, ID, misses discarded | `SD/memory_manager.py:462-478` (F-32 with 192 slots) |
| Emitted once | born on a token ranked 193-256 | visible in this frame's output only | F-61 |
| Sequence reset | new-sequence flag | slot re-initialised | §2 |

```mermaid
flowchart TD
  A["last-layer parent score s"] --> B{"slot active?"}
  B -- "no" --> C{"s >= 0.35"}
  C -- "yes" --> D["birth: new ID"]
  C -- "no" --> E["inactive (-1)"]
  B -- "yes" --> F{"s >= 0.35"}
  F -- "yes" --> G["keep"]
  F -- "no" --> H{"s < 0.25"}
  H -- "no" --> I["coast"]
  H -- "yes" --> J["misses += 1"]
  J --> K{"misses > 4"}
  K -- "yes" --> L["death: ID -1"]
  K -- "no" --> M["still active"]
  D --> N{"rank among 480"}
  E --> N
  G --> N
  I --> N
  M --> N
  L --> N
  N -- "1-192" --> O["output and propagated to t+1"]
  N -- "193-256" --> P["output, not propagated (F-61)"]
  N -- "257-480" --> Q["neither output nor propagated"]
```

---

## 5. Disappearance, reappearance and sensor-coverage scenarios (inference)

| Scenario | Expected behaviour | Mechanism |
|---|---|---|
| Object leaves the FC1 sector (±55.8°) | Track continues on radar evidence only; camera term becomes the constant `ReLU6(calib_embed)` vector | F-10 mechanism; `SD/head.py:790-791` |
| Object visible to camera only (radar sees nothing) | Learned or memory queries must carry it; no radar proposal exists | `SD/head.py:241-319` |
| Short occlusion (≤ 4 low frames), token stays in top-192 | ID kept | `track_id_manager.py:82` |
| Dense scene | Tracks below rank 192 evicted at once; re-detection by a radar or learned query yields a new ID | `SD/memory_manager.py:462-478` |
| Score hovering in `[0.25, 0.35)` | Coasting indefinitely; excluded from the tracking metric below 0.3 | `TC/:106` |
| Object leaves the BEV range | Memory positions not clamped (`SD/fusion_head.py:1322`); track may continue outside the range | as GT |
| Real radar outage on the vehicle | The encoder sees empty or partial pillar input; training only simulated outages by zeroing the encoder **output**, so the deployed input distribution differs from the trained one | candidate 1V-C7 |
| Sequence boundary | Everything forgotten, IDs restart | §2 |

Training covers 10-frame windows only (`RT/model.py:983-999`), evaluation whole recordings (`MAX_POSSIBLE_SEQUENCE_LENGTH`, `RT/model.py:985`).

---

## 6. False positives, false negatives and duplicates specific to 1v5r (hypotheses)

The GT catalogue (`../ground_truth/07_inference_and_tracking.md` §6, FP-1..6, FN-1..7, D-1..5) applies. Additional 1v5r mechanisms:

| # | Type | Mechanism | Evidence |
|---|---|---|---|
| R-FP1 | FP | Radar clutter (guard rails, bridges, multipath) produces heatmap peaks above 0.01 and therefore radar queries; outside the FC1 sector there is no camera evidence to veto them | `SD/head.py:299-304`; F-10 |
| R-FP2 | FP | Origin parking: sub-threshold radar proposals and empty first-frame memory tokens share one normalised position with zero content | `04_query_lifecycle.md` §3.3, 1V-C1 |
| R-FP3 | FP / eval | QNN predictions are not filtered by radar FOV while GT is masked in the loader; matters for radar-subset evaluations | F-68 |
| R-FN1 | FN | Only about 3.7 learned queries reach each BEV point (vs 13 in GT); camera-only objects outside radar coverage rely on sparse learned coverage | `04_query_lifecycle.md` §2 |
| R-FN2 | FN | HeatmapNms with an 8 m radius keeps one peak per 9 x 9 cell window of 2 m cells; two objects closer than about 8 m share one radar proposal | `TC/:404`; `heatmap_nms.py:41-43` |
| R-FN3 | FN | 192-slot memory evicts tracks earlier than GT's 256 | `V5/model.py:387` |
| R-D1 | Duplicate | A fresh radar proposal on an already-tracked object competes with the memory token; with the -1.25 bias learned in training the radar copy should stay low, but nothing suppresses it explicitly | `SD/fusion_head_loss.py:384-388` |

---

## 7. Latency-relevant behaviour

No numeric latency budget, target FPS or per-graph time limit exists in the reference code (`../design_study/1v5r/README.md#dc-r-09`). What determines on-device cost, read from the code:

| Item | 1v5r | Evidence |
|---|---|---|
| Deployable graphs | camera encoder, radar encoder, sparse-detection head (Bazel `dyo_sparse_query_*`) | `SDT/model.py:259-270,322-335` |
| Tokens per frame | 480 (GT 1152) | `04_query_lifecycle.md` §1 |
| Decoder | 4 layers, 8 heads x 32 d, FFN 2048 (≈ 63 % of decoder MACs, F-81) | `TC/:425`; `SD/sparse_detection_parameters.py:57` |
| Decoder cost | ≈ 3.0 GMAC per frame (derivation in `../design_study/1v5r/README.md#dc-r-04`) | |
| Cross-attention | 1 point per query per layer, fixed sum of 2 maps, no softmax | `TC/:338`; F-12 |
| Radar map embedding | 64 → 64 on 288 x 96 (≈ 113 MMAC), 64 → 256 after sampling | `SD/head.py:169-176`; derivation in DC-R-02 |
| Radar head | conv3x3 + bilinear resize 288 x 96 → 144 x 48 + 9 x 9 MaxPool + TopK(32 of 6,912) | `SD/bev_auxiliary_head.py:57-70`; F-74 |
| TopK ops per frame | 32 / 6,912 (radar), 256 / 480 (decode), 192 / 480 (memory), 300 / 480 (AL) | §3 |
| Static shapes | radar top-k + `where` padding (no boolean indexing), fixed decode k, fixed memory k, static batch | `SD/head.py:248-252`; `MM/configs/convert.py:38` |
| Precision | 16-bit islands for odometry, state, decoder, prediction head, query embedder, decoder outputs, radar head; rest 8-bit | `SDT/definitions.py:28-129`; `12_export_quantisation_and_evaluation.md` §4 |
| Temporal depth | `memory_num_frames = 1` (a comment in another SDT builder says a higher value "breaks onnx", `SDT/model.py:399`) | `TC/:418` |
| Profiling | `QnnProfilingLevel.BASIC` for `PROFILE_QNN` (detailed profiling "getting stucked") | `RT/model.py:755-757,776-785` |

Training-only parts never reach the device: DN, focal head, radar head loss, modality dropout (`SD/head.py:403,487-490,552-555`).

---

## 8. Evaluation-time sequence handling

| Item | Value | Evidence |
|---|---|---|
| Sequence length | whole recordings (`MAX_POSSIBLE_SEQUENCE_LENGTH`) for evaluate steps; 5 frames for convert | `RT/model.py:983-988`; `RT/model.py:236` |
| Batch | `batch_size_val = 8` (default), 6 for `evaluate_qnn`, 1 for `profile_qnn` (trifocal base; the deprecated monofocal base uses 8 for `evaluate_qnn`) | `RT/model.py:1036,1529` |
| Loader coverage transform | `FixedRadarDropout(FC1_MRR_CRF_CRR)`; appended again after the QNN input converter for `EVALUATE_QNN` | `RT/model.py:1051,1290-1303` |
| Reset | per slot on `first_frame_in_sequence` | §2 |
| Detection metric | 5e-5, BEV filtering off (`fusion_bev_layout = None`), plus FOV sectors `fc1` [-55.8°, 55.8°] and `radar-only` [55.8°, -55.8°] | `TC/:282`; `SD/task.py:1365,1380-1395`; `V5/model.py:400-403` |
| Tracking metric | score ≥ 0.3, active IDs only | `TC/:106` |
| evil | `alliance_sequential` → `dynamic_objects/{online,offline}_multimodal.yml`, combined metrics `box3d_sequential.yml` | `TC/:162,270-281`; `MM/configs/evaluate.py:144-146` |

Details of the evaluation stack and the torch/QNN comparability are in `12_export_quantisation_and_evaluation.md` §7-8.

---

## Differences from GT inference (summary)

| Aspect | GT | 1v5r | Evidence (1v5r) |
|---|---|---|---|
| Deployment | offline, torch/ONNX | online, QNN HTP (3 graphs) | `SDT/model.py:259-263` |
| Data-dependent queries | none | 32 radar proposals computed inside the graph | `SD/head.py:451-473` |
| State | `[B,256,512]` embeddings, fp32 | `[B,192,256]`, 16-bit on target | §1.2 |
| Decode / memory | 256 / 256 (equal sets) | 256 / 192 (F-61) | §3 |
| Torch saver cap | 300 | 100 | `TC/:285` |
| Scoring | all classes | parent classes | `SD/fusion_head.py:148-158` |
| Extra output | none | active-learning entropy | `SD/head.py:639-642` |

---

## Candidate findings

Not registered; take F-numbers from `../ground_truth/11_findings.md` when confirming. Registered findings relied on: F-10, F-12, F-32, F-61, F-67, F-68, F-74, F-81.

| ID | Category | Finding | Evidence | Status |
|---|---|---|---|---|
| F-114 (1V-C7) | ARCH | Radar outages are simulated in training by zeroing the radar **encoder output** (`torch.where(radar_dropout, 0.0, radar_features)`), while a real outage, or a radar-subset evaluation variant, removes points **before** the encoder (`_filter_radar_point_cloud` sets them to NaN, then voxelisation). The encoder's response to empty pillars (conv biases, BN, QAT) is a non-zero map that training never paired with "radar absent", so robustness learned from dropout may not transfer to real outages or to the subset KPIs. | `SD/head.py:439-441`; `RFT/:136-168`; `RT5/model.py:964-994` | Mechanism confirmed by reading; size of the gap unmeasured |

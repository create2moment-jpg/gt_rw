# 07 Inference and tracking (GT model `sparse_detection_temporal_ground_truth_loomy`)

Line references are relative to the reference project root and were re-read for this document. "(inference)" = derived from code, not executed or observed. Query kinds, slot layout, the TrackIdManager rule and memory selection are specified in `04_query_lifecycle.md`; this document covers how they behave at inference and evaluation and which failure modes they produce.

Path aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`, `XT/` = `xtorch/src/xtorch/`, `XE/` = `xtorch_extensions/src/xtorch_extensions/`.

---

## 1. Inference pipeline

### 1.1 Per-frame path
1. Sequence-start check and per-slot state reset (section 2).
2. Encoders -> `SparseDetectionHead.forward`: no DN (`self.training` is False, `SD/head.py:552-555`), modality dropout in inference mode (`SD/head.py:558`), camera and lidar preparation, `FusionHead` (`SD/head.py:593-610`).
3. FusionHead: 896 learned + 256 propagated memory queries, 4 decoder layers without attention mask (`SD/fusion_head.py:946,994-1003`), shared prediction head (`:1018`), TrackIdManager and memory update on the last layer (`:1086-1125`). `nan_to_num` is skipped when inferencing (`:1005-1006`).
4. If the head is in `ModuleState.INFERENCE`: `InferenceBoxDecoder` (`SD/head.py:635-661`) returns a `SparseDetectionInferenceOutput` with decoded tracked boxes and the active-learning entropy; otherwise the full per-layer `SparseDetectionHeadOutput` is returned (`SD/head.py:663-666`) and decoding happens in callbacks/metrics.

### 1.2 State carry-over
The temporal state is the `MemoryState` dataclass with 6 tensors (`SD/memory_manager.py:62-88`):

| Field | Shape | dtype |
|---|---|---|
| `token_embedding` | `[B, 256, 512]` | float32 |
| `reference_points` | `[B, 256, 3]` (metres, previous ego frame) | float32 |
| `velocities` | `[B, 256, 2]` | float32 |
| `track_indices` | `[B, 256]` | int32 |
| `num_misses` | `[B, 256]` | int32 |
| `max_track_id` | `[B]` | int32 |

dtypes from `SD/memory_manager.py:100-110`; shapes from `SD/memory_manager.py:404-413` with `memory_num_frames = 1`, `memory_num_tokens = 256` (`GT/model.py:220-221`).

### 1.3 Torch backend
`MultiModalTorchTemporalBackend` is built when `eval_torch_model` is set (`MM/modules/training.py:711-718`). `TorchTemporalBackend.forward` calls `model(batch, previous_state)` and stores the returned state as the next previous state (`XT/inference/backend.py:203-210`). The output conversion `_save_temporal_state` optionally dumps every state field as `.npy` per (sequence, frame) when `save_temporal_data` is set (`MM/modules/training.py:667-691`; `SD/memory_manager.py:197-207`).

### 1.4 ONNX backend
- Export feeds the temporal state sample as a second graph input (`MM/export.py:209-220`); GT uses a static batch axis (`onnx_export_dynamic_batch_axis = False`, `GT/model.py:456`) and no model partition (`GT/model.py:458`). ONNX evaluation is configured for `evaluate_onnx` and `visualization_onnx` (`GT/model.py:435-442`) with batch size 1 (`GT/model.py:332`), although the builder docstring says ONNX conversion is disabled (`GT/model.py:251`).
- `OnnxTemporalInferenceBackend.forward` (`XE/onnx/inference_backend.py:218-232`): flatten the state into named inputs `temporal_state_sparse_detection_<field>` (`SD/memory_manager.py:28,90-93,127-129`), run the session, read the outputs named by the bare field name (`SD/memory_manager.py:95-98,122-125`) back into the state with the dtypes above, deleting them from the output dict (`SD/memory_manager.py:135-141`).
- The TrackIdManager per-batch Python loop (`XT/nn/heads/object_detection/track_id_manager.py:86-94`) is unrolled at export time, consistent with the static batch (inference).

```mermaid
sequenceDiagram
  autonumber
  participant Mod as TemporalInferenceModule
  participant BE as Backend (torch or ONNX)
  participant Net as Model / ONNX session
  Mod->>Mod: is_new_sequence(batch) via first_frame_in_sequence
  alt any slot starts a sequence
    Mod->>BE: reset_temporal_state(mask)
    BE->>BE: state[mask] = initial_state[mask] (ids -1, max_id -1, zeros)
  end
  Mod->>BE: forward(batch)
  alt torch
    BE->>Net: model(batch, state t-1)
    Net-->>BE: preds, state t
  else ONNX
    BE->>BE: inputs += state.to_flat_tensor_dict()
    BE->>Net: session.run(inputs)
    Net-->>BE: outputs incl. 6 state tensors
    BE->>BE: state.extract_from_flat_dict(outputs)
  end
  BE-->>Mod: preds (256 boxes with track_id)
```

---

## 2. Reset on new sequence

- `TemporalInferenceModule.predict_step` computes `is_new_sequence` and calls `reset_temporal_state` on every backend before inference (`XT/inference/temporal_inference_module.py:60-72,74-83`).
- `TemporalInferenceBackend.reset_temporal_state` does a masked per-slot reset to a clone of the initial state (`XT/inference/backend.py:102-110`; `SD/memory_manager.py:167-195`).
- `is_new_sequence` comes from `NewSequenceCheck`: with Loomy data the `first_frame_in_sequence` flag is used (`xtorch_common/src/xtorch_common/datasets/alliance/new_sequence_check.py:64-88`), set when the iterator starts a sequence (`XE/datasets/loomy/iterator.py:174-178`) (inference: flag mapping from `start_of_sequence` to `first_frame_in_sequence` not traced).
- Resets can be disabled (`disable_state_reset`, or automatically when temporal training is off), in which case an all-false mask of size `batch_size_val` is returned (`MM/modules/training.py:635,764-778`).
- After reset: `max_track_id = -1`, so track IDs restart at 0 in every sequence (`SD/memory_manager.py:412`; `XT/nn/heads/object_detection/track_id_manager.py:90`). IDs are only unique within a (sequence, batch slot).

---

## 3. Decoding

`InferenceBoxDecoder(max_num_detections = 256, reorder_topk = False)` (`SD/head.py:208-213`; `TC/:454`):

1. Score per token: `max_k logit_k` over all K classes (`SD/fusion_head.py:160`).
2. `topk(256)` over all 1152 tokens (learned and memory mixed), sorted by score (`SD/fusion_head.py:161`); `reorder_topk` is False so no slot-keeping (`:167`).
3. Gather position, `exp(log dims)`, quaternion from `(sin, cos)`, velocity, acceleration, yaw rate, light softmax, `track_id` (`SD/fusion_head.py:223-272,465-486`); objectness = `sigmoid(max logit)` (`:178`).
4. **No NMS** anywhere in this path and **no score threshold** in the forward (`SD/fusion_head.py:559-560`). Every frame emits exactly 256 boxes per batch element.

Filtering happens only downstream, in `get_filtered_boxes` / `_filter_boxes_for_metric`: BEV range, `score >= threshold`, optionally `track_id != -1` (`SD/fusion_head.py:489-542,606-659`).

Decoded set = memory set: both use the last layer and the same monotonic ranking over the same 1152 tokens (`SD/fusion_head.py:1094`; `SD/memory_manager.py:462-463`), so every decoded box's token is propagated to the next frame (derivation; ties aside). The 300-box decoding used by `NumpyBevBox3DSaver` when it receives a full head output (`SD/task.py:732`; `SD/callbacks.py:196-204`; `GT/model.py:225`) adds 44 boxes that are not propagated (F-01).

---

## 4. Track lifecycle at inference

Parameters: birth `>= 0.35`, low `< 0.25`, death `num_misses > 4`, `prioritise_tracks = False` (`TC/:415,421-423`). Update rule: `04_query_lifecycle.md` section 6.

| Event | Condition (per token, per frame) | Effect | Evidence |
|---|---|---|---|
| Birth | inactive token (any learned slot, or inactive memory slot) with `s >= 0.35` | new ID `max_track_id + 1`, misses 0 | `track_id_manager.py:85-94`; `SD/fusion_head.py:1205-1213` |
| Keep | active, `s >= 0.35` | misses reset to 0 | `track_id_manager.py:82` |
| Coast | active, `0.25 <= s < 0.35` | misses unchanged | `track_id_manager.py:76-83` |
| Miss | active, `s < 0.25` | misses + 1 | `track_id_manager.py:83` |
| Death | misses > 4 (5th consecutive miss) | ID = -1, token may remain in memory as inactive | `track_id_manager.py:96,100` |
| Implicit death | token not in the frame's top-256 of 1152 | token, ID and misses discarded | `SD/memory_manager.py:462-478` (F-32) |
| Sequence reset | new sequence flag | whole slot state re-initialized | section 2 |

```mermaid
flowchart TD
  A["token score s (last layer)"] --> B{"slot active?"}
  B -- "no" --> C{"s >= 0.35"}
  C -- "yes" --> D["birth: new ID"]
  C -- "no" --> E["stays inactive (-1)"]
  B -- "yes" --> F{"s >= 0.35"}
  F -- "yes" --> G["keep: misses = 0"]
  F -- "no" --> H{"s < 0.25"}
  H -- "no" --> I["coast: misses unchanged"]
  H -- "yes" --> J["misses += 1"]
  J --> K{"misses > 4"}
  K -- "yes" --> L["death: ID = -1"]
  K -- "no" --> M["still active"]
  D --> N{"in top-256 of 1152?"}
  E --> N
  G --> N
  I --> N
  M --> N
  L --> N
  N -- "yes" --> O["kept in memory, propagated to t+1"]
  N -- "no" --> P["dropped: implicit death if it was active"]
```

---

## 5. Disappearance and reappearance (inference from the rules above)

| Scenario | Expected behaviour | Mechanism |
|---|---|---|
| Short occlusion, score falls below 0.25 for at most 4 frames, token stays in top-256 | ID kept; on reappearance with `s >= 0.35` the same ID continues | misses reset at `track_id_manager.py:82` |
| Partial visibility, score hovers in `[0.25, 0.35)` | Track coasts indefinitely without accumulating misses; boxes below the tracking threshold 0.3 are filtered out of the tracking metric but the ID stays alive | hysteresis `:76-83`; threshold `TC/:106` |
| Occlusion longer than 4 low frames | ID is set to -1; if the same token later scores `>= 0.35` it gets a **new** ID (fragmentation, ID switch in MOT terms) | `:85-100` |
| Dense scene, track outranked | Track dropped immediately regardless of its miss counter; reappearing object is re-detected by a learned query with a new ID | `SD/memory_manager.py:462-478` (F-32) |
| Occluded object keeps moving | Memory reference is re-set every frame to the last-layer predicted centre and propagated with the re-predicted velocity; there is no Kalman state, so the coasting position is whatever the network predicts from a token that sees no evidence (inference) | `SD/fusion_head.py:1096,1115-1116,1554-1565` |
| Object leaves the BEV range | Memory positions are not clamped (`SD/fusion_head.py:1322`); the track can continue outside the range with out-of-distribution positional input; metrics drop it by BEV filtering | `SD/fusion_head.py:505-510` |
| Sequence boundary | Everything forgotten; IDs restart at 0 | section 2 |

Training only covers 10-frame windows (`GT/model.py:337`), so occlusions and track ages longer than about 10 frames are outside the training distribution of memory content (inference).

---

## 6. False positives, false negatives, duplicates: mechanisms (hypotheses)

All items are hypotheses grounded in the cited code; none has been measured. They are candidates for the debugger and the research roadmap.

### 6.1 False positives
| # | Mechanism | Evidence |
|---|---|---|
| FP-1 | No NMS and no forward threshold: 256 boxes per frame always; any FP above the evaluation threshold survives (evil picks an F1-optimal threshold; detection metric uses `5e-5`; tracking 0.3) | `SD/fusion_head.py:559-560`; `TC/:106,282`; `evil/src/evil/config/configs/prototypes/dynamic_objects/offline_ground_truth.yml:143-160` |
| FP-2 | Ghost continuation: a memory token keeps its content embedding after the object vanishes and is propagated with constant velocity; with 5 low frames needed for explicit death and coasting in `[0.25, 0.35)`, the track can persist (it is output whenever its score ranks in the top-256) | `SD/fusion_head.py:1314-1332`; `track_id_manager.py:76-100` |
| FP-3 | Camera out-of-view leak: samples outside a camera image become `ReLU6(calib_embed)` instead of 0 and are added with fixed weights, a constant bias per non-seeing camera (F-10) | `SD/deformable_cross_attention.py:289,687-701,606-610`; `SD/head.py:790-791` |
| FP-4 | First frame after reset: 256 identical zero-content memory tokens at the ego origin produce identical predictions; if their score is not suppressed they appear as stacked boxes near `(0,0,0)` | `SD/memory_manager.py:404-413`; `SD/fusion_head.py:1586-1587` (`04` section 4.4) |
| FP-5 | Ignore regions only remove classification loss for unmatched predictions; the model is never pushed down there, so it may fire in regions that evaluation counts as background if evaluation ignore handling differs | `SD/fusion_head_loss.py:742`; tracking `filter_predictions_in_ignore_regions=True` at `TC/:106` |
| FP-6 | Learned queries on already-tracked objects: the memory bias teaches suppression only within the 1.25 cost margin; if a learned query is better localized than the memory query, both may score high (see duplicates) | `SD/fusion_head_loss.py:366-388`; `TC/:500` |

### 6.2 False negatives
| # | Mechanism | Evidence |
|---|---|---|
| FN-1 | Hard cap: at most 256 decoded boxes; in scenes with many objects (GT allows 250 per frame) plus tracks of recently vanished objects, valid objects can fall out of the top-256 | `TC/:454`; `SD/definitions.py:30` |
| FN-2 | Saver uses 300 while the inference decoder uses 256 (F-01); which one evaluation uses depends on the backend output type | `GT/model.py:225`; `SD/callbacks.py:196-212`; `SD/head.py:208-213` |
| FN-3 | Learned queries can only move `+-10 m` per axis from a static learned point and have no iterative refinement; coverage holes appear if reference points cluster (weight decay pulls them to the range corner) | `SD/fusion_head.py:721,1468`; `MM/modules/training.py:333-341` (F-13, F-14, F-27) |
| FN-4 | One sampling point per query per layer, fixed-sum fusion: small or distant objects may receive weak evidence | `SD/sparse_detection_parameters.py:55`; `SD/deformable_cross_attention.py:606-610` (F-12) |
| FN-5 | Tracking metric only counts active IDs: an object detected with score in `[0.3, 0.35)` by a fresh learned query has ID -1 and is excluded from the tracking evaluation (miss), while it counts in detection evaluation | `SD/metrics/access_functions.py:110`; `TC/:106`; `track_id_manager.py:85` |
| FN-6 | Implicit death plus memory bias: once a track is evicted, the learned query that re-detects it was trained to stay silent while a memory query covered the object; reacquisition needs the learned query to cross 0.35 (inference) | `SD/memory_manager.py:462-478`; `SD/fusion_head_loss.py:366-388` |
| FN-7 | Sensor-level gaps: out-of-view camera samples carry no signal; lidar-only regions rely on lidar features alone (inference) | `SD/deformable_cross_attention.py:268-292` |

### 6.3 Duplicates
| # | Mechanism | Evidence |
|---|---|---|
| D-1 | No NMS; duplicate suppression relies entirely on learned self-attention among the 1152 tokens | `SD/fusion_head.py:559-560`; full visibility at inference `SD/fusion_head.py:946` |
| D-2 | Learned + memory copy of the same object both `>= 0.35`: TrackIdManager has no spatial de-duplication, so the learned copy is born with a new ID; both are in the top-256 and both enter memory, giving two persistent tracks for one object | `track_id_manager.py:85-94`; `SD/memory_manager.py:462-478` |
| D-3 | Two memory tokens converge onto one object (e.g. after a near-miss); both keep their IDs since identity is token-bound | `04_query_lifecycle.md` section 6.4 |
| D-4 | First-frame identical memory tokens (FP-4) produce exact duplicates | `SD/memory_manager.py:404-413` |
| D-5 | Training only penalizes duplicates through one-to-one matching of the current frame; the memory bias makes the memory copy the positive, so a duplicate learned copy is a negative, but the second copy of a duplicated **track** (D-2) is a memory query too and gets the same bias (inference) | `SD/fusion_head_loss.py:384-388` |

ID switches (inference): there is no identity supervision; a memory query is matched to the cheapest GT each frame. A memory token that drifts to a nearby object keeps its ID, producing an ID switch without any birth/death event (`SD/fusion_head_loss.py:449-483`, no ID term in the cost).

---

## 7. Evaluation-time sequence handling

| Item | Value | Evidence |
|---|---|---|
| Sequence length | `MAX_POSSIBLE_SEQUENCE_LENGTH = -1`: a sequence is a maximal run of consecutive frame indices of one recording; split at index gaps | `GT/model.py:337,349-351`; `XE/datasets/loomy/iterator.py:36,160-188` |
| Batch | `batch_size_val = 8` for torch evaluation, 1 for ONNX evaluate/visualization | `GT/model.py:332` |
| State reset | per slot on `first_frame_in_sequence` | section 2 |
| Online validation during training | disabled for `train` and `pretrain` | `GT/model.py:466-467` |
| Detection metric threshold | `eval_objectness_threshold = 5e-5` | `TC/:282`; `SD/task.py:1253` |
| Tracking metric | score `>= 0.3`, active IDs only, centre distance `max_distance = 2.0` m default | `TC/:106`; `SD/metrics/access_functions.py:104-110`; `XE/metrics/tracking/tracking.py:108` |
| Box saver | `NumpyBevBox3DSaver`, objectness `5e-5`, up to 300 boxes when re-decoding, predictions deleted afterwards | `SD/task.py:722-740`; `SD/callbacks.py:196-212` |
| evil GT config | `dynamic_objects/<name>_ground_truth.yml` + `box3d_ground_truth.yml` for the offline GT dataset | `MM/configs/evaluate.py:148-150` |
| evil offline config | centre matcher `max_dist 10.0`, `iop_3d_yaw_rotated`, F1-optimal confidence threshold, FP analysis with worst-sequence threshold 0.6, subset `alliance_manual_labels` | `evil/src/evil/config/configs/prototypes/dynamic_objects/offline_ground_truth.yml:110,129,136,143-160,217-225,241` |

Consequences (inference):
- Evaluation runs whole recordings as single sequences, whereas training never exceeds 10 frames; long-horizon memory behaviour (FP-2, section 5) is only exercised at evaluation.
- Track IDs restart per sequence and per batch slot; any cross-sequence ID comparison must key on (sequence, ID).
- Since the decoded boxes equal the memory tokens (section 3), a frame's output fully determines what the next frame can track; analysing the 256 outputs per frame is sufficient to reconstruct the memory content positions, but not the embeddings (those require the state dump of section 1.3).

---

## Corrections to discovery notes

| Note | Claim | Correction | Evidence |
|---|---|---|---|
| 04 section 1 | "Born but not kept -> ID never seen again (inference)" | With the 256-box inference decoder, every decoded (and therefore every visible born) token is also the token kept in memory; only the extra 44 boxes of the 300-box saver path can show IDs that are never propagated. Born IDs on tokens outside the top-256 are never visible at all | `SD/fusion_head.py:160-161,1094`; `SD/memory_manager.py:462-463`; `GT/model.py:225` |
| 04 section 1 | Track update described as "score >= 0.35 resets misses; < 0.25 -> misses+1" | Correct; add the hysteresis band `[0.25, 0.35)` where active tracks coast without misses | `XT/nn/heads/object_detection/track_id_manager.py:76-83` |
| 04 section 2 | "Export ... opset 18, static batch" | Static batch confirmed via `onnx_export_dynamic_batch_axis = False`; opset value not re-verified here | `GT/model.py:456`; `MM/export.py:232,259` |
| 04 section 1 | No correction | `OnnxTemporalInferenceBackend.forward` round-trip confirmed; note the GT builder docstring claims ONNX conversion is disabled, but ONNX evaluation is configured | `XE/onnx/inference_backend.py:218-232`; `GT/model.py:251,435-442` |
| 02 section 5 | Inference decoder "max over classes -> top-k(256)" | Correct; additionally decoded set equals the memory set (same ranking) | `SD/fusion_head.py:160-178`; `SD/memory_manager.py:462-463` |

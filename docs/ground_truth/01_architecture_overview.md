# 01 Architecture overview

Model: `sparse_detection_temporal_ground_truth_loomy` (builder `GT/model.py:235`). Paths: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`. Evidence notes: `docs/research/discovery/`. Findings: `11_findings.md`.

## What the model does

A **temporal, multimodal 3D object detector and tracker** used to generate ground-truth-like labels offline (auto-labelling). For every frame of a sequence it outputs up to 256 3D boxes in the ego frame with class, confidence, size, yaw, velocity, acceleration, yaw rate, vehicle-light states and a track ID (`SD/fusion_head.py:126-486`; F-01 for the 256 vs 300 limit).

It is a larger, offline-oriented variant of the production sparse detector. Compared to the release config it uses a REF_LIDAR input, wider cameras at finer strides, a 512-d decoder, more queries (896 vs 256) and more memory tokens (256 vs 64) (`GT/model.py:187-232`), and it is trained on the `dyo_ground_truth` dataset with 5% manual and 95% auto labels (`GT/model.py:353-360`).

Intended uses (inference from config and naming): offline label generation, label refinement, evaluation against manual labels (`evil` subset `alliance_manual_labels`), and active-learning signals (sum hard entropy output, `SD/head.py:343-347`).

## Inputs and outputs

| | Default variant (`LIDAR_FC1_TV_INPUT_MODALITIES`, `GT/definitions.py:56-62`) |
|---|---|
| Cameras | 4 × TV (surround, cylindrical; stride 16) + 1 × FC1 (front, stride 8), YOLOv4-tiny, 64 ch |
| Lidar | REF_LIDAR point cloud → PointPillars (2304 × 768 pillars at 0.125 m) → UNet, strides 4 and 32, 64 ch |
| Radar | **Not used** in the default variant (only `_5v5r1l`) |
| Ego | Relative odometry and timestamp (ego-motion compensation of memory) |
| State | `MemoryState` from the previous frame: 256 tokens (embedding, 3D position, velocity, track ID, misses), max track ID |
| Output per frame | Top-256 boxes: center, log-size → size, quaternion, objectness, label, light probabilities, velocity, acceleration, yaw rate, track ID; updated `MemoryState`; AL entropy |
| Range | x ∈ [−96, 192] m, y ∈ [−48, 48] m, z ∈ [−5, 5] m (`MM/configs/geometry.py:124-131`) |

## Architecture at a glance

```mermaid
flowchart LR
  subgraph Encoders
    TV["TV cams x4<br/>YOLOv4-tiny s16"] --> TVF["[B,64,H/16,W/16] x4"]
    FC1["FC1 cam<br/>YOLOv4-tiny s8"] --> FCF["[B,64,H/8,W/8]"]
    LID["Lidar<br/>PointPillars+UNet"] --> L4["s4 [B,64,576,192]"]
    LID --> L32["s32 [B,64,72,24]"]
  end
  L4 --> LE["1x1 conv 64->512<br/>(before sampling)"]
  L32 --> LE
  subgraph FusionHead
    Q["896 learned ref points<br/>+ zero content"] --> CAT
    MEM["256 memory tokens<br/>ego-motion + const-vel"] --> CAT["[DN | Q | TR]<br/>1152 (+DN in train)"]
    CAT --> L1["Decoder layer x4:<br/>self-attn -> 1-point multimodal sampling<br/>(fixed sum) -> FFN"]
    L1 --> PH["PredictionHead<br/>(each layer)"]
  end
  TVF --> L1
  FCF --> L1
  LE --> L1
  PH --> DEC["top-256 decode"]
  PH --> TOPK["top-256 by score -> new memory<br/>+ TrackIdManager"]
  TOPK -.next frame.-> MEM
```

## Major subsystems

1. **Encoders** (`MM/components/multimodal_encoder.py:620`): per-sensor feature maps; no BEV fusion and no camera BEV lifting in this config (`MultiviewSplit.CAM`, BEV fusion off).
2. **Query system** (`SD/fusion_head.py:715-976,1243-1362`): learned static reference points (no data-dependent query selection), propagated memory queries, DN queries in training. See `04_query_lifecycle.md`.
3. **Decoder** (`SD/transformer.py:111-311`): 4 post-norm layers. Self-attention among all queries; cross-modal feature gathering by projecting one 3D point per query into every camera and BEV map, then summing (no learned attention weights, F-12). No iterative reference refinement (F-13). See `05_feature_extraction_and_sampling.md`.
4. **Prediction head** (`SD/fusion_head.py:1365-1485`): shared across layers; predicts residual position (±10 m), log size, sin/cos yaw, motion, lights, class logits.
5. **Temporal memory and tracking** (`SD/memory_manager.py`, `xtorch/.../track_id_manager.py`): top-256 selection, MOTR-style ID birth/death. See `07_inference_and_tracking.md`.
6. **Training** (`SD/fusion_head_loss.py`, `xtorch/.../temporal_training_module.py`): per-layer Hungarian matching with memory bias, focal + L1/SmoothL1, DN, uncertainty weighting, one frame per optimizer step. See `06_training_and_losses.md`.
7. **Evaluation** (`evil`, `SD/metrics/`): nuScenes-style detection metric, motmetrics/HOTA tracking, evil PR curves and FP analysis. See `12_evaluation_and_visualization_infra.md`.

## Training vs inference

| Aspect | Training | Inference |
|---|---|---|
| Queries | DN (G=10 × max GT) + 896 + 256 | 896 + 256 |
| Output | all 4 layers (deep supervision) | last layer decoded, top-256 |
| Memory | updated every frame, **detached** (no BPTT) | updated every frame |
| Modality dropout | p = 0.1 per sample (`SD/head.py:892-946`) | off |
| Step | 1 frame per optimizer step, sequences of 10 | full sequences (`MAX_POSSIBLE_SEQUENCE_LENGTH`) |
| Precision | bf16-mixed | torch or ONNX (opset 18) |

## Key assumptions built into the design

1. **Objects can be found from a fixed set of learned 3D positions** plus a ±10 m residual. There is no data-dependent proposal stage. Recall therefore depends on the learned point distribution covering the 288 × 96 m range.
2. **One sample per sensor map is enough evidence** per query per layer, combined by a plain sum. Sensor reliability (occlusion, out-of-view, night) is not weighted explicitly.
3. **Previous-frame top-256 queries carry all temporal information** (`memory_num_frames=1`, forced by ONNX, F-20). Objects ranked below 256 lose their history (F-32).
4. **Constant-velocity motion** propagates memory reference points between frames.
5. **Ego frame per frame**: targets and predictions live in the current ego frame; memory is transformed into it.
6. **Cylindrical camera model** for all cameras, including TV deformed-cylinder cameras (F-11, reported).

## Where to go next
- Parameters: `02_configuration_reference.md`
- Components and math: `03_module_reference.md`
- Query lifecycle: `04_query_lifecycle.md`
- Features and sampling: `05_feature_extraction_and_sampling.md`
- Training: `06_training_and_losses.md`
- Inference and tracking: `07_inference_and_tracking.md`
- Tensors: `08_tensor_reference.md`
- Navigation: `09_code_navigation.md`; glossary `10_glossary.md`; findings `11_findings.md`

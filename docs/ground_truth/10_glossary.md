# 10 Glossary

Model-specific terms as used in the reference code and these docs. Paths: `SD/` = `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/`.

| Term | Meaning |
|---|---|
| **GT model** | The `sparse_detection_temporal_ground_truth_loomy` config: an offline, larger sparse detector used to generate ground-truth-like labels |
| **Sparse detection** | Query-based (DETR-family) detection: a fixed set of queries each predicts at most one object, instead of dense per-pixel heads |
| **Fusion head** | `FusionHead` (`SD/fusion_head.py:662`): the query-based decoder that fuses camera and lidar (and radar in 5v5r1l) evidence |
| **Learned queries** | The 896 slots `[0, 896)` initialised from learned static 3D reference points with zero content |
| **Memory tokens / tracked queries / TR** | The 256 slots `[896, 1152)` carried from the previous frame (top-256 by score), ego-motion and constant-velocity compensated |
| **Reference point** | A query's 3D anchor (normalised to the detection range inside the head, metric for sampling). In this config it is fixed across decoder layers |
| **Sampling point** | Reference point + a predicted metric 3D offset (`PositionPredictor`), where features are gathered for the query in a layer (1 per query per layer) |
| **Hybrid attention** | Self-attention over `[DN | learned | memory]` queries with a mask (`SD/transformer.py:163-179`); "hybrid" because it mixes current and temporal queries |
| **Multimodal deformable cross-attention** | `MultiModalAndLevelDeformableAttention`: projects sampling points into each camera and BEV map, bilinear-samples and (in GT) sums without learned weights |
| **Sensor contribution** | Workbench term: the L2 norm of the sampled 512-d vector from one feature map before the fixed sum, used as the evidence share per sensor |
| **Calibration embedding** | `CalibEmbedder` output: an MLP embedding of camera intrinsics/extrinsics added to camera features after sampling |
| **DN / denoising queries** | Training-only queries built from noisy GT centres (DN-DETR/DINO style), in 10 groups; positive if the noise ≤ 0.7 of the half-extent on every axis, otherwise background |
| **Jumbo Hungarian** | CUDA Hungarian matcher variant supporting > 1024 predictions (1152 here), 10-15% slower (`xtorch_extensions/.../hungarian_matcher.py:60-61`) |
| **Memory query cost bias** | −1.25 added to the matching cost of memory slots, favouring tracked queries for matched GT (`SD/fusion_head_loss.py:366-388`) |
| **TrackIdManager** | MOTR-style ID logic: birth at score ≥ 0.35, miss when < 0.25, death after > 4 misses (`xtorch/.../track_id_manager.py:60-101`) |
| **Eviction** | Workbench term: an active track lost because its query fell out of the top-256 memory selection (F-32), not by the miss rule |
| **MemoryState** | Per-sequence state: token embeddings, reference points, velocities, track indices, misses, max track id (`SD/memory_manager.py:62-125`) |
| **Temporal training** | One frame per optimizer step along sequences of 10 frames; state detached each step (no backprop through time) |
| **Uncertainty weighting (UW)** | Multi-task loss weighting with learned log-sigmas per subloss (`xtorch/src/xtorch/losses/multi_task/uncertainty_weighted_task_loss.py`) |
| **Modality dropout** | Training-time random removal of one modality for some samples (p = 0.1, kept for 11 iterations) |
| **Sum hard entropy** | Active-learning output: binary entropy summed over top-300 scores (`SD/head.py:343-347`); not a loss |
| **TV / FC1 / SCF / RCW** | Camera groups: TV = 4 surround cameras (cylindrical/deformed cylindrical), FC1 = front camera; SCF/RCW are other camera ids in the ordering (`SD/definitions.py:584-589`) |
| **REF_LIDAR** | Reference lidar point cloud input used by the GT config |
| **REL_ODOM** | Relative odometry input for ego-motion compensation |
| **BEV** | Bird's-eye view grid in the ego frame; GT layout x ∈ [−96, 192], y ∈ [−48, 48] m at 0.125 m |
| **Loomy** | The dataset format/loader used for training data (`loomy`, `xtorch_extensions/datasets/loomy`) |
| **DYO / dyo_ground_truth** | Dynamic-objects label domain; `dyo_ground_truth` is the GT training dataset (train v13, val/test v14) |
| **Manual vs auto labels** | Human labels vs labels from an automatic pipeline; sampled 5% / 95% in training |
| **evil** | EValuation Implementation Library: YAML-driven matching/metrics/views (`evil/`) |
| **Alliance** | Label/data domain name used in layouts and evil subsets (e.g. `alliance_manual_labels`) |
| **CCT** | Checkpoint source checked first when resolving the training checkpoint (`MM/train.py:209-258`) |
| **Run mode** | SHORT/MEDIUM/LONG override sets; local runs default to SHORT |
| **QNN** | Qualcomm neural network toolchain for deployment; disabled for GT |
| **TRACE / introspection tracer** | Built-in HDF5 tracing of tagged tensors enabled by `INTROSPECTION_OUTPUT_DIR` (`MM/scripts/introspection/introspection_tracer.py`) |
| **Artifact bundle** | Workbench term: a captured run in schema v1 (`schemas/README.md`) |
| **Observation / correlation / hypothesis** | Workbench evidence levels: computed values, statistics across many cases, suggested explanations. Only observations are facts |

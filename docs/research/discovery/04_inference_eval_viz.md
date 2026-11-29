# Discovery notes 04: Inference, tracking, evaluation, visualization, tests

Read-only static analysis. `SD`=`xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection`, `CFG`=`xtorch_usecases/src/xtorch_usecases/multimodal/configs`, `GT`=`CFG/model/sparse_detection_temporal_ground_truth`. "(inference)" = not directly read.

## 1. Inference
- `TemporalInferenceModule.predict_step` resets state on new sequence (`xtorch/src/xtorch/inference/temporal_inference_module.py:60-83`); `TorchTemporalBackend` carries state (`xtorch/src/xtorch/inference/backend.py:203-219`), per-element reset (`:102-110`; `SD/memory_manager.py:167-195`). Backends built in `multimodal/modules/training.py:694-731`; new-sequence detection `:764-778`.
- Head forward order: modality dropout -> camera/radar/lidar prep -> FusionHead (`SD/head.py:527-666`). INFERENCE state returns `SparseDetectionInferenceOutput` (decoded boxes, AL entropy top-300, latents); otherwise full per-layer `SparseDetectionHeadOutput`.
- Post-processing: max-over-class score -> topk(256) -> sigmoid (`SD/fusion_head.py:160-178`). **No NMS** in the fusion path. No score threshold in forward; filtering in `get_filtered_boxes` / `_filter_boxes_for_metric` (`:489-542,606-659`).
- Track IDs (`xtorch/src/xtorch/nn/heads/object_detection/track_id_manager.py:60-101`): score >= 0.35 resets misses; active and < 0.25 -> misses+1; birth: inactive >= 0.35 gets `max_track_id+1`; death: misses > 4. **Implicit second death**: memory keeps top-256 by score with prioritise_tracks False, so a track that leaves the top-256 is silently dropped (`SD/memory_manager.py:462-478`) (F-32). Born but not kept -> ID never seen again (inference).

## 2. ONNX
- Export with temporal state as inputs (`multimodal/export.py:205-290`), opset 18, `model_partition=[]`, static batch.
- `OnnxTemporalInferenceBackend.forward` round-trips all 6 MemoryState tensors (`xtorch_extensions/src/xtorch_extensions/onnx/inference_backend.py:217-232`; `SD/memory_manager.py:127-141`).
- MemoryState can be dumped to `.npy` per (sequence, frame, field) when `save_temporal_data` (`SD/memory_manager.py:197-237`; `modules/training.py:667-691`).

## 3. Evaluation
- `evil` = YAML-driven evaluation library (load -> match -> filter -> evaluate -> views) (`evil/README.md:9-30`).
- GT selection -> `dynamic_objects/{online|offline}_ground_truth.yml` + `box3d_ground_truth.yml` (`CFG/evaluate.py:148-150`). Offline config: center matcher max_dist 10 + `iop_3d_yaw_rotated`; F1 threshold selection, PR curves 0-300 m bins, bb3d match at 0.8/0.9/0.95, attribute confusion, `false_positives_analysis` (200 worst frames, conf 0.6); only on `alliance_manual_labels` (`evil/src/evil/config/configs/prototypes/dynamic_objects/offline_ground_truth.yml:120-252`).
- Task callbacks (`SD/task.py:714-817`): PerClassCombinedMetric, NumpyBevBox3DSaver (objectness 5e-5, predictions deleted afterwards), EvilEvaluation, TaskCombinedMetrics, WorstCaseFramesVisualization (evaluate only). Image writer not added for GT.
- Torchmetrics: `DetectionMetric` nuScenes-style mAP @0.5/1/2/4 m + mATE/mASE/mAOE/mAVE/mAAE (`SD/metrics/detection_metric.py:380-404`); `TrackingMetric` motmetrics + HOTA/DetA/AssA, center cdist 2.0 m (`xtorch_extensions/src/xtorch_extensions/metrics/tracking/tracking.py:108,144-150,644-653`). No AMOTA.
- **TP/FP matching**: greedy confidence-sorted center-distance `_match_boxes` (`SD/metrics/detection_matcher.py:242-294`), `_accumulate_frames` (`:417-499`): per-detection results internal, only per-sequence/bin stats persisted (`detection_metric.py:882-905`). Tracking `tracking_matching_results.parquet` with MATCH/SWITCH/MISS (no FP) (`tracking.py:736-740`).
- NPZ predictions lack track_id and are deleted (`SD/callbacks.py:268-329`; `SD/task.py:730`). `BBox3DPredictionAndGroundtruthSaver` dumps IDs but is disabled.

## 4. Visualization (reusable)
- Topic publishers -> Foxglove MCAP / Rerun writers (`SD/task.py:915-1126`; `xtorch_extensions/src/xtorch_extensions/visualization/callbacks/visualization.py:303+`).
- `WorstCaseFramesVisualizer` PNGs (`SD/visualization/visualize_worst_case_frames.py`).
- **Loomy Browser**: Dash/Flask + Rerun, ckpt/onnx/qnn inference, sparse-detection plugin, model comparison (`multimodal/scripts/loomy_browser/README.md`, `plugins/sparse_detection.py`, `inference_backends.py`); `SKIP_LOADING.ckpt` = random weights (`:38-64`).
- **Visual Inspection Tool**: Flask/SocketIO, browses GT/prediction parquets with DSL filters (`multimodal/scripts/visual_inspection/README.md`).
- `image_logging_frequency` not consumed by sparse_detection (F-33).

## 5. Instrumentation already present (key for the debugger)
- **Introspection tracer** `TRACE()` -> HDF5, enabled by env `INTROSPECTION_OUTPUT_DIR`, tags `INTROSPECTION_TAGS=+tracking,attention|all` (`multimodal/scripts/introspection/introspection_tracer.py:1-116,595`). Call sites: fusion head params (`fusion_head.py:669`), last-layer logits/positions/track indices/misses (`:1082-1107`), ref points before/after motion compensation (`:1306-1319`), per-layer self-attention weights (`transformer.py:174,181-199`), frame metadata (`head.py:721`). Reader `introspection_trace_reader.py`, scripts `print_trace_file.py`, `plot_mean_attn.py`, `visualize_temporal_ref_points.py`.
- Deformable sampling locations are **not** returned or traced (`deformable_cross_attention.py:580-614`) -> need forward hooks on the position predictor (workspace-side).
- `FusionHeadOutput` always holds all L layers in train/val; any layer decodable via `layer_index` (`fusion_head.py:275-367,570-592`).
- Flags: `return_input_feature_maps` (`head.py:618`), `has_latent_output` (`fusion_head.py:1155-1160`).
- No `register_forward_hook` in SD.

## 6. Tests and sample data
- ~25 unit test files under `xtorch_usecases/tests/xtorch_usecases_tests/multimodal/tasks/sparse_detection/` + synthetic GT `conftest.py`.
- GT integration tests `.../multimodal/models/sparse_detection_temporal_ground_truth/` (slow, LFS data, `--run_mode short`).
- pytest: `--disable-socket`, `testpaths=tests` (`xtorch_usecases/pyproject.toml:34-41`).
- **Local data**: `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy` (228 MB, real Loomy splits incl. tiny_test, visu), `release_multitask` (947 MB), `lidar_only_dyo_loomy` (182 MB). `LocalRunOverrides` shrink BEV to 1 m / 128x128 m and images (`GT/overrides/environment.py:56-137`).

## 7. Dependencies and checkpoints
- Python 3.12; torch unpinned; pytorch-lightning 2.6.1; onnxruntime-gpu; motmetrics custom build; aimet; flash-attn-3; triton.
- **No GT sparse-detection checkpoint or ONNX in the repo.** Only `lidar_pointpillars.ckpt` (453 MB), `radar_encoder_nvradarnet.ckpt` (22 MB), tiny test zips.

## 8. tmp / evaluation
- `evaluation/*` empty.
- `tmp/` = nested personal git repo: `tmp/scripts_collection/` (GT system docs hub `README.md`, `reference/system.md`, eval scripts, `replay_evil_standalone.py`, `_tooling/model_forensic_pipline_v1` localhost GUI for AML job forensics) and `tmp/documentation/`. **Prior owner work: read and reuse, do not duplicate.**

# Phase 1 discovery report: GT temporal sparse detection model

Date: 2026-11-29. Read-only static analysis of the reference project (no code executed, reference verified UNCHANGED against baseline after each step). Evidence with `path:line` is in `docs/research/discovery/01-04`. Finding IDs (F-xx) are tracked in `11_findings.md`.

Path aliases: `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`.

---

## 1. Repository structure overview

| Package | Role for the GT model |
|---|---|
| `xtorch` | Core framework: temporal training/inference modules, `TemporalMultiTaskModel`, losses (uncertainty weighting), `TrackIdManager`, box3d heads |
| `xtorch_common` | Config manager (`load_config_with_overrides`), pipeline steps, LR schedulers, dataset loaders |
| `xtorch_extensions` | Hungarian matcher (incl. jumbo CUDA kernel), ONNX temporal backend, tracking metrics (motmetrics/HOTA), visualization writers (Foxglove/Rerun), savers |
| `xtorch_usecases` | **The GT model**: `MM/` configs, encoders (camera/lidar/radar), `SD/` sparse detection task, entry scripts, tools (Loomy Browser, introspection tracer, visual inspection) |
| `evil` | YAML-driven evaluation library (matching, PR curves, FP analysis, views) |
| `xcontract` | Data contracts: input IDs, image views, multiview splits |
| `loomy`, `loomy_usecases` | Loomy dataset format and loaders |
| `xusecases` | Older/other usecases; test data |
| `tmp/` | Nested personal repo: GT docs hub, eval scripts, AML forensic GUI (owner's prior work; to be reused) |
| `evaluation/` | Empty output folders |

Size: 94,377 files, 28 GB (mostly `tmp/` 18.8 GB and `xtorch_usecases` 6 GB incl. test data).

## 2. Primary model configuration

- **Builder**: `GT/model.py:235` `get_run_config_loomy_temporal_gt`, registered as `sparse_detection_temporal_ground_truth_loomy` (`MM/configs/config_collection.py:339-380`).
- **Layering**: release multitask (`release_temporal/model.py:1352`) -> sparse detection temporal (`sparse_detection_temporal/model.py:232`) -> GT builder -> GT head overrides (`GT/model.py:187-232`) -> environment and run-mode overrides (`GT/overrides/`) -> CLI `--overrides k=v` -> `finalize()`.
- **Run**: `python -m xtorch_usecases.multimodal.train --config_name sparse_detection_temporal_ground_truth_loomy` (also `evaluate`, `onnx_evaluate`, `export`, `scripts/sequence_runner_torch` for visualization). Local runs default to `--run_mode short`.
- **Effective model** (default variant): cameras TV x4 (stride 16) + FC1 (stride 8), YOLOv4-tiny, 64 ch; REF_LIDAR PointPillars + UNet strides (4, 32), 64 ch; **no radar** (radar only in `_5v5r1l`); fusion head embed 512, 896 learned queries + 256 memory queries, 4 decoder layers, DN 10 groups, BEV range x [-96, 192] m, y [-48, 48] m; dataset `dyo_ground_truth` (5% manual / 95% auto labels).

## 3. Construction and execution dependency map

```mermaid
flowchart TD
  CLI["train.py / evaluate.py --config_name ..."] --> CM["config_manager.load_config_with_overrides"]
  CM --> B0["release_temporal.get_run_config_loomy"]
  B0 --> B1["sparse_detection_temporal.get_run_config_loomy"]
  B1 --> B2["GT get_run_config_loomy_temporal_gt"]
  B2 --> TC["task_config.get_sparse_detection_temporal_task_config<br/>_get_head_config / _get_loss_config"]
  B2 --> OV["_sparse_task_head_gt_overrides<br/>embed 512, Q 896, TR 256, 4 layers"]
  CM --> ENV["GT overrides: Local / Kubernetes, run mode"]
  B2 --> MOD["MultiModalUseCaseTrainingModule (training.py:174)"]
  MOD --> TMM["TemporalMultiTaskModel"]
  TMM --> ENC["MultimodalEncoder"]
  ENC --> CAM["CameraMultiviewEncoder TV, FC1<br/>YOLOv4-tiny"]
  ENC --> LID["LidarBevEncoder<br/>PointPillars + UNet"]
  ENC -.5v5r1l only.-> RAD["RadarBevEncoder"]
  TMM --> HEAD["SparseDetectionHead"]
  HEAD --> FH["FusionHead"]
  FH --> MEM["MemoryManager + TrackIdManager"]
  FH --> DEC["TransformerDecoder x4<br/>self-attn + multimodal deformable cross-attn + FFN"]
  FH --> PH["PredictionHead (shared, per layer)"]
  FH --> DN["QueryDenoising (train only)"]
  HEAD --> LOSS["FusionHeadLoss: Hungarian (jumbo) + focal + L1/SmoothL1 + DN"]
  LOSS --> UW["Uncertainty-weighted aggregation"]
  HEAD --> DECODE["InferenceBoxDecoder top-256"]
  DECODE --> EVAL["Callbacks: NumpyBevBox3DSaver -> evil, DetectionMetric, TrackingMetric"]
```

## 4. Core architectural components (verified)

| Component | What the code actually does | Evidence |
|---|---|---|
| Object queries | 896 **learned 3D reference points** (`nn.Parameter(torch.rand(Q,3))`, normalized), zero content, MLP positional embedding + type embedding. No top-k/heatmap query selection, no anchors | `SD/fusion_head.py:715-746,921-929` |
| Tracked queries | Top-256 last-layer tokens by score, ego-motion + constant-velocity compensated, re-embedded, **appended** to the 896 queries (1152 total) | `SD/fusion_head.py:1243-1362`; `SD/memory_manager.py:462-496` |
| Self-attention | "Hybrid" attention over [DN, Q, TR] with DN group mask; 8 heads | `SD/transformer.py:163-179`; `SD/denoising.py:364-459` |
| Cross-attention | **1 sampling point per query**, metric 3D offset from a Linear layer, projected into each camera (cylindrical model) and lidar BEV levels, bilinear sample, **fixed unweighted sum** across 7 feature maps (`compute_weights=False`). Cross-attention head count unused | `SD/deformable_cross_attention.py:171-200,268-292,345-359,601-610,687-701` |
| Decoder | 4 post-norm layers; FFN with BatchNorm; **no iterative reference refinement** (all layers use initial reference points) | `SD/transformer.py:111-213,311`; `SD/fusion_head.py:991,1464-1468` |
| Heads | Shared PredictionHead per layer: class logits, position = ref + clip(Δ, ±10 m), log dims, sin/cos yaw, velocity, acceleration, yaw rate, lights | `SD/fusion_head.py:1365-1485` |
| Matching | One-to-one Hungarian per layer, cost 2·focal + L1 box (no motion), memory slots get −1.25 bias; jumbo CUDA kernel because 1152 > 1024 | `SD/fusion_head_loss.py:247-255,366-388,449-483` |
| Losses | Focal cls (α 0.4, γ 1), SmoothL1 xyz, L1 dims/yaw/motion, deep supervision on 4 layers, DN loss, uncertainty weighting | `SD/fusion_head_loss.py:673-840,1162-1196` |
| Denoising | DN-DETR/DINO-style, 10 groups, centre-only uniform noise; ~66% become negatives | `SD/denoising.py:252-306` |
| Tracking | MOTR-style `TrackIdManager` (birth ≥ 0.35, miss < 0.25, death after 4 misses) **plus implicit death when a track leaves the top-256 memory** | `xtorch/.../track_id_manager.py:60-101`; `SD/memory_manager.py:462-478` |
| Temporal training | One frame per step, state detached every frame: **no gradient through time** | `xtorch/.../temporal_training_module.py:166-200`; `SD/memory_manager.py:489-496` |
| Post-processing | Max-over-class, top-256, sigmoid; **no NMS** | `SD/fusion_head.py:160-178` |

**Components the master prompt assumed that do not exist here:** query selection from encoder features (two-stage DINO-style), iterative box refinement, learned deformable attention weights, multiple sampling points, separate temporal cross-attention memory, identity-based tracked-query assignment (MOTR-style "track query matched to its own GT"), NMS.

## 5. Existing evaluation and visualization infrastructure

| Asset | What it gives us | Reuse plan |
|---|---|---|
| `evil` offline GT config | PR curves, F1 working point, distance bins, attribute confusion, `false_positives_analysis` worst frames | Run unchanged on debugger-captured predictions |
| `SD/metrics/detection_matcher.py` `_match_boxes` | Greedy center-distance TP/FP per detection (internal only) | Import read-only in an adapter to emit per-detection TP/FP/FN labels |
| `TrackingMetric` (motmetrics + HOTA) | MATCH/SWITCH/MISS events parquet (no FP) | Reuse for tracking explorer; add FP events ourselves |
| Introspection tracer `TRACE()` | HDF5 traces of logits, positions, track IDs, ref points before/after motion compensation, self-attention weights; enabled by env var | **Primary capture mechanism** with output dir pointed into the workspace; extend with workspace-side forward hooks for sampling points |
| `FusionHeadOutput` | All 4 decoder layers' predictions in train/val mode | Decoder-layer evolution view without instrumentation |
| Loomy Browser (Dash + Rerun) | Run ckpt/onnx inference on recordings, model comparison | Reference for data loading and backends; not the base of the new UI |
| Visual Inspection Tool (Flask) | Parquet browsing with DSL filters | Ideas for search/filter |
| Worst-case frame visualizer, Foxglove/MCAP writers | Static PNGs, MCAP topics | Export targets |
| `tmp/scripts_collection` | Owner's GT docs hub, `replay_evil_standalone.py`, AML forensic GUI | Read before writing docs, to avoid duplicating |
| Local data `test_data/multimodal/dyo_ground_truth_loomy` (228 MB) | Real Loomy sample incl. tiny_test, visu splits | Fixture for capture tests (on a machine with the model environment) |

## 6. Questions and uncertainties

1. **No model environment on this PC.** No torch/numpy, no NVIDIA GPU, no Node.js. The model needs Linux + CUDA (jumbo Hungarian kernel, flash-attn-3, aimet). **Decision**: capture runs where the model runs (your GPU/AML environment) and the workbench reads artifacts locally. Mode 2 here is not possible.
2. **No GT checkpoint in the repo.** Where do trained checkpoints live (AML run IDs referenced, for example `2b0eac3c-...` at `GT/model.py:628`)? Needed for meaningful debugging; random weights only validate plumbing.
3. **Class names** of `boxes_generic_extended_vru_veh_only_5class` v1.0.2 (label-set file not in repo).
4. **Camera image resolutions** for TV and FC1 at inference.
5. Is the **default variant** (no radar) the production GT model, or `_5v5r1l`?
6. Is ONNX inference (top-256) or torch (top-300 in savers) the production GT path? This matters for F-01.
7. Frontend toolchain: installing Node.js LTS is a system-wide change and needs your OK. Without it the frontend must be build-free.

## 7. Execution plan

| Phase | Deliverable | Notes |
|---|---|---|
| 2 Documentation | `docs/ground_truth/01-12` per `00_DOCUMENTATION_PLAN.md` | In progress next |
| 3 Research | `docs/research/ROADMAP.md` (P0-P4), grounded in verified findings | Strongest P0/P1 candidates: F-10 camera out-of-view leak, F-02 DN factor, F-01 256 vs 300, F-32 implicit track death, F-13 no iterative refinement, single-point sampling |
| 4 Debugger design | `docs/architecture/DEBUGGER_DESIGN.md` | Artifact-driven: capture adapter (runs with the model) -> versioned artifact bundle -> local backend -> web workbench |
| 5 Implementation | `adapters/capture`, `backend/`, `frontend/`, `schemas/` | Order: schema + synthetic fixture -> detection explorer -> FP investigation (centrepiece) -> query lineage -> sampling microscope -> tracking timeline -> comparison |
| 6 Validation | Tests: schema, backend, frontend; capture-equivalence test (instrumentation on vs off) to run on the GPU machine | |
| 7 Final docs | Setup, usage, workflows, artifact format, extension points | |

### Design consequences already visible
- An "attention heads explorer" for cross-attention would show nothing: there are no learned cross-attention weights in this config. The meaningful replacement is a **per-sensor sample contribution view**: the 7 sampled 512-d vectors per query per layer, their norms and their share of the summed feature (exactly what the model aggregates).
- Self-attention weights **are** available (tracer) and are informative for duplicate and suppression analysis among the 1152 queries.
- "Query evolution through layers" is cheap: per-layer predictions already exist.
- Tracked vs object query comparison maps cleanly onto slots [0, 896) vs [896, 1152).

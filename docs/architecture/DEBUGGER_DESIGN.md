# GT Observability Workbench: technical design

Status: v1 design. It is grounded in what the GT model actually computes (`docs/ground_truth/`); where an item from the master prompt does not apply to this model, this document says so and gives the replacement.

## 1. Goals and non-goals

**Goals**
- Answer, for any single detection or miss: *what did the model compute, where did it look, how did that change across layers and frames, and what does matching say?*
- Work offline from captured artifacts: reopen, compare and share investigations without rerunning inference.
- Leave the reference project and normal model behaviour unchanged.

**Non-goals (v1)**
- Live training dashboards (training diagnostics come from logs and captured training steps).
- Claiming causality. The UI shows **observations** (computed values), **correlations** (statistics over many detections) and **hypotheses** (suggested explanations), visibly labelled as such.

## 2. Constraints that shape the design

| Constraint | Consequence |
|---|---|
| Model needs Linux + CUDA (jumbo Hungarian, flash-attn-3, aimet); this PC has no torch, GPU or Node | **Artifact-driven**: capture where the model runs, analyse and view anywhere |
| Reference is read-only | Capture uses `register_forward_hook` and the existing `TRACE()` tracer (env-var controlled, output directed outside the reference). No monkeypatching by default, no source edits |
| No package downloads without owner approval | v1 backend and tooling are **Python stdlib only**; frontend is **build-free ES modules**. This is an interim constraint: the target is the best-in-class stack in [decision 0003](../decisions/0003-technology-stack.md), once B3 is approved |
| Large tensors (feature maps up to [512, 576, 192]) | Capture levels; feature maps stored downsampled or as ROI crops; tensors as raw binary, loaded lazily |

## 3. Architecture

```mermaid
flowchart LR
  subgraph GPU["GPU / AML machine (model environment)"]
    REF["Reference GT code<br/>(read-only on sys.path)"]
    CAP["adapters/capture<br/>forward hooks + TRACE()"]
    REF --- CAP
    CAP --> BUNDLE["Artifact bundle v1<br/>manifest.json + frames/*.json + *.bin"]
  end
  BUNDLE -->|copy| STORE["artifacts/runs/<run_id>/"]
  subgraph Local["Workstation (this PC)"]
    STORE --> BE["backend/ (stdlib HTTP)<br/>run index, lazy tensors,<br/>matching, analyses"]
    BE --> FE["frontend/ (ES modules, Canvas)<br/>workbench UI"]
    FE --> SESS["sessions/*.json<br/>(investigations)"]
    SESS --> BE
  end
  SYN["tools/synth<br/>synthetic bundle generator"] --> STORE
```

Three layers, as requested:
1. **Instrumentation** (`adapters/capture`): captures a run into a bundle.
2. **Data and analysis** (`backend/`): indexes bundles, serves lazy tensor slices, computes matching (TP/FP/FN), lineage and statistics. It is pure Python, so it is unit-testable here.
3. **Visualisation** (`frontend/`): the workbench.

The **artifact schema** is the contract between them. It is versioned (`schemas/`) so captures from old runs stay readable.

## 4. What can be captured (mapped to real code)

| Capture item | Source in the model | Mechanism | Level |
|---|---|---|---|
| Frame meta, ego pose, timestamps | head inputs (`SD/head.py:721` TRACE) | hook on `SparseDetectionHead` input | minimal |
| GT boxes (+ track ids, ignore boxes) | batch targets (`MM/utils/bbox.py:312-398`) | read from batch in capture loop | minimal |
| Final detections (top-256) | `InferenceBoxDecoder` | hook on decoder output | minimal |
| Per-layer predictions for **all 1152 queries** | `FusionHeadOutput` (all L layers, `SD/fusion_head.py:275-314`) | hook on `FusionHead` output (eval mode, not INFERENCE) | standard |
| Query slot type (learned / memory) and track ids, misses | `track_indices` [B,1152], MemoryState | FusionHead output + state | standard |
| Reference points per query (normalized + metric) | `rescaled_positions` (`SD/fusion_head.py:991`) | hook on `TransformerDecoder` input | standard |
| Memory before/after motion compensation | TRACE tag `tracking` (`fusion_head.py:1306-1319`) | tracer env var | standard |
| Sampling points per query per layer (3D, metric) | `PositionPredictor` output (`SD/deformable_cross_attention.py:171-200`) | hook per layer | detailed |
| Projected 2D sample location per camera + validity | recomputed in capture from 3D points + camera model (same equations, `:203-292`) | pure function in adapter; validated against `grid_sample` input via hook | detailed |
| **Per-sensor sampled feature vectors** and norms [L, maps, 512] | input of `ReduceConv1x1` (`:606-610`) | hook on reducer input | detailed |
| Self-attention weights per layer [8 heads, 1152, 1152] | TRACE tag `attention` (`SD/transformer.py:174-199`) | tracer; stored sparsely (top-k per row) | detailed |
| Query embeddings per layer [1152, 512] | decoder layer outputs | hook per layer, fp16 | detailed |
| Feature maps (camera s8/s16, lidar s4/s32) | encoder outputs / embedders | hook; stored downsampled (channel-norm map + PCA-3 RGB) and ROI crops around selected boxes | full |
| DN queries, noisy boxes, DN predictions | `DenoisingOutputs` (`fusion_head.py:1023-1075`) | hook in a training-mode forward without optimizer step | full (train capture) |
| Matching (per layer, Hungarian assignment and cost terms) | `FusionHeadLoss` matcher | call loss on captured outputs in capture script (no backward) | full (train capture) |

**Not applicable to this model** (master prompt items):
- **Cross-attention weights per head:** with `cross_attn_compute_weights=False` there are none (F-12). The replacement is the *sensor contribution view* (per-map sampled-vector norms and their share of the sum).
- **Two-stage query selection:** there is none. "Query initialisation quality" is analysed through the learned reference point distribution vs object density.
- **Sampling offsets for multiple points:** P=1, so there is one point per query per layer, which the microscope shows across layers instead.

## 5. Artifact bundle v1

```
artifacts/runs/<run_id>/
  manifest.json            # schema_version, run meta, frames index, tensor catalog
  frames/<seq>/<frame>.json  # small per-frame records: boxes, queries summary, matches
  tensors/<seq>/<frame>.bin  # concatenated little-endian arrays
  tensors/<seq>/<frame>.idx.json  # name -> {dtype, shape, offset, nbytes}
  images/<seq>/<frame>/<camera>.png  # optional camera images (downscaled)
```
- Tensors are raw little-endian (`f32`, `f16`, `i32`, `u8`). They can be read with stdlib `array` and in the browser with `TypedArray`s over one `fetch(...).arrayBuffer()` range. No numpy or HDF5 is required to view.
- JSON is the source for everything the UI lists or filters. Binary is only for per-query or per-pixel arrays.
- The manifest records the reference **baseline manifest hash**, config name, checkpoint path/hash, capture level and capture code version, for reproducibility.
- Formal schema: `schemas/gtdebug_artifact_v1.schema.json`, documented in `schemas/README.md`.

## 6. Analysis layer (backend)

All analyses are pure functions over bundle data (stdlib, deterministic, tested).
- **Matching:** configurable greedy center-distance matching that mirrors `SD/metrics/detection_matcher.py:242-294` (thresholds 0.5/1/2/4 m), plus BEV rotated IoU. It gives each detection TP/FP and each GT TP/FN, with nearest-GT distances and IoUs. It is cross-checked against the reference matcher on the GPU machine (validation item V5).
- **Query lineage:** the slot that produced a detection (via top-k indices), whether that slot is learned or memory, the track id, and the memory history across frames (same track id, previous slot).
- **Decoder evolution:** per-layer box, score and class for any query; displacement and score change per layer.
- **Duplicate detection:** pairs of detections with centre distance < τ and same class, and their self-attention mutual weight if captured.
- **Hypothesis rules** (FP triage, labelled as hypotheses with the evidence that triggered them):
  - *duplicate* (another TP within 1 m, same class)
  - *localisation* (nearest GT within 2-4 m)
  - *class confusion* (nearest GT within 1 m, other class)
  - *temporal carry-over* (memory slot, track active, no GT for ≥ n frames)
  - *background* (no GT within 4 m)
  - *out-of-view/border* (sample invalid in ≥ k cameras)
  - *late-layer drift* (score rose only in the last layer)
- **Track analytics:** births, deaths (explicit: misses > 4; eviction: left top-256 with misses ≤ 4, F-32), ID switches vs GT tracks, fragmentation.
- **Dataset level:** FP clusters by (class, distance bin, hypothesis), calibration curve (objectness vs precision), error heatmaps in BEV.

## 7. Frontend

**Shell:** left navigation (tabs), top bar (run, sequence, frame and an experiment B for comparison), main workspace, right inspector, bottom timeline. All selections (detection, query, track, frame) live in one **linked selection store**; every view subscribes, so selecting a detection updates the query, sampling, decoder and track panels.

**Tabs (v1)**

| Tab | Content |
|---|---|
| Overview | Run metadata, per-class TP/FP/FN, PR summary, calibration, worst frames |
| Detections | BEV canvas (zoom/pan, GT vs pred, TP/FP/FN colouring, filters by class/score/IoU/distance), camera views with projected boxes |
| FP / FN Investigation | Ranked error list; per error: evidence cards (nearest GT, IoU, decoder evolution, query origin, memory history, sensor contributions, sampling points per layer, hypothesis badges); "similar errors" and "similar TPs" lists |
| Queries | All 1152 queries: reference points in BEV, score heat, slot type, learned point coverage vs GT density; per query: layer evolution, history |
| Learned vs Tracked | Side-by-side statistics and synchronised views for slots [0,896) and [896,1152) |
| Sampling Microscope | For a query: 3D sample per layer in BEV and projected per camera, validity per camera, per-sensor contribution bars, lidar level comparison |
| Self-attention | Top attended queries for the selected query per layer/head (when captured) |
| Tracking | Timeline (tracks × frames), births/deaths/evictions, ID switches, per-track history |
| Compare | Run A vs B on the same frames: improved / regressed / appeared / disappeared detections, ID changes |
| Sessions | Saved investigations: selection, filters, notes; export as JSON/Markdown report with PNG snapshots |

**Rendering:** Canvas 2D for BEV and camera overlays (thousands of boxes at 60 fps); WebGL only where needed later (dense feature maps). Heavy arrays are fetched lazily per frame and cached.

**State preservation:** each tab keeps its view state in the store; investigations serialise the store (minus caches) to `sessions/`.

## 8. Debug sessions and reproducibility

A session JSON holds `run_id`(s), bundle manifest hashes, frame, selections, filters, view state, notes and hypothesis verdicts. Reopening a session needs only the bundle. Export produces a self-contained report folder (Markdown + PNG + the JSON).

## 9. Capture adapter: safety and equivalence

- Imports reference modules with `sys.dont_write_bytecode = True`, from a process whose cwd is the workspace. All caches/temp dirs are redirected (PROJECT_RULES mode 2).
- Hooks only **read** tensors: `.detach().to("cpu", non_blocking=True)`, fp16 for embeddings, and no autograd graph is retained (`torch.inference_mode()`).
- **Equivalence test (V1):** run the same frames with hooks off and on; predictions must be bit-identical (same device, deterministic algorithms) or within 1e-6. This runs on the GPU machine; it is written in `tests/capture/` and cannot run on this PC.
- Integrity: `integrity.py verify` before and after every capture run.

## 10. Validation plan

| ID | Check | Where |
|---|---|---|
| V1 | Predictions unchanged with capture on/off | GPU machine |
| V2 | Captured tensors' shapes match `08_tensor_reference.md` | GPU machine |
| V3 | Recomputed camera projections equal the model's `grid_sample` inputs | GPU machine |
| V4 | Overlays align: GT box corners projected with the camera model land on objects (visual + numeric) | both |
| V5 | Workbench matching equals the reference `_match_boxes` on the same data | GPU machine |
| V6 | Schema validation of every bundle; backend unit tests; frontend smoke tests | here |
| V7 | Large sequence: 1000 frames × 1152 queries indexed and browsable; memory bounded | here (synthetic) |

## 11. Upgrade path (needs owner approval: downloads)

**Superseded by [decision 0003](../decisions/0003-technology-stack.md):** the target is the best-in-class stack, not
just an upgrade when needed. That stack is:
- uv, ruff, pyright and pytest;
- FastAPI, Pydantic and numpy;
- Parquet, safetensors, DuckDB and Polars;
- Vite, React 19 and TypeScript, with three.js, deck.gl, ECharts and TanStack;
- optionally, Rerun, FiftyOne and MLflow.

The migration runs in steps T0-T4, each gated by the same contract tests. The record also sets the tool-selection
policy, a "why not X?" register and a quarterly review. The stdlib v1 below stays the reference implementation
until each step passes.

# Documentation plan: GT model (`sparse_detection_temporal_ground_truth`)

Status: plan, written after Phase 1 discovery. Every statement in the final docs must cite `path:line` in the reference project, a derivation, or an external reference. Unverified statements are labelled **(inference)**. Evidence notes live in `docs/research/discovery/`.

## Principles
1. **Code is the source of truth.** Docs describe what the GT config actually builds, not what parameter names suggest (for example, "cross-attention heads" are unused in this config).
2. **One config, many variants.** The main text covers `sparse_detection_temporal_ground_truth_loomy` (cameras TV x4 + FC1, REF_LIDAR, no radar). Variants (5v5r1l, lidar_only, camera_only, lightweight, finetune, fc1_innoviz, dle) get a delta table rather than separate docs.
3. **Shapes always concrete.** Use the GT values (B=6, Q=896, TR=256, C=512, L=4 layers, K = 4 classes (inference)) next to symbols.
4. **Findings are separate from description.** Docs describe behaviour; `11_findings.md` lists suspected bugs with evidence and verification status. Docs link to finding IDs (F-xx).
5. **Diagrams in Mermaid**, kept next to the text they explain.

## Document set (`docs/ground_truth/`)

| # | File | Content | Main sources | Depends on |
|---|---|---|---|---|
| 01 | `01_architecture_overview.md` | Purpose (offline auto-labelling / GT generation), inputs/outputs, module tree, data flow diagram, train vs inference differences, key assumptions | notes 02, 03 | - |
| 02 | `02_configuration_reference.md` | Layered config chain (release -> SDT -> GT -> overrides -> CLI), every overridden parameter: meaning, defined at, consumed at, default, effect on architecture/quality/cost, interactions; unused/duplicated/misleading flags; Mermaid dependency graph | note 01 | - |
| 03 | `03_module_reference.md` | Per component: purpose, location, class/function, I/O shapes, math, trainable params, dependencies, execution order, failure modes. Components: camera encoder, lidar encoder, radar encoder, embedders, CalibEmbedder, FusionHead, decoder layer, deformable cross-attn, PredictionHead, InferenceBoxDecoder, MemoryManager, TrackIdManager, QueryDenoising, ModalityDropout | note 02 | 01 |
| 04 | `04_query_lifecycle.md` | Learned (896) vs memory/tracked (256) vs DN (G·max_gt) vs radar (off) queries; creation, embedding, ego-motion propagation, self-attention mask, matching (Hungarian + memory bias), top-256 memory selection, track-ID assignment, positives/negatives, matched/unmatched; state diagrams | notes 02, 03 | 03 |
| 05 | `05_feature_extraction_and_sampling.md` | Feature levels and resolutions; projection order (camera embed after sampling, BEV embed before); reference point normalization; offset predictor; cylindrical projection math; BEV sampling; fixed-sum aggregation; failure modes (out-of-view leak F-10, TV deformed-cylinder mismatch F-11, single point, no refinement) | note 02 | 03 |
| 06 | `06_training_and_losses.md` | Targets, ignore regions, matching cost, focal/L1/SmoothL1 losses with equations, deep supervision, DN loss, uncertainty weighting, temporal training loop, optimizer/schedule/precision, gradient flow diagram (incl. no BPTT) | note 03 | 03, 04 |
| 07 | `07_inference_and_tracking.md` | Inference path, top-k decoding, TrackIdManager birth/keep/death thresholds, disappearance/reappearance, duplicate/FP/FN behaviour, ONNX state feedback, evaluation-time sequence handling | notes 02, 04 | 04 |
| 08 | `08_tensor_reference.md` | Tables of every key tensor at every stage: shape, dtype, coordinate frame, normalization, meaning | notes 02, 03 | 03-07 |
| 09 | `09_code_navigation.md` | Concept -> file/class/function/config key; "how do I..." recipes (run train/eval, add a capture point, change queries) | all | all |
| 10 | `10_glossary.md` | Terms: DN, memory token, TR, hybrid attention, jumbo Hungarian, evil, Loomy, DYO, CCT, ref view, etc. | all | all |
| 11 | `11_findings.md` | F-xx register: claim, evidence (`path:line`), status (confirmed / plausible / to test), impact, proposed experiment | notes 01-04 | - |
| 12 | `12_evaluation_and_visualization_infra.md` | evil evaluation, metrics, tracking eval, existing visualizers/callbacks, what the debugger can reuse | note 04 | - |

Later phases (separate directories):
- `docs/research/ROADMAP.md`: Phase 3 ranked P0-P4 roadmap.
- `docs/architecture/DEBUGGER_DESIGN.md`: Phase 4 debugger design.

## Order of writing
1. `11_findings.md` (captures evidence before details fade)
2. `01` -> `02` -> `03` -> `05` -> `04` -> `06` -> `07` -> `08`
3. `12` (needs the eval/viz discovery note)
4. `09`, `10` last (index over the rest)

## Verification standard
- Each F-xx marked **confirmed** has been re-read by hand at the cited lines (not only reported by a discovery agent).
- Shapes marked (inference) are verified later in mode 2 (subprocess run with capture) and the doc updated.
- Integrity check after each doc milestone.

## Open questions to resolve while writing
- Exact class names of `boxes_generic_extended_vru_veh_only_5class` (label-set file not in repo).
- Camera image resolutions per view (TV, FC1).
- Whether a local checkpoint and local Loomy sample exist for mode-2 execution.
- Hungarian kernel output index semantics after transpose (`hungarian_matcher.py:221,248-252`).

# Documentation plan: online 1v5r model (`sparse_detection_temporal_1v5r`)

**Starting point (owner-confirmed):** `xtorch_usecases/src/xtorch_usecases/multimodal/configs/model/sparse_detection_temporal_1v5r/model.py`. Builders `get_run_config_loomy` (`:244`) and `get_run_config_loomy_trifocal` (`:266`), with helpers `_apply_1v5r_modifications` (`:175`), `_apply_1v5r_common_training_config` (`:315`), `_apply_1v5r_convert_config` (`:328`), `_build_1v5r_inputs_config` (`:341`), `_apply_1v5r_sparse_detection_config` (`:366`) and `_remove_topview_input_streams` (`:406`).

**What it is:** the online camera-radar model: 1 FC1 front camera (mono or trifocal) + 5 radars, QNN-quantised, latency-bound. It shares the sparse-detection head (`SD/`) with the DYO ground-truth model.

This set mirrors `../ground_truth/` so the two models can be compared document by document.

## Document set (`docs/online_1v5r/`)
| # | File | Content |
|---|---|---|
| 01 | `01_architecture_overview.md` | Purpose (online, deployed), inputs/outputs, module tree, data-flow diagram, train vs inference vs QNN, key assumptions, **side-by-side with GT** |
| 02 | `02_configuration_reference.md` | Full config chain from the start file (base `sparse_detection_temporal` → 1v5r modifications → trifocal → overrides → CLI), every meaningful parameter (defined, consumed, value, effects), problematic parameters, mono vs trifocal and the other registered 1v5r variants, a Mermaid dependency diagram |
| 03 | `03_module_reference.md` | Every component as built for 1v5r: FC1 camera encoder (mono/trifocal), radar voxeliser + DeepRadarNet + FPN, radar BEV embedder (64) and expander, radar auxiliary heatmap head, radar queries, camera focal head, fusion head and decoder at C=256, prediction heads with subclasses, decoder, memory, tracking |
| 04 | `04_query_lifecycle.md` | Radar queries [0,32) + learned [32,288) + memory [288,480): creation (radar heatmap top-k), embedding, propagation, masks, matching, memory selection (192), decode-vs-memory mismatch, track IDs |
| 05 | `05_feature_extraction_and_sampling.md` | FC1 camera features (strides, trifocal crops), radar BEV (resolution, crop level, half-res), projections, sampling, aggregation, FoV (±55.8°) and sensor-coverage effects, failure modes |
| 06 | `06_training_and_losses.md` | Targets (incl. FoV/coverage filtering, radar-dropout GT handling), matching, losses (fusion, radar head, camera focal head, subclasses), DN, weighting (task weight 42 in release), modality dropout (radar only), schedule, datasets |
| 07 | `07_inference_and_tracking.md` | Online inference, state handling, decoding (top-K, caps), track lifecycle, latency-relevant behaviour |
| 08 | `08_tensor_reference.md` | Tensor tables at every stage for 1v5r (shapes, dtypes, frames, quantisation-relevant ranges) |
| 09 | `09_code_navigation.md` | Concept → file/class/config key for 1v5r; how-to recipes (train, eval torch/ONNX/QNN, change radar setup) |
| 10 | `10_glossary.md` | 1v5r-specific terms (MRR/CRR/SRR, trifocal, FC1, QNN, quantisation overrides, …) plus links to the GT glossary |
| 11 | `11_findings.md` | **Pointer only:** findings live in the single register `../ground_truth/11_findings.md`; this file lists the F-ids relevant to 1v5r and any new candidates (`1V-C<k>`) awaiting central merge |
| 12 | `12_export_quantisation_and_evaluation.md` | ONNX/QNN export and conversion, quantisation overrides (16-bit, calibration), on-device constraints, evaluation configs and metrics, sensor-coverage filtering (torch vs QNN), how numbers compare to GT |

## Conventions
- **Aliases:** `MM/`, `SD/`, `TC/` as in `../ground_truth/09_code_navigation.md`, plus `V5/` = `MM/configs/model/sparse_detection_temporal_1v5r/` and `RT5/` = `MM/configs/model/release_temporal_1v5r/`.
- **Citations:** every technical statement cites `path:line`. Mark inferences "(inference)". Use concrete 1v5r values from the code.
- **Reuse:** link to `../design_study/1v5r/README.md` (DC-R-xx) for design reasoning and to `../ground_truth/*` for shared-head behaviour; do not copy, describe the 1v5r specifics.
- **New issues:** candidates go in each file's "Candidate findings" section as `1V-C<k>`. **Do not edit** `../ground_truth/11_findings.md`.
- **Scope:** `project/tmp/` is not a source of truth.

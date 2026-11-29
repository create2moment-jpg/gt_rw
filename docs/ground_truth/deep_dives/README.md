# GT deep dives

The docs in `../01-12` describe the GT model. These deep dives go one level further: every function, every number, every transformation of the data, written so an engineer can predict the model's behaviour **without running it** and can recognise each failure mechanism in the workbench.

| # | File | Content |
|---|---|---|
| DD-01 | `DD-01_data_pipeline.md` | Loomy dataset → recording/stream/sample → loaders (camera, lidar, radar, odometry, labels) → transforms/augmentations → collation → batch → conversion to model inputs and targets. Exact fields, dtypes, units, frames, padding, NaN conventions (F-58), caps (points, boxes) |
| DD-02 | `DD-02_one_frame_worked_example.md` | One GT frame traced end to end with concrete numbers: input sizes, encoder outputs, embedder outputs, queries and memory, each decoder layer (attention, sampling, FFN), heads, decoding, memory update, track update. Every tensor with shape, dtype, value range and frame |
| DD-03 | `DD-03_code_walkthrough.md` | Function-by-function walkthrough of `SD/` (and the xtorch pieces it calls): call graph, responsibilities, inputs/outputs, invariants, assertions, side effects, dead code |
| DD-04 | `DD-04_math_appendix.md` | Every equation with derivation and numeric sanity check: projections, normalisations, positional encodings, attention, sampling, box parameterisation and decoding, matching costs, losses, DN noise and probabilities, UW weighting, schedules |
| DD-05 | `DD-05_compute_memory_budget.md` | Parameters, MACs, activation memory and training memory per module (encoders, embedders, decoder layers, heads, matcher, DN), for GT and its variants; what dominates and what is wasted |
| DD-06 | `DD-06_temporal_dynamics.md` | Behaviour over a sequence: first frames, memory fill, track birth/keep/miss/death/eviction, ego-motion propagation errors, sequence resets, training (1 frame/step) vs inference behaviour, ONNX state round-trip |
| DD-07 | `DD-07_evaluation_pipeline.md` | Evaluation in depth: callbacks order, savers, evil offline/online GT configs line by line, matchers, metric definitions with formulas, subsets (manual labels), what each reported number means and where it can mislead |
| DD-08 | `DD-08_failure_mode_catalogue.md` | Every known failure mechanism (from findings, design study and sensors): mechanism → expected symptom (FP/FN/localisation/ID) → workbench signature (tab, card, tensor) → confirming experiment → fix options |

## Conventions
- **Aliases:** `MM/`, `SD/`, `GT/`, `TC/`, as in `../09_code_navigation.md`.
- **Citations:** every technical statement cites `path:line` in the reference. Mark inferences "(inference)".
- **Concrete values:** use GT values (B=6 train / 1 eval, Q=896, TR=256, C=512, L=4, 5 cameras, 2 lidar levels, K=4 (inference)).
- **No duplication:** link to `../01-12`, the design study (DC-xx) and findings (F-xx) instead of repeating them; add depth.
- **New issues:** list them in a "Candidate findings" section at the end of the file with IDs `DD<n>-C<k>` (e.g. `DD03-C2`). Do **not** edit `../11_findings.md`; candidates are merged centrally.
- **Scope:** `project/tmp/` is not a source of truth.

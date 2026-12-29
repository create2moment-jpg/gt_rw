# GT model: lidar + cameras (offline)

Applies to: `sparse_detection_temporal_ground_truth`. No latency limit; must still export to ONNX (`GT/`, the model file), no QNN. Status: **planned, nothing measured**. Aliases, rules and open questions: `../../README.md`. Origin: `../../brainstorms/2026-12-28_model_debugging_heads.md`, `../../brainstorms/2026-12-28_literature_verdict.md`.
Every effect is a hypothesis until a row of the table says "measured".

## Overview
Order = order of work. "Now" = designed and built with an off switch; trained only when its check passes.

| ID | Plan | Training needed | Cost | Status | Result |
|---|---|---|---|---|---|
| [G-1](G-1_runtime_checks.md) | Six runtime facts (lidar NaN, camera start weights, frame rates, point time, ONNX need, tracker stages) | no | minutes | first: card C1 and its addition | |
| [G-2](G-2_manual_labels_score.md) | The whole chain on manual labels: raw model, after tracker, final label | no | S | needs a checkpoint, T5 and fact 6 of G-1 | |
| [G-3](G-3_offline_tracking.md) | Behind the tracker: one size per track, smoothing, checked gap filling | no | S-M | **now** (lever 1): build the package; use after G-2 | |
| [G-9](G-9_label_confidence.md) | Label confidence per box and track from a small model | no (small fit) | S | **now** (lever 2): build the core; use after SS-3 and T5 | |
| [G-6](G-6_repairs_and_ema.md) | Repairs + EMA | yes, one | M | after G-1, G-2 (training T-D) | |
| [G-7](G-7_reference_refinement.md) | Reference refinement (code of R-4); lidar heatmap queries as a second arm | yes | M each | arm 1 only after a gain on 1v5r or its gate; arm 2 waits for G-2 | |
| [G-5](G-5_lidar_sweeps.md) | 3 to 5 lidar sweeps, past and future | yes | M-L | waits for G-1 (facts 4, 5) and G-2 | |
| [G-4](G-4_views_and_checkpoints.md) | Ensemble of epoch checkpoints (test-time flips removed) | no | S | waits for G-2 | |
| [G-8](G-8_lidar_time_of_moving_objects.md) | Lidar time of moving objects: fact first | check no, fix yes | S / M | **replaced by [FP-10](../../gt_full_power/prompts/FP-10_point_time.md)**: point time can be recovered from the stored points | |
| [G-10](G-10_learned_track_refiner.md) | Learned track refiner from points and boxes | yes, small | M | waits for G-3 and the count of manual tracks | |

**Not now:** augmentation (own plan only after the owner says why the existing transform is off, and a train / validation gap is shown), rare-class sampling, foundation camera backbone, height-aware lidar backbone, identity-aware assignment, separate models for parked and moving objects.

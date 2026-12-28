# GT model: lidar + cameras (offline)

Applies to: `sparse_detection_temporal_ground_truth`. No latency limit, no export. Status: **planned, nothing measured**. Aliases, rules and open questions: `../../README.md`. Origin: `../../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

## Overview
| ID | Plan | Training needed | Cost | Status | Result |
|---|---|---|---|---|---|
| [G-1](G-1_runtime_checks.md) | Two runtime checks (lidar NaN times, camera start weights) | no | minutes | first: card C1 | |
| [G-2](G-2_manual_labels_score.md) | Score on manual labels, ignore regions honoured | no | S | needs a checkpoint and T5 | |
| [G-3](G-3_offline_tracking.md) | Offline tracking, both directions, smoothing | no | S-M | after G-2 | |
| [G-4](G-4_views_and_checkpoints.md) | Several views, several checkpoints | no | S | after G-2 | |
| [G-5](G-5_lidar_sweeps.md) | Several lidar sweeps, past and future | yes | M-L | after G-1 | |
| [G-6](G-6_repairs_and_ema.md) | Repairs + EMA | yes, one | M | after G-1, G-2 | |
| [G-7](G-7_reference_refinement.md) | Reference refinement (same change as R-4), lidar heatmap queries | yes | M | after G-1 to G-6 | |

**Not now:** foundation camera backbone (L, and F-94 must be settled first), height-aware lidar backbone, identity-aware assignment.

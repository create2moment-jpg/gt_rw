# 1v5r: camera + 5 radars (release model)

Applies to: `sparse_detection_temporal_1v5r` (S1, detection only) and `release_temporal_1v5r` (R1, detection + occupancy). Name the config in every result. Status: **planned, nothing measured**. Aliases, rules and open questions: `../../README.md`. Origin: `../../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

## Overview
| ID | Plan | Training needed | Cost | Status | Result |
|---|---|---|---|---|---|
| [R-1](R-1_score_gap.md) | Split the score gap by rule | no | S | first: card C3, C6 | |
| [R-2](R-2_labels_sensors_cannot_see.md) | Labels the sensors cannot see: ignore, report apart | measure no, fix yes | S / M | measure first | |
| [R-3](R-3_radar_dropout_path.md) | Repair the radar dropout path | yes, one | M | after card C5 | |
| [R-4](R-4_reference_refinement.md) | Refine the reference point per layer; radar query content | yes | M each | needs the error budget | |
| [R-5](R-5_weight_averaging.md) | Weight averaging (EMA) | inside another training | M | ride along with R-3 | |
| [R-6](R-6_duplicates_wrong_class.md) | Duplicates and wrong class after the model | no | S | needs the error budget | |
| [R-7](R-7_dense_labels_from_gt.md) | Dense labels from the GT model | yes | L | after the GT gate | |

Ranking rule: certainty of the mechanism first, then cost. R-1 and R-2 (measuring) need no retraining and decide the order of the rest.

**Deliberately not in the list:** OPP-08 and F-61 (the brainstorm of 2026-12-28), radar quality features W47-R (evidence is two recordings, points only, and card R0
"does the vehicle interface deliver the fields" is an unanswered hard gate), FC1 stride 16 (latency budget unknown), multi-point sampling (after R-4),
multi-rate training (not an F1 lever on a 2 Hz ruler; it is a field-safety lever and belongs to the AEB thread W37).

Ideas ranked down: [demoted.md](demoted.md)

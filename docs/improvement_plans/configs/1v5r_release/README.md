# 1v5r: camera + 5 radars (release model)

Applies to: `sparse_detection_temporal_1v5r` (S1, detection only) and `release_temporal_1v5r` (R1, detection + occupancy). Name the config in every result. Status: **planned, nothing measured**. Aliases, rules and open questions: `../../README.md`. Origin: `../../brainstorms/2026-12-28_model_debugging_heads.md`, `../../brainstorms/2026-12-28_literature_verdict.md`.
Every effect is a hypothesis until a row of the table says "measured".

## Overview
Order = order of work. "Now" = designed and built with an off switch; trained only when its check passes.

| ID | Plan | Training needed | Cost | Status | Result |
|---|---|---|---|---|---|
| [R-1](R-1_score_gap.md) | Split the score gap by rule; error table | no | S | first: cards C3, C4, C6 | |
| [R-5](R-5_weight_averaging.md) | EMA weights saved beside the raw ones, in every training | no own training | S | **now** (infrastructure): build the callback; first use in the baseline repeat T-A | |
| [R-4](R-4_reference_refinement.md) | Reference refinement per decoder layer (same code as G-7) | yes, one | M | **now** (lever 1): build with switch; train only if C8 and C9 pass | |
| [R-8](R-8_quality_head_in_score.md) | Quality head into the score | head-only fine-tune | S-M | **now** (lever 2): wire with switch; fine-tune only if C10 is material | |
| [R-9](R-9_radar_query_content.md) | Radar-query content: fix the axis order, content as own arm later | fix no, arm yes | S / M | fix after card C7; arm waits for the error table | |
| [R-2](R-2_labels_sensors_cannot_see.md) | Labels the sensors cannot see: ignore, report apart | measure no, fix yes | S / M | measure in C4; fix waits for the error table | |
| [R-3](R-3_radar_dropout_path.md) | Repair the radar dropout path | yes, one | M | after card C5; waits for the error table | |
| [R-10](R-10_frame_rate_sensitivity.md) | Frame-rate sensitivity: one check, then frame skipping | check no | S / M | waits for owner question 1 (full-rate labelled data) | |
| [R-6](R-6_duplicates_wrong_class.md) | Duplicates and wrong class after the model (measurement, what-if) | no | S | waits for the error table | |
| [R-11](R-11_ring_denoising.md) | Denoising negatives in a ring outside the object, range-scaled | yes | M | waits for the error table; after the repairs of R-3 | |
| [R-12](R-12_camera_proposal_queries.md) | Camera proposals as queries, placed by radar | yes | M-L | waits for the error table | |
| [R-13](R-13_doppler_direction.md) | Doppler with its line of sight | yes, interface change | M + device | waits for the error table and gate R0 | |
| [R-7](R-7_dense_labels_from_gt.md) | Dense labels from the GT model | yes | L | after the teacher gate (G-2, G-9) | |

Ranking rule: certainty of the mechanism first, then cost. R-1 and R-2 (measuring) need no retraining and decide the order of the rest.

**Deliberately not in the list:** OPP-08 and F-61 (the brainstorm of 2026-12-28), radar quality features W47-R (evidence is two recordings, points only, and card R0
"does the vehicle interface deliver the fields" is an unanswered hard gate), FC1 stride 16 (latency budget unknown), multi-point sampling (after R-4).
The frame rate cannot be seen in a 2 Hz score but can matter in the vehicle: R-10.

Ideas ranked down: [demoted.md](demoted.md)

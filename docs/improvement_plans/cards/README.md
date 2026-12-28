# Task cards for the assistant on the target machine

Applies to: Copilot. Status: **C1 to C10 open**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

| Card | Decides | Status | Result (link, version, date) |
|---|---|---|---|
| [C1](C1_gt_runtime_checks.md) | G-1 | open | |
| [C2](C2_saturation_and_cap_counts.md) | F-61, box limits | open | |
| [C3](C3_the_same_predictions_under_the_existing_rules.md) | R-1 | open, after the night | |
| [C4](C4_error_budget_tables.md) | error budget | open, after the night | |
| [C5](C5_radar_off_evaluation.md) | R-3 | open, after the night | |
| [C6](C6_project_evaluation_with_and_without_the_ignore_filter.md) | R-1, ignore regions | open | |
| [C7](C7_radar_pooling_axis_order.md) | R-9 | open, can be done today | |
| [C8](C8_score_with_layers_dropped.md) | R-4, G-7 | open, after the night | |
| [C9](C9_centre_error_by_track_age.md) | R-4, R-10 | open, after the night | |
| [C10](C10_bounded_oracle_quality_score.md) | R-8 | open, after the night | |

## Rules
Common rules for every card: read `AGENTS.md` and `worklog/HANDOVER_TARGET.md` first. The reference project is read-only. Do not change `matching/`,
`store/link.py`, `gc`, `pick_version`, `same_checkpoint`, `accepted_failures`, any test assertion or time limit. No recording names, places or vehicle
numbers in any output. Report numbers with the interval by sequence; write no conclusion. Escalate (stop and send the last 40 log lines) when a check
fails twice, when two numbers that should agree do not, or when a step needs an edit in the reference.

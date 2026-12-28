# Sensor state: gaps to close

Applies to: `modules/sensor_state`, night, GUI. Status: **first gap in work**. Aliases, rules and open questions: `../README.md`. Origin: `../brainstorms/2026-12-28_model_debugging_heads.md`.
Every effect is a hypothesis until a row of the table says "measured".

Full audit with code references: `../../feature_development/sensor_state_evaluation_platform/status/2026-12-28_AUDIT.md`.

| # | Gap | Why it matters | Who | Size | Status |
|---|---|---|---|---|---|
| SS-1 | Range of the config not applied | far labels count as missed | Claude | S-M | done (v5.346), with the model grid: the project drops labels more than 48 m to the side |
| SS-2 | "Why missed" uses camera and radar only | wrong for lidar + camera models: many lidar points can still read "too little input" | Claude | M | open |
| SS-3 | Predicted boxes have no sensor points, nearest label, visibility | "real object without a label" and "nothing there" cannot be told apart | Claude designs, Copilot builds | M-L | designed: [designs/SS-3](designs/SS-3_facts_for_predicted_boxes.md); build only if "false box, nothing near" is on top of the error table |
| SS-4 | Error budget table | ranks the levers (`error_budget.md`) | Claude | M | designed: [designs/SS-4](designs/SS-4_error_budget_table.md); command `budget` and `export/budget.csv` done (v5.349); AP and GUI open |
| SS-5 | Models in separate results folders cannot be compared | radar against lidar | Claude + review | M-L | after SS-1 to SS-3 |
| SS-6 | Official scores beside ours | trust | Copilot | M | open |
| SS-7 | Size in pixels, distance to neighbours, radar quality | better weak spots | Copilot, reader change reviewed | M | after the first real result |
| SS-8 | How reliable is the score; best limit per class on held-out recordings | calibration | Copilot, statistics reviewed | S-M | after the first real result |
| SS-9 | Track quality over time (lost, swapped, flicker) | temporal weaknesses | Claude designs, Copilot builds | M | after the first real result |
| SS-10 | Ignore regions are not honoured in the matching | false boxes and AP can differ from the project's, only when its config has the filter on | Claude designs, Copilot builds | S-M | designed: [designs/SS-10](designs/SS-10_ignore_aware_matching.md); build only if the night's config has `detection_kpis.filter_predictions_in_ignore_regions` on |

**Dropped or parked:** web service with login, Databricks, writing into Loomy, full takeover of `evidence/`, camera blur and exposure, one framework for all heads now.

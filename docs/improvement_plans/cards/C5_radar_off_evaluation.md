# C5 Radar-off evaluation (card R4 of W47-R, first half)

Rules for every card and status: [README.md](README.md).

- Goal: how much of the result the radar carries, per sector.
- Steps: second night into a **new results folder** with one extra override:
  `task_configs.sparse_detection.head_config.fusion_head_params.modality_dropout_params.drop_radar_in_inference=true`. Rehearse first. Then C3 for
  this run.
- Acceptance: both folders use the same scene facts version; the report names the override.
- Escalate: if the model fails to build with the override (the dropped-radar path changes the query count), stop; do not patch the reference.

## Result

# C6 Project evaluation with and without the ignore filter

Rules for every card and status: [README.md](README.md).

- Goal: the size of the ignore-region artefact in the project's own mAP.
- Steps: two runs of the project's evaluation of the same checkpoint on the same 340 sequences, the second with
  `task_configs.sparse_detection.metric_configs.detection_kpis.filter_predictions_in_ignore_regions=true`; copy the per-class AP and the mAP of both.
- Acceptance: the first run reproduces the known number of this checkpoint (or T2's number).
- Must not: change the default in any config. Escalate if the override path does not exist in the composed config (print it first).

## Result

# C1 GT runtime checks (F-58, F-94, frame spacing)

Rules for every card and status: [README.md](README.md).

- Goal: three facts, each a yes / no with the evidence.
- Files: `adapters/capture/gtdebug_capture/` (existing `check_lidar_nan`); read-only use of the reference configs.
- Steps: (1) run `python -m gtdebug_capture.check_lidar_nan --frames 5` in the model environment on the GT data; (2) compose the GT training config
  as a real job would and print `weight_init_fc1_experiment_or_path` and `weight_init_tv_experiment_or_path`, and whether
  `AZUREML_DATAREFERENCE_ingest_init` is set in the job environment (ask the owner for one real job's environment if it cannot be read);
  (3) histogram of `relative_ego_pose_timestamps_s` over 200 batches for the GT and for the 1v5r evaluation data.
- Acceptance: a table with three rows (check, result, evidence line) appended to `worklog/HANDOVER_TARGET.md` Log.
- Must not: fix anything. Escalate if the lidar check reports dropped points.

## Result

## Addition of 2026-12-28: facts 4 to 6 of G-1
- Steps added: (4) in the raw lidar data of the GT data set, list the per-point fields and say whether a per-point time exists before the loader (`LIDAR_FEATURES_TO_LOAD` in `xtorch_common/src/xtorch_common/datasets/alliance/definitions.py` loads `intensity`, `delta_t`; report min, max and the number of distinct `delta_t` values in one sweep); (5) ask the owner or read the label-production job: is the GT model run from the ONNX file; (6) ask the owner or read the label-production configuration: is the backward tracking pass on for the current label version, and which stages follow the model.
- Acceptance: three more rows in the same table. Must not: fix anything.

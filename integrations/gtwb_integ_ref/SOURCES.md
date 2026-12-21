# Reference sources named in the product's comments

The product (backend, frontend, docs of the workbench) words these neutrally ("the reference loader", ...) and points
here for the exact file. Paths are relative to the reference repository; line numbers are those cited in the comments.

| Id | Cited in | Where the reference defines it |
| -- | -------- | ------------------------------ |
| S1 | `aeb/corridor.py` (fixed corridor, F-161) | `evil/src/evil/components/datasets/loaders/numpyLoader.py:80-111` |
| S2 | `aeb/predict.py` (collision scorer, `HM` = planner package) | `xtorch_usecases/src/xtorch_usecases/multimodal/tasks/hydra_mdp_planner` (`HM`); `MM` = `xtorch_usecases/src/xtorch_usecases/multimodal` |
| S3 | `geometry.py`, `frontend/js/core/geometry.js` (deformed cylinder) | `xtorch/src/xtorch/camera_models/deformed_cylinder.py` (`get_deformed_cylinder_projection`, `_get_spherical_projection`, `_squeeze_factor`; lines 87-181, 184-279) |
| S4 | `namespaces/det3d.py` (manual labels without velocity) | `bev_box3d_loader.py:431-443` (the reference box loader) |
| S5 | `radar_attrs/job.py` (radar fields the model loads) | `xtorch_common/datasets/alliance/definitions.py:62-68` |
| S6 | `training_logs/parser.py` (CSV logger, metric names) | `xtorch/src/xtorch/training/runner.py:462-464`, `metric_handling.py:22-49` |
| S7 | `frontend/js/core/referenceMetrics.js` (detection metric) | `xtorch_usecases/.../sparse_detection/metrics/detection_metric.py` |
| S8 | `adapters/live/gtdebug_live/ego.py` (relative ego convention) | `xtorch/data/definitions/bev.py` (`RelativeEgoMotionData`) |

Finding F-58 (docs/ground_truth/11_findings.md): the reference GT loader sets lidar `delta_t` to NaN.

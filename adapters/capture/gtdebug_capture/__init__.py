"""gtdebug capture adapter: writes schema-1.1 debug bundles next to a Loomy sparse-detection model (GT or any other config, decision 0002).

Pure-stdlib modules (importable anywhere): ``safety``, ``bundle_writer``, ``geometry``, ``convert``, ``profiles`` (and the pure helpers of ``sensor_export``, the ``--no-model`` schema-1.2 sensor export).
GPU-machine modules (import torch lazily, inside functions): ``hooks``, ``run_capture``, ``equivalence``.
Schema-1.3 explain capture: ``explain`` (pure bookkeeping, stdlib-tested; torch glue imported lazily) and
``explain.report`` (bundle checks without torch).
Schema-1.4 (off by default): ``recorder`` (flight recorder: triggers, ring buffer, windows), ``patches`` (feature
patches at the sampling points; ``patches.torch_glue`` lazy torch), ``egomotion`` (ego motion from the batch
EgoMotionData), ``points`` and ``schema14`` (bundle checks), all stdlib except the glue.
Camera images + calibration from the batch (``cameras``; stdlib list path, torch / torchvision lazily).
"""

CAPTURE_CODE_VERSION = "gtdebug_capture 0.7.0"  # 0.7: reference lidar opt-in for sensor exports (--with-lidar), surround cameras; 0.6: scene source (decision 0005), radar debug fields; 0.5: camera images + calibration (cameras)
SCHEMA_VERSION = "1.1.0"

# Default model setup of the workbench: the online 1v5r trifocal config (1 camera + 5 radars, no lidar).
# The lidar / ground-truth (DYO GT) config stays fully supported: pass it explicitly (GT_CONFIG).
DEFAULT_CONFIG = "sparse_detection_temporal_1v5r_loomy_trifocal"
MONO_1V5R_CONFIG = "sparse_detection_temporal_1v5r_loomy"
GT_CONFIG = "sparse_detection_temporal_ground_truth_loomy"

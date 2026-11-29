"""gtdebug capture adapter: writes schema-1.1 debug bundles next to a Loomy sparse-detection model (GT or any other config, decision 0002).

Pure-stdlib modules (importable anywhere): ``safety``, ``bundle_writer``, ``geometry``, ``convert``, ``profiles`` (and the pure helpers of ``sensor_export``, the ``--no-model`` schema-1.2 sensor export).
GPU-machine modules (import torch lazily, inside functions): ``hooks``, ``run_capture``, ``equivalence``.
Schema-1.3 explain capture: ``explain`` (pure bookkeeping, stdlib-tested; torch glue imported lazily) and
``explain.report`` (bundle checks without torch).
"""

CAPTURE_CODE_VERSION = "gtdebug_capture 0.3.0"
SCHEMA_VERSION = "1.1.0"

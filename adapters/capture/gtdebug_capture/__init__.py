"""gtdebug capture adapter: writes schema-v1 debug bundles next to the reference GT model.

Pure-stdlib modules (importable anywhere): ``safety``, ``bundle_writer``, ``geometry``, ``convert``.
GPU-machine modules (import torch lazily, inside functions): ``hooks``, ``run_capture``, ``equivalence``.
"""

CAPTURE_CODE_VERSION = "gtdebug_capture 0.1.0"
SCHEMA_VERSION = "1.0.0"

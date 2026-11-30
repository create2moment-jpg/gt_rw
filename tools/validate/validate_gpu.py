"""One command for everything in the GT Research Workspace that needs the real model / GPU / Linux.

    tools/validate/run_validation.sh --checkpoint /ckpt/gt.ckpt --data-root <loomy data> [--quick] [--bundle-report]
    python tools/validate/validate_gpu.py --dry-run          # any machine, no torch needed
    python tools/validate/validate_gpu.py --list             # stages, checks, A6000 estimates

Runbook: docs/runbooks/GPU_VALIDATION.md. Stdlib only; the model-side work runs in child processes with the model
environment's python (``--python``) and the reference ``*/src`` dirs + adapters on PYTHONPATH.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gpuval.cli import main  # noqa: E402  # pyrefly: ignore[missing-import]

if __name__ == "__main__":
    sys.exit(main())

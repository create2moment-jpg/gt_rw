"""Start the workbench backend in isolated mode.

    py -3.13 -I -B backend\\run_backend.py [--port 8765] [--host 127.0.0.1]
        [--runs-dir artifacts/runs] [--sessions-dir sessions] [--frontend-dir frontend] [--verbose]

`-I` ignores PYTHONPATH and the cwd, so this script puts its own directory (backend/) on
sys.path before importing gtdebug_backend.
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gtdebug_backend.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

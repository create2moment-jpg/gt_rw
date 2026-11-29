"""Entry point: py -3.13 -I -B adapters\\loomy_direct\\run_export.py --split tiny_test  (from the workspace root)."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gtdebug_loomy_direct.export import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

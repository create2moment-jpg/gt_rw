"""Entry point: py -3.13 -I -B adapters/loomy_direct/run_checks.py <run_dir> [max_frames_per_seq]."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gtdebug_loomy_direct.checks import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

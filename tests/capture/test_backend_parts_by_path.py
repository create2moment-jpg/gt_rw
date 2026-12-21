"""The capture and the model server load parts of the backend by file path, without the backend package on the path (their
environment need not have it). A relative import that leaves such a part breaks them, and no backend test notices."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
PARTS = {
    "aeb": "from gtdebug_capture.recorder import aeb_core; aeb_core.load()",
    "hardware": "from gtdebug_live import hwprofile; hwprofile.plan()",
    "stages": "from gtdebug_live import timing; timing.load_stages()",
    "point_filter": "from gtdebug_capture import radar_point_filter as r; r._pf()",
}


@pytest.mark.parametrize("part", sorted(PARTS))
def test_a_backend_part_loads_without_the_backend_package(part, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "GTDEBUG_AEB_DIR")}
    env["PYTHONPATH"] = os.pathsep.join(str(WS / "adapters" / x) for x in ("capture", "live"))
    r = subprocess.run([sys.executable, "-B", "-c", PARTS[part]], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=60, check=False)
    assert r.returncode == 0, r.stderr

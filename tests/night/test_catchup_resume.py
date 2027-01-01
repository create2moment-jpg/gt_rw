"""A night that is stopped between two catch-up parts and started again: the recordings still open are evaluated, not taken for done."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_overnight import SAMPLE, drive, state  # pyrefly: ignore[missing-import]

pytestmark = pytest.mark.skipif(not (SAMPLE / "train").is_dir(), reason="the small Loomy sample is not here")


def test_open_recordings_get_a_new_part_after_a_stop(tmp_path):
    lossy = {"NIGHT_BATCH": "2", "NIGHT_CHUNK": "2", "FAKE_TAIL": "0"}
    r = drive(tmp_path, **lossy)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    assert r.returncode == 0, "every recording was caught up, nothing is left to warn about: " + r.stdout
    st = state(tmp_path)
    model, recs = next(iter(st["recs"].items()))
    assert [k for k in st["chunks"] if "_catch" in k] == [f"{model}_catch000"]
    # as after a stop: the first catch-up part is done, the other recording still waits for its own
    waiting = next(h for h, v in recs.items() if v["status"] == "complete")
    recs[waiting].update(status="pending_catchup", missing=2)
    (Path(str(tmp_path / "store with space") + ".night") / "state.json").write_text(json.dumps(st), encoding="utf-8")

    r = drive(tmp_path, **lossy)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    st = state(tmp_path)
    assert st["recs"][model][waiting] == {"status": "caught_up", "missing": 0, "chunk": f"{model}_catch001"}
    assert st["chunks"][f"{model}_catch000"]["status"] == "done"

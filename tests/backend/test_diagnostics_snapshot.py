"""P1.3 snapshot: the real-data diagnostics of the synthetic runs (sensors, GT-less sensors, a broken run) must
not change when the sensor checks move between packages. Golden file: tests/backend/golden/diagnostics_real_data.json
(timings dropped). Regenerate on purpose with ``GTWB_UPDATE_GOLDEN=1``."""
from __future__ import annotations

import json
import os
import unittest

from gtdebug_backend.diagnostics import checks as K
from gtdebug_backend.server import App
from helpers import WS, tmpdir
from test_diagnostics import runs_dir

GOLDEN = os.path.join(WS, "tests", "backend", "golden", "diagnostics_real_data.json")


def snapshot() -> list[dict]:
    app = App(runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
    _rows, runs = K.run_checks(app)
    out = []
    for c in K.Diagnostics(app).real_data(runs):
        d = {k: v for k, v in c.items() if k != "ms"}
        out.append(json.loads(json.dumps(d, sort_keys=True)))
    return out


class RealDataSnapshot(unittest.TestCase):
    def test_real_data_unchanged(self):
        got = snapshot()
        if os.environ.get("GTWB_UPDATE_GOLDEN") == "1":
            os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
            with open(GOLDEN, "w", encoding="utf-8", newline="\n") as f:
                json.dump(got, f, indent=1, sort_keys=True)
                f.write("\n")
        with open(GOLDEN, encoding="utf-8") as f:
            want = json.load(f)
        self.assertEqual([c["id"] for c in got], [c["id"] for c in want], "same checks in the same order")
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()

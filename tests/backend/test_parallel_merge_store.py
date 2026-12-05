"""A merged parallel capture is a valid run for the workbench (owner report 2026-12-05: a merged sensor export was
written but rejected as "not in the workbench's runs folder": its model.notes broke the schema)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import unittest
from pathlib import Path

from gtdebug_backend.store import Store
from helpers import synth_runs, tmpdir

CAPTURE = str(Path(__file__).resolve().parents[2] / "adapters" / "capture")


def merge_parts(*a, **k):
    """parallel_plan.merge_parts (the capture package is not on the backend path)."""
    if CAPTURE not in sys.path:
        sys.path.insert(0, CAPTURE)
    from gtdebug_capture.parallel_plan import merge_parts as mp

    return mp(*a, **k)


class MergedRunLoads(unittest.TestCase):
    def test_merged_parts_load_without_schema_errors(self):
        src = Path(synth_runs()["a"])
        root = Path(tmpdir())
        parts = []
        for i in range(2):
            d = root / f"sx_p{i}"
            shutil.copytree(src, d)
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            m["run_id"] = d.name
            m.setdefault("source", {})["shard"] = f"{i}/2"
            (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            parts.append(d)
        res = merge_parts(parts, root / "sx", "sx")
        self.assertEqual(res["parts"], 2)
        rows = {r["run_id"]: r for r in Store(str(root)).list_runs()}
        self.assertIn("sx", rows)
        self.assertNotIn("error", rows["sx"], rows["sx"])
        self.assertFalse(os.path.exists(parts[0]))

    def test_old_plain_text_notes_still_load(self):
        """Runs merged before the fix (model.notes as strings) open instead of being rejected."""
        root = Path(tmpdir())
        d = root / "old_merge"
        shutil.copytree(Path(synth_runs()["a"]), d)
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["run_id"] = "old_merge"
        m.setdefault("model", {})["notes"] = ["merged from 2 parallel captures", "[p0] something"]
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        rows = {r["run_id"]: r for r in Store(str(root)).list_runs()}
        self.assertNotIn("error", rows["old_merge"], rows["old_merge"])


if __name__ == "__main__":
    unittest.main()

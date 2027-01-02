"""Head in training: reading the recordings of the training recorder, and the tool that starts one (no torch)."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any
from unittest import mock

import helpers
from gtdebug_backend.ext import headstats as X
from gtdebug_backend.headstats import read as R
from gtdebug_backend.store import BadRequest, NotFound

WS = Path(helpers.WS)
_spec = importlib.util.spec_from_file_location("training_recorder_run", WS / "tools" / "training_recorder" / "run.py")
assert _spec is not None and _spec.loader is not None
RUN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUN)


def recording(ws: Path, name: str, rows, **meta) -> Path:
    head = ws / "artifacts" / "training_records" / name / "head"
    head.mkdir(parents=True)
    (head / "meta.json").write_text(json.dumps({"schema": R.SCHEMA, "version": 1, "status": "finished", "started": "2027-01-02 10:00:00", "looks": 2, "step": 9, **meta}), encoding="utf-8")
    (head / "head_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return head


class Reading(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.ws = Path(t.name)
        self.app = NS(workspace_root=str(self.ws))

    def get(self, *parts: str, **q: str) -> Any:
        return X.handle(self.app, "GET", list(parts), {k: [v] for k, v in q.items()}, None)

    def test_sums_are_added_so_every_label_counts_the_same(self):
        recording(self.ws, "a", [{"kind": "look", "step": 1, "values": {"who/tracked": [1, 1], "move2/x": [1, 4]}},
                                 {"kind": "look", "step": 2, "values": {"who/tracked": [0, 9], "move2/x": [3, 12]}},
                                 {"kind": "look", "step": 100, "values": {"who/tracked": [0, 0]}},
                                 {"kind": "all", "step": 50, "values": {"loss/a": [2.0, 0.1, 10]}}])
        t = self.get("runs", "a", bins="10")
        self.assertEqual(t["look"]["x"], [2, 100])
        self.assertEqual(t["look"]["series"]["who/tracked"], {"v": [0.1, None], "n": [10, 0]})      # no label = a gap, not 0
        self.assertEqual(t["look"]["series"]["move/x"]["v"], [0.5, None])
        self.assertEqual(t["all"]["series"]["loss/a"]["v"], [2.0])

    def test_a_running_training_with_a_cut_off_line_can_be_read(self):
        head = recording(self.ws, "a", [{"kind": "look", "step": 1, "values": {"labels": [4, 2]}}], status="running")
        with open(head / "head_stats.jsonl", "a", encoding="utf-8") as f:
            f.write('{"kind":"look","step":2,"val')
        self.assertEqual(self.get("runs", "a")["look"]["x"], [1])
        self.assertEqual(self.get("runs")["runs"][0]["status"], "running")
        os.utime(head / "meta.json", (1, 1))
        self.assertEqual(self.get("runs")["runs"][0]["status"], "stopped without an end")

    def test_wrong_requests_are_refused_in_words(self):
        recording(self.ws, "new", [], version=2)
        for parts, kind in ((("runs", "..", ), BadRequest), (("runs", "nope"), NotFound), (("runs", "new"), BadRequest), (("other",), NotFound)):
            with self.assertRaises(kind):
                self.get(*parts)
        with self.assertRaises(BadRequest):
            X.handle(self.app, "POST", ["runs"], {}, None)
        self.assertEqual(X.handle(NS(workspace_root=str(self.ws / "empty")), "GET", ["runs"], {}, None), {"runs": []})


class Starting(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        (self.d / "ref" / "xtorch_usecases").mkdir(parents=True)
        (self.d / "x.ckpt").write_bytes(b"1")

    def run_tool(self, *more, call=None):
        out = io.StringIO()
        calls = []

        def fake(cmd, env, cwd):
            calls.append((cmd, env))
            return call(Path(cwd).parent) if call else 0
        with mock.patch.object(RUN.subprocess, "call", fake), mock.patch.object(RUN.shutil, "disk_usage", lambda p: NS(free=1e12)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = RUN.main(["--root", str(self.d / "out"), "--reference", str(self.d / "ref"), "--python", "py", "--config", "c", *more])
        return rc, out.getvalue(), calls

    def done(self, ledger: Any = None, **meta: Any):
        def call(folder):
            if ledger != {}:
                (folder / "ledger").mkdir()
                (folder / "ledger" / "start.json").write_text(json.dumps({"status": "finished", "problems": [], "steps": 20, **(ledger or {})}), encoding="utf-8")
            (folder / "head").mkdir()
            (folder / "head" / "meta.json").write_text(json.dumps({"looks": 4, "step": 20, "said": ["Matching: recorded."], "problems": [], **meta}), encoding="utf-8")
            return 0
        return call

    def test_a_good_smoke_test(self):
        with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "x", "AZUREML_RUN_ID": "y"}):
            rc, said, calls = self.run_tool("--name", "one", call=self.done())
        cmd, env = calls[0]
        self.assertEqual(rc, 0, said)
        self.assertIn("trainer.max_steps=20", cmd)
        self.assertIn("enable_debug_data_logging=false", cmd)
        self.assertFalse([k for k in env if k.startswith(("MLFLOW_TRACKING", "AZUREML_"))])
        self.assertEqual(env["MLFLOW_DISABLE_TELEMETRY"], "true")
        self.assertIn("Matching: recorded.", said)
        self.assertEqual(self.run_tool("--name", "one")[0], 2)                       # never into an existing folder

    def test_success_is_only_said_when_something_was_recorded(self):
        for meta, words in (({"looks": 0}, "NOT USABLE"), ({"problems": ["group sensors: x"]}, "PARTLY")):
            rc, said, _ = self.run_tool("--name", words[:3], call=self.done(**meta))
            self.assertEqual(rc, 1)
            self.assertIn(words, said)
        rc, said, _ = self.run_tool("--name", "none")
        self.assertEqual(rc, 1)
        self.assertIn("NOTHING RECORDED", said)

    def test_the_ledger_is_on_unless_switched_off_and_the_seed_reaches_the_config(self):
        _, _, calls = self.run_tool("--name", "on", "--checkpoint", str(self.d / "x.ckpt"), "--seed", "7", call=self.done())
        cmd = calls[0][0]
        self.assertIn(f"trainer.callbacks.GtTrainingLedger.out={(self.d / 'out' / 'on' / 'ledger').resolve().as_posix()}", cmd)
        self.assertIn(f"trainer.callbacks.GtTrainingLedger.checkpoint={(self.d / 'x.ckpt').as_posix()}", cmd)
        self.assertIn("trainer.callbacks.GtTrainingLedger.config=c", cmd)
        self.assertIn("training_config.seed=7", cmd)
        rc, _, calls = self.run_tool("--name", "off", "--no-ledger", call=self.done(ledger={}))
        self.assertEqual(rc, 0)
        self.assertFalse([c for c in calls[0][0] if "Ledger" in c or c.startswith("training_config.seed")])

    def test_the_end_says_what_the_ledger_found_at_the_start(self):
        start = {"steps": 20, "settings": {"warmup_steps": 5000, "planned_steps": 1000, "time_limit": False},
                 "weights": {"compared": True, "parts": {"start points": {"weights": 10, "same": 10}, "boxes and classes": {"weights": 30, "same": 0}}},
                 "kinds": {"manual": {"planned": 0.1, "recordings": 0}, "auto": {"planned": 0.9, "recordings": 5}}}
        rc, said, _ = self.run_tool("--name", "a", "--mode", "finetune", "--checkpoint", str(self.d / "x.ckpt"), call=self.done(ledger=start))
        self.assertEqual(rc, 0, said)
        for words in ("25.0 % are those of the checkpoint; not (all of) these parts: boxes and classes.", "never reaches the planned rate",
                      "ended early: 20 of 1000 steps", "No recording at all for: manual."):
            self.assertIn(words, said)

    def test_a_ledger_that_is_missing_or_stopped_is_not_a_success(self):
        for name, ledger, words in (("none", {}, "no ledger was written"),
                                    ("stop", {"status": "ledger stopped", "problems": ["ledger stopped: x"]}, "PROBLEM (ledger): ledger stopped: x")):
            rc, said, _ = self.run_tool("--name", name, call=self.done(ledger=ledger))
            self.assertEqual(rc, 1, said)
            self.assertIn(words, said)
            self.assertIn("PARTLY", said)

    def test_the_night_ends_by_the_clock_and_versions_name_the_split(self):
        (self.d / "data").mkdir()
        _, _, calls = self.run_tool("--mode", "night", "--hours", "7.5", "--data", str(self.d / "data"), "--versions", "13,14", call=self.done())
        cmd = calls[0][0]
        self.assertIn("trainer.max_time=00:07:30:00", cmd)
        self.assertFalse([c for c in cmd if c.startswith("trainer.max_steps")])
        self.assertIn("loomy_data_config.local_dataset_version={Usage.TRAINING: 13, Usage.VALIDATION: 14}", cmd)
        self.assertFalse([c for c in cmd if "TEST" in c])

    def test_settings_that_cannot_work_are_named_before_anything_starts(self):
        for args, words in ((("--mode", "finetune"), "needs a checkpoint"), (("--checkpoint", "/no.ckpt"), "no checkpoint file"), (("--name", "a b"), "name may only"),
                            (("--batch", "x"), "must be a number"), (("--checkpoint-steps", "a"), "numbers with commas")):
            rc, said, calls = self.run_tool(*args)
            self.assertEqual((rc, calls), (2, []), said)
            self.assertIn(words, said)


if __name__ == "__main__":
    unittest.main()

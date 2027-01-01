"""The results folders of the nights: details, trash, restore, empty (night_results.py and its routes in ext/launcher.py)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "backend"))

from gtdebug_backend import launcher as L
from gtdebug_backend import night_results as NR
from gtdebug_backend.ext import launcher as X
from gtdebug_backend.store import BadRequest, Forbidden, NotFound

STATE = {"n_recordings": 5, "left_out": {"e": "x"}, "models": {"m": {"run_name": "model_a"}},
         "chunks": {"c0": {"hashes": ["a", "b"], "missing": ["b"], "frames": 10, "boxes": 7}, "c1": {"hashes": ["c"], "frames": 4, "boxes": 2}, "c2": {"hashes": ["d"]}}}


class NightResults(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = os.path.realpath(tmp.name)
        self.base = os.path.join(self.top, "results")
        self.folder = self.night("2026_12_31_185800")
        self.lc = L.Launcher(os.path.join(self.top, "ws"))
        self.status = "ok"
        self.runs = [("n1", self.folder)]
        patch = mock.patch.object(self.lc, "runs", side_effect=lambda limit=50: {"runs": [
            {"name": n, "command": "overnight", "status": self.status, "facts": {"mode": "night", "folder": f}} for n, f in self.runs]})
        patch.start()
        self.addCleanup(patch.stop)

    def night(self, name: str) -> str:
        folder = os.path.join(self.base, name)
        os.makedirs(os.path.join(folder, "night"))
        with open(os.path.join(folder, "night", "state.json"), "w", encoding="utf-8") as fh:
            json.dump(STATE, fh)
        return folder

    def test_what_a_night_holds(self) -> None:
        got = self.lc.nights()["nights"]["n1"]
        self.assertEqual({k: got[k] for k in ("recordings", "evaluated", "left_out", "frames", "boxes", "models", "can_delete")},
                         {"recordings": 5, "evaluated": 2, "left_out": 1, "frames": 14, "boxes": 9, "models": ["model_a"], "can_delete": True})

    def test_runs_without_a_folder_of_their_own_have_their_state_beside_the_chosen_one(self) -> None:
        chosen = os.path.join(self.top, "store")
        cases = {"old": ({"mode": "night", "store": chosen, "run": "night"}, ".night"),
                 "named": ({"mode": "night", "store": chosen + "/", "run": "model b"}, ".night_model_b"),
                 "reh": ({"mode": "rehearse", "store": chosen, "run": "night"}, ".night_rehearsal"),
                 "said": ({"mode": "night", "store": chosen, "run": "night", "folder": chosen, "folder_base": ""}, ".night"),
                 "lost": ({"mode": "night", "store": os.path.join(self.top, "gone")}, "")}
        for _facts, work in cases.values():
            if work:
                os.makedirs(chosen + work, exist_ok=True)
                with open(os.path.join(chosen + work, "state.json"), "w", encoding="utf-8") as fh:
                    json.dump({**STATE, "n_recordings": 5}, fh)
        rows = [{"name": n, "command": "overnight", "status": "ok", "facts": f} for n, (f, _) in cases.items()]
        with mock.patch.object(self.lc, "runs", return_value={"runs": rows}):
            got = self.lc.nights()["nights"]
        self.assertEqual({n: got[n]["evaluated"] for n in cases}, {"old": 2, "named": 2, "reh": 2, "said": 2, "lost": None})
        self.assertFalse(any(x["can_delete"] for x in got.values()))
        self.assertIn("gone.night", got["lost"]["note"])
        self.assertTrue(got["old"]["shared"])

    def test_a_damaged_state_is_unknown_not_an_error(self) -> None:
        with open(os.path.join(self.folder, "night", "state.json"), "w", encoding="utf-8") as fh:
            fh.write("{")
        self.assertIsNone(self.lc.nights()["nights"]["n1"]["evaluated"])

    def test_to_the_trash_and_back(self) -> None:
        self.assertGreater(self.lc.night_trash("n1")["bytes"], 0)
        self.assertTrue(os.path.isdir(self.folder))   # a dry run is the default
        moved = self.lc.night_trash("n1", dry_run=False)
        self.assertFalse(os.path.exists(self.folder))
        self.assertEqual([x["trash_id"] for x in self.lc.night_trash_list()["items"]], [moved["trash_id"]])
        self.assertFalse(self.lc.nights()["nights"]["n1"]["can_delete"])
        self.lc.night_restore("n1", moved["trash_id"])
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "night", "state.json")))

    def test_what_is_never_moved(self) -> None:
        self.status = "running"
        with self.assertRaises(BadRequest):
            self.lc.night_trash("n1", dry_run=False)
        self.status = "ok"
        plain = os.path.join(self.base, "facts")
        os.makedirs(os.path.join(plain, "night"))
        empty = os.path.join(self.base, "2026_12_30_000000")
        os.makedirs(empty)
        self.runs += [("n2", plain), ("n3", empty)]
        for run in ("n2", "n3"):
            with self.assertRaises(BadRequest):
                self.lc.night_trash(run, dry_run=False)
        with self.assertRaises(NotFound):
            self.lc.night_trash("other", dry_run=False)
        self.assertTrue(all(os.path.isdir(p) for p in (self.folder, plain, empty)))

    def test_a_rehearsal_goes_with_its_work_folder_and_comes_back(self) -> None:
        for base in ("", "/facts"):   # its work folder stands beside the store, or is in it
            chosen = os.path.join(self.top, "s" + str(len(base)))
            store = chosen + ("_rehearsal" if base else "_gt_light_rehearsal")
            work = os.path.join(store, "night_gt_light") if base else chosen + ".night_gt_light_rehearsal"
            for d in (store, work):
                os.makedirs(d, exist_ok=True)
            for path, doc in ((os.path.join(store, "store.json"), {}), (os.path.join(work, "state.json"), STATE)):
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(doc, fh)
            facts = {"mode": "rehearse", "store": chosen, "run": "gt_light", "base": base}
            row = {"name": "r1", "command": "overnight", "status": "ok", "facts": facts}
            with mock.patch.object(self.lc, "runs", return_value={"runs": [row]}):
                got = self.lc.nights()["nights"]["r1"]
                self.assertEqual((got["can_delete"], got["why"], got["folder"]), (True, "", store))
                row["status"] = "running"
                with self.assertRaises(BadRequest):
                    self.lc.night_trash("r1", dry_run=False)
                row["status"] = "ok"
                tid = self.lc.night_trash("r1", dry_run=False)["trash_id"]
                self.assertFalse(os.path.exists(store) or os.path.exists(work))
                self.assertEqual([x["trash_id"] for x in self.lc.night_trash_list()["items"]], [tid])
                self.lc.night_restore("r1", tid)
                self.assertTrue(os.path.isfile(os.path.join(store, "store.json")) and os.path.isfile(os.path.join(work, "state.json")))
                os.remove(os.path.join(store, "store.json"))   # not a store: never touched
                with self.assertRaises(BadRequest):
                    self.lc.night_trash("r1", dry_run=False)

    def test_restore_refuses_a_foreign_or_taken_place(self) -> None:
        tid = self.lc.night_trash("n1", dry_run=False)["trash_id"]
        for bad in ("../x", "2026_12_30_000000__20270101T000000", ""):
            with self.assertRaises(BadRequest):
                self.lc.night_restore("n1", bad)
        self.night("2026_12_31_185800")
        with self.assertRaises(BadRequest):
            self.lc.night_restore("n1", tid)

    def test_empty_deletes_only_what_the_preview_named(self) -> None:
        self.runs.append(("n2", self.night("2026_12_30_185800")))
        self.lc.night_trash("n1", dry_run=False)
        foreign = os.path.join(self.base, NR.TRASH, "something_else")
        os.makedirs(foreign)
        old = self.lc.night_trash_empty()
        self.assertEqual(old["count"], 1)
        self.lc.night_trash("n2", dry_run=False)
        with self.assertRaises(BadRequest):
            self.lc.night_trash_empty(old["token"])
        self.assertEqual(self.lc.night_trash_list()["count"], 2)
        done = self.lc.night_trash_empty(self.lc.night_trash_empty()["token"])
        self.assertEqual((done["deleted"], done["failed"], os.listdir(os.path.join(self.base, NR.TRASH))), (2, [], ["something_else"]))

    def test_the_routes_and_their_gate(self) -> None:
        app = SimpleNamespace(bind_host="127.0.0.1")
        with mock.patch.object(L, "get", return_value=self.lc):
            self.assertIn("n1", X.handle(app, "GET", ["nights"], {}, None)["nights"])
            self.assertTrue(X.handle(app, "POST", ["night_trash"], {}, b'{"run": "n1"}')["dry_run"])
            tid = X.handle(app, "POST", ["night_trash"], {}, b'{"run": "n1", "dry_run": false}')["trash_id"]
            self.assertEqual(X.handle(app, "GET", ["night_trash"], {}, None)["count"], 1)
            X.handle(app, "POST", ["night_restore"], {}, json.dumps({"run": "n1", "trash_id": tid}).encode())
            self.assertEqual(X.handle(app, "POST", ["night_trash_empty"], {}, b"{}")["count"], 0)
            with mock.patch.dict(os.environ, {"GTWB_ALLOW_LAUNCH": ""}):
                wide = SimpleNamespace(bind_host="0.0.0.0")
                for method, route in (("GET", "nights"), ("GET", "night_trash"), ("POST", "night_trash"), ("POST", "night_restore"), ("POST", "night_trash_empty")):
                    with self.assertRaises(Forbidden):
                        X.handle(wide, method, [route], {}, b'{"run": "n1", "dry_run": false}')
        self.assertTrue(os.path.isdir(self.folder))


if __name__ == "__main__":
    unittest.main()

"""Run Control, Source = Recording (.scene) (decision 0005): the Recording fields of 'Evaluate a checkpoint' and the
probe command (when / browse, the required Recording, hidden fields never sent), the file browser filter, and the
Recent setups of a recording (id, fit, status). Fake paths in temp folders only."""
from __future__ import annotations

import hashlib
import os
import shutil
import unittest

from gtdebug_backend import launcher as L
from gtdebug_backend import launcher_browse as B
from gtdebug_backend import launcher_memory as M
from gtdebug_backend.integ_ref import launch_commands as LC
from gtdebug_backend.store import BadRequest
from helpers import WS, tmpdir
from test_launcher import fake_workspace


def scene_workspace() -> tuple[L.Launcher, str]:
    ws = fake_workspace()
    for name in ("25_eval_capture.sh", "26_live_server.sh", "18_scene_probe.sh"):
        shutil.copy(os.path.join(WS, "commands", name), os.path.join(ws, "commands"))
    return L.Launcher(ws, own_pgid=-1), ws


def fake_scene(name: str = "fake_scene_001.scene") -> str:
    path = os.path.join(tmpdir(), name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("recbin")
    return path


class WhenHolds(unittest.TestCase):
    def test_equal_not_equal_and_alternatives(self):
        self.assertTrue(L.when_holds("", {}))
        self.assertTrue(L.when_holds("EVAL_DATA=scene", {"EVAL_DATA": "scene"}))
        self.assertFalse(L.when_holds("EVAL_DATA=scene", {"EVAL_DATA": "remote"}))
        self.assertFalse(L.when_holds("EVAL_DATA=scene", {}))
        self.assertTrue(L.when_holds("EVAL_DATA!=scene", {"EVAL_DATA": "mirror"}))
        self.assertTrue(L.when_holds("EVAL_DATA!=scene", {}))
        self.assertFalse(L.when_holds("EVAL_DATA!=scene", {"EVAL_DATA": "scene"}))
        self.assertTrue(L.when_holds("EVAL_DATA=local|mirror", {"EVAL_DATA": "mirror"}))


class Catalog(unittest.TestCase):
    def test_catalog_tells_the_form_which_fields_are_for_recordings(self):
        lc, _ws = scene_workspace()
        cmds = {c["id"]: c for c in lc.catalog()["commands"]}
        ev = {p["name"]: p for p in cmds["eval_capture"]["params"]}
        self.assertIn("scene", ev["EVAL_DATA"]["choices"])
        self.assertEqual((ev["EVAL_SCENE"]["when"], ev["EVAL_SCENE"]["browse"], ev["EVAL_SCENE"]["role"]),
                         ("EVAL_DATA=scene", "scene", "scene_file"))
        self.assertEqual(ev["EVAL_SPLIT"]["when"], "EVAL_DATA!=scene")
        self.assertEqual(ev["SPLIT_SHA"]["when"], "EVAL_DATA!=scene")
        self.assertEqual(ev["SPLIT_SHA"]["role"], "split_sha")
        live = {p["name"]: p for p in cmds["live_server"]["params"]}
        self.assertNotIn("scene", live["EVAL_DATA"]["choices"])   # the what-if server refuses recordings
        probe = {p["name"]: p for p in cmds["scene_probe"]["params"]}
        self.assertTrue(probe["EVAL_SCENE"]["required"])
        self.assertEqual(probe["EVAL_SCENE"]["when"], "")
        self.assertNotIn("EVAL_RADAR_DEBUG", probe)
        self.assertEqual(cmds["scene_probe"]["needs"], ["model_env"])


class Build(unittest.TestCase):
    def test_scene_source_passes_the_recording_and_blanks_the_loomy_fields(self):
        lc, _ws = scene_workspace()
        scene = fake_scene()
        _c, _a, env = lc.build("eval_capture", {"EVAL_DATA": "scene", "EVAL_SCENE": scene, "EVAL_SPLIT": "VAL",
                                                "SPLIT_SHA": "abcdef1234", "EVAL_SCENE_START": "5",
                                                "EVAL_MOCK_CALSTORAGE": "1", "EVAL_ODOM_SOURCE": "getk"})
        self.assertEqual(env["EVAL_SCENE"], scene)
        self.assertEqual((env["EVAL_SCENE_START"], env["EVAL_MOCK_CALSTORAGE"], env["EVAL_ODOM_SOURCE"]), ("5", "1", "getk"))
        self.assertEqual((env["EVAL_SPLIT"], env["SPLIT_SHA"]), ("", ""))   # not part of a recording run

    def test_recording_is_required_and_must_exist(self):
        lc, _ws = scene_workspace()
        with self.assertRaises(BadRequest) as cm:
            lc.build("eval_capture", {"EVAL_DATA": "scene"})
        self.assertIn("Recording is required", str(cm.exception))
        with self.assertRaises(BadRequest) as cm:
            lc.build("eval_capture", {"EVAL_DATA": "scene", "EVAL_SCENE": os.path.join(tmpdir(), "missing.scene")})
        self.assertIn("file not found", str(cm.exception))

    def test_scene_fields_of_another_source_are_never_sent_or_checked(self):
        lc, _ws = scene_workspace()
        _c, _a, env = lc.build("eval_capture", {"EVAL_DATA": "remote", "EVAL_SCENE": "/no/such.scene",
                                                "EVAL_SCENE_START": "not a number", "EVAL_SPLIT": "VAL"})
        self.assertEqual((env["EVAL_SCENE"], env["EVAL_SCENE_START"], env["EVAL_SPLIT"]), ("", "", "VAL"))

    def test_bad_choice_in_a_scene_field_is_refused(self):
        lc, _ws = scene_workspace()
        with self.assertRaises(BadRequest):
            lc.build("eval_capture", {"EVAL_DATA": "scene", "EVAL_SCENE": fake_scene(), "EVAL_ODOM_SOURCE": "bogus"})

    def test_what_if_server_has_no_recording_source(self):
        lc, _ws = scene_workspace()
        with self.assertRaises(BadRequest):
            lc.build("live_server", {"EVAL_DATA": "scene"})

    def test_probe_needs_a_recording_and_sends_every_field(self):
        lc, _ws = scene_workspace()
        with self.assertRaises(BadRequest):
            lc.build("scene_probe", {})
        scene = fake_scene()
        _c, _a, env = lc.build("scene_probe", {"EVAL_SCENE": scene, "PROBE_FRAMES": "3", "EVAL_RADAR_SOURCE": "getk"})
        self.assertEqual((env["EVAL_SCENE"], env["PROBE_FRAMES"], env["EVAL_RADAR_SOURCE"]), (scene, "3", "getk"))


class Browse(unittest.TestCase):
    def test_only_scene_lists_recordings_yaml_and_folders(self):
        root = tmpdir()
        for name in ("a.scene", "b.yaml", "c.yml", "d.ckpt", "e.txt"):
            with open(os.path.join(root, name), "w", encoding="utf-8") as fh:
                fh.write("x")
        os.makedirs(os.path.join(root, "sub"))
        got = [e["name"] for e in B.list_dir(root, [root], only="scene")["entries"]]
        self.assertEqual(sorted(got), ["a.scene", "b.yaml", "c.yml", "sub"])
        with self.assertRaises(BadRequest):
            B.list_dir(root, [root], only="nonsense")


class Setups(unittest.TestCase):
    def rec(self, mem: M.FormMemory, scene: str, source: str = "scene") -> M.Setup:
        return M.record_setup(mem, config="cfg_a", checkpoint="/ck/a.ckpt", source=source, data_root="", split="",
                              split_sha=None, command_id="eval_capture", now=1.0, scene=scene)

    def test_two_recordings_are_two_setups_and_old_ids_are_unchanged(self):
        mem = M.empty()
        a, b = self.rec(mem, "/rec/a.scene"), self.rec(mem, "/rec/b.scene")
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(self.rec(mem, "/rec/a.scene")["id"], a["id"])
        self.assertEqual(len(mem["setups"]), 2)
        self.assertEqual(self.rec(M.empty(), "/rec/a.scene", source="remote")["scene"], "")   # only for source scene
        key = "\n".join(("cfg_a", "/ck/a.ckpt", "remote", ""))   # the id of a Loomy setup is what it always was
        self.assertEqual(M.setup_id("cfg_a", "/ck/a.ckpt", "remote", ""),
                         hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:12])

    def test_memory_round_trip_keeps_the_recording(self):
        mem = M.empty()
        s = self.rec(mem, "/rec/a.scene")
        back = M.normalize(mem)
        self.assertEqual(back["setups"][0]["scene"], "/rec/a.scene")
        self.assertEqual(back["setups"][0]["id"], s["id"])
        legacy = {"setups": [{"config": "cfg_a", "checkpoint": "/ck/a.ckpt", "source": "remote"}]}   # a file from before
        self.assertEqual(M.normalize(legacy)["setups"][0]["scene"], "")

    def test_a_start_records_the_recording_and_fit_follows_the_command(self):
        lc, _ws = scene_workspace()
        scene = fake_scene()
        ck = os.path.join(WS, "commands", "_common.sh")
        _c, _a, env = lc.build("eval_capture", {"EVAL_DATA": "scene", "EVAL_SCENE": scene, "EVAL_CHECKPOINT_PATH": ck,
                                                "EVAL_CONFIG": LC.CONFIGS[0]})
        lc.remember("eval_capture", {"EVAL_DATA": "scene"}, env)
        row = lc.setups("eval_capture")["items"][0]
        self.assertEqual((row["source"], row["scene"]), ("scene", scene))
        self.assertTrue(row["fits"])
        self.assertIn("scene_file", row["applies"])
        self.assertEqual(row["status"]["scene"], "ok")
        os.remove(scene)
        L.Launcher(lc.ws, own_pgid=-1)._path_status.ttl_s = 0.0
        lc._path_status.ttl_s = 0.0
        self.assertEqual(lc.setups("eval_capture")["items"][0]["status"]["scene"], "missing")
        fits, why, _applies = L.setup_fit(LC.BY_ID["live_server"], lc.form_memory()["setups"][0])
        self.assertFalse(fits)
        self.assertIn("Recording", why)


if __name__ == "__main__":
    unittest.main()

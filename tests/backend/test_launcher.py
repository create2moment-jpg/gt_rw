"""W34 Run Control (/api/x/launcher/): catalog with env.local.sh defaults, parameter checks, terminal preview,
request guard (Host / Origin / JSON / loopback bind), and - on POSIX - a real start through commands/_common.sh
(run folder, pid, log, Run Control values winning over env.local.sh) and a stop of the process group."""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unittest
from typing import Any
from unittest import mock

from gtdebug_backend import launcher as L
from gtdebug_backend import launcher_memory as M
from gtdebug_backend.ext import launcher as XL
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import BadRequest, Forbidden, NotFound
from gtwb_integ_ref import launch_commands as LC
from helpers import WS, tmpdir

POSIX = os.name == "posix" and shutil.which("sh") is not None


def fake_workspace(env_local: str = "", script_body: str | None = None) -> str:
    """A workspace with the real commands/_common.sh and a fake 00_dry_run.sh / 90_list_stages.sh."""
    root = tmpdir()
    cdir = os.path.join(root, "commands")
    os.makedirs(cdir)
    shutil.copy(os.path.join(WS, "commands", "_common.sh"), cdir)
    shutil.copy(os.path.join(WS, "commands", "95_processes.sh"), cdir)
    body = script_body or ('. "$(dirname "$0")/_common.sh"\n'
                           "logged sh -c 'echo HEARTBEAT_S=$HEARTBEAT_S; echo LOCAL=${LOCAL_DATA_ROOT:-none}; sleep 60'\n")
    for name in ("00_dry_run.sh", "90_list_stages.sh"):
        with open(os.path.join(cdir, name), "w", newline="\n") as f:
            f.write("#!/usr/bin/env sh\n" + body)
    with open(os.path.join(cdir, "10_prepare_local_testdata.sh"), "w", newline="\n") as f:
        f.write('. "$(dirname "$0")/_common.sh"\nlogged sh -c \'echo LOCAL=${LOCAL_DATA_ROOT:-none}\'\n')
    if env_local:
        with open(os.path.join(cdir, "env.local.sh"), "w", newline="\n") as f:
            f.write(env_local)
    os.makedirs(os.path.join(root, "artifacts", "runs", "run_a"))
    with open(os.path.join(root, "artifacts", "runs", "run_a", "manifest.json"), "w") as f:
        f.write("{}")
    return root


class CatalogAndChecks(unittest.TestCase):
    def test_env_local_parsed_not_executed(self):
        root = fake_workspace('export HEARTBEAT_S="7"\n# export REMOTE_SPLIT="VAL"\nexport X=$(touch /tmp/pwn)\n'
                              "export LOCAL_SPLIT='TINY_TEST'  # comment\n")
        env = L.read_env_local(os.path.join(root, "commands", "env.local.sh"))
        self.assertEqual(env["HEARTBEAT_S"], "7")
        self.assertEqual(env["LOCAL_SPLIT"], "TINY_TEST")
        self.assertNotIn("REMOTE_SPLIT", env)
        self.assertEqual(env["X"], "$(touch")   # parsed as text, never run

    def test_catalog_only_existing_scripts_with_defaults(self):
        root = fake_workspace('export HEARTBEAT_S="7"\n')
        cat = L.Launcher(root, own_pgid=-1).catalog()
        ids = {c["id"] for c in cat["commands"]}
        self.assertEqual(ids, {"dry_run", "list_stages", "prepare_testdata"})
        hb = next(p for c in cat["commands"] if c["id"] == "dry_run" for p in c["params"] if p["name"] == "HEARTBEAT_S")
        self.assertEqual((hb["default"], hb["default_source"]), ("7", "env.local.sh"))
        self.assertEqual(cat["export_runs"], ["run_a"])

    def test_without_a_command_table_nothing_can_start_and_the_reason_is_shown(self):
        with mock.patch.object(L, "commands_data", return_value=L._NO_COMMANDS):
            cat = L.Launcher(WS, own_pgid=-1).catalog()
        self.assertEqual((cat["commands"], cat["can_launch"]), ([], False))
        self.assertIn("did not load", cat["reason"])

    def test_the_catalog_route_keeps_the_reason_when_nothing_can_start(self):
        s = Server(fake_workspace())
        try:
            with mock.patch.object(L, "commands_data", return_value=L._NO_COMMANDS):
                st, cat = s.req("GET", "/api/x/launcher/catalog")
            self.assertEqual((st, cat["can_launch"]), (200, False))
            self.assertTrue(cat["reason"])
        finally:
            s.close()

    def test_real_catalog_matches_scripts(self):
        lc = L.Launcher(WS, own_pgid=-1)
        ids = {c["id"] for c in lc.catalog()["commands"]}
        self.assertEqual(ids, {c.id for c in LC.CATALOG})   # every catalog script exists in commands/
        for c in LC.CATALOG:
            with open(os.path.join(WS, "commands", c.script), encoding="utf-8") as f:
                src = f.read()
            for p in c.params:
                if not p.name.startswith("ARG:") and p.name not in ("GTVAL_PYTHON", "HEARTBEAT_S", "FORCE_EXPORT", "VAL_WORKERS", "RUN_PROFILER"):
                    self.assertIn(p.name, src, f"{c.script} does not use {p.name}")
                # the form's default is the script's own default (${NAME:-default}) where it has one
                # (${NAME:-x} first; ${NAME-x} = "unset means x, empty means off" where the form sends an empty value)
                m = re.search(r"\$\{" + re.escape(p.name) + r":-([^}]*)\}", src) or re.search(r"\$\{" + re.escape(p.name) + r"-([^}]*)\}", src)
                if m and "$" not in m.group(1):   # nested defaults (${A:-${B:-}}) are resolved by the script
                    # one deliberate difference: a start in a terminal without NIGHT_RUNS keeps NIGHT_STORE as the folder of the run (worklog/run_folders.md)
                    want = "resume" if p.name == "NIGHT_RUNS" else m.group(1)
                    self.assertEqual((p.default, m.group(1) if p.name == "NIGHT_RUNS" else ""), (want, ""), f"{c.script}: default of {p.name}")

    def test_every_visible_command_says_what_you_get_and_can_be_searched(self):
        cat = {c["id"]: c for c in L.Launcher(WS, own_pgid=-1).catalog()["commands"]}
        for c in LC.CATALOG:
            if c.hidden:
                continue
            self.assertTrue(0 < len(c.goal) <= 110 and "\n" not in c.goal, c.id)
            self.assertTrue(c.keywords.split(), c.id)
            self.assertEqual((cat[c.id]["goal"], cat[c.id]["keywords"]), (c.goal, c.keywords))
        for cid, names in LC.RUN_FACTS.items():
            self.assertLessEqual(set(names.values()), {p.name for p in LC.BY_ID[cid].params})

    def test_value_checks(self):
        lc = L.Launcher(fake_workspace(), own_pgid=-1)
        P = L.Param
        self.assertEqual(lc.check_value(P("A", "a", "int"), " 20 "), "20")
        self.assertEqual(lc.check_value(P("A", "a", "bool"), "true"), "1")
        self.assertEqual(lc.check_value(P("A", "a", "bool"), "no"), "")
        self.assertEqual(lc.check_value(P("A", "a", "stages"), "s3, s5"), "S3,S5")
        self.assertEqual(lc.check_value(P("A", "a", "run"), "run_a"), "run_a")
        bad = [(P("A", "a", "int"), "1; rm -rf /"), (P("A", "a", "split"), "TEST$(x)"),
               (P("A", "a", "config"), "a b"), (P("A", "a", "sequences"), "1\nexport X=1"),
               (P("A", "a", "stages"), "S3;S4"), (P("A", "a", "run"), "../etc"), (P("A", "a", "run"), "missing"),
               (P("A", "a", "file"), "/no/such/file.ckpt"), (P("A", "a", "dir"), "/no/such/dir"),
               (P("A", "a", "int", required=True), "")]
        for p, v in bad:
            with self.assertRaises(BadRequest, msg=f"{p.kind}={v!r}"):
                lc.check_value(p, v)

    def test_build_and_preview(self):
        root = fake_workspace('export HEARTBEAT_S="7"\n')
        lc = L.Launcher(root, own_pgid=-1)
        _, _, env = lc.build("dry_run", {})
        self.assertEqual(env, {"HEARTBEAT_S": "7"})   # env.local.sh value when the form sends nothing
        _, _, env = lc.build("dry_run", {"HEARTBEAT_S": "2"})
        self.assertEqual(env["HEARTBEAT_S"], "2")
        with self.assertRaises(BadRequest):
            lc.build("dry_run", {"EVIL": "1"})
        with self.assertRaises(NotFound):
            lc.build("sensors_remote", {})          # script not present in this workspace
        self.assertEqual(lc.preview("dry_run", {"HEARTBEAT_S": "2"})["terminal"], "HEARTBEAT_S=2 sh commands/00_dry_run.sh")
        self.assertEqual(L.shell_line("x.sh", ["a b"], {"P": "/x y", "E": ""}), "E='' P='/x y' sh commands/x.sh 'a b'")


class _H(dict):
    def get(self, k, d=None):  # case-insensitive like http.client headers
        for kk, v in self.items():
            if kk.lower() == k.lower():
                return v
        return d


class Guard(unittest.TestCase):
    def test_guard(self):
        app = type("A", (), {"bind_host": "127.0.0.1"})()
        XL.request_guard(app, "GET", _H({"Host": "127.0.0.1:8765"}))
        XL.request_guard(app, "POST", _H({"Host": "localhost:8765", "Content-Type": "application/json",
                                          "Origin": "http://localhost:8765"}))
        XL.request_guard(app, "POST", _H({"Host": "127.0.0.1:8765", "Content-Type": "application/json"}))  # curl
        for m, h in [("GET", {"Host": "evil.example:8765"}),                                  # DNS rebinding
                     ("POST", {"Host": "127.0.0.1:8765", "Content-Type": "text/plain"}),       # simple CSRF form
                     ("POST", {"Host": "127.0.0.1:8765", "Content-Type": "application/json",
                               "Origin": "https://evil.example"})]:
            with self.assertRaises(Forbidden, msg=str(h)):
                XL.request_guard(app, m, _H(h))

    def test_not_loopback_bound(self):
        app = type("A", (), {"bind_host": "0.0.0.0"})()
        old = os.environ.pop("GTWB_ALLOW_LAUNCH", None)
        try:
            ok, why = XL.launch_allowed(app)
            self.assertFalse(ok)
            self.assertTrue("loopback" in why or "POSIX" in why)
        finally:
            if old is not None:
                os.environ["GTWB_ALLOW_LAUNCH"] = old


class Server:
    def __init__(self, root: str):
        self.app = App(os.path.join(root, "artifacts", "runs"), os.path.join(tmpdir(), "sessions"),
                       os.path.join(WS, "frontend"))
        self.app.ext_state["launcher"] = {"launcher": L.Launcher(root)}
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def req(self, method, path, body=None, headers=None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json", "Content-Length": str(len(data or b""))}
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw or b"null")
        except ValueError:
            return r.status, raw.decode("utf-8", "replace")

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class Http(unittest.TestCase):
    def test_catalog_and_refusals_over_http(self):
        s = Server(fake_workspace())
        try:
            st, cat = s.req("GET", "/api/x/launcher/catalog")
            self.assertEqual(st, 200)
            self.assertEqual(cat["can_launch"], POSIX)
            st, _ = s.req("POST", "/api/x/launcher/start", {"command": "dry_run"},
                          headers={"Origin": "https://evil.example"})
            self.assertEqual(st, 403)
            st, _ = s.req("POST", "/api/x/launcher/preview", {"command": "dry_run", "params": {"HEARTBEAT_S": "x"}})
            self.assertEqual(st, 400)
            st, _ = s.req("GET", "/api/x/launcher/log?run=../../etc")
            self.assertEqual(st, 404)
        finally:
            s.close()

    @unittest.skipUnless(POSIX, "starting commands needs POSIX process groups")
    def test_start_log_stop(self):
        root = fake_workspace('export HEARTBEAT_S="30"\nexport LOCAL_DATA_ROOT="/tmp"\n')
        lc = L.Launcher(root)
        lc.grace_s = 2
        s = Server(root)
        s.app.ext_state["launcher"]["launcher"] = lc
        try:
            st, out = s.req("POST", "/api/x/launcher/start", {"command": "dry_run", "params": {"HEARTBEAT_S": "1"}})
            self.assertEqual(st, 200, out)
            run = None
            for _ in range(100):
                st, rs = s.req("GET", "/api/x/launcher/runs")
                if rs["runs"] and rs["runs"][0]["status"] == "running" and rs["runs"][0]["heartbeat"]:
                    run = rs["runs"][0]
                    break
                time.sleep(0.1)
            self.assertIsNotNone(run, rs)
            assert run is not None
            self.assertEqual(run["group"], out["group"])
            self.assertEqual(run.get("job"), out["job"])
            st, lg = s.req("GET", f"/api/x/launcher/log?run={run['name']}&offset=0")
            self.assertIn("HEARTBEAT_S=1", lg["text"])            # the form's value won over env.local.sh (30)
            self.assertIn("[heartbeat]", lg["text"])
            self.assertIn(f"(group {out['group']})", lg["text"])
            st, more = s.req("GET", f"/api/x/launcher/log?run={run['name']}&offset={lg['offset']}")
            self.assertGreaterEqual(more["offset"], lg["offset"])
            st, sp = s.req("POST", "/api/x/launcher/stop", {"run": run["name"]})
            self.assertEqual(sp["status"], "stopping")
            for _ in range(100):
                st, rs = s.req("GET", "/api/x/launcher/runs")
                r = next(x for x in rs["runs"] if x["name"] == run["name"])
                if r["status"] not in ("running", "stopping"):
                    break
                time.sleep(0.1)
            self.assertIn(r["status"], ("interrupted", "stopped"), r)
            self.assertFalse(L._alive_group(out["group"]))
            # env.local.sh still applies to what the form did not send
            st, out2 = s.req("POST", "/api/x/launcher/start", {"command": "prepare_testdata", "params": {}})
            self.assertEqual(st, 200, out2)
            for _ in range(100):
                st, rs = s.req("GET", "/api/x/launcher/runs")
                r2 = rs["runs"][0]
                if r2["script"] == "10_prepare_local_testdata" and r2["status"] == "ok":
                    break
                time.sleep(0.1)
            st, lg2 = s.req("GET", f"/api/x/launcher/log?run={r2['name']}")
            self.assertIn("LOCAL=/tmp", lg2["text"])
        finally:
            s.close()

    @unittest.skipUnless(POSIX, "needs POSIX process groups")
    def test_never_stops_own_group(self):
        root = fake_workspace()
        lc = L.Launcher(root)
        d = os.path.join(lc.runs_root(), "20260101_000000_00_dry_run")
        os.makedirs(d)
        getpgid = L._getpgid
        assert getpgid is not None
        with open(os.path.join(d, "pid"), "w") as f:
            f.write(f"{os.getpid()} {getpgid(0)}\n")   # POSIX-only os.getpgid, looked up by the module
        with self.assertRaises(Forbidden):
            lc.stop("20260101_000000_00_dry_run")
        self.assertTrue(lc.runs()["runs"][0]["is_workbench"])


class HeadReplayPresets(unittest.TestCase):
    """W38 B4: presets are filtered by the sensors of the chosen run (form build time) and refused at Start."""

    def _ws(self) -> str:
        root = fake_workspace()
        shutil.copy(os.path.join(WS, "commands", "27_head_replay.sh"), os.path.join(root, "commands"))
        radar_slots = [{"id": "radar", "kind": "radar", "start": 0, "count": 32},
                       {"id": "learned", "kind": "learned", "start": 32, "count": 256}]
        gt_slots = [{"id": "learned", "kind": "learned", "start": 0, "count": 256}]
        for name, fms, groups in (("no_lidar", [{"id": "CAM_s8", "sensor": "CAM", "kind": "camera"},
                                                {"id": "radar", "sensor": "radar", "kind": "bev"}], radar_slots),
                                  ("with_lidar", [{"id": "CAM_s8", "sensor": "CAM", "kind": "camera"},
                                                  {"id": "lidar_s8", "sensor": "lidar", "kind": "bev"}], gt_slots),
                                  # GT-like: a radar BEV map (sampled radar features) but use_radar_queries off
                                  ("gt_like", [{"id": "CAM_s8", "sensor": "CAM", "kind": "camera"},
                                               {"id": "lidar_s8", "sensor": "lidar", "kind": "bev"},
                                               {"id": "radar", "sensor": "radar", "kind": "bev"}], gt_slots)):
            d = os.path.join(root, "artifacts", "runs", name)
            os.makedirs(d)
            with open(os.path.join(d, "manifest.json"), "w") as f:
                json.dump({"model": {"feature_maps": fms, "slot_groups": groups}}, f)
        return root

    def test_presets_filtered_by_run_sensors(self):
        lc = L.Launcher(self._ws(), own_pgid=-1)
        out = lc.replay_presets("no_lidar")
        self.assertEqual(out["groups"], ["camera", "radar"])
        self.assertFalse(out["presets"]["drop_lidar"]["ok"])
        self.assertIn("lidar", out["presets"]["drop_lidar"]["reason"])
        for ok in ("none", "drop_camera", "drop_radar", "radar_off", "no_memory"):
            self.assertTrue(out["presets"][ok]["ok"], ok)
        out = lc.replay_presets("with_lidar")
        self.assertTrue(out["presets"]["drop_lidar"]["ok"])
        self.assertFalse(out["presets"]["radar_off"]["ok"])
        # an unknown run or one without feature maps: nothing is known, nothing is refused
        self.assertTrue(all(v["ok"] for v in lc.replay_presets("run_a")["presets"].values()))
        self.assertTrue(all(v["ok"] for v in lc.replay_presets("../x")["presets"].values()))

    def test_radar_off_is_refused_on_a_run_with_a_radar_map_but_no_radar_queries(self):
        lc = L.Launcher(self._ws(), own_pgid=-1)
        out = lc.replay_presets("gt_like")
        self.assertFalse(out["presets"]["radar_off"]["ok"])
        self.assertIn("radar query", out["presets"]["radar_off"]["reason"])
        self.assertTrue(out["presets"]["drop_radar"]["ok"])
        self.assertIn("whole radar path", out["presets"]["drop_radar"]["note"])
        self.assertNotIn("note", lc.replay_presets("no_lidar")["presets"]["drop_radar"])
        with self.assertRaises(BadRequest):
            lc.build("head_replay", {"HR_FROM_RUN": "gt_like", "HR_PRESET": "radar_off"})

    def test_start_refuses_a_preset_the_run_cannot_do(self):
        lc = L.Launcher(self._ws(), own_pgid=-1)
        with self.assertRaises(BadRequest) as cm:
            lc.build("head_replay", {"HR_FROM_RUN": "no_lidar", "HR_PRESET": "drop_lidar"})
        self.assertIn("lidar", str(cm.exception))
        _, _, env = lc.build("head_replay", {"HR_FROM_RUN": "no_lidar", "HR_PRESET": "radar_off"})
        self.assertEqual(env["HR_PRESET"], "radar_off")
        cat = {p["name"]: p for c in lc.catalog()["commands"] if c["id"] == "head_replay" for p in c["params"]}
        self.assertEqual(cat["HR_PRESET"]["by_run"], "HR_FROM_RUN")
        self.assertEqual(len(cat["HR_PRESET"]["labels"]), len(cat["HR_PRESET"]["choices"]))
        self.assertIn("radar queries kept", cat["HR_PRESET"]["labels"][cat["HR_PRESET"]["choices"].index("drop_radar")])


if __name__ == "__main__":
    unittest.main()


class Progress(unittest.TestCase):
    def test_validation_progress_and_plan_in_runs(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d = os.path.join(lc.runs_root(), "20260101_000000_20_quick_trifocal_remote")
        os.makedirs(d)
        with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as f:
            f.write("10:00:00 [S2] capture_standard | [capture 10:00:00 +  1.0s] plan: 2 sequence(s), up to 20 frames "
                    "each = up to 40 frames\n"
                    "10:00:31 [S2] capture_standard | [capture 10:00:31 + 31.0s] frame 12/40: seqA/11 (sequence 1/2, "
                    "frame 12/20 of it; 30 s since setup)\n"
                    "10:01:00 [heartbeat] still running: 60s elapsed  (group 5)\n")
        row = lc.runs()["runs"][0]
        self.assertEqual(row["plan"], "2 sequence(s), up to 20 frames each = up to 40 frames")
        self.assertTrue(row["progress_line"].startswith("capture_standard · frame 12/40: seqA/11 (sequence 1/2"))
        self.assertTrue(row["gpu"])
        # the real catalog: every validation command takes sequences and frames (script: VAL_SEQUENCES / VAL_FRAMES)
        real = L.Launcher(WS, own_pgid=-1)
        ckpt = os.path.join(WS, "commands", "_common.sh")   # any existing file stands in for the checkpoint
        for cid in ("quick_trifocal_remote", "quick_trifocal_local", "full_trifocal_remote", "full_gt_remote"):
            key = "GT_CHECKPOINT_PATH" if "gt" in cid else "TRIFOCAL_CHECKPOINT_PATH"
            _, _, env = real.build(cid, {key: ckpt, "VAL_SEQUENCES": "2", "VAL_FRAMES": "40"})
            self.assertEqual((env["VAL_SEQUENCES"], env["VAL_FRAMES"]), ("2", "40"), cid)


class EvalAndSplits(unittest.TestCase):
    def test_radar_frames_knob_is_a_choice_passed_to_the_script(self):
        lc = L.Launcher(WS, own_pgid=-1)
        p = next(x for x in LC.BY_ID["eval_capture"].params if x.name == "EVAL_RADAR_FRAMES")
        self.assertEqual((p.kind, p.default, p.advanced, p.choices[0], p.choices[-1], p.labels[0]),
                         ("choice", "", False, "", "12", "model default (6)"))
        self.assertEqual(len(p.choices), 13)
        ckpt = os.path.join(WS, "commands", "_common.sh")
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_RADAR_FRAMES": "8"})
        self.assertEqual(env["EVAL_RADAR_FRAMES"], "8")
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt})
        self.assertEqual(env["EVAL_RADAR_FRAMES"], "")                       # empty = the model default (script: -n check)
        for bad in ("13", "0", "6.5", "x"):
            with self.assertRaises(BadRequest):
                lc.check_value(p, bad)
        with open(os.path.join(WS, "commands", "25_eval_capture.sh"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("--radar-frames-per-sensor", text)
        self.assertGreaterEqual(text.count("EVAL_RADAR_FRAMES"), 4)         # header documents it, the body passes it on

    def test_radar_point_filter_is_checked_canonicalised_and_passed_as_one_value(self):
        lc = L.Launcher(WS, own_pgid=-1)
        ckpt = os.path.join(WS, "commands", "_common.sh")
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_RADAR_FILTER": "static_weak ; vr_og > 30"})
        self.assertEqual(env["EVAL_RADAR_FILTER"], "is_static == 1 & rcs < -15 ; radial_velocity_over_ground > 30")
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt})
        self.assertEqual(env["EVAL_RADAR_FILTER"], "")
        with self.assertRaises(BadRequest):
            lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_RADAR_FILTER": "z < 1 $(id)"})
        with open(os.path.join(WS, "commands", "25_eval_capture.sh"), encoding="utf-8") as f:
            self.assertIn('--radar-point-filter "$EVAL_RADAR_FILTER"', f.read())

    def test_surround_cameras_param_is_additive_off_by_default_and_passed_to_the_scripts(self):
        lc = L.Launcher(WS, own_pgid=-1)
        ckpt = os.path.join(WS, "commands", "_common.sh")
        p = next(x for x in LC.BY_ID["eval_capture"].params if x.name == "EVAL_SURROUND")
        self.assertEqual((p.kind, p.default, p.when), ("bool", "0", "EVAL_DATA!=scene"))
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt})
        self.assertEqual(env["EVAL_SURROUND"], "")                          # off unless asked for (a bool off is empty; the script tests = 1)
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_SURROUND": "1"})
        self.assertEqual(env["EVAL_SURROUND"], "1")
        for cid, script in (("sensors_remote", "52_sensors_remote_config.sh"), ("sensors_local", "51_sensors_local_config.sh")):
            sp = next(x for x in LC.BY_ID[cid].params if x.name == "SENSOR_SURROUND")
            self.assertEqual((sp.kind, sp.default, sp.advanced), ("bool", "0", True))
            _c, _a, env = lc.build(cid, {})
            self.assertEqual(env["SENSOR_SURROUND"], "")
            with open(os.path.join(WS, "commands", script), encoding="utf-8") as f:
                self.assertIn("--surround-cameras", f.read())
        for cid, script, name, flag in (("sensors_remote", "52_sensors_remote_config.sh", "SENSOR_LIDAR", "--with-lidar"),
                                        ("sensors_local", "51_sensors_local_config.sh", "SENSOR_LIDAR", "--with-lidar"),
                                        ("sensors_stdlib", "50_sensors_local_stdlib.sh", "STDLIB_LIDAR", "--with-lidar")):
            lp = next(x for x in LC.BY_ID[cid].params if x.name == name)
            self.assertEqual((lp.kind, lp.default, lp.label), ("bool", "0", "Load reference lidar"))   # off by default
            _c, _a, env = lc.build(cid, {})
            self.assertEqual(env[name], "")
            _c, _a, env = lc.build(cid, {name: "1"})
            self.assertEqual(env[name], "1")
            with open(os.path.join(WS, "commands", script), encoding="utf-8") as f:
                body = f.read()
            self.assertIn(flag, body)
            self.assertIn(f'"${{{name}:-0}}" = "1"', body)
        with open(os.path.join(WS, "commands", "25_eval_capture.sh"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("--surround-cameras", text)
        self.assertGreaterEqual(text.count("EVAL_SURROUND"), 2)             # header documents it, the body passes it on

    def test_frames_minus_one_and_the_aeb_report_param(self):
        lc = L.Launcher(WS, own_pgid=-1)
        ckpt = os.path.join(WS, "commands", "_common.sh")
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_FRAMES": "-1"})
        self.assertEqual(env["EVAL_FRAMES"], "-1")                          # -1 = all frames is accepted for the frame count
        for bad in ("-2", "1.5", "abc", "-"):
            with self.assertRaises(BadRequest):
                lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_FRAMES": bad})
        with self.assertRaises(BadRequest):                                 # only EVAL_FRAMES takes -1
            lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_WORKERS": "-1"})
        live_cmds = [c for c in LC.CATALOG if c.id != "eval_capture" and any(p.name == "EVAL_FRAMES" for p in c.params)]
        self.assertTrue(live_cmds)                                               # the live server form has the same param
        live = live_cmds[0]
        with self.assertRaises(BadRequest):                                      # ... but -1 (all frames) is for the eval capture only
            lc.build(live.id, {"EVAL_FRAMES": "-1", **({"EVAL_CHECKPOINT_PATH": ckpt} if any(p.name == "EVAL_CHECKPOINT_PATH" for p in live.params) else {})})
        with self.assertRaises(BadRequest):                                      # 0 frames: the live script refuses it too
            lc.build(live.id, {"EVAL_FRAMES": "0", **({"EVAL_CHECKPOINT_PATH": ckpt} if any(p.name == "EVAL_CHECKPOINT_PATH" for p in live.params) else {})})
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_FRAMES": "0"})
        self.assertEqual(env["EVAL_FRAMES"], "0")                                # 0 stays 0 frames, as before
        fp = next(x for x in LC.BY_ID["eval_capture"].params if x.name == "EVAL_FRAMES")
        self.assertIn("-1 = all frames", fp.help)
        a = next(x for x in LC.BY_ID["eval_capture"].params if x.name == "EVAL_AEB_REPORT")
        self.assertEqual((a.kind, a.default, a.label), ("bool", "1", "AEB report after the capture"))   # on by default
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt})
        self.assertEqual(env["EVAL_AEB_REPORT"], "1")
        _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_AEB_REPORT": ""})
        self.assertEqual(env["EVAL_AEB_REPORT"], "")                         # off: empty, the script tests = 1 with unset = on
        with open(os.path.join(WS, "commands", "25_eval_capture.sh"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn('"${EVAL_AEB_REPORT-1}" = "1"', text)
        self.assertIn("-1) _frames_all=1", text)
        self.assertIn('${_mf:+--max_frames "$_mf"} --run_id', text)    # before "$@": a --max_frames of your own wins

    def test_loomy_shuffle_and_seed_params_and_script_mapping(self):
        lc = L.Launcher(WS, own_pgid=-1)
        ckpt = os.path.join(WS, "commands", "_common.sh")
        for cid, shuf, seed, script in (("eval_capture", "EVAL_SHUFFLE", "EVAL_SEED", "25_eval_capture.sh"),
                                        ("sensors_remote", "SENSOR_SHUFFLE", "SENSOR_SEED", "52_sensors_remote_config.sh"),
                                        ("sensors_local", "SENSOR_SHUFFLE", "SENSOR_SEED", "51_sensors_local_config.sh")):
            ps = next(x for x in LC.BY_ID[cid].params if x.name == shuf)
            pd = next(x for x in LC.BY_ID[cid].params if x.name == seed)
            want = ("Shuffle recordings (variety)", "Seed") if cid == "eval_capture" else ("Loomy shuffle", "Loomy seed")
            self.assertEqual((ps.kind, ps.default, ps.label), ("choice", "none", want[0]))
            self.assertEqual((pd.kind, pd.default, pd.label), ("int", "", want[1]))
            self.assertEqual((ps.advanced, pd.advanced, ps.when), (False, False, "") if cid == "eval_capture" else (True, True, ps.when))
            self.assertIn("recording", ps.choices)
            base = {"EVAL_CHECKPOINT_PATH": ckpt} if cid == "eval_capture" else {}
            _c, _a, env = lc.build(cid, base)
            self.assertEqual((env[shuf], env[seed]), ("none", ""))                   # off by default
            _c, _a, env = lc.build(cid, {**base, shuf: "recording", seed: "4294967295"})
            self.assertEqual((env[shuf], env[seed]), ("recording", "4294967295"))
            for bad_shuffle in ("random", "frame", "partition"):                 # only none | recording are offered
                with self.assertRaises(BadRequest):
                    lc.build(cid, {**base, shuf: bad_shuffle})
            with self.assertRaises(BadRequest):                                  # numeric maximum 2**32 - 1, not just digits
                lc.build(cid, {**base, seed: "4294967296"})
            with self.assertRaises(BadRequest):
                lc.build(cid, {**base, seed: "-3"})
            with open(os.path.join(WS, "commands", script), encoding="utf-8") as f:
                body = f.read()
            self.assertIn("--loomy-shuffle", body)
            self.assertIn("--loomy-seed", body)
        self.assertEqual(next(x for x in LC.BY_ID["eval_capture"].params if x.name == "EVAL_SHUFFLE").choices, ("none", "recording"))
        with open(os.path.join(WS, "commands", "25_eval_capture.sh"), encoding="utf-8") as f:
            self.assertIn('--scene-shuffle-seed "$EVAL_SEED"', f.read())        # a .scene YAML list shuffles too

    def test_new_kinds_and_eval_command(self):
        lc = L.Launcher(WS, own_pgid=-1)
        P = L.Param
        self.assertEqual(lc.check_value(P("S", "s", "sha"), " abcdef1, abcdef1 0123456 "), "abcdef1,0123456")
        self.assertEqual(lc.check_value(P("C", "c", "choice", choices=("remote", "local")), "local"), "local")
        for p, v in [(P("S", "s", "sha"), "abc"), (P("S", "s", "sha"), "abcdef1;$(x)"),
                     (P("C", "c", "choice", choices=("remote", "local")), "s3")]:
            with self.assertRaises(BadRequest):
                lc.check_value(p, v)
        ckpt = os.path.join(WS, "commands", "_common.sh")
        c, argv, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ckpt, "EVAL_SEQUENCES": "2",
                                                 "SPLIT_SHA": "abcdef1"})
        self.assertEqual((c.opens, argv), ("detections", []))
        self.assertEqual((env["EVAL_LEVEL"], env["EVAL_DATA"], env["SPLIT_SHA"], env["EVAL_SEQUENCES"]),
                         ("explain", "remote", "abcdef1", "2"))
        ids = [x.id for x in LC.CATALOG if any(p.name == "SPLIT_SHA" for p in x.params)]
        self.assertEqual(set(ids), {"sensors_remote", "sensors_local", "data_checks", "eval_capture", "mirror_split", "live_server",
                                    "quick_trifocal_remote", "quick_trifocal_local", "full_trifocal_remote",
                                    "stage_rerun", "quick_gt_testdata", "full_gt_remote", "validate"})
        for cid in ids:   # every script that offers SPLIT_SHA passes it on
            with open(os.path.join(WS, "commands", LC.BY_ID[cid].script), encoding="utf-8") as f:
                self.assertIn("SPLIT_SHA", f.read(), cid)

    def test_compute_defaults_come_from_settings_when_changed(self):
        """Owner request 2026-12-05: batch size / workers chosen once in Settings > Compute fill every form."""
        from gtdebug_backend.settings import registry as R

        class Stub(R.SettingsRegistry):
            def __init__(self, rows: dict) -> None:   # no declarations needed: resolve() is answered here
                self.rows = rows

            def resolve(self, run: str | None = None) -> dict[str, dict]:
                return self.rows

        prev = R.set_registry(Stub({"compute.batch": {"value": "6", "source": "user"},
                                    "compute.workers": {"value": 0, "source": "default"}}))
        try:
            self.assertEqual(L.setting_default("EVAL_PARALLEL"), "6")
            self.assertIsNone(L.setting_default("EVAL_WORKERS"))       # not changed: env.local.sh / script decide
            self.assertIsNone(L.setting_default("EVAL_CONFIG"))        # not a compute parameter
            ws = fake_workspace('export EVAL_PARALLEL="2"\nexport EVAL_WORKERS="4"\n')
            shutil.copy(os.path.join(WS, "commands", "25_eval_capture.sh"), os.path.join(ws, "commands"))
            lc = L.Launcher(ws, own_pgid=-1)
            ev = next(c for c in lc.catalog()["commands"] if c["id"] == "eval_capture")
            par = next(p for p in ev["params"] if p["name"] == "EVAL_PARALLEL")
            self.assertEqual((par["default"], par["default_source"], par["setting"]), ("6", "Settings", "compute.batch"))
            wk = next(p for p in ev["params"] if p["name"] == "EVAL_WORKERS")
            self.assertEqual((wk["default"], wk["default_source"]), ("4", "env.local.sh"))   # Settings untouched
            lc = L.Launcher(WS, own_pgid=-1)
            ck = os.path.join(WS, "commands", "_common.sh")
            _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ck})
            self.assertEqual(env["EVAL_PARALLEL"], "6")
            _c, _a, env = lc.build("eval_capture", {"EVAL_CHECKPOINT_PATH": ck, "EVAL_PARALLEL": "3"})
            self.assertEqual(env["EVAL_PARALLEL"], "3")                  # the form value still wins
        finally:
            R.set_registry(prev)

    def test_form_remembers_the_last_start_and_recent_paths(self):
        """Owner request 2026-12-05: the checkpoint path (and every other value) is kept for next time."""
        ws = fake_workspace()
        shutil.copy(os.path.join(WS, "commands", "25_eval_capture.sh"), os.path.join(ws, "commands"))
        shutil.copy(os.path.join(WS, "commands", "26_live_server.sh"), os.path.join(ws, "commands"))
        lc = L.Launcher(ws, own_pgid=-1)
        lc.remember("eval_capture", {"EVAL_CHECKPOINT_PATH": "/ck/a.ckpt", "EVAL_SEQUENCES": "4", "EVAL_LEVEL": "explain"})
        lc.remember("eval_capture", {"EVAL_CHECKPOINT_PATH": "/ck/b.ckpt", "EVAL_SEQUENCES": "8"})
        lc.remember("eval_capture", {"EVAL_CHECKPOINT_PATH": "/ck/a.ckpt", "EVAL_SEQUENCES": "8", "BAD": "x\ny"})
        lc.remember("update", {"UPDATE_STASH": "1"})                       # hidden commands are not remembered
        cat = L.Launcher(ws, own_pgid=-1).catalog()                         # a new process: read from disk
        ev = next(c for c in cat["commands"] if c["id"] == "eval_capture")
        ck = next(p for p in ev["params"] if p["name"] == "EVAL_CHECKPOINT_PATH")
        self.assertEqual(ck["last"], "/ck/a.ckpt")
        self.assertEqual(ck["recent"], ["/ck/a.ckpt", "/ck/b.ckpt"])        # newest first, no duplicates
        lvl = next(p for p in ev["params"] if p["name"] == "EVAL_LEVEL")
        self.assertIsNone(lvl["last"])                                      # not given at the last Start
        self.assertEqual(lvl["recent"], [])                                 # choices need no recent list
        live = next(c for c in cat["commands"] if c["id"] == "live_server")
        self.assertEqual(next(p for p in live["params"] if p["name"] == "EVAL_CHECKPOINT_PATH")["recent"][0], "/ck/a.ckpt")
        self.assertNotIn("update", L.Launcher(ws, own_pgid=-1).form_memory()["last"])
        for _ in range(12):
            lc.remember("eval_capture", {"EVAL_CHECKPOINT_PATH": f"/ck/{_}.ckpt"})
        self.assertEqual(len(lc.form_memory()["recent"]["EVAL_CHECKPOINT_PATH"]), L.RECENT_MAX)

    def test_validate_config_or_preset_never_both(self):
        """Owner request 2026-12-05: a preset sets config / data / split; the form's values never reach the script."""
        lc = L.Launcher(WS, own_pgid=-1)
        _c, _a, env = lc.build("validate", {"VAL_PRESET": "gt_remote", "VAL_CONFIG": "some_other_config",
                                            "VAL_DATA": "local", "VAL_SPLIT": "VAL", "VAL_CHECK": "dry_run"})
        self.assertEqual((env["VAL_PRESET"], env["VAL_CONFIG"], env["VAL_DATA"], env["VAL_SPLIT"]), ("gt_remote", "", "", ""))
        _c, _a, env = lc.build("validate", {"VAL_PRESET": "", "VAL_CONFIG": "lanesegnet_loomy", "VAL_DATA": "local",
                                            "VAL_CHECK": "dry_run"})
        self.assertEqual((env["VAL_PRESET"], env["VAL_CONFIG"], env["VAL_DATA"]), ("", "lanesegnet_loomy", "local"))
        with self.assertRaises(BadRequest):
            lc.build("validate", {"VAL_PRESET": "no_such_preset"})
        cat = lc.catalog()
        v = next(c for c in cat["commands"] if c["id"] == "validate")
        pre = next(p for p in v["params"] if p["name"] == "VAL_PRESET")
        self.assertEqual(pre["replaces"], ["VAL_CONFIG", "VAL_DATA", "VAL_SPLIT"])
        self.assertEqual(len(pre["labels"]), len(pre["choices"]))
        hidden = {c["id"] for c in cat["commands"] if c["hidden"]}
        self.assertEqual(hidden, {"quick_trifocal_remote", "quick_trifocal_local", "full_trifocal_remote", "stage_rerun",
                                  "quick_gt_testdata", "full_gt_remote", "dry_run_trifocal", "update"})

    def test_validation_captures_listed_and_linked(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        work = os.path.join(root, "artifacts", "runs", "gpuval_20260101T000000")
        for cap in ("r0_standard", "explain_fp32", "_equiv_standard", "r5_killed"):
            os.makedirs(os.path.join(work, cap))
            seqs = [] if cap == "r0_standard" else [{"id": 0, "frames": [{"index": 0}, {"index": 1}]}]
            with open(os.path.join(work, cap, "manifest.json"), "w") as f:
                json.dump({"sequences": seqs}, f)
        with open(os.path.join(work, "r5_killed", "progress.json"), "w") as f:
            json.dump({"state": "failed"}, f)
        d = os.path.join(lc.runs_root(), "20260101_000000_20_quick_trifocal_remote")
        os.makedirs(d)
        with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as f:
            f.write(f"00:00:00 report folder: {d}/report\n00:00:00 work folder:   {work}\n")
        row = lc.runs()["runs"][0]
        # internal _* left out; best first: a finished one with frames, then the known order; failed / empty last
        self.assertEqual(row["captures"], ["explain_fp32", "r0_standard", "r5_killed"])
        self.assertEqual(row["capture_pick"], "explain_fp32")
        info = {c["name"]: c for c in row["capture_info"]}
        self.assertEqual((info["explain_fp32"]["label"], info["explain_fp32"]["frames"], info["explain_fp32"]["sequences"]),
                         ("Explain, fp32", 2, 1))
        self.assertEqual(info["r5_killed"]["state"], "failed")
        self.assertTrue(info["r5_killed"]["about"])
        with self.assertRaises(NotFound):
            lc.open_capture(row["name"], "_equiv_standard")
        if not POSIX:
            return   # symlinks: Linux (the target)
        res = lc.open_capture(row["name"], "r0_standard")
        self.assertEqual(res, {"run_id": "gpuval_20260101T000000.r0_standard", "linked": True})
        link = os.path.join(root, "artifacts", "runs", res["run_id"])
        self.assertTrue(os.path.islink(link) and os.path.isfile(os.path.join(link, "manifest.json")))
        self.assertFalse(lc.open_capture(row["name"], "r0_standard")["linked"])   # idempotent


class RunManager(unittest.TestCase):
    def test_run_names_with_the_date_in_one_piece_or_in_parts(self):
        root = fake_workspace()
        lc = L.Launcher(root)
        for name in ("20261230_174639_63_overnight", "2026_12_30_180000_63_overnight"):
            self._finished_run(lc, root, name)
        rows = lc.runs()["runs"]
        self.assertEqual([r["name"] for r in rows], ["2026_12_30_180000_63_overnight", "20261230_174639_63_overnight"])
        self.assertEqual([r["script"] for r in rows], ["63_overnight"] * 2)
        self.assertEqual([time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["started"])) for r in rows], ["2026-12-30 18:00:00", "2026-12-30 17:46:39"])

    def _finished_run(self, lc, root, name, export=None, rc=0):
        d = os.path.join(lc.runs_root(), name)
        os.makedirs(os.path.join(d, "report"))
        with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as f:
            f.write("12:00:00 hello\n" + (f"12:00:01 open it: sh commands/60_workbench.sh   then the Sensor Player tab, "
                                          f"run {export}\n" if export else ""))
        with open(os.path.join(d, "exit_code"), "w") as f:
            f.write(f"{rc}\n")
        if export:
            b = os.path.join(root, "artifacts", "runs", export)
            os.makedirs(b, exist_ok=True)
            with open(os.path.join(b, "manifest.json"), "w") as f:
                f.write("{}" + " " * 2000)
        return d

    def test_lines_passed_on_from_another_program_are_not_the_last_line_of_a_run(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d = self._finished_run(lc, root, "20260101_000000_63_overnight")
        with open(os.path.join(d, "log.txt"), "a", encoding="utf-8") as f:
            f.write("12:00:02 12:00:02 progress: part 2 of 15\n" + "12:00:03 12:00:03 DEBUG evaluator | plan: not ours\n" * 40)
        row = lc.runs()["runs"][0]
        self.assertEqual((row["last_line"], row["plan"]), ("12:00:02 12:00:02 progress: part 2 of 15", ""))

    def test_job_without_run_folder_is_a_row_and_can_be_dismissed(self):
        import subprocess
        import sys
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        out_dir = os.path.join(lc.runs_root(), "_launcher")
        os.makedirs(out_dir, exist_ok=True)
        jobs, procs = {}, {}
        for jid, code in (("done1", "print('setting up'); print('ERROR: no checkpoint')"), ("live1", "import time; time.sleep(30)")):
            outp = os.path.join(out_dir, jid + ".out")
            with open(outp, "w", encoding="utf-8") as fh:
                fh.write("12:00:00 setting up\n12:00:01 ERROR: no checkpoint\n" if jid == "done1" else "")
            proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL)
            procs[jid] = proc
            jobs[jid] = L.Job(jid, "dry_run", "00_dry_run.sh", {}, proc.pid, time.time(), outp, proc)
            lc.jobs[jid] = jobs[jid]
        try:
            procs["done1"].wait(30)
            rows = {j["job"]: j for j in lc.runs()["jobs"]}
            self.assertEqual(rows["done1"]["status"], "failed" if procs["done1"].returncode else "ok")
            self.assertEqual(rows["done1"]["last_line"], "12:00:01 ERROR: no checkpoint")
            self.assertIsNone(rows["done1"]["group"])
            self.assertEqual(rows["live1"]["status"], "starting")
            self.assertEqual(rows["live1"]["group"], jobs["live1"].pid)
            self.assertTrue(rows["live1"]["title"])
            with self.assertRaises(BadRequest):        # a running job is stopped, not dismissed
                lc.dismiss_job("live1")
            with self.assertRaises(NotFound):
                lc.dismiss_job("nope")
            self.assertTrue(lc.dismiss_job("done1")["dismissed"])
            self.assertNotIn("done1", {j["job"] for j in lc.runs()["jobs"]})
        finally:
            procs["live1"].kill()
            procs["live1"].wait(10)

    def test_delete_dry_run_then_real_with_and_without_data(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d1 = self._finished_run(lc, root, "20260101_000001_52_sensors_remote_config", export="sens_a")
        d2 = self._finished_run(lc, root, "20260101_000002_52_sensors_remote_config", export="sens_a", rc=1)
        info = lc.run_sizes(os.path.basename(d1))
        self.assertEqual(info["export_shared_with"], 1)                      # export reuse: d2 points to it too
        self.assertEqual([x["kind"] for x in info["data"]], ["bundle"])
        dry = lc.delete([os.path.basename(d1)], include_data=True, dry_run=True)
        self.assertTrue(dry["dry_run"] and dry["total_bytes"] > 2000 and os.path.isdir(d1))   # nothing removed
        res = lc.delete([os.path.basename(d1)], include_data=False, dry_run=False)
        self.assertEqual(len(res["runs"]), 1)
        self.assertFalse(os.path.exists(d1))
        self.assertTrue(os.path.isdir(os.path.join(root, "artifacts", "runs", "sens_a")))     # data kept
        lc.delete([os.path.basename(d2)], include_data=True, dry_run=False)
        self.assertFalse(os.path.exists(d2) or os.path.exists(os.path.join(root, "artifacts", "runs", "sens_a")))
        with self.assertRaises(BadRequest):
            lc.delete([], dry_run=True)
        self.assertEqual(lc.delete(["../../etc"], dry_run=True)["skipped"][0]["run"], "../../etc")

    def test_running_run_is_never_deleted_and_rerun_needs_saved_options(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d = os.path.join(lc.runs_root(), "20260101_000003_00_dry_run")
        os.makedirs(d)
        getpgid = L._getpgid
        group = getpgid(0) if getpgid is not None else os.getpid()
        with open(os.path.join(d, "pid"), "w") as f:
            f.write(f"{os.getpid()} {group}\n")     # this test process and its group: alive -> "running"
        if POSIX:
            res = lc.delete([os.path.basename(d)], dry_run=False)
            self.assertEqual(res["runs"], [])
            self.assertTrue(os.path.isdir(d) and res["skipped"])
        d2 = self._finished_run(lc, root, "20260101_000004_00_dry_run")
        with self.assertRaises(BadRequest):
            lc.rerun(os.path.basename(d2))                 # not started from Run Control: no saved options

    def _facts_run(self, lc: L.Launcher, root: str, name: str, params: dict[str, str] | None) -> str:
        """A finished scene facts run; ``params`` None = started in a terminal (no launch record)."""
        d = self._finished_run(lc, root, name)
        if params is not None:
            jid = "20260101_000000_abc123"
            with open(os.path.join(d, "env.txt"), "a", encoding="utf-8") as f:
                f.write(f"launch_job:    {jid}\n")
            os.makedirs(os.path.join(lc.runs_root(), "_launcher"), exist_ok=True)
            with open(os.path.join(lc.runs_root(), "_launcher", jid + ".json"), "w", encoding="utf-8") as f:
                json.dump({"job": jid, "command": "scene_facts", "params": params, "started": 1.0}, f)
        return name

    def test_a_scene_facts_run_says_its_mode_and_store(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        shutil.copy(os.path.join(WS, "commands", "64_scene_facts.sh"), os.path.join(root, "commands"))
        params = {"FACTS_MODE": "check", "FACTS_STORE": "/res/store", "FACTS_DATA": "/data/set", "FACTS_SPLIT": "TEST", "FACTS_SEQUENCES": "",
                  "FACTS_DATASET_NAME": "set_a", "FACTS_DATASET_VERSION": "14", "FACTS_LABELS": "label_dyo", "FACTS_WORKERS": "4", "NOT_A_PARAMETER": "x"}
        mine = self._facts_run(lc, root, "20260101_000005_64_scene_facts", params)
        term = self._facts_run(lc, root, "20260101_000006_64_scene_facts", None)
        other = os.path.basename(self._finished_run(lc, root, "20260101_000007_00_dry_run"))
        rows = {r["name"]: r for r in lc.runs()["runs"]}
        self.assertEqual(rows[mine]["facts"], {"mode": "check", "store": "/res/store", "data": "/data/set", "split": "TEST", "sequences": "", "name": "set_a", "version": "14", "labels": "label_dyo"})
        self.assertNotIn("facts", rows[term])                                  # no launch record and no command line
        with open(os.path.join(WS, "commands", "64_scene_facts.sh"), encoding="utf-8") as f:
            script = f.read()
        order = re.findall(r" (--(?:mode|data|store|split|dataset-name|dataset-version|labels|sequences|groups)) \"", script)
        self.assertEqual(order, ["--mode", "--data", "--store", "--split", "--dataset-name", "--dataset-version", "--labels", "--sequences", "--groups"])   # what the pattern reads
        for seqs in ("", "5"):
            with open(os.path.join(lc.runs_root(), term, "command.txt"), "w", encoding="utf-8") as f:
                f.write(f"python -I -B /ws/tools/sensor_state/scene_facts.py --mode try --data /data/my set --store /res/store --split TEST "
                        f"--dataset-name n --dataset-version 14 --sequences {seqs} --groups  --workers auto --python python\n")
            row = next(r for r in lc.runs()["runs"] if r["name"] == term)
            self.assertEqual(row["facts"], {"mode": "try", "store": "/res/store", "data": "/data/my set", "split": "TEST", "sequences": seqs, "name": "n", "version": "14"})
            self.assertFalse(row["rerun"])
        self.assertNotIn("facts", rows[other])
        got = lc.run_values(mine)
        self.assertEqual((got["command"], got["values"]["FACTS_WORKERS"]), ("scene_facts", "4"))
        self.assertNotIn("NOT_A_PARAMETER", got["values"])
        with self.assertRaises(BadRequest):
            lc.run_values(term)
        with self.assertRaises(NotFound):
            lc.run_values("../../etc")

    def _label_run(self, lc, root, name, out, rc=0, **more):
        """A label check of a terminal: its command line, its results folder and its report."""
        facts = {"check": "label_quality", "mode": "run", "split": "TRAIN", "labels": "all", "recordings": "", **more}
        d = self._finished_run(lc, root, f"{name}_66_dataset_check", rc=rc)
        with open(os.path.join(d, "command.txt"), "w", encoding="utf-8") as f:
            f.write(f"python -I -B /ws/tools/dataset_checks/run.py --check {facts['check']} --mode {facts['mode']} --data /data/my set --out {out} --split {facts['split']} --labels {facts['labels']} --recordings {facts['recordings']} --workers auto\n")
        folder = os.path.join(out, facts["check"])
        os.makedirs(folder, exist_ok=True)
        for path, doc in ((os.path.join(folder, "report.json"), {}), (os.path.join(d, "report", "dataset_check.json"), {"recordings_done": 1200, "recordings_chosen": 1250})):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(doc, f)
        return folder

    def test_the_data_quality_form_offers_the_finished_label_checks_only(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        for s in ("66_dataset_check.sh", "68_data_quality.sh"):
            shutil.copy(os.path.join(WS, "commands", s), os.path.join(root, "commands"))
        out = tmpdir()

        def field():
            return next(p for c in lc.catalog()["commands"] if c["id"] == "data_quality" for p in c["params"] if p["name"] == "DQ_RESULTS")
        none = field()
        self.assertEqual((none["choices"], none["default"]), ([""], ""))
        self.assertIn("Labels that contradict themselves", none["labels"][0])
        with self.assertRaises(BadRequest):
            lc.build("data_quality", {})
        self._label_run(lc, root, "2026_12_01_100000", os.path.join(out, "a"), mode="try")
        self._label_run(lc, root, "2026_12_01_110000", os.path.join(out, "b"), rc=1)                    # stopped
        self._label_run(lc, root, "2026_12_01_120000", os.path.join(out, "c"), check="basic_counts")
        self._label_run(lc, root, "2026_12_01_130000", os.path.join(out, "d"), labels="manual")          # a selection: it could only be refused
        self._label_run(lc, root, "2026_12_01_140000", os.path.join(out, "e"), recordings="1000")
        self.assertEqual(field()["choices"], [""])
        old = self._label_run(lc, root, "2026_12_02_100000", os.path.join(out, "old"))
        new = self._label_run(lc, root, "2026_12_03_100000", os.path.join(out, "new"))
        self._label_run(lc, root, "2026_12_04_100000", os.path.join(out, "new"))                        # the same folder, continued: one entry
        val = self._label_run(lc, root, "2026_12_05_100000", os.path.join(out, "val"), split="VAL")
        gone = self._label_run(lc, root, "2026_12_06_100000", os.path.join(out, "gone"))
        shutil.rmtree(gone)
        lc.remember("data_quality", {"DQ_RESULTS": old})                                                 # the last Start never hides a newer check
        got = field()
        self.assertEqual((got["choices"], got["default"], got["last"]), ([new, old, val], new, None))
        self.assertIn("2026-12-04 10:00, TRAIN, 1,200 of 1,250 recordings (new)", got["labels"][0])
        self.assertEqual(lc.build("data_quality", {})[2]["DQ_RESULTS"], new)
        self.assertEqual(lc.build("data_quality", {"DQ_RESULTS": old, "DQ_POLICY": ""})[2]["DQ_RESULTS"], old)
        with self.assertRaises(BadRequest):
            lc.build("data_quality", {"DQ_RESULTS": gone})

    def test_the_form_finds_an_old_label_check_behind_many_others_and_reads_each_run_once(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        for s in ("66_dataset_check.sh", "68_data_quality.sh"):
            shutil.copy(os.path.join(WS, "commands", s), os.path.join(root, "commands"))
        out = tmpdir()
        want = self._label_run(lc, root, "2026_12_01_100000", os.path.join(out, "old"))
        for i in range(60):
            self._label_run(lc, root, f"2026_12_02_10{i:02}00", os.path.join(out, "tries"), mode="try")
        live = self._label_run(lc, root, "2026_12_03_100000", os.path.join(out, "live"))
        code = os.path.join(lc.runs_root(), "2026_12_03_100000_66_dataset_check", "exit_code")
        os.remove(code)

        def offered():
            return next(p["choices"] for c in lc.catalog()["commands"] if c["id"] == "data_quality" for p in c["params"] if p["name"] == "DQ_RESULTS")
        self.assertEqual(offered(), [want])
        read = []
        real = L._read_head
        with mock.patch.object(L, "_read_head", lambda p, n=8192: (read.append(p), real(p, n))[1]), mock.patch.object(lc, "_run_row", side_effect=AssertionError("the full row is not needed")):
            self.assertEqual(offered(), [want])
            self.assertEqual([p for p in read if "66_dataset_check" in p], [])                            # a finished run is read once
            with open(code, "w", encoding="utf-8") as f:
                f.write("0\n")
            self.assertEqual(offered(), [live, want])                                                     # one that was running is looked at again
            self.assertEqual({os.path.basename(os.path.dirname(p)) for p in read if "66_dataset_check" in p}, {"2026_12_03_100000_66_dataset_check"})
        shutil.rmtree(os.path.dirname(code))
        self.assertEqual(offered(), [want])                                                               # deleted: not remembered
        with mock.patch.object(L, "DONE_ROWS_MAX", 5):
            lc._done_rows.clear()
            self.assertEqual(offered(), [want])
            self.assertLessEqual(len(lc._done_rows), 5)

    def test_a_row_says_when_the_run_ended(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d = self._finished_run(lc, root, "2026_12_07_100000_66_dataset_check")
        os.utime(os.path.join(d, "exit_code"), (2e9, 2e9))
        self.assertEqual(lc.runs()["runs"][0]["ended"], 2e9)
        os.remove(os.path.join(d, "exit_code"))
        self.assertIsNone(lc.runs()["runs"][0]["ended"])

    def test_a_data_quality_run_says_its_first_line_and_its_policy(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d = self._finished_run(lc, root, "2026_12_07_100000_68_data_quality", rc=3)
        for name, text in (("outcome.json", json.dumps({"kind": "warning", "headline": "NO LIST WRITTEN: why."})), ("report/data_quality.json", "{}"),
                           ("command.txt", "python -I -B /ws/tools/dataset_checks/_data_quality.py --results /r/my checks/label_quality --policy /p/my policy.toml --data  --dataset-name\n")):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        s = Server(root)
        s.app.ext_state["launcher"]["launcher"] = lc
        try:
            row = s.req("GET", "/api/x/launcher/runs")[1]["runs"][0]
            self.assertEqual((row["command"], row["status"], row["outcome"]["headline"]), ("data_quality", "failed", "NO LIST WRITTEN: why."))
            self.assertEqual(row["facts"], {"results": "/r/my checks/label_quality", "policy": "/p/my policy.toml"})
            self.assertEqual(row["report_files"], ["report/data_quality.json"])
            self.assertEqual(s.req("GET", f"/api/x/launcher/file?run={row['name']}&path=report/data_quality.json")[0], 200)
        finally:
            s.close()

    def test_the_options_of_a_run_are_behind_the_gate_of_the_setups(self):
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        name = self._facts_run(lc, root, "20260101_000005_64_scene_facts", {"FACTS_MODE": "try", "FACTS_STORE": "/res/store", "FACTS_DATA": "/data/set"})
        def app(host: str) -> Any:
            return type("A", (), {"bind_host": host, "ext_state": {"launcher": {"launcher": lc}}, "workspace_root": root})()
        with mock.patch.dict(os.environ):
            os.environ.pop("GTWB_ALLOW_LAUNCH", None)
            self.assertEqual(XL.handle(app("127.0.0.1"), "GET", ["runs"], {}, None)["runs"][0]["facts"]["store"], "/res/store")
            self.assertEqual(XL.handle(app("127.0.0.1"), "GET", ["run_values"], {"run": name}, None)["values"]["FACTS_DATA"], "/data/set")
            self.assertEqual(XL.handle(app("0.0.0.0"), "GET", ["runs"], {}, None)["runs"][0]["facts"], {"mode": "try"})
            lc.jobs["j"] = L.Job("j", "scene_facts", "64_scene_facts.sh", {"FACTS_MODE": "build", "FACTS_STORE": "/res/store"}, 0, 1.0, os.path.join(root, "none.out"), None)
            self.assertEqual(XL.handle(app("127.0.0.1"), "GET", ["runs"], {}, None)["jobs"][0]["facts"]["store"], "/res/store")
            self.assertEqual(XL.handle(app("0.0.0.0"), "GET", ["runs"], {}, None)["jobs"][0]["facts"], {"mode": "build"})
            with self.assertRaises(Forbidden):
                XL.handle(app("0.0.0.0"), "GET", ["run_values"], {"run": name}, None)
        for h in ({"Host": "127.0.0.1:8765", "Origin": "https://evil.example"}, {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "cross-site"}):
            with self.assertRaises(Forbidden):
                XL.route_guard(app("127.0.0.1"), "GET", ["run_values"], h)

    @unittest.skipUnless(POSIX, "starting commands needs POSIX process groups")
    def test_launched_run_gets_its_own_run_folder_and_can_be_rerun(self):
        root = fake_workspace('export HEARTBEAT_S="0"\n', script_body='. "$(dirname "$0")/_common.sh"\nlogged sh -c "echo done"\n')
        lc = L.Launcher(root)
        os.environ["RUN_DIR"] = "/tmp/the_workbench_run"      # what 60_workbench.sh leaves in the backend's env
        os.environ["LOG"] = "/tmp/the_workbench_run/log.txt"
        try:
            out = lc.start("dry_run", {"HEARTBEAT_S": "0"})
            row = None
            for _ in range(100):
                rows = [r for r in lc.runs()["runs"] if r.get("job") == out["job"]]
                if rows and rows[0]["status"] == "ok":
                    row = rows[0]
                    break
                time.sleep(0.1)
            self.assertIsNotNone(row, lc.runs())
            assert row is not None
            self.assertTrue(row["path"].startswith(lc.runs_root()) and row["rerun"])
            self.assertFalse(os.path.exists("/tmp/the_workbench_run"))
            again = lc.rerun(row["name"])
            self.assertNotEqual(again["job"], out["job"])
        finally:
            os.environ.pop("RUN_DIR", None)
            os.environ.pop("LOG", None)


class DataSource(unittest.TestCase):
    """The Source panel's lookup (owner request 2026-12-06: local / remote dataset per config, as loomy_browser)."""

    def test_answer_line_parsed(self):
        ok = L.parse_data_source('noise\nGTDEBUG_DATA_SOURCE {"config": "a", "remote": {"basepath": "x"}}\n', "", 0)
        self.assertEqual((ok["state"], ok["result"]["remote"]["basepath"]), ("ready", "x"))
        err = L.parse_data_source('GTDEBUG_DATA_SOURCE {"config": "a", "error": "ValueError: no loomy"}', "", 2)
        self.assertEqual((err["state"], err["error"]), ("error", "ValueError: no loomy"))
        none = L.parse_data_source("", "cannot import torch", 2)
        self.assertEqual(none["state"], "error")
        self.assertIn("cannot import torch", none["error"])

    def test_bad_names_refused(self):
        lc = L.Launcher(fake_workspace(), own_pgid=-1)
        with self.assertRaises(BadRequest):
            lc.data_source("cfg; rm -rf /")
        with self.assertRaises(BadRequest):
            lc.data_source("cfg", "/a\nb")
        with self.assertRaises(BadRequest):
            lc.data_source("cfg", "", "abc$(x)")

    @unittest.skipUnless(POSIX, "runs a script with sh")
    def test_lookup_runs_in_background_and_form_values_win(self):
        root = fake_workspace('export LOCAL_DATA_ROOT="/from/env_local"\nexport DS_CONFIG="from_env"\n')
        with open(os.path.join(root, "commands", LC.DATA_SOURCE_SCRIPT), "w", newline="\n") as f:
            f.write('. "$(dirname "$0")/_common.sh"\n'
                    'echo "GTDEBUG_DATA_SOURCE {\\"config\\": \\"$DS_CONFIG\\", \\"root\\": \\"$LOCAL_DATA_ROOT\\", '
                    '\\"sha\\": \\"$SPLIT_SHA\\"}"\n')
        lc = L.Launcher(root, own_pgid=-1)
        self.assertEqual(lc.data_source("cfg_a", "/mine", "abc1234")["state"], "probing")
        for _ in range(100):
            out = lc.data_source("cfg_a", "/mine", "abc1234")
            if out["state"] != "probing":
                break
            time.sleep(0.05)
        self.assertEqual(out["state"], "ready", out)
        self.assertEqual(out["result"], {"config": "cfg_a", "root": "/mine", "sha": "abc1234"})
        self.assertEqual(lc.data_source("cfg_a", "/mine", "abc1234", refresh=True)["state"], "probing")   # Check again

    def test_the_lookup_uses_the_model_python_of_the_newest_start(self):
        lc = L.Launcher(fake_workspace(), own_pgid=-1)
        self.assertEqual(lc._last_model_python(), "")
        ids = [c.id for c in LC.CATALOG if "model_env" in c.needs and not c.hidden
               and any(p.name == "GTVAL_PYTHON" for p in c.params)]
        lc.remember(ids[0], {"GTVAL_PYTHON": sys.executable})
        self.assertEqual(lc._last_model_python(), sys.executable)
        lc.remember(ids[0], {"GTVAL_PYTHON": "/no/such/python"})   # gone: the environment decides
        self.assertEqual(lc._last_model_python(), "")

    def test_a_crashing_probe_does_not_stay_probing(self):
        lc = L.Launcher(fake_workspace(), own_pgid=-1)
        entry = {"state": "probing", "config": "c", "data_root": "", "split_sha": "", "started": time.time()}
        lc._ds["k"] = entry
        lc._probe_data_source("k", "/no/such/dir/script.sh", entry)
        self.assertEqual(lc._ds["k"]["state"], "error")


class StoreInUse(unittest.TestCase):
    """Two live runs on one results store share its work files: the second Start is refused (facts builds and nights alike)."""

    def setUp(self) -> None:
        self.root = fake_workspace()
        self.lc = L.Launcher(self.root, own_pgid=-1)
        for name in ("63_overnight.sh", "64_scene_facts.sh", "65_take_run.sh"):
            shutil.copy(os.path.join(WS, "commands", name), os.path.join(self.root, "commands"))
        self.data = tmpdir()
        self.store = os.path.join(tmpdir(), "store")

    def live(self, command: str, **values: str) -> None:
        prefix = "FACTS_" if command == "scene_facts" else "NIGHT_"
        job = L.Job("j1", command, LC.BY_ID[command].script, {prefix + k: v for k, v in values.items()}, 0, time.time(), os.path.join(self.root, "none.out"), None)
        self.proc = mock.Mock()
        self.proc.poll.return_value = None
        job.proc = self.proc
        self.lc.jobs = {"j1": job}

    def start(self, command: str, force: bool = False, **values: str) -> dict:
        prefix = "FACTS_" if command == "scene_facts" else "NIGHT_"
        started = mock.Mock(pid=1)
        with mock.patch.object(L, "posix_ok", return_value=(True, "")), mock.patch.object(L.procrun, "start", return_value=started) as go:
            try:
                return self.lc.start(command, {prefix + k: v for k, v in {"DATA": self.data, **values}.items()}, force=force)
            except BadRequest:
                go.assert_not_called()
                raise

    def test_the_same_store_is_refused_by_name_also_with_force(self):
        self.live("scene_facts", MODE="build", STORE=self.store)
        same = os.path.join(os.path.dirname(self.store), "x", "..", "store") + os.sep
        for command, mode in (("scene_facts", "build"), ("overnight", "night"), ("overnight", "check")):
            with self.assertRaises(BadRequest) as err:
                self.start(command, force=True, MODE=mode, STORE=same)
            self.assertIn("in use by Build scene facts", str(err.exception))
            self.assertNotIn("already running", str(err.exception))       # the form offers "start anyway" for that text
        self.live("overnight", MODE="night", STORE=self.store, RUN_NAME="model_b")
        with self.assertRaises(BadRequest):
            self.start("scene_facts", MODE="build", STORE=self.store)

    def test_other_stores_checks_and_ended_runs_do_not_block(self):
        self.live("scene_facts", MODE="build", STORE=self.store)
        self.start("scene_facts", MODE="build", STORE=self.store + "_2")
        self.assertEqual(self.lc.form_memory()["last"]["scene_facts"]["FACTS_STORE"], self.store + "_2")   # the form remembers a Start
        self.live("scene_facts", MODE="build", STORE=self.store)
        self.start("scene_facts", MODE="check", STORE=self.store)         # writes nothing
        self.live("scene_facts", MODE="build", STORE=self.store)
        self.start("overnight", MODE="rehearse", STORE=self.store)        # its own folder
        self.live("scene_facts", MODE="check", STORE=self.store)
        self.start("scene_facts", MODE="build", STORE=self.store)
        self.live("scene_facts", MODE="build", STORE=self.store)
        self.proc.poll.return_value = 0
        self.start("overnight", MODE="night", STORE=self.store)

    def test_a_rehearsal_of_the_same_store_with_a_slash_at_its_end_is_refused(self):
        self.live("overnight", MODE="rehearse", STORE=self.store + "/")
        with self.assertRaises(BadRequest):
            self.start("overnight", MODE="rehearse", STORE=self.store)

    def test_a_run_that_has_its_folder_but_no_pid_file_yet_counts(self):
        self.live("overnight", MODE="night", STORE=self.store)
        d = os.path.join(self.lc.runs_root(), "20260101_000001_63_overnight")
        os.makedirs(d)
        self.lc.jobs["j1"].run_dir = d
        self.assertEqual(self.lc.runs()["runs"][0]["status"], "unknown")
        with self.assertRaises(BadRequest) as err:
            self.start("overnight", MODE="night", STORE=self.store)
        self.assertIn("20260101_000001_63_overnight", str(err.exception))

    def test_a_start_that_hangs_blocks_only_starts_on_a_store_and_not_for_ever(self):
        with self.lc._start_lock, mock.patch.object(L, "START_WAIT_S", 0.01):
            with self.assertRaises(BadRequest) as err:
                self.start("overnight", MODE="night", STORE=self.store)
            self.assertIn("nothing was started", str(err.exception))
            with mock.patch.object(L, "posix_ok", return_value=(True, "")), mock.patch.object(L.procrun, "start", return_value=mock.Mock(pid=1)) as go:
                self.lc.start("dry_run", {})
            go.assert_called_once()

    def test_a_dead_run_whose_number_another_process_has_now_does_not_block(self):
        d = os.path.join(self.lc.runs_root(), "20260101_000001_63_overnight")
        os.makedirs(d)
        with open(os.path.join(d, "pid"), "w", encoding="utf-8") as f:
            f.write("4242 4242\n")
        with open(os.path.join(d, "command.txt"), "w", encoding="utf-8") as f:
            f.write("".join(f"# {n}={ {'mode': 'night', 'store': self.store}.get(g, '')}\n" for g, n in LC.RUN_FACTS["overnight"].items()))
        proc = tmpdir()
        os.makedirs(os.path.join(proc, "4242"))
        with mock.patch.object(L, "PROC", proc), mock.patch.object(L, "_alive_group", return_value=True), mock.patch.object(L, "_alive_pid", return_value=True):
            for words, status in ((None, "running"), (b"", "running"), (b"sh\0/ws/commands/63_overnight.sh\0", "running"), (b"/usr/sbin/sshd\0-D\0", "lost")):
                if words is not None:
                    with open(os.path.join(proc, "4242", "cmdline"), "wb") as fb:
                        fb.write(words)
                self.assertEqual(self.lc.runs()["runs"][0]["status"], status, words)
                if status == "running":
                    with self.assertRaises(BadRequest):
                        self.start("overnight", MODE="night", STORE=self.store)
            self.start("overnight", MODE="night", STORE=self.store)

    def test_which_folder_a_run_writes_to(self):
        def of(command: str, mode: str, run: str = "") -> str:
            return LC.written_store(command, {"mode": mode, "store": "/s", "run": run})
        self.assertEqual([of("scene_facts", m) for m in ("check", "try", "build")], ["", "/s_rehearsal", "/s"])
        self.assertEqual([of("overnight", m, "night") for m in ("rehearse", "night", "check", "export", "status", "tune")], ["/s_rehearsal", "/s", "/s", "/s", "", ""])
        self.assertEqual(of("overnight", "rehearse", "model_b"), "/s_model_b_rehearsal")
        self.assertEqual([LC.written_store("overnight", {"mode": "rehearse", "store": s}) for s in ("/s/", "/")], ["/s_rehearsal", "/_rehearsal"])
        linked = {"store": "/r/model_b", "base": "/s", "run": "model_b"}   # a results folder belongs to one model
        self.assertEqual([LC.written_store("overnight", {**linked, "mode": m}) for m in ("rehearse", "night", "status")], ["/r/model_b_rehearsal", "/r/model_b", ""])
        self.assertEqual(LC.written_store("scene_facts", {"mode": "try", "store": "/s/"}), "/s/_rehearsal")   # that script appends to the text
        self.assertEqual(LC.written_store("scene_facts", {"mode": "build", "store": "/r/scene_facts/"}), "/r")   # shared by the runs in /r: a night there may build them too
        self.assertEqual(LC.written_store("metrics", {"store": "/s"}), "")


class NightForm(unittest.TestCase):
    def test_a_night_of_a_terminal_says_what_it_works_on(self):
        with open(os.path.join(WS, "commands", "63_overnight.sh"), encoding="utf-8") as f:
            script = f.read()
        self.assertEqual(re.findall(r"# (NIGHT_\w+)=%s", script), list(LC.RUN_FACTS["overnight"].values()))   # what the pattern reads, in its order
        root = fake_workspace()
        lc = L.Launcher(root, own_pgid=-1)
        d = os.path.join(lc.runs_root(), "20260101_000008_63_overnight")
        os.makedirs(d)
        want = {"mode": "rehearse", "store": "/res/my store", "data": "/data/set", "split": "TEST", "name": "set_a", "version": "14", "labels": "label_dyo", "run": "night", "base": "/res/facts", "runs": "resume", "config": "config_a"}
        with open(os.path.join(d, "command.txt"), "w", encoding="utf-8") as f:
            f.write("".join(f"# {n}={want[g]}\n" for g, n in LC.RUN_FACTS["overnight"].items()) + "python -I -B /ws/tools/sensor_state/overnight.py --rehearse\n")
        shutil.copy(os.path.join(WS, "commands", "63_overnight.sh"), os.path.join(root, "commands"))
        self.assertEqual(lc.runs()["runs"][0]["facts"], want)
        # the run says itself which folder it made below the chosen one; a file that is being written says nothing yet
        for text, more in (('{"store": "/res/my store/20260101_000008", "base": "/res/facts"}', {"folder": "/res/my store/20260101_000008", "folder_base": "/res/facts"}), ('{"sto', {}), ("[1]", {})):
            with open(os.path.join(d, "results_folder.json"), "w", encoding="utf-8") as f:
                f.write(text)
            self.assertEqual(lc.runs()["runs"][0]["facts"], {**want, **more})
        # where it stands: only while it runs, and never from a file that is damaged or of another version
        for text, out in (('{"version": 1, "steps": [], "done": 3}', {"version": 1, "steps": [], "done": 3}), ('{"ver', None), ('{"version": 2, "steps": []}', None), ("[1]", None)):
            with open(os.path.join(d, "progress.json"), "w", encoding="utf-8") as f:
                f.write(text)
            self.assertEqual(lc._progress(d), out)
        self.assertIsNone(lc.runs()["runs"][0]["progress"])
        # how it ended, in its own words
        with open(os.path.join(d, "exit_code"), "w", encoding="utf-8") as f:
            f.write("1")
        for text, out in (('{"kind": "warning", "headline": "finished, 1 warning"}', {"kind": "warning", "headline": "finished, 1 warning"}), ('{"ki', None), ("[1]", None)):
            with open(os.path.join(d, "outcome.json"), "w", encoding="utf-8") as f:
                f.write(text)
            self.assertEqual(lc.runs()["runs"][0]["outcome"], out)

    def test_the_form_is_told_where_a_start_would_write(self):
        root = fake_workspace()
        for name in ("63_overnight.sh", "65_take_run.sh"):
            shutil.copy(os.path.join(WS, "commands", name), os.path.join(root, "commands"))
        lc = L.Launcher(root, own_pgid=-1)
        data = os.path.join(root, "data").replace(os.sep, "/")
        os.makedirs(data)
        ck = data + "/a.ckpt"
        with open(ck, "w", encoding="utf-8") as f:
            f.write("x")
        v = {"NIGHT_MODE": "night", "NIGHT_DATA": data, "NIGHT_STORE": data + "/results", "NIGHT_CHECKPOINT": ck}
        got = lc.results_folder("overnight", v)
        self.assertEqual(got["kind"], "new")
        self.assertIn("results", got["text"])
        self.assertEqual(lc.results_folder("overnight", {**v, "NIGHT_MODE": "rehearse"}), {})
        # a tuning works in a temporary folder: none is asked for, and one that was filled in is not sent
        _c, _argv, env = lc.build("overnight", {"NIGHT_MODE": "tune", "NIGHT_DATA": data, "NIGHT_CHECKPOINT": ck})
        self.assertEqual((env["NIGHT_STORE"], env["NIGHT_TUNE_MINUTES"], env["NIGHT_WORKERS"]), ("", "90", "auto"))
        self.assertEqual(lc.build("overnight", {**v, "NIGHT_MODE": "tune"})[2]["NIGHT_STORE"], "")
        # Tune measures by default, a night only when asked; each has its own switch and the other one is not sent as on
        self.assertEqual((env["NIGHT_TUNE_LOOK"], env.get("RUN_PROFILER") == "1"), ("1", False))
        night = lc.build("overnight", {**v, "RUN_PROFILER": "short", "NIGHT_TUNE_LOOK": "1"})[2]
        self.assertEqual((night["RUN_PROFILER"], night.get("NIGHT_TUNE_LOOK") == "1"), ("short", False))
        for old, now in {"0": "basic", "1": "full", "": ""}.items():   # "run again" of a run of an older version
            self.assertEqual(lc.build("overnight", {**v, "RUN_PROFILER": old})[2]["RUN_PROFILER"], now)
        with self.assertRaises(BadRequest):   # Tune always measures
            lc.build("overnight", {**v, "NIGHT_MODE": "tune", "NIGHT_TUNE_LOOK": "0"})
        with self.assertRaises(BadRequest):
            lc.build("overnight", {**v, "NIGHT_STORE": ""})
        self.assertFalse(os.path.exists(data + "/results"))   # asking makes nothing

    def test_runs_of_before_and_after_the_labels_setting_are_read(self):
        new = "scene_facts.py --mode build --data /d --store /s --split TEST --dataset-name n --dataset-version 14 --labels label_dyo --sequences  --groups  --workers"
        for line, labels in ((new, "label_dyo"), (new.replace("--labels label_dyo ", ""), None)):
            m = LC.RUN_FACTS_LINE["scene_facts"].search(line)
            assert m
            self.assertEqual((m["version"], m["labels"], m["sequences"]), ("14", labels, ""))
        old = "".join(f"# {n}=x\n" for g, n in LC.RUN_FACTS["overnight"].items() if g not in ("labels", "base", "runs", "config"))
        m = LC.RUN_FACTS_LINE["overnight"].search(old)
        assert m
        self.assertIsNone(m["labels"])
        self.assertIsNone(m["base"])
        self.assertIsNone(m["runs"])

    def test_taking_a_run_over_checks_its_fields_and_says_what_it_worked_on(self):
        root = fake_workspace()
        shutil.copy(os.path.join(WS, "commands", "65_take_run.sh"), os.path.join(root, "commands"))
        lc = L.Launcher(root, own_pgid=-1)
        store = os.path.join(root, "store").replace(os.sep, "/")
        os.makedirs(store)
        good = {"TAKE_FROM": store, "TAKE_RUN": "0a" * 16, "TAKE_STORE": store + "_results/b", "TAKE_BASE": store}
        _c, _argv, env = lc.build("take_run", good)
        self.assertEqual({k: env[k] for k in ("TAKE_MODE", *good)}, {"TAKE_MODE": "take", **good})
        self.assertEqual(lc.build("take_run", {**good, "TAKE_MODE": "match", "TAKE_FROM": ""})[2]["TAKE_FROM"], "")   # not needed any more
        for bad in ({"TAKE_RUN": "--base=/etc"}, {"TAKE_RUN": "a b"}, {"TAKE_RUN": ""}, {"TAKE_STORE": "/x\n/y"}, {"TAKE_MODE": "delete"}, {"TAKE_FROM": ""}, {"TAKE_BASE": ""}, {"TAKE_BASE": store + "/gone"}):
            with self.assertRaises(BadRequest, msg=str(bad)):
                lc.build("take_run", {**good, **bad})
        self.assertEqual(LC.written_store("take_run", {"mode": "take", "store": "/s_results/b/", "base": "/s"}), "/s_results/b")
        line = "python -I -B /ws/tools/sensor_state/take_run.py --mode take --run r1 --store /s results/b --base /s --from /s --python /v/python"
        m = LC.RUN_FACTS_LINE["take_run"].search(line)
        assert m
        self.assertEqual(m.groupdict(), {"mode": "take", "run": "r1", "store": "/s results/b", "base": "/s", "from": "/s"})

    def test_the_night_can_name_everything_the_scene_facts_were_built_with(self):
        def names(cid, prefix):
            return {p.name.removeprefix(prefix) for p in LC.BY_ID[cid].params if p.name.startswith(prefix)}
        need = {"DATA", "STORE", "SPLIT", "DATASET_NAME", "DATASET_VERSION", "LABELS"}   # one missing: the night would not find the facts
        self.assertLessEqual(need, names("scene_facts", "FACTS_"))
        self.assertLessEqual(need, names("overnight", "NIGHT_"))

    def test_the_evaluation_range_of_the_night_is_an_optional_number(self):
        """Empty: as the evaluator's settings say."""
        lc = L.Launcher(WS, own_pgid=-1)
        p = next(x for x in LC.BY_ID["overnight"].params if x.name == "NIGHT_EVAL_RANGE")
        self.assertEqual((p.kind, p.default, p.advanced), ("int", "", True))
        self.assertEqual([lc.check_value(p, x) for x in ("", "100")], ["", "100"])
        for bad in ("0", "1001", "100 m", "1;2", "$(x)", "--store=x"):
            with self.assertRaises(BadRequest, msg=bad):
                lc.check_value(p, bad)

    def test_the_training_run_id_of_the_night_is_checked(self):
        """It comes from the browser and is written into the results: only a run id as Model Forensic takes it."""
        p = next(x for x in LC.BY_ID["overnight"].params if x.name == "NIGHT_TRAINING_RUN")
        check = LC.VALUE_CHECKS[p.kind]
        for good in ("lane_v7", "workspace:3f9a12c0-4b7e"):
            self.assertEqual(check(good), good)
        for bad in ("../x", "a/b", "a b", "-x", "--store=x", "x;y", "$(x)", "a:b:c", "a\nb", "x" * 129):
            with self.assertRaises(ValueError, msg=bad):
                check(bad)
        from gtwb_integ_ref.mf_bridge.runs import RUN_ID_RE
        self.assertEqual(LC.TRAINING_RUN_RE.pattern, RUN_ID_RE.pattern)
        with open(os.path.join(WS, "tools", "sensor_state", "overnight.py"), encoding="utf-8") as fh:
            self.assertIn(RUN_ID_RE.pattern, fh.read())   # the night runs without the workbench: its own copy


CFG = LC.CONFIGS[0]


def setups_workspace() -> tuple[str, str, str]:
    """A workspace with every catalog script, a fake checkpoint file and a data folder (all under tmpdir)."""
    ws = fake_workspace()
    for c in LC.CATALOG:
        shutil.copy(os.path.join(WS, "commands", c.script), os.path.join(ws, "commands"))
    ck = os.path.join(ws, "models", "exp1", "checkpoints", "a.ckpt")
    os.makedirs(os.path.dirname(ck))
    with open(ck, "w", encoding="utf-8") as fh:
        fh.write("x")
    root = os.path.join(ws, "data", "loomy_local")
    os.makedirs(root)
    return ws, ck, root


def start_record(lc: L.Launcher, cid: str, values: dict[str, str]) -> dict[str, str]:
    """What start() does after a successful launch: check the values, then remember them with the checked values."""
    _c, _argv, env = lc.build(cid, values)
    lc.remember(cid, values, env)
    return env


class RecentSetups(unittest.TestCase):
    def test_roles_are_tagged_on_every_visible_command(self):
        roles = set(L.SETUP_ROLES + L.CARD_ROLES)
        for c in LC.CATALOG:
            seen = [p.role for p in c.params if p.role]
            once = [r for r in seen if r != "profile"]   # Tune and the nights have a field each, never both at once
            self.assertEqual(len(once), len(set(once)), f"{c.id}: a role twice")
            self.assertTrue(set(seen) <= roles, c.id)
            if c.hidden:
                continue
            for p in c.params:
                if p.kind == "config":
                    self.assertEqual(p.role, "config", f"{c.id}.{p.name}")
                if p.name.endswith("CHECKPOINT_PATH"):
                    self.assertEqual(p.role, "checkpoint", f"{c.id}.{p.name}")
                if p.kind == "choice" and p.name.endswith("_DATA"):
                    self.assertEqual(p.role, "source", f"{c.id}.{p.name}")
                if p.kind == "sha":
                    self.assertEqual(p.role, "split_sha", f"{c.id}.{p.name}")
        self.assertEqual(set(LC.FIXED_SOURCE) - {c.id for c in LC.CATALOG}, set())

    def test_evaluate_records_absolute_checkpoint_and_local_root_only_for_local(self):
        ws, ck, root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        vals = {"EVAL_CONFIG": CFG, "EVAL_CHECKPOINT_PATH": ck, "EVAL_DATA": "local", "LOCAL_DATA_ROOT": root,
                "EVAL_SPLIT": "VAL", "SPLIT_SHA": "abcdef1"}
        env = start_record(lc, "eval_capture", vals)
        (s,) = lc.form_memory()["setups"]
        self.assertEqual((s["config"], s["source"], s["split"], s["split_sha"]), (CFG, "local", "VAL", "abcdef1"))
        self.assertEqual((s["checkpoint"], s["data_root"]), (env["EVAL_CHECKPOINT_PATH"], env["LOCAL_DATA_ROOT"]))
        self.assertTrue(os.path.isabs(s["checkpoint"]) and os.path.isabs(s["data_root"]))
        start_record(lc, "eval_capture", {**vals, "EVAL_DATA": "remote"})   # the root is typed but not used
        mem = lc.form_memory()
        self.assertEqual([(x["source"], x["data_root"]) for x in mem["setups"]], [("remote", ""), ("local", env["LOCAL_DATA_ROOT"])])
        self.assertEqual(mem["source_by_config"][CFG]["source"], "remote")
        self.assertIn("eval_capture", mem["last_at"])
        start_record(lc, "eval_capture", vals)                               # same combination again
        (top, other) = lc.form_memory()["setups"]
        self.assertEqual((top["source"], top["uses"], other["uses"]), ("local", 2, 1))

    def test_default_checkpoint_is_a_setup_of_its_own_and_an_unreadable_memory_survives_a_start(self):
        ws, _ck, _root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        start_record(lc, "eval_capture", {"EVAL_CONFIG": CFG, "EVAL_DATA": "remote"})          # env.local.sh default
        start_record(lc, "sensors_remote", {"SENSOR_CONFIG": CFG})                              # no checkpoint field
        mem = lc.form_memory()
        self.assertEqual({(s["checkpoint"], s["checkpoint_role"]) for s in mem["setups"]}, {("", True), ("", False)})
        by_cmd = {s["commands"][0]: s for s in mem["setups"]}
        _fits, _why, applies = L.setup_fit(LC.BY_ID["eval_capture"], by_cmd["sensors_remote"])
        self.assertNotIn("checkpoint", applies)
        _fits, _why, applies = L.setup_fit(LC.BY_ID["validate"], by_cmd["eval_capture"])
        self.assertIn("checkpoint", applies)
        before = M.load(os.path.join(lc.runs_root(), "_launcher", L.FORM_MEMORY))
        with mock.patch("builtins.open", side_effect=PermissionError("denied")):
            lc.remember("eval_capture", {"EVAL_CONFIG": CFG}, {"EVAL_CONFIG": CFG})             # logged, never raised
        self.assertEqual(lc.form_memory()["setups"], before["setups"])
        # split SHAs are only replaced by a command that has them
        start_record(lc, "eval_capture", {"EVAL_CONFIG": CFG, "EVAL_DATA": "remote", "SPLIT_SHA": "abcdef1"})
        start_record(lc, "eval_capture", {"EVAL_CONFIG": CFG, "EVAL_DATA": "remote", "SPLIT_SHA": ""})
        eval_setup = next(s for s in lc.form_memory()["setups"] if s["commands"][0] == "eval_capture")
        self.assertEqual(eval_setup["split_sha"], "")

    def test_a_preset_records_no_setup_but_the_last_values(self):
        ws, ck, _root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        start_record(lc, "validate", {"VAL_PRESET": "gt_remote", "VAL_CHECKPOINT_PATH": ck, "VAL_CHECK": "dry_run"})
        mem = lc.form_memory()
        self.assertEqual(mem["setups"], [])
        self.assertEqual(mem["last"]["validate"]["VAL_PRESET"], "gt_remote")
        start_record(lc, "validate", {"VAL_PRESET": "", "VAL_CONFIG": CFG, "VAL_CHECKPOINT_PATH": ck, "VAL_CHECK": "quick"})
        (s,) = lc.form_memory()["setups"]
        self.assertEqual((s["config"], s["source"], s["commands"]), (CFG, "remote", ["validate"]))

    def test_commands_with_a_fixed_source_and_the_mirror(self):
        ws, _ck, root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        start_record(lc, "sensors_local", {"SENSOR_CONFIG": CFG, "LOCAL_DATA_ROOT": root})
        start_record(lc, "sensors_remote", {"SENSOR_CONFIG": CFG, "REMOTE_SPLIT": "VAL"})
        start_record(lc, "mirror_split", {"MIRROR_CONFIG": CFG, "REMOTE_SPLIT": "TEST"})
        mem = lc.form_memory()
        self.assertEqual([(s["source"], s["checkpoint"], s["commands"]) for s in mem["setups"]],
                         [("", "", ["mirror_split"]), ("remote", "", ["sensors_remote"]), ("local", "", ["sensors_local"])])
        self.assertEqual(mem["source_by_config"][CFG]["source"], "remote")   # the newest source known for the config
        start_record(lc, "sensors_local", {"SENSOR_CONFIG": CFG, "LOCAL_DATA_ROOT": root})
        sbc = lc.form_memory()["source_by_config"][CFG]
        self.assertEqual((sbc["source"], sbc["data_root"]), ("local", os.path.join(root)))
        before = lc.form_memory()
        start_record(lc, "dry_run", {})                                       # no config or checkpoint: no setup
        self.assertEqual(len(lc.form_memory()["setups"]), len(before["setups"]))

    def test_catalog_has_roles_last_at_and_source_memory(self):
        ws, ck, _root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        start_record(lc, "validate", {"VAL_CONFIG": CFG, "VAL_CHECKPOINT_PATH": ck, "VAL_DATA": "local"})
        cat = lc.catalog()
        val = next(c for c in cat["commands"] if c["id"] == "validate")
        self.assertEqual({p["name"]: p["role"] for p in val["params"] if p["role"]},
                         {"VAL_CONFIG": "config", "VAL_DATA": "source", "VAL_SPLIT": "split", "VAL_CHECKPOINT_PATH": "checkpoint",
                          "SPLIT_SHA": "split_sha", "LOCAL_DATA_ROOT": "data_root", "RUN_PROFILER": "profile"})
        self.assertIsInstance(val["last_at"], float)
        self.assertIsNone(next(c for c in cat["commands"] if c["id"] == "eval_capture")["last_at"])
        self.assertEqual(cat["source_by_config"][CFG]["source"], "local")
        self.assertEqual(cat["migrated"], {})

    def test_setup_paths_are_browse_roots(self):
        ws, ck, _root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        mem = M.empty()
        M.record_setup(mem, config=CFG, checkpoint=ck, source="remote", data_root="", split="TEST", split_sha="",
                       command_id="eval_capture", now=1.0)
        M.save(os.path.join(lc.runs_root(), "_launcher", L.FORM_MEMORY), mem)
        self.assertEqual(lc.form_memory()["recent"], {})                       # only the setup knows the path
        paths = {os.path.normcase(os.path.normpath(r["path"])) for r in lc.browse_roots()["roots"]}
        self.assertTrue({os.path.normcase(os.path.normpath(os.path.dirname(ck))),
                         os.path.normcase(os.path.normpath(os.path.join(ws, "models", "exp1")))} & paths, paths)

    def test_setups_route_status_fit_pin_forget_import(self):
        ws, ck, root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        mirror = {"EVAL_CONFIG": CFG, "EVAL_CHECKPOINT_PATH": ck, "EVAL_DATA": "mirror", "EVAL_SPLIT": "VAL"}
        start_record(lc, "eval_capture", mirror)
        start_record(lc, "eval_capture", {**mirror, "EVAL_DATA": "local", "LOCAL_DATA_ROOT": root})
        s = Server(ws)
        s.app.ext_state["launcher"]["launcher"] = lc
        try:
            st, got = s.req("GET", "/api/x/launcher/setups?command=validate")
            self.assertEqual(st, 200, got)
            by_src = {i["source"]: i for i in got["items"]}
            self.assertFalse(by_src["mirror"]["fits"])
            self.assertEqual(by_src["mirror"]["why"], "'Validate a checkpoint' has no Mirror source")
            self.assertTrue(by_src["local"]["fits"])
            self.assertEqual(by_src["local"]["status"], {"checkpoint": "ok", "data_root": "ok", "scene": "n/a"})
            self.assertEqual(by_src["mirror"]["status"], {"checkpoint": "ok", "data_root": "n/a", "scene": "n/a"})
            self.assertEqual(by_src["local"]["applies"], ["config", "checkpoint", "source", "data_root", "split", "split_sha"])
            st, got = s.req("GET", "/api/x/launcher/setups?command=sensors_remote")
            self.assertIn("'Sensor data, remote' always reads Azure (remote) data", {i["why"] for i in got["items"]})
            self.assertEqual(s.req("GET", "/api/x/launcher/setups?command=update")[0], 404)
            self.assertEqual(s.req("GET", "/api/x/launcher/setups?command=nope")[0], 404)
            local_id = by_src["local"]["id"]
            os.remove(ck)
            lc._path_status = M.PathStatus(ttl_s=0.0)
            st, got = s.req("GET", "/api/x/launcher/setups?command=eval_capture")
            self.assertEqual({i["status"]["checkpoint"] for i in got["items"]}, {"missing"})
            # pin / unpin / limit
            st, got = s.req("POST", "/api/x/launcher/setups/pin", {"id": local_id, "pinned": True})
            self.assertEqual((st, got["item"]["pinned"]), (200, True))
            st, got = s.req("GET", "/api/x/launcher/setups?command=eval_capture")
            self.assertEqual(got["items"][0]["id"], local_id)                  # pinned first
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/pin", {"id": "nope", "pinned": True})[0], 404)
            # forget one, then all (the pinned one stays)
            other = next(i["id"] for i in got["items"] if i["id"] != local_id)
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/forget", {"id": other})[1]["removed"], 1)
            start_record(lc, "validate", {"VAL_CONFIG": CFG, "VAL_CHECKPOINT_PATH": __file__})
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/forget", {"all": True})[1]["removed"], 1)
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/forget", {})[0], 400)
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/forget", {"all": True, "pinned_too": True})[1]["removed"], 1)
            # import: only unknown configs, once flagged
            st, got = s.req("POST", "/api/x/launcher/setups/import", {"source_by_config": {CFG: "mirror", "other_cfg": "local", "bad name": "local"}})
            self.assertEqual((st, got["imported"]), (200, 1))                  # CFG is already remembered
            self.assertEqual(lc.catalog()["migrated"], {L.MIGRATED_SOURCES: True})
            self.assertEqual(lc.catalog()["source_by_config"]["other_cfg"]["source"], "local")
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/import", {"source_by_config": [1]})[0], 400)
            too_many = {f"c{i}": "local" for i in range(M.SOURCE_MAX + 1)}
            self.assertEqual(s.req("POST", "/api/x/launcher/setups/import", {"source_by_config": too_many})[0], 400)
        finally:
            s.close()

    def test_pin_limit_is_a_400(self):
        ws, _ck, _root = setups_workspace()
        lc = L.Launcher(ws, own_pgid=-1)
        mem = M.empty()
        ids = [M.record_setup(mem, config=CFG, checkpoint=f"/ck/{n}.ckpt", source="remote", data_root="", split="TEST",
                              split_sha="", command_id="eval_capture", now=float(n))["id"] for n in range(M.SETUPS_PIN_MAX + 1)]
        M.save(os.path.join(lc.runs_root(), "_launcher", L.FORM_MEMORY), mem)
        for sid in ids[:M.SETUPS_PIN_MAX]:
            lc.pin_setup(sid, True)
        with self.assertRaises(BadRequest):
            lc.pin_setup(ids[-1], True)

    def test_route_guard_refuses_cross_origin_setups(self):
        app = type("A", (), {"bind_host": "127.0.0.1"})()
        for route in (["setups"], ["setups", "pin"], ["setups", "forget"], ["setups", "import"]):
            XL.route_guard(app, "GET", route, _H({"Host": "127.0.0.1:8765"}))
            for h in ({"Host": "127.0.0.1:8765", "Origin": "https://evil.example"},
                      {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "cross-site"},
                      {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "same-site"}):
                with self.assertRaises(Forbidden, msg=f"{route} {h}"):
                    XL.route_guard(app, "GET", route, _H(h))
            XL.route_guard(app, "GET", route, _H({"Host": "127.0.0.1:8765", "Origin": "http://localhost:8765",
                                                  "Sec-Fetch-Site": "same-origin"}))

    def test_changing_setups_needs_a_loopback_bound_server(self):
        ws, _ck, _root = setups_workspace()
        app = type("A", (), {"bind_host": "0.0.0.0", "ext_state": {"launcher": {"launcher": L.Launcher(ws, own_pgid=-1)}},
                             "workspace_root": ws})()
        old = os.environ.pop("GTWB_ALLOW_LAUNCH", None)
        try:
            for route, body in (("setups/pin", {"id": "x"}), ("setups/forget", {"all": True}),
                                ("setups/import", {"source_by_config": {}})):
                with self.assertRaises(Forbidden, msg=route):
                    XL.handle(app, "POST", list(route.split("/")), {}, json.dumps(body).encode())
            got = XL.handle(app, "GET", ["setups"], {"command": "validate"}, None)   # paths: the browser's gate
            self.assertEqual(got["items"], [])
            self.assertIn("loopback", got["reason"])
        finally:
            if old is not None:
                os.environ["GTWB_ALLOW_LAUNCH"] = old

    def test_the_memory_file_is_git_ignored(self):
        git = shutil.which("git")
        if git is None:
            self.skipTest("git is not installed")
        rel = "artifacts/command_runs/_launcher/form_memory.json"
        r = subprocess.run([git, "check-ignore", "-q", rel], cwd=WS, check=False, capture_output=True)
        if r.returncode == 128:
            self.skipTest("not a git work tree")
        self.assertEqual(r.returncode, 0, "form_memory.json holds checkpoint paths: it must stay git-ignored")


class DefaultSetupTests(unittest.TestCase):
    """1v5r trifocal is the default of every form; mono 1v5r and the lidar GT config stay selectable."""

    def test_default_and_choices(self):
        self.assertEqual(LC.CONFIGS[0], "sparse_detection_temporal_1v5r_loomy_trifocal")
        self.assertIn("sparse_detection_temporal_1v5r_loomy", LC.CONFIGS)
        self.assertIn("sparse_detection_temporal_ground_truth_loomy", LC.CONFIGS)
        for c in LC.CATALOG:
            for p in c.params:
                if p.kind == "config":
                    self.assertEqual(p.default, LC.CONFIGS[0], f"{c.id}.{p.name}")
                    self.assertEqual(p.choices, LC.CONFIGS)

    def test_gt_presets_stay(self):
        presets = [p for c in LC.CATALOG for p in c.params if p.kind == "preset"]
        self.assertTrue(any("gt_local_testdata" in p.choices for p in presets))
        self.assertTrue(any(c.script == "30_quick_gt_local_testdata.sh" for c in LC.CATALOG))

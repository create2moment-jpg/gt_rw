"""W34 Run Control (/api/x/launcher/): catalog with env.local.sh defaults, parameter checks, terminal preview,
request guard (Host / Origin / JSON / loopback bind), and - on POSIX - a real start through commands/_common.sh
(run folder, pid, log, Run Control values winning over env.local.sh) and a stop of the process group."""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import threading
import time
import unittest
from typing import Any

from gtdebug_backend import launcher as L
from gtdebug_backend.ext import launcher as XL
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import BadRequest, Forbidden, NotFound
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

    def test_real_catalog_matches_scripts(self):
        lc = L.Launcher(WS, own_pgid=-1)
        ids = {c["id"] for c in lc.catalog()["commands"]}
        self.assertEqual(ids, {c.id for c in L.CATALOG})   # every catalog script exists in commands/
        for c in L.CATALOG:
            with open(os.path.join(WS, "commands", c.script), encoding="utf-8") as f:
                src = f.read()
            for p in c.params:
                if not p.name.startswith("ARG:") and p.name not in ("GTVAL_PYTHON", "HEARTBEAT_S", "FORCE_EXPORT", "VAL_WORKERS"):
                    self.assertIn(p.name, src, f"{c.script} does not use {p.name}")
                # the form's default is the script's own default (${NAME:-default}) where it has one
                m = re.search(r"\$\{" + re.escape(p.name) + r":-([^}]*)\}", src)
                if m and "$" not in m.group(1):   # nested defaults (${A:-${B:-}}) are resolved by the script
                    self.assertEqual(p.default, m.group(1), f"{c.script}: default of {p.name}")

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
        ids = [x.id for x in L.CATALOG if any(p.name == "SPLIT_SHA" for p in x.params)]
        self.assertEqual(set(ids), {"sensors_remote", "sensors_local", "data_checks", "eval_capture", "mirror_split", "live_server",
                                    "quick_trifocal_remote", "quick_trifocal_local", "full_trifocal_remote",
                                    "stage_rerun", "quick_gt_testdata", "full_gt_remote", "validate"})
        for cid in ids:   # every script that offers SPLIT_SHA passes it on
            with open(os.path.join(WS, "commands", L._BY_ID[cid].script), encoding="utf-8") as f:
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
        with open(os.path.join(root, "commands", L.DATA_SOURCE_SCRIPT), "w", newline="\n") as f:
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

    def test_a_crashing_probe_does_not_stay_probing(self):
        lc = L.Launcher(fake_workspace(), own_pgid=-1)
        entry = {"state": "probing", "config": "c", "data_root": "", "split_sha": "", "started": time.time()}
        lc._ds["k"] = entry
        lc._probe_data_source("k", "/no/such/dir/script.sh", entry)
        self.assertEqual(lc._ds["k"]["state"], "error")

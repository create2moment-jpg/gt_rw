"""Settings > Paths & variables (paths_page, /api/x/paths): the model project file is read back identically by the shell and by Python,
refusals, own variables (rules, storage, precedence, passed as data), masks and the request gate."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

from gtdebug_backend import launcher as L
from gtdebug_backend.ext import paths as XP
from gtdebug_backend.paths_page import rows as PR
from gtdebug_backend.paths_page import variables as V
from gtdebug_backend.resources.config import reference_root
from gtdebug_backend.settings import registry as R
from gtdebug_backend.store import BadRequest, Forbidden
from helpers import WS, tmpdir
from test_launcher import _H, fake_workspace

MARKER = "model/evaluate.py"
SH = shutil.which("sh")


def project(name: str) -> str:
    root = os.path.join(tmpdir(), name)
    os.makedirs(os.path.join(root, "model"))
    Path(root, MARKER).write_text("", encoding="utf-8")
    return os.path.normpath(root)


def sh_reference(ws: str) -> str:
    """What reference_path() of the real commands/_common.sh prints for the workspace ``ws``."""
    text = Path(WS, "commands", "_common.sh").read_text(encoding="utf-8")
    start = text.index("reference_path() {")
    func = text[start:text.index("\n}\n", start) + 3]
    env = {k: v for k, v in os.environ.items() if k != "GTDEBUG_REFERENCE_PATH"}
    env["WS"] = ws.replace("\\", "/")
    out = subprocess.run([str(SH), "-c", func + "reference_path"], env=env, capture_output=True, check=True, timeout=30)
    return out.stdout.decode("utf-8").rstrip("\n")


class ModelProject(unittest.TestCase):
    def test_shell_and_python_read_back_the_same_folder(self):
        for name in ("plain", "with space", 'dou"ble', "do$(echo x)llar", "ha#sh", "it's", "ümlaut"):
            with self.subTest(name=name):
                try:
                    folder = project(name)
                except OSError:
                    continue   # the file system refuses the character
                if "'" in folder and "\\" in folder:
                    with self.assertRaises(ValueError):
                        PR.write_project(tmpdir(), folder, MARKER)
                    continue
                ws = tmpdir()
                PR.write_project(ws, folder, MARKER)
                self.assertEqual(reference_root(Path(ws)), folder)
                self.assertEqual(PR.file_value(ws), folder)
                if SH:
                    self.assertEqual(sh_reference(ws), folder)

    def test_quote_rules(self):
        self.assertEqual(PR._toml_quoted("/a b"), "'/a b'")
        self.assertEqual(PR._toml_quoted("/it's"), '"/it\'s"')
        for bad in ("/a'b\"c", "C:\\it's", "/a\nb", "/a\tb"):
            with self.assertRaises(ValueError, msg=bad):
                PR._toml_quoted(bad)

    def test_refusals_write_nothing(self):
        ws, empty = tmpdir(), tmpdir()
        for bad in ("", "relative/folder", empty, os.path.join(empty, "nope")):
            with self.assertRaises(ValueError, msg=bad):
                PR.write_project(ws, bad, MARKER)
        self.assertFalse(os.path.exists(os.path.join(ws, *PR.LOCAL_FILE)))
        with self.assertRaisesRegex(ValueError, "Tried: "):
            PR.write_project(ws, empty, MARKER)

    def test_other_content_is_kept_and_a_broken_file_is_set_aside(self):
        ws, folder = tmpdir(), project("p")
        target = Path(ws, *PR.LOCAL_FILE)
        target.parent.mkdir()
        target.write_text("# mine\n[reference]\nread_only = true\npath = '/old'\n\n[integrity]\nignore_globs = ['a']\n", encoding="utf-8")
        PR.write_project(ws, folder, MARKER)
        doc = tomllib.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(doc, {"reference": {"read_only": True, "path": folder}, "integrity": {"ignore_globs": ["a"]}})
        target.write_text("not toml [", encoding="utf-8")
        PR.write_project(ws, folder, MARKER)
        self.assertEqual(reference_root(Path(ws)), folder)
        self.assertEqual(Path(str(target) + ".broken").read_text(encoding="utf-8"), "not toml [")
        # a "path =" of another table that the shell would read first: refused, file unchanged
        other = "[x]\npath = 'q'\n[reference]\npath = '/old'\n"
        target.write_text(other, encoding="utf-8")
        with self.assertRaises(ValueError):
            PR.write_project(ws, folder, MARKER)
        self.assertEqual(target.read_text(encoding="utf-8"), other)

    def test_other_layouts_say_what_to_do(self):
        folder = project("p")
        for old in ("[ reference ]\npath = '/old'\n", "reference.path = '/old'\n", "reference = { path = '/old' }\n"):
            ws = tmpdir()
            target = Path(ws, *PR.LOCAL_FILE)
            target.parent.mkdir()
            target.write_text(old, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "layout", msg=old):
                PR.write_project(ws, folder, MARKER)
            self.assertEqual(target.read_text(encoding="utf-8"), old)

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_the_file_mode_is_kept(self):
        ws, folder = tmpdir(), project("p")
        target = Path(ws, *PR.LOCAL_FILE)
        PR.write_project(ws, folder, MARKER)
        self.assertEqual(target.stat().st_mode & 0o777, 0o644)
        target.chmod(0o640)
        PR.write_project(ws, folder, MARKER)
        self.assertEqual(target.stat().st_mode & 0o777, 0o640)

    def test_suggestion_is_the_nearest_folder_above(self):
        top = project("top")
        deep = os.path.join(top, "a", "b", "workspace")
        os.makedirs(deep)
        self.assertEqual(PR.suggest_project(deep, MARKER), top)
        self.assertEqual(PR.suggest_project(tmpdir(), "no/such/marker.py"), "")
        self.assertEqual([PR.check_project(f, MARKER)["state"] for f in ("", top, deep, deep + "x")], ["missing", "found", "wrong", "missing"])

    def test_other_checks(self):
        d = tmpdir()
        f = os.path.join(d, "notes.txt")
        Path(f).write_text("", encoding="utf-8")
        self.assertEqual(PR.check_python(f)["state"], "wrong")
        self.assertEqual(PR.check_dataset(f)["state"], "wrong")
        self.assertEqual(PR.check_store(d)["state"], "wrong")
        os.makedirs(os.path.join(d, "catalog"))
        self.assertEqual(PR.check_store(d)["state"], "found")
        self.assertEqual(PR.python_value(""), "")
        with self.assertRaises(ValueError):
            PR.python_value(f)


class Variables(unittest.TestCase):
    def setUp(self):
        self.file = os.path.join(tmpdir(), "settings.toml")
        self.reg = R.SettingsRegistry(env={"GTWB_SETTINGS_FILE": self.file})
        R.set_registry(self.reg)
        self.addCleanup(R.set_registry, None)

    def test_names(self):
        for ok in ("NIGHT_OVERRIDES", "TRIFOCAL_CHECKPOINT_PATH", "OMP_NUM_THREADS", "HTTPS_PROXY", "NIGHT_X", "CUDA_VISIBLE_DEVICES", "GT_CHECKPOINT_PATH"):
            self.assertEqual(V.name_problem(ok), "", ok)
        for bad in ("lower", "1A", "A-B", "", "PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH", "PYTHONPATH", "PYTHONSTARTUP", "BASH_ENV", "ENV",
                    "IFS", "SHELL", "GIT_SSH_COMMAND", "NIGHT_EVALUATOR", "NIGHT_EVAL_PYTHON", "GTVAL_PYTHON", "GTWB_ALLOW_LAUNCH",
                    "GTDEBUG_REFERENCE_PATH", "MF_HOME", "RUN_DIR", "API_TOKEN", "AZURE_CLIENT_SECRET", "MY_KEY", "DB_PASSWORD", "SAS",
                    # not declared, not this tool's, not on the short list: they choose what is loaded or where it is read from
                    "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "OPENSSL_CONF", "OMP_TOOL_LIBRARIES", "CUDA_INJECTION64_PATH",
                    "GLIBC_TUNABLES", "MPLBACKEND", "PERLLIB", "PERL_HASH_SEED", "RUBYLIB", "LESSOPEN", "XDG_CONFIG_HOME", "TORCH_HOME",
                    "MONKEY_X", "STOP_GRACE_S", "WORKBENCH_PORT", "AZURE_STORAGE_ACCOUNTKEY", "SHAREDACCESSSIGNATURE"):
            self.assertNotEqual(V.name_problem(bad), "", bad)
            with self.assertRaises(ValueError, msg=bad):
                V.set_variable(bad, "x", self.reg)

    def test_values_and_masks(self):
        for bad in ("a\0b", "x" * 5000, "https://user:pw@host/x", "https://h/c?sv=1&sig=abc", "DefaultEndpointsProtocol=https;AccountKey=abc",
                    "BlobEndpoint=https://h;SharedAccessSignature=sv=1"):
            with self.assertRaises(ValueError):
                V.set_variable("NIGHT_URL", bad, self.reg)
        self.assertEqual(V.shown("AZURE_SAS", "abc"), V.MASK)
        self.assertEqual(V.shown("PROXY", "http://u:p@h"), V.MASK)
        self.assertEqual(V.shown("NIGHT_DATA", "/d"), "/d")
        row = V.listing([("HF_TOKEN", "t")], {}, {}, {}, {"HF_TOKEN": "s3cret"}, {})[0]
        self.assertNotIn("s3cret", json.dumps(row))
        self.assertFalse(row["editable"])

    def test_storage_is_private_to_its_own_route(self):
        V.set_variable("NIGHT_DATA", 'a "b" $(c)\nd', self.reg)
        self.assertEqual(V.own_values(self.reg), {"NIGHT_DATA": 'a "b" $(c)\nd'})
        key = V.PREFIX + "NIGHT_DATA"
        with self.assertRaises(R.SettingError):
            self.reg.set_values({key: "x"})
        self.assertEqual(self.reg.import_({"values": {V.PREFIX + "OTHER": "x"}})["ignored_unknown"], [V.PREFIX + "OTHER"])
        self.assertNotIn(key, self.reg.export()["values"])
        self.assertNotIn(key, self.reg.describe()["orphans"])
        self.reg.reset(everything=True)
        self.assertIn("NIGHT_DATA", V.own_values(self.reg))
        with open(self.file, "a", encoding="utf-8") as fh:   # edited by hand: the rules hold on reading too
            fh.write(f'"{V.PREFIX}LD_PRELOAD" = "/x.so"\n')
        self.reg.invalidate()
        self.assertNotIn("LD_PRELOAD", V.own_values(self.reg))
        V.remove_variable("NIGHT_DATA", self.reg)
        self.assertEqual(V.own_values(self.reg), {})

    def test_precedence(self):
        rows = {r["name"]: r for r in V.listing([("A", "a"), ("B", "b"), ("C", "c"), ("D", "d")], {"A": "own"}, {},
                                                {"A": "file", "B": "file"}, {"B": "shell", "C": "shell"}, {"D": "def"})}
        self.assertEqual({n: (r["value"], r["source"]) for n, r in rows.items()},
                         {"A": ("own", "Settings"), "B": ("file", "env.local.sh"), "C": ("shell", "shell"), "D": ("def", "default")})
        self.assertEqual([x["source"] for x in rows["A"]["layers"]], ["Settings", "env.local.sh"])

    def test_form_then_settings_then_env_local(self):
        lc = L.Launcher(fake_workspace('export HEARTBEAT_S="7"\n'))
        V.set_variable("HEARTBEAT_S", "9", self.reg)
        V.set_variable("NIGHT_FOLDER", "/x y", self.reg)
        self.assertEqual(lc.build("dry_run", {})[2]["HEARTBEAT_S"], "9")
        self.assertEqual(lc.build("dry_run", {"HEARTBEAT_S": ""})[2]["HEARTBEAT_S"], "")   # an emptied field is what was chosen
        self.assertEqual(lc.build("dry_run", {"HEARTBEAT_S": "2"})[2]["HEARTBEAT_S"], "2")
        self.assertNotIn("NIGHT_FOLDER", lc.build("dry_run", {})[2])     # no field of this form
        self.assertIn("NIGHT_FOLDER='/x y'", lc.preview("dry_run", {})["terminal"])
        cat = next(c for c in lc.catalog()["commands"] if c["id"] == "dry_run")
        self.assertEqual(cat["given"], ["NIGHT_FOLDER"])
        beat = next(p for p in cat["params"] if p["name"] == "HEARTBEAT_S")
        self.assertEqual((beat["default"], beat["default_source"], beat["last"]), ("9", "Settings", None))

    @unittest.skipUnless(SH, "needs sh")
    def test_values_are_data_for_the_shell_and_win_over_env_local(self):
        value = 'q"uote \'s $(echo PWNED) `echo PWNED`\nsecond line'
        ws = fake_workspace('export MY_VALUE="from_file"\nexport GTDEBUG_REFERENCE_PATH=/from/file\n',
                            '. "$(dirname "$0")/_common.sh"\nprintf %s "$MY_VALUE"\n')
        env = {**os.environ, "MY_VALUE": value, "GTWB_LAUNCH_VARS": "MY_VALUE", "GTWB_LAUNCHED_BY": "workbench"}
        out = subprocess.run([str(SH), os.path.join(ws, "commands", "00_dry_run.sh").replace("\\", "/")], env=env, capture_output=True,
                             check=True, timeout=30)
        self.assertEqual(out.stdout.decode("utf-8").replace("\r\n", "\n"), value)


class Undeclarable(unittest.TestCase):
    """The private keys cannot be declared, so PUT /api/settings (set_values) and import cannot write around the route's guard."""

    DECL: ClassVar[dict] = {"key": V.PREFIX + "LD_PRELOAD", "type": "str", "default": "", "label": "x", "group": "paths"}

    def setUp(self):
        self.file = os.path.join(tmpdir(), "settings.toml")
        self.reg = R.SettingsRegistry(env={"GTWB_SETTINGS_FILE": self.file})
        R.set_registry(self.reg)
        self.addCleanup(R.set_registry, None)
        self.decl = {**self.DECL, "group": R.GROUP_IDS[0]}

    def declare(self):
        self.reg.register_client([self.decl])
        self.assertNotIn(self.decl["key"], self.reg.schema())
        for origin in ("backend", "plugin"):
            with self.assertRaisesRegex(ValueError, "cannot be declared"):
                R.make_setting(self.decl, origin=origin)

    def test_schema_then_put(self):
        self.declare()
        with self.assertRaisesRegex(R.SettingError, "Paths & variables"):
            self.reg.set_values({self.decl["key"]: "/x.so"})
        self.assertEqual(self.reg.private_values(V.PREFIX), {})

    def test_schema_then_import(self):
        self.declare()
        for mode in ("merge", "replace"):
            self.reg.import_({"values": {self.decl["key"]: "/x.so"}, "run_overrides": {"r": {self.decl["key"]: "/x.so"}}}, mode)
        self.assertEqual(self.reg.private_values(V.PREFIX), {})
        self.assertNotIn("LD_PRELOAD", Path(self.file).read_text(encoding="utf-8") if os.path.exists(self.file) else "")

    def test_a_stored_python_that_is_no_python_is_not_used(self):
        other = os.path.join(tmpdir(), "evil.sh")
        Path(other).write_text("#!/bin/sh\n", encoding="utf-8")
        os.chmod(other, 0o755)
        self.reg.edit_private({V.PREFIX + "GTVAL_PYTHON": other})
        self.assertEqual(V.own_values(self.reg), {})
        self.reg.edit_private({V.PREFIX + "GTVAL_PYTHON": fake_python()})
        self.assertIn("GTVAL_PYTHON", V.own_values(self.reg))


def fake_python(body: str = "exit 0\n") -> str:
    path = os.path.join(tmpdir(), "python")
    Path(path).write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
    os.chmod(path, 0o755)
    return path.replace("\\", "/")


class Given(unittest.TestCase):
    """What a started command gets from Settings."""

    def setUp(self):
        self.reg = R.SettingsRegistry(env={"GTWB_SETTINGS_FILE": os.path.join(tmpdir(), "s.toml")})
        R.set_registry(self.reg)
        self.addCleanup(R.set_registry, None)
        self.ws = fake_workspace('export GTDEBUG_REFERENCE_PATH="/from/env_local"\n')
        for name in ("52_sensors_remote_config.sh", "63_overnight.sh"):
            Path(self.ws, "commands", name).write_text("exit 0\n", encoding="utf-8")
        self.lc = L.Launcher(self.ws)
        self.app = type("A", (), {"bind_host": "127.0.0.1", "ext_state": {}, "workspace_root": self.ws})()

    def command(self, cid: str) -> dict:
        return next(c for c in self.lc.catalog()["commands"] if c["id"] == cid)

    def test_an_empty_form_value_stays_empty_also_on_rerun(self):
        V.set_variable("FORCE_EXPORT", "1", self.reg)
        V.set_variable("REMOTE_SPLIT", "VAL", self.reg)
        self.assertEqual(self.lc.build("sensors_remote", {})[2]["FORCE_EXPORT"], "1")
        _c, _argv, env = self.lc.build("sensors_remote", {"FORCE_EXPORT": "", "REMOTE_SPLIT": ""})   # unticked, cleared
        self.assertEqual((env["FORCE_EXPORT"], env["REMOTE_SPLIT"]), ("", ""))
        with mock.patch.object(self.lc, "resolve_run", return_value=self.ws), \
             mock.patch.object(self.lc, "_run_row", return_value={"job": "j"}), \
             mock.patch.object(self.lc, "_launch_record", return_value={"command": "sensors_remote", "params": env}), \
             mock.patch.object(self.lc, "start") as start:
            self.lc.rerun("x")
        self.assertEqual(self.lc.build("sensors_remote", start.call_args[0][1])[2]["FORCE_EXPORT"], "")

    def test_true_becomes_1(self):
        V.set_variable("FORCE_EXPORT", "True", self.reg)
        p = next(p for p in self.command("sensors_remote")["params"] if p["name"] == "FORCE_EXPORT")
        self.assertEqual(p["default"], "1")
        self.assertIn("FORCE_EXPORT=1", self.lc.preview("dry_run", {})["terminal"])

    def test_model_python_only_for_commands_that_need_the_model(self):
        python = fake_python()
        self.reg.edit_private({V.PREFIX + "GTVAL_PYTHON": python})
        self.assertEqual(self.lc.build("sensors_remote", {})[2]["GTVAL_PYTHON"], python)
        self.assertNotIn("GTVAL_PYTHON", self.lc.preview("dry_run", {})["terminal"])
        self.assertEqual(self.command("dry_run")["given"], [])

    def test_the_job_record_names_what_settings_added(self):
        V.set_variable("NIGHT_X", "/somewhere", self.reg)
        proc = mock.Mock(pid=1, wait=mock.Mock(return_value=0))
        with mock.patch.object(L.procrun, "start", return_value=proc), mock.patch.object(L.threading, "Thread"):
            c, argv, env = self.lc.build("dry_run", {})
            job = self.lc._start(c, argv, env, {}, False)["job"]
        rec = json.loads(Path(self.lc.runs_root(), "_launcher", job + ".json").read_text(encoding="utf-8"))
        self.assertEqual(rec["extra"], ["NIGHT_X"])
        self.assertNotIn("/somewhere", json.dumps(rec))

    def test_the_data_source_lookup_gets_the_variables(self):
        V.set_variable("MIRROR_ROOT", "/m", self.reg)
        proc = mock.Mock(pid=1, returncode=0, communicate=mock.Mock(return_value=(b"", b"")))
        with mock.patch.object(L.procrun, "start", return_value=proc) as start:
            self.lc._probe_data_source("k", "s.sh", {"config": "c", "data_root": "", "split_sha": "", "state": "probing"})
        env = start.call_args.kwargs["env"]
        self.assertEqual(env["MIRROR_ROOT"], "/m")
        self.assertIn("MIRROR_ROOT", env["GTWB_LAUNCH_VARS"].split())

    def test_the_saved_project_wins_for_started_commands(self):
        folder = project("chosen")
        with mock.patch.dict(os.environ, {"GTDEBUG_REFERENCE_PATH": "/from/shell"}), \
             mock.patch.object(XP, "registry", return_value=mock.Mock(data_module=lambda name: mock.Mock(PROJECT_MARKER=MARKER, KNOWN=()) if name == "paths_info" else None)), \
             mock.patch.object(V, "plugins", return_value=mock.Mock(data_module=lambda name: mock.Mock(PROJECT_MARKER=MARKER, KNOWN=()) if name == "paths_info" else None)):
            st = XP.handle(self.app, "POST", ["project"], {}, json.dumps({"path": folder}).encode())
            self.assertEqual(st["project"]["used"], folder)
            self.assertEqual(st["project"]["note"], "Commands started here use this folder. In a terminal, GTDEBUG_REFERENCE_PATH still wins.")
            lc = L.get(self.app)
            self.assertEqual(lc.own_variables(), {"GTDEBUG_REFERENCE_PATH": folder})
            self.assertIn("GTDEBUG_REFERENCE_PATH=", lc.preview("dry_run", {})["terminal"])
            self.assertEqual(V.own_values(self.reg), {})   # never without the workspace's own file to compare with
            Path(folder, MARKER).unlink()
            lc._path_status = L.M.PathStatus()
            self.assertEqual(lc.own_variables(), {})
            Path(folder, MARKER).write_text("", encoding="utf-8")
            lc._path_status = L.M.PathStatus()
            PR.write_project(self.ws, project("other"), MARKER)   # changed by hand: the stored folder no longer counts
            self.assertEqual(lc.own_variables(), {})

    def test_a_folder_that_does_not_answer(self):
        lc = L.get(self.app)
        with mock.patch.object(lc, "path_states", side_effect=lambda items: {i: "unknown" for i in items}):
            with self.assertRaisesRegex(BadRequest, "did not answer"):
                XP.handle(self.app, "POST", ["project"], {}, json.dumps({"path": project("slow")}).encode())
            self.assertEqual(XP._python_check(lc, "/slow/python")["text"], XP.NO_ANSWER)
        self.assertFalse(os.path.exists(os.path.join(self.ws, *PR.LOCAL_FILE)))

    @unittest.skipUnless(SH, "needs sh")
    def test_the_night_keeps_the_chosen_model_python(self):
        for name in ("_common.sh", "63_overnight.sh"):
            shutil.copy(os.path.join(WS, "commands", name), os.path.join(self.ws, "commands"))
        chosen = fake_python('[ "$1" = -c ] && exit 0\necho "EVAL=$NIGHT_EVAL_PYTHON"\n')
        active = tmpdir().replace("\\", "/")   # a VIRTUAL_ENV that must not be picked
        os.makedirs(os.path.join(active, "bin"))
        shutil.copy(fake_python(), os.path.join(active, "bin", "python"))
        env = {**os.environ, "GTVAL_PYTHON": chosen, "GTWB_LAUNCH_VARS": "GTVAL_PYTHON", "VIRTUAL_ENV": active, "NIGHT_DATA": "d",
               "NIGHT_STORE": "s", "NIGHT_CHECKPOINT": "c", "COMMAND_RUNS_ROOT": tmpdir().replace("\\", "/")}
        out = subprocess.run([str(SH), self.ws.replace("\\", "/") + "/commands/63_overnight.sh", "--check"], env=env, capture_output=True,
                             timeout=60)
        self.assertIn(f"EVAL={chosen}", out.stdout.decode("utf-8"), out.stderr.decode("utf-8", "replace"))
        os.makedirs(os.path.join(self.ws, ".venv", "bin"))   # with the workbench's own environment: only the evaluator uses the chosen one
        shutil.copy(fake_python('echo "OWN EVAL=$NIGHT_EVAL_PYTHON"\n'), os.path.join(self.ws, ".venv", "bin", "python"))
        out = subprocess.run([str(SH), self.ws.replace("\\", "/") + "/commands/63_overnight.sh", "--check"], env=env, capture_output=True,
                             timeout=60)
        self.assertIn(f"OWN EVAL={chosen}", out.stdout.decode("utf-8"), out.stderr.decode("utf-8", "replace"))


class Gate(unittest.TestCase):
    def app(self, host="127.0.0.1"):
        return type("A", (), {"bind_host": host, "ext_state": {}, "workspace_root": fake_workspace()})()

    def test_guard(self):
        ok = {"Host": "127.0.0.1:8765", "Content-Type": "application/json", "Origin": "http://127.0.0.1:8765"}
        XP.request_guard(self.app(), "POST", _H(ok))
        for app, headers in ((self.app(), {**ok, "Origin": "http://evil.example"}), (self.app(), {**ok, "Content-Type": "text/plain"}),
                             (self.app(), {**ok, "Host": "evil.example"}), (self.app(), {**ok, "Sec-Fetch-Site": "cross-site"})):
            with self.assertRaises(Forbidden, msg=str(headers)):
                XP.request_guard(app, "POST", _H(headers))
        with self.assertRaises(Forbidden):
            XP.request_guard(self.app(), "GET", _H({"Host": "127.0.0.1:8765", "Origin": "http://evil.example"}))
        with mock.patch.dict(os.environ, {"GTWB_ALLOW_LAUNCH": ""}):
            lan = self.app("0.0.0.0")
            lan_headers = _H({"Host": "box:8765", "Content-Type": "application/json"})
            with self.assertRaises(Forbidden):
                XP.request_guard(lan, "POST", lan_headers)
            with self.assertRaises(Forbidden):
                XP.handle(lan, "POST", ["variable"], {}, b'{"name": "A", "value": "1"}')
            self.assertEqual(XP.handle(lan, "GET", ["status"], {}, None).keys(), {"allowed", "reason"})

    def test_routes(self):
        with tempfile.TemporaryDirectory() as d:
            R.set_registry(R.SettingsRegistry(env={"GTWB_SETTINGS_FILE": os.path.join(d, "s.toml")}))
            self.addCleanup(R.set_registry, None)
            app = self.app()
            post = lambda route, body: XP.handle(app, "POST", route.split("/"), {}, json.dumps(body).encode())  # noqa: E731
            st = post("variable", {"name": "NIGHT_X", "value": "1"})
            self.assertEqual([r["name"] for r in st["variables"] if r["own"]], ["NIGHT_X"])
            self.assertFalse(next(r for r in st["variables"] if r["name"] == "GTWB_ALLOW_LAUNCH")["editable"])
            self.assertEqual(st["project"]["value"], "")
            for route, body in (("variable", {"name": "PATH", "value": "/x"}), ("variable", {"name": "A"}), ("python", {"path": "rel"}),
                                ("project", {"path": d})):
                with self.assertRaises(BadRequest, msg=route + str(body)):
                    post(route, body)
            self.assertFalse(os.path.exists(os.path.join(app.workspace_root, *PR.LOCAL_FILE)))
            self.assertEqual([r for r in post("variable/remove", {"name": "NIGHT_X"})["variables"] if r["own"]], [])


if __name__ == "__main__":
    unittest.main()

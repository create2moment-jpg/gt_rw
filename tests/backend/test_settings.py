"""W25 settings registry: declarations, value validation, the precedence chain default < hardware (auto) < repo
config < user file < env < per-run, persistence (atomic TOML), reset / use auto / export / import, frontend schema
registration, the cache-root limits store (resources W24 backward compatibility), the ai.toml migration, port and
analysis defaults, and the /api/settings HTTP contract. Temp files only; never the developer's real settings."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import threading
import tomllib
import unittest

from gtdebug_backend.settings import registry as R
from gtdebug_backend.settings import userfile as U
from helpers import WS, BundleBuilder, det, gt, tmpdir


def make_ws(cache_toml: str = "", ai_toml: str = "", server_toml: str = "") -> str:
    ws = tempfile.mkdtemp(prefix="gtwb_set_ws_")
    os.makedirs(os.path.join(ws, "config"))
    for name, txt in (("cache.toml", cache_toml), ("ai.toml", ai_toml), ("server.toml", server_toml)):
        if txt:
            with open(os.path.join(ws, "config", name), "w", encoding="utf-8") as f:
                f.write(txt)
    return ws


class Fixture(unittest.TestCase):
    def setUp(self):
        self.ws = make_ws('[ram]\nmax_mb = 2048\n[disk]\nmax_gb = 40.0\n', '[ai]\nmodel = "repo-model"\n',
                          '[server]\nport = 8799\n')
        self.cache = tempfile.mkdtemp(prefix="gtwb_set_cache_")
        self.user = os.path.join(tempfile.mkdtemp(prefix="gtwb_set_user_"), "sub", "settings.toml")
        self.env = {"GTWB_CACHE_ROOT": self.cache}
        self.reg = R.SettingsRegistry(self.ws, env=self.env, user_file=self.user)
        self.reg.hardware_provider = lambda: {}

    def tearDown(self):
        for d in (self.ws, self.cache, os.path.dirname(os.path.dirname(self.user))):
            shutil.rmtree(d, ignore_errors=True)


class DeclarationTests(unittest.TestCase):
    def test_backend_catalogue_loads(self):
        reg = R.SettingsRegistry(make_ws(), env={}, user_file=os.path.join(tempfile.mkdtemp(), "s.toml"))
        decl = reg.declarations()
        self.assertEqual(reg.errors, [])
        for k in ("resources.ram.max_mb", "resources.cache_root", "ai.base_url", "eval.score_thr", "server.port",
                  "server.workers", "gpu.vram_budget_mb", "gpu.precision", "gpu.torch_compile", "gpu.replay_batch",
                  "guard.mode", "advanced.debug_logging", "advanced.diagnostics_window"):
            self.assertIn(k, decl)
        for s in decl.values():
            self.assertIn(s.group, R.GROUP_IDS, s.key)
            self.assertTrue(s.owner, s.key)
            self.assertIn(s.apply, R.APPLY)

    def test_malformed_declarations(self):
        for bad in ({"key": "x", "type": "nope", "default": 1}, {"key": "plot.a", "type": "enum", "default": "a"},
                    {"key": "nogroup.a", "type": "int", "default": 1}, {"key": "plot.a", "type": "int", "default": 99, "max": 3},
                    {"key": "plot..a", "type": "int", "default": 1}):
            with self.assertRaises(ValueError, msg=str(bad)):
                R.make_setting(bad)

    def test_coerce(self):
        s = R.make_setting({"key": "plot.n", "type": "int", "default": 5, "min": 1, "max": 10})
        self.assertEqual(R.coerce(s, "7"), 7)
        self.assertEqual(R.coerce(s, 7.0), 7)
        for bad in (0, 11, "x", True, 7.5, None):
            with self.assertRaises(ValueError):
                R.coerce(s, bad)
        b = R.make_setting({"key": "plot.b", "type": "bool", "default": False})
        self.assertTrue(R.coerce(b, "on"))
        self.assertFalse(R.coerce(b, "0"))
        f = R.make_setting({"key": "plot.f", "type": "float", "default": 1.0, "nullable": True})
        self.assertIsNone(R.coerce(f, ""))
        with self.assertRaises(ValueError):
            R.coerce(f, "nan")
        e = R.make_setting({"key": "plot.e", "type": "enum", "default": "a", "choices": ["a", "b"]})
        self.assertEqual(R.coerce(e, "b"), "b")
        with self.assertRaises(ValueError):
            R.coerce(e, "c")
        lst = R.make_setting({"key": "plot.roi", "type": "list", "items": "float", "default": [], "lengths": [0, 4]})
        self.assertEqual(R.coerce(lst, "1, 2, 3, 4"), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(R.coerce(lst, "[1,2,3,4]"), [1.0, 2.0, 3.0, 4.0])
        with self.assertRaises(ValueError):
            R.coerce(lst, [1, 2])

    def test_env_name(self):
        self.assertEqual(R.env_name("player.lidar.max_points"), "GTWB_PLAYER_LIDAR_MAX_POINTS")


class PrecedenceTests(Fixture):
    def test_chain(self):
        r = self.reg.resolve()
        self.assertEqual((r["gpu.precision"]["value"], r["gpu.precision"]["source"]), ("auto", "default"))
        self.assertEqual((r["resources.ram.max_mb"]["value"], r["resources.ram.max_mb"]["source"]), (2048, "repo"))
        self.assertEqual(r["ai.model"]["value"], "repo-model")
        # hardware (auto) layer: above defaults, below the repo config
        self.reg.hardware_provider = lambda: {"gpu.vram_budget_mb": {"value": 40000, "reason": "A6000 48 GB"},
                                              "resources.ram.max_mb": {"value": 65536, "reason": "128 GB RAM"},
                                              "resources.prefetch.ahead": {"value": 6, "reason": "fast disk"},
                                              "nobody.knows": {"value": 2, "reason": "x"}}
        self.reg.refresh_hardware()
        r = self.reg.resolve()
        self.assertEqual((r["gpu.vram_budget_mb"]["value"], r["gpu.vram_budget_mb"]["source"]), (40000, "hardware"))
        self.assertEqual(r["gpu.vram_budget_mb"]["auto_reason"], "A6000 48 GB")
        self.assertTrue(r["gpu.vram_budget_mb"]["auto"])
        self.assertEqual(r["resources.ram.max_mb"]["source"], "repo", "the repo config masks the hardware layer")
        self.assertEqual(r["resources.prefetch.frames_ahead"]["layers"]["hardware"], 6, "alias key mapped")
        self.assertEqual(self.reg.describe()["hardware"]["unmatched"], ["nobody.knows"])
        # user file
        self.reg.set_values({"gpu.vram_budget_mb": 1000, "ai.model": "mine"})
        r = self.reg.resolve()
        self.assertEqual((r["gpu.vram_budget_mb"]["value"], r["gpu.vram_budget_mb"]["source"]), (1000, "user"))
        self.assertEqual(r["ai.model"]["value"], "mine")
        # env (GTWB_<KEY> and aliases)
        self.env["GTWB_GPU_VRAM_BUDGET_MB"] = "2000"
        self.env["GTWB_PORT"] = "9000"
        self.reg.invalidate()
        r = self.reg.resolve()
        self.assertEqual((r["gpu.vram_budget_mb"]["value"], r["gpu.vram_budget_mb"]["source"]), (2000, "env"))
        self.assertEqual((r["server.port"]["value"], r["server.port"]["layers"]["env_var"]), (9000, "GTWB_PORT"))
        self.env["GTWB_GPU_REPLAY_BATCH"] = "lots"
        self.reg.invalidate()
        r = self.reg.resolve()
        self.assertEqual(r["gpu.replay_batch"]["source"], "default", "an invalid env value is ignored")
        self.assertIn("env", r["gpu.replay_batch"]["problems"])
        # per run (scope=run only)
        self.reg.set_values({"eval.score_thr": 0.55}, run="runA")
        self.assertEqual(self.reg.get("eval.score_thr"), 0.3)
        self.assertEqual(self.reg.get("eval.score_thr", run="runA"), 0.55)
        self.assertEqual(self.reg.resolve("runA")["eval.score_thr"]["source"], "run")
        with self.assertRaises(R.SettingError):
            self.reg.set_values({"gpu.precision": "fp16"}, run="runA")

    def test_hardware_absent_or_broken(self):
        self.reg.hardware_provider = None
        recs, note = self.reg.hardware()
        self.assertIsInstance(recs, dict)
        self.assertTrue(note is None or isinstance(note, str))

        def boom():
            raise RuntimeError("nvidia-smi exploded")
        self.reg.hardware_provider = boom
        self.reg.refresh_hardware()
        recs, note = self.reg.hardware()
        self.assertEqual(recs, {})
        self.assertIn("nvidia-smi exploded", note or "")
        self.assertEqual(self.reg.get("gpu.precision"), "auto", "settings keep working")


class PersistenceTests(Fixture):
    def test_put_validates_and_writes_atomically(self):
        with self.assertRaises(R.SettingError) as cm:
            self.reg.set_values({"gpu.replay_batch": 0, "nope.key": 1})
        self.assertEqual(set(cm.exception.problems), {"gpu.replay_batch", "nope.key"})
        self.assertFalse(os.path.exists(self.user), "nothing written on a validation error")
        rep = self.reg.set_values({"gpu.replay_batch": 8, "guard.pinned": ["player.lidar.max_points"]})
        self.assertEqual(rep["changed"], ["gpu.replay_batch", "guard.pinned"])
        with open(self.user, "rb") as f:
            doc = tomllib.load(f)
        self.assertEqual(doc["values"]["gpu.replay_batch"], 8)
        self.assertEqual(doc["schema"], U.SCHEMA)
        self.assertEqual([n for n in os.listdir(os.path.dirname(self.user)) if n.endswith(".tmp")], [])
        rep = self.reg.set_values({"gpu.torch_compile": True})
        self.assertEqual(rep["restart_required"], ["gpu.torch_compile"])

    def test_unknown_keys_in_file_are_kept(self):
        U.write(self.user, {"values": {"someone.else": 3}, "run_overrides": {}})
        self.reg.set_values({"gpu.replay_batch": 2})
        self.assertEqual(U.read(self.user)[0]["values"]["someone.else"], 3)
        self.assertEqual(self.reg.describe()["orphans"], {"someone.else": 3})

    def test_broken_file_reported_not_overwritten(self):
        os.makedirs(os.path.dirname(self.user), exist_ok=True)
        with open(self.user, "w") as f:
            f.write("this is = = not toml")
        d = self.reg.describe()
        self.assertTrue(d["user_file_error"])
        with self.assertRaises(R.SettingError):
            self.reg.set_values({"gpu.replay_batch": 2})
        with open(self.user) as f:
            self.assertIn("not toml", f.read())

    def test_reset_key_group_all(self):
        self.reg.set_values({"gpu.replay_batch": 4, "gpu.precision": "fp16", "ai.model": "x"})
        self.reg.reset(keys=["gpu.replay_batch"])
        self.assertEqual(self.reg.get("gpu.replay_batch"), 1)
        self.assertEqual(self.reg.get("gpu.precision"), "fp16")
        self.reg.reset(group="gpu")
        self.assertEqual(self.reg.get("gpu.precision"), "auto")
        self.assertEqual(self.reg.get("ai.model"), "x")
        self.reg.reset(everything=True)
        self.assertEqual(self.reg.get("ai.model"), "repo-model")
        with self.assertRaises(R.SettingError):
            self.reg.reset(group="nope")

    def test_use_auto(self):
        self.reg.hardware_provider = lambda: {"resources.ram.max_mb": {"value": 65536, "reason": "128 GB RAM"}}
        self.reg.refresh_hardware()
        with self.assertRaises(R.SettingError):
            self.reg.use_auto(["gpu.precision"])        # no recommendation for it
        self.reg.use_auto(["resources.ram.max_mb"])
        r = self.reg.resolve()["resources.ram.max_mb"]
        self.assertEqual((r["value"], r["source"], r["auto"]), (65536, "user", True), "auto wins over the repo config")
        self.assertIn("resources.ram.max_mb", U.read(self.user)[0]["auto"])
        self.reg.set_values({"resources.ram.max_mb": 3000})    # an explicit value ends "auto"
        self.assertNotIn("resources.ram.max_mb", U.read(self.user)[0]["auto"])
        self.assertEqual(self.reg.get("resources.ram.max_mb"), 3000)

    def test_export_import(self):
        self.reg.set_values({"gpu.replay_batch": 4})
        self.reg.set_values({"eval.match_dist": 1.5}, run="r1")
        doc = self.reg.export()
        self.assertEqual(doc["values"]["gpu.replay_batch"], 4)
        self.assertEqual(doc["run_overrides"]["r1"]["eval.match_dist"], 1.5)
        json.dumps(doc)
        other = R.SettingsRegistry(self.ws, env=self.env, user_file=self.user + ".2")
        other.hardware_provider = lambda: {}
        rep = other.import_({**doc, "values": {**doc["values"], "zzz.unknown": 1}})
        self.assertEqual(rep["ignored_unknown"], ["zzz.unknown"])
        self.assertEqual(other.get("gpu.replay_batch"), 4)
        self.assertEqual(other.get("eval.match_dist", run="r1"), 1.5)
        other.set_values({"gpu.precision": "fp32"})
        other.import_({"values": {"gpu.replay_batch": 2}}, mode="replace")
        self.assertEqual((other.get("gpu.replay_batch"), other.get("gpu.precision")), (2, "auto"))

    def test_client_schema(self):
        rep = self.reg.register_client([
            {"key": "player.lidar.max_points", "type": "int", "default": 400000, "min": 1000, "max": 5000000, "group": "plot",
             "owner": "frontend/js/core/settingsSchema.js"},
            {"key": "appearance.theme", "type": "enum", "default": "dark", "choices": ["dark", "light", "auto"]},
            {"key": "ai.model", "type": "str", "default": "x"},             # backend key: rejected
            {"key": "bad", "type": "int"},
        ])
        self.assertEqual(rep["registered"], 2)
        self.assertEqual(set(rep["rejected"]), {"ai.model", "bad"})
        self.reg.set_values({"player.lidar.max_points": 150000})
        self.env["GTWB_APPEARANCE_THEME"] = "light"
        self.reg.invalidate()
        r = self.reg.resolve()
        self.assertEqual(r["player.lidar.max_points"]["value"], 150000)
        self.assertEqual(r["appearance.theme"]["source"], "env")
        with self.assertRaises(R.SettingError):
            self.reg.set_values({"player.lidar.max_points": 10})

    def test_listeners(self):
        seen = []
        off = self.reg.subscribe("gpu.", lambda k, v: seen.append((k, v)))
        self.reg.set_values({"gpu.replay_batch": 3, "ai.model": "y"})
        self.assertEqual(seen, [("gpu.replay_batch", 3)])
        off()
        self.reg.set_values({"gpu.replay_batch": 5})
        self.assertEqual(len(seen), 1)


class MigrationTests(Fixture):
    def test_limits_stay_in_the_cache_root_file(self):
        """W24 backward compatibility: resources limits are registry settings stored in <cache_root>/settings.json."""
        from gtdebug_backend.resources import config as C
        C.save_settings(self.cache, {"disk.max_gb": 12.5})      # written by the old Resources route
        r = self.reg.resolve()["resources.disk.max_gb"]
        self.assertEqual((r["value"], r["source"]), (12.5, "user"))
        self.reg.set_values({"resources.ram.max_mb": 1024, "resources.disk.quota_gb.raw": 5.0})
        lim = C.read_settings(self.cache)["limits"]
        self.assertEqual((lim["ram.max_mb"], lim["disk.quota_gb.raw"], lim["disk.max_gb"]), (1024, 5.0, 12.5))
        self.assertFalse(os.path.exists(self.user), "limits do not go to the user file")
        cfg = C.load_config(os.path.join(self.ws, "config", "cache.toml"), env={"GTWB_CACHE_ROOT": self.cache})
        self.assertEqual(cfg["ram"]["max_mb"], 1024, "resources/config.load_config sees the same value")
        self.reg.reset(keys=["resources.ram.max_mb"])
        self.assertNotIn("ram.max_mb", C.read_settings(self.cache)["limits"])
        self.assertEqual(self.reg.get("resources.ram.max_mb"), 2048)
        with self.assertRaises(R.SettingError):
            self.reg.set_values({"resources.ram.max_mb": 1})

    def test_hardware_applies_without_repo_user_env(self):
        """config/cache.toml documents [ram] / [prefetch] counts as comments: the hardware (auto) layer applies by
        default; an explicit user value still wins."""
        from gtdebug_backend import hardware
        rec = hardware.recommendations()["resources.ram.max_mb"]["value"]
        reg = R.SettingsRegistry(WS, env={"GTWB_CACHE_ROOT": self.cache}, user_file=self.user)
        r = reg.resolve()["resources.ram.max_mb"]
        self.assertEqual((r["value"], r["source"]), (rec, "hardware"))
        self.assertTrue(r["auto"])
        reg.set_values({"resources.ram.max_mb": 777})
        self.assertEqual(reg.get("resources.ram.max_mb"), 777)
        reg.reset(keys=["resources.ram.max_mb"])
        self.assertEqual(reg.get("resources.ram.max_mb"), rec)

    def test_limit_env_layer_in_load_config(self):
        from gtdebug_backend.resources import config as C
        cfg = C.load_config(os.path.join(self.ws, "none.toml"), env={"GTWB_CACHE_ROOT": self.cache,
                                                                    "GTWB_RESOURCES_RAM_MAX_MB": "777"})
        self.assertEqual(cfg["ram"]["max_mb"], 777)

    def test_cache_root_from_user_file(self):
        from gtdebug_backend.resources import config as C
        root2 = tempfile.mkdtemp(prefix="gtwb_set_root2_")
        U.write(self.user, {"values": {"resources.cache_root": root2, "resources.prefetch.enabled": False},
                            "run_overrides": {}})
        cfg = C.load_config(os.path.join(self.ws, "none.toml"), env={"GTWB_SETTINGS_FILE": self.user})
        self.assertEqual(os.path.normcase(cfg["cache"]["root"]), os.path.normcase(os.path.abspath(root2)))
        self.assertFalse(cfg["prefetch"]["enabled"])
        cfg = C.load_config(os.path.join(self.ws, "none.toml"), env={"GTWB_SETTINGS_FILE": self.user,
                                                                    "GTWB_CACHE_ROOT": self.cache})
        self.assertEqual(cfg["cache"]["root"], os.path.abspath(self.cache), "env beats the user file")
        cfg = C.load_config(os.path.join(self.ws, "none.toml"), env={"GTWB_CACHE_ROOT": self.cache})
        self.assertTrue(cfg["prefetch"]["enabled"], "an injected env without GTWB_SETTINGS_FILE never reads the user file")
        shutil.rmtree(root2, ignore_errors=True)

    def test_ai_toml_is_the_repo_layer(self):
        from gtdebug_backend.ext import insights as I
        from gtdebug_backend.server import App
        root = tmpdir()
        app = App(os.path.join(root, "r"), os.path.join(root, "s"), os.path.join(WS, "frontend"))
        prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=self.user))
        try:
            self.assertEqual(I.load_config(app)["ai"]["base_url"], "http://127.0.0.1:8081/v1")
            R.registry().set_values({"ai.model": "user-model", "ai.temperature": 0.7})
            c = I.load_config(app)
            self.assertEqual((c["ai"]["model"], c["ai"]["temperature"]), ("user-model", 0.7))
            with self.assertRaises(R.SettingError) as cm:
                R.registry().set_values({"ai.base_url": "http://example.com/v1"})
            self.assertIn("non-localhost", cm.exception.problems["ai.base_url"])
            R.registry().set_values({"ai.base_url": "http://example.com/v1", "ai.allow_remote": True})
            self.assertTrue(I.load_config(app)["valid"])
        finally:
            R.set_registry(prev)

    def test_port_precedence_with_user_file(self):
        from gtdebug_backend.startup import configured_port
        U.write(self.user, {"values": {"server.port": 8811}, "run_overrides": {}})
        env = {"GTWB_SETTINGS_FILE": self.user}
        self.assertEqual(configured_port(None, self.ws, env), (8811, "user"))
        self.assertEqual(configured_port(None, self.ws, {**env, "GTWB_PORT": "8812"}), (8812, "env"))
        self.assertEqual(configured_port(8813, self.ws, env), (8813, "cli"))
        self.assertEqual(configured_port(None, self.ws, {}), (8799, "config"), "no file named: user file not read")

    def test_analysis_defaults_follow_settings(self):
        from gtdebug_backend.analysis import params_from_query
        prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=self.user))
        try:
            self.assertEqual(params_from_query({}).score_thr, 0.3)
            R.registry().set_values({"eval.score_thr": 0.45, "eval.match_dist": 3.0})
            R.registry().set_values({"eval.score_thr": 0.6}, run="r9")
            self.assertEqual((params_from_query({}).score_thr, params_from_query({}).dist_thr), (0.45, 3.0))
            self.assertEqual(params_from_query({}, run="r9").score_thr, 0.6)
            self.assertEqual(params_from_query({"score_thr": "0.1"}, run="r9").score_thr, 0.1, "the request wins")
        finally:
            R.set_registry(prev)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gtdebug_backend.server import App, make_server
        cls.tmp = tempfile.mkdtemp(prefix="gtwb_set_api_")
        cls.cache = os.path.join(cls.tmp, "cache")
        os.makedirs(cls.cache)
        runs = os.path.join(tmpdir(), "runs")
        b = BundleBuilder(runs, "r1")
        b.add_frame("s1", 0, [gt(0, 0, 10.0, 0.0)], [det(0, 0, 0, 0.9, 10.2, 0.0)])
        b.write()
        cls.app = App(runs, os.path.join(cls.tmp, "sessions"), os.path.join(WS, "frontend"))
        cls.reg = R.SettingsRegistry(WS, env={"GTWB_CACHE_ROOT": cls.cache}, user_file=os.path.join(cls.tmp, "u.toml"))
        cls.reg.hardware_provider = lambda: {"gpu.precision": {"value": "bf16", "reason": "Ampere GPU"}}
        cls.app.ext_state["settings"] = {"registry": cls.reg}
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        m = cls.app.ext_state.get("resources", {}).get("manager")
        if m:
            m.close()
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json",
                                                     "Content-Length": str(len(data or b""))})
        r = c.getresponse()
        out = json.loads(r.read() or b"null")
        c.close()
        return r.status, out

    def test_get_put_reset(self):
        st, d = self.req("GET", "/api/settings")
        self.assertEqual(st, 200, d)
        rows = {r["key"]: r for r in d["settings"]}
        self.assertEqual((rows["gpu.precision"]["value"], rows["gpu.precision"]["auto"]), ("bf16", True))
        self.assertEqual(rows["gpu.precision"]["auto_reason"], "Ampere GPU")
        self.assertIn("default", d["layers"])
        self.assertEqual(next(g["id"] for g in d["groups"]), "appearance")
        st, d = self.req("PUT", "/api/settings", {"values": {"gpu.replay_batch": 0}})
        self.assertEqual(st, 400)
        self.assertIn("gpu.replay_batch", d["error"]["details"]["problems"])
        st, d = self.req("PUT", "/api/settings", {"values": {"gpu.replay_batch": 6, "advanced.debug_logging": True}})
        self.assertEqual(st, 200, d)
        self.assertTrue(self.app.verbose, "advanced.debug_logging applies live")
        self.req("PUT", "/api/settings", {"values": {"advanced.debug_logging": False}})
        self.assertFalse(self.app.verbose)
        st, d = self.req("PUT", "/api/settings", {"values": {"advanced.diagnostics_window": 120}})
        self.assertEqual(self.app.timings.window, 120)
        st, d = self.req("POST", "/api/settings/reset", {"keys": ["gpu.replay_batch"]})
        self.assertEqual(st, 200, d)
        self.assertEqual({r["key"]: r for r in d["settings"]["settings"]}["gpu.replay_batch"]["value"], 1)
        st, d = self.req("POST", "/api/settings/reset", {})
        self.assertEqual(st, 400)

    def test_run_overrides_and_unknown_run(self):
        st, d = self.req("PUT", "/api/settings", {"values": {"eval.score_thr": 0.5}, "run": "r1"})
        self.assertEqual(st, 200, d)
        st, d = self.req("GET", "/api/settings?run=r1")
        self.assertEqual({r["key"]: r for r in d["settings"]}["eval.score_thr"]["source"], "run")
        st, _fr = self.req("GET", "/api/runs/r1/frames/s1/0")
        self.assertEqual(st, 200)
        st, d = self.req("GET", "/api/settings?run=nope")
        self.assertEqual(st, 404)

    def test_resources_limits_live(self):
        st, d = self.req("PUT", "/api/settings", {"values": {"resources.prefetch.frames_ahead": 7}})
        self.assertEqual(st, 200, d)
        st, p = self.req("GET", "/api/x/resources/prefetch")
        self.assertEqual(p["frames_ahead"], 7, "applied to the running prefetcher")
        with open(os.path.join(self.cache, "settings.json")) as f:
            self.assertEqual(json.load(f)["limits"]["prefetch.frames_ahead"], 7)
        self.req("POST", "/api/settings/reset", {"keys": ["resources.prefetch.frames_ahead"]})

    def test_auto_export_import_schema(self):
        st, d = self.req("POST", "/api/settings/schema", {"settings": [
            {"key": "camera.view", "type": "enum", "default": "native", "choices": ["native", "rectified"]}]})
        self.assertEqual((st, d["registered"]), (200, 1))
        st, d = self.req("PUT", "/api/settings", {"values": {"camera.view": "rectified", "gpu.precision": "fp32"}})
        self.assertEqual(st, 200, d)
        st, d = self.req("POST", "/api/settings/auto", {"keys": ["gpu.precision"]})
        self.assertEqual(st, 200, d)
        row = {r["key"]: r for r in d["settings"]["settings"]}["gpu.precision"]
        self.assertEqual((row["value"], row["auto"]), ("bf16", True))
        st, exp = self.req("GET", "/api/settings/export")
        self.assertEqual(exp["values"]["camera.view"], "rectified")
        self.assertIn("gpu.precision", exp["auto"])
        st, d = self.req("POST", "/api/settings/import", {"values": {"camera.view": "native"}})
        self.assertEqual(st, 200, d)
        st, d = self.req("POST", "/api/settings/hardware/refresh", {})
        self.assertEqual(st, 200)


if __name__ == "__main__":
    unittest.main()

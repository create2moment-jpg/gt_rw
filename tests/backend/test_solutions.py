"""Configurator (cards P3.1 - P3.3): solution files, the solution layer of the settings, problems with their fixes, the snapshot
recorded with a run, and the routes of the Solution page."""
from __future__ import annotations

import http.client
import json
import os
import threading
from pathlib import Path
from typing import Any

import helpers
import pytest
from gtdebug_backend.plugins import PluginRegistry
from gtdebug_backend.settings import registry as R
from gtdebug_backend.settings import userfile
from gtdebug_backend.solutions import checks as C
from gtdebug_backend.solutions import files as F
from gtdebug_backend.solutions import model as M
from gtdebug_backend.solutions import snapshot as S

WS = Path(helpers.WS)

GOOD = """
[solution]
id = "demo"
title = "Demo"
plugins = ["app.aeb"]

[config]
aeb.vehicle_classes = ["car"]
"eval.score_thr" = 0.4
"""


def write(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.toml"
    p.write_text(text, encoding="utf-8")
    return p


class Bench:
    """A settings registry of its own (workspace, user file, environment) with the built-in plugins."""

    def __init__(self, tmp: Path, env: dict[str, str] | None = None):
        self.ws, self.user = tmp / "ws", tmp / "user"
        (self.ws / "config").mkdir(parents=True)
        self.env = env if env is not None else {}
        self.reg = R.SettingsRegistry(self.ws, env=self.env, user_file=str(self.user / "settings.toml"))
        self.reg.hardware_provider = lambda: {}
        self.plugins = PluginRegistry(local_dir=tmp / "none", entry_points=lambda: [], get_setting=self.reg.get)
        self.check = C.Checker(self.reg, self.plugins, self.reg.solution_files())

    def shipped(self, text: str, name: str = "demo") -> None:
        write(self.ws / "solutions", name, text)
        self.reg.invalidate()

    def mine(self, text: str, name: str = "demo") -> None:
        write(self.user / "solutions", name, text)
        self.reg.invalidate()

    def ids(self) -> list[str]:
        return [p.id for p in self.check.problems()]

    def row(self, key: str) -> dict:
        return self.reg.resolve()[key]


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


def demo(config: str = "", plugins: str = "[]", sid: str = "demo") -> str:
    return f'[solution]\nid = "{sid}"\ntitle = "T"\nplugins = {plugins}\n[config]\n{config}\n'


# ------------------------------------------------------------------------------------------------ file format


def test_a_solution_is_read_and_round_trips():
    s = M.parse(GOOD.encode(), "demo")
    assert (s.id, s.title, s.plugins) == ("demo", "Demo", ("app.aeb",))
    assert s.config == {"aeb.vehicle_classes": ["car"], "eval.score_thr": 0.4}      # dotted and quoted keys are the same
    assert M.parse(M.dumps(s).encode(), "demo") == s


@pytest.mark.parametrize(("text", "message"), [
    ("x = [", "not valid TOML"),
    ("", "[solution]: missing"),
    (GOOD.replace('id = "demo"', 'id = "other"'), "differs from the file name"),
    (GOOD.replace('title = "Demo"', ""), "[solution].title"),
    (GOOD.replace('title = "Demo"', 'titel = "Demo"'), "unknown key 'titel'"),
    (GOOD.replace('["app.aeb"]', '"app.aeb"'), "[solution].plugins"),
    (GOOD + "[confg]\n", "unknown table or key 'confg'"),
    (GOOD + "aeb.day = 2026-01-01\n", "only finite numbers"),
    (GOOD + '"aeb.vehicle_classes" = []\n', "set twice"),
    ("#" * (M.MAX_BYTES + 1), "larger than"),
])
def test_a_bad_file_says_why(text, message):
    with pytest.raises(M.SolutionError) as e:
        M.parse(text.encode(), "demo")
    assert message in str(e.value)


# what a shipped solution changes on purpose; the reference solution changes nothing (it writes the defaults out)
CHANGES = {"player": {"ui.single_tab", "plugins.disabled"}}


def test_the_shipped_solutions_are_valid_and_change_only_what_they_say(tmp_path):
    files = sorted((WS / "solutions").glob("*.toml"))
    assert files
    for f in files:
        b = Bench(tmp_path / f.stem)
        b.shipped(f.read_text(encoding="utf-8"), f.stem)
        b.reg.register_client([])
        before = {k: r["value"] for k, r in b.reg.resolve().items()}
        b.check.activate(f.stem)
        assert b.ids() == []
        changed = {k for k, r in b.reg.resolve().items() if k != "solution.active" and r["value"] != before[k]}
        assert changed == CHANGES.get(f.stem, set()), f.stem


def test_the_player_solution_names_plugins_that_exist():
    from gtdebug_backend.plugins import registry
    from gtdebug_backend.solutions.model import parse
    sol = parse((WS / "solutions" / "player.toml").read_bytes(), "player")
    have = {p.id for p in registry().plugins()} | {"integ.mf_bridge"}          # the last one belongs to the integration package
    assert set(sol.plugins) | set(sol.config["plugins.disabled"]) <= have and not set(sol.plugins) & set(sol.config["plugins.disabled"])


# ------------------------------------------------------------------------------------------------ settings layer


def test_without_an_active_solution_nothing_changes(bench):
    bench.shipped(GOOD)
    assert bench.reg.active_solution() == "" and bench.row("eval.score_thr")["source"] == "default"
    assert "solution" not in {r["source"] for r in bench.reg.resolve().values()} and bench.ids() == []


def test_precedence_default_solution_hardware_user_env_run(bench):
    bench.shipped(GOOD)
    key = "eval.score_thr"
    bench.check.activate("demo")
    assert (bench.row(key)["value"], bench.row(key)["source"]) == (0.4, "solution")
    bench.reg.hardware_provider = lambda: {key: {"value": 0.45, "reason": "test"}}
    bench.reg.refresh_hardware()
    assert bench.row(key)["source"] == "hardware"
    bench.reg.set_values({key: 0.5})
    assert (bench.row(key)["value"], bench.row(key)["source"]) == (0.5, "user")
    bench.env["GTWB_EVAL_SCORE_THR"] = "0.6"
    bench.reg.invalidate()
    assert (bench.row(key)["value"], bench.row(key)["source"]) == (0.6, "env")
    bench.reg.set_values({key: 0.7}, run="r1")
    assert bench.reg.resolve("r1")[key]["source"] == "run" and bench.row(key)["layers"]["solution"] == 0.4


def test_the_environment_can_choose_the_solution(tmp_path):
    b = Bench(tmp_path, env={"GTWB_SOLUTION_ACTIVE": "demo"})
    b.shipped(GOOD)
    assert b.row("eval.score_thr")["value"] == 0.4
    with pytest.raises(C.FixError, match="GTWB_SOLUTION_ACTIVE"):
        b.check.activate("")


def test_an_edited_solution_file_is_seen(bench):
    bench.shipped(GOOD)
    bench.check.activate("demo")
    write(bench.ws / "solutions", "demo", GOOD.replace("0.4", "0.41"))
    bench.reg._resolved = {k: (0.0, *v[1:]) for k, v in bench.reg._resolved.items()}      # past the 0.5 s cache
    assert bench.row("eval.score_thr")["value"] == 0.41


def test_settings_of_the_machine_are_locked(bench):
    decl = bench.reg.declarations()
    free = {k for k, s in decl.items() if not s.locked}
    for prefix in ("server.", "resources.", "gpu.", "guard.", "compute.", "ai.", *(("mf.",) if helpers.INTEGRATION_PRESENT else ()), "storage.", "jobs.", "live."):
        hit = {k for k in decl if k.startswith(prefix)}
        assert hit and not hit & free, prefix
    assert {"solution.active", "model.checkpoint_roots", "configs.collection_path", "perf.mode"} & free == set()
    # a folder, a program or a budget is never settable by a solution
    assert not [k for k in free if any(w in k for w in ("path", "dir", "root", "command", "url", "port", "worker", "timeout", "_mb", "_gb"))]
    # a new family of settings needs a decision: add it here, or declare it "locked"
    known = ("aeb.", "eval.", "negative_effects.", "radar_attrs.", "radar_scans.", "refpoints.", "run_diff.", "player.health.")
    assert {k for k in free if not k.startswith(known)} == {"plugins.disabled", "layouts.enabled", "ui.single_tab", *(["configs.show_deprecated"] if helpers.INTEGRATION_PRESENT else [])}


def test_a_solution_cannot_set_a_locked_key_or_choose_itself(bench):
    bench.mine(demo('server.port = 9999\nsolution.active = "x"\nmf.command = "evil"\nai.allow_remote = true'))
    bench.check.activate("demo")
    for key in ("server.port", "ai.allow_remote", *(("mf.command",) if helpers.INTEGRATION_PRESENT else ())):
        assert bench.row(key)["source"] == "default" and "cannot be set by a solution" in bench.row(key)["problems"]["solution"]
        assert f"value:{key}" in bench.ids()
    assert bench.reg.active_solution() == "demo"


def test_a_solution_can_switch_a_plugin_off(bench):
    bench.mine(demo('plugins.disabled = ["app.aeb"]'))
    assert bench.plugins.states()["app.aeb"][0] == "active"
    bench.check.activate("demo")
    assert bench.plugins.states()["app.aeb"][0] == "disabled" and bench.ids() == []


def test_settings_know_their_plugin(bench):
    decl = bench.reg.declarations()
    assert decl["aeb.vehicle_classes"].plugin == "app.aeb" and decl["server.port"].plugin == "kernel.workbench"
    assert {s.plugin for s in decl.values()} <= {p.id for p in bench.plugins.plugins()}


# ------------------------------------------------------------------------------------------------ problems and fixes


def test_a_problem_needs_a_fix():
    with pytest.raises(TypeError):
        C.Problem("x", "message")          # type: ignore[call-arg]
    bad: dict[str, Any]
    for bad in ({"label": "x"}, {"label": "", "tab": "t"}, {"label": "x", "tab": "t", "run": lambda: None}):
        with pytest.raises(ValueError, match="a fix needs"):
            C.Fix(**bad)


def test_a_typo_is_a_problem_whose_fix_renames_the_key(bench):
    bench.mine(demo('aeb.vehicle_clases = ["car"]'))
    bench.check.activate("demo")
    assert bench.ids() == []                         # it may be a browser setting until a page has connected
    bench.reg.register_client([])
    p = bench.check.problems()[0]
    assert "Did you mean aeb.vehicle_classes?" in p.message and p.fix.label == "Rename to aeb.vehicle_classes"
    bench.check.apply(p.id)
    assert bench.ids() == [] and bench.row("aeb.vehicle_classes")["value"] == ["car"]


def test_an_unknown_key_and_a_bad_value_are_removed(bench):
    bench.mine(demo("zzz.qqq = 1\neval.score_thr = 7.0\neval.match_dist = 3.0"))
    bench.check.activate("demo")
    bench.reg.register_client([])
    assert sorted(bench.ids()) == ["unknown:zzz.qqq", "value:eval.score_thr"]
    for pid in bench.ids():
        bench.check.apply(pid)
    e = bench.reg.solution_files().get("demo")
    assert bench.ids() == [] and e is not None and e.solution is not None and e.solution.config == {"eval.match_dist": 3.0}


def test_fixing_a_shipped_solution_edits_a_copy(bench):
    bench.shipped(demo("eval.score_thr = 7.0\neval.match_dist = 3.0"))
    before = (bench.ws / "solutions" / "demo.toml").read_bytes()
    bench.check.activate("demo")
    bench.check.apply("value:eval.score_thr")
    assert bench.reg.active_solution() == "demo_mine" and bench.ids() == [] and bench.row("eval.match_dist")["value"] == 3.0
    assert (bench.ws / "solutions" / "demo.toml").read_bytes() == before


def test_missing_and_broken_active_solutions(bench):
    bench.reg.set_values({"solution.active": "gone"})
    assert bench.ids() == ["active:missing"]
    bench.check.apply("active:missing")
    assert bench.ids() == [] and bench.reg.active_solution() == ""
    bench.mine("x = [")
    bench.reg.set_values({"solution.active": "demo"})
    assert bench.ids() == ["active:broken"]
    bench.check.apply("active:broken")
    assert bench.ids() == ["file:user::demo.toml"]
    bench.check.apply("file:user::demo.toml")
    assert bench.ids() == [] and (bench.user / "solutions" / "demo.toml.removed").read_text() == "x = ["


def test_a_needed_plugin_is_switched_on_with_what_it_needs(bench):
    bench.mine(demo(plugins='["app.aeb_review", "app.none"]'))
    bench.check.activate("demo")
    needs = next(p for p in bench.plugins.available() if p["id"] == "app.aeb_review")["requires"]
    bench.check.switch("app.aeb", False)
    bench.check.switch("app.aeb_review", False)
    assert "app.aeb" in needs and bench.ids() == ["needs:app.aeb_review", "needs:app.none"]
    bench.check.apply("needs:app.aeb_review")
    assert bench.reg.get("plugins.disabled") == [] and bench.ids() == ["needs:app.none"]
    bench.check.apply("needs:app.none")
    assert bench.ids() == []


def test_broken_plugins_and_dead_ids_have_a_fix(bench, tmp_path):
    folder = tmp_path / "local" / "bad_pkg"
    folder.mkdir(parents=True)
    (folder / "plugin.toml").write_text("[plugin]\nid = 3\n", encoding="utf-8")
    bench.plugins = PluginRegistry(local_dir=tmp_path / "local", entry_points=lambda: [], get_setting=bench.reg.get)
    bench.check = C.Checker(bench.reg, bench.plugins, bench.reg.solution_files())
    bench.reg.set_values({"plugins.disabled": ["no.such"]})
    assert bench.ids() == ["plugin:bad_pkg", "ignored:no.such"]
    for pid in bench.ids():
        bench.check.apply(pid)
    assert bench.ids() == [] and bench.reg.get("plugins.disabled") == ["bad_pkg"]


def test_a_required_plugin_stays_on_and_a_stale_problem_is_refused(bench):
    with pytest.raises(C.FixError, match="cannot run without"):
        bench.check.switch("kernel.workbench", False)
    with pytest.raises(C.FixError, match="no plugin"):
        bench.check.switch("nope", False)
    with pytest.raises(C.FixError, match="no longer exists"):
        bench.check.apply("value:whatever")


HUGE = {"a huge integer": demo("eval.match_dist = 1" + "0" * 400), "too many digits": demo("eval.match_dist = " + "1" * 5000),
        "nested text": demo('aeb.vehicle_classes = "' + "[" * 60000 + '"'), "a deep key": demo("a." * 20000 + "a = 1"),
        "nan": demo("eval.match_dist = nan"), "a table in a list": demo("aeb.vehicle_classes = [{a = 1}]")}


@pytest.mark.parametrize("kind", list(HUGE))
def test_no_file_content_takes_the_settings_down(bench, kind):
    """The user's own settings keep working, active or not, and the page can undo it."""
    bench.reg.set_values({"eval.score_thr": 0.55, "server.port": 9001})
    bench.mine(HUGE[kind])
    bench.reg.set_values({"solution.active": "demo"})
    assert bench.row("eval.score_thr")["value"] == 0.55 and bench.row("server.port")["value"] == 9001
    for _ in range(3):
        for p in bench.check.problems():
            bench.check.apply(p.id)
    assert bench.ids() == [] and bench.row("eval.match_dist")["source"] == "default"


def test_the_validator_of_a_setting_runs_on_solution_values(bench):
    bench.mine(demo("aeb.vehicle_classes = []\neval.score_thr = 0.4"))
    bench.check.activate("demo")
    assert bench.row("aeb.vehicle_classes")["source"] == "default" and bench.row("eval.score_thr")["source"] == "solution"
    assert bench.ids() == ["value:aeb.vehicle_classes"]
    assert S.build(bench.reg, bench.plugins)["values"]["aeb.vehicle_classes"]
    bench.check.apply("value:aeb.vehicle_classes")
    assert bench.ids() == []


def test_the_right_file_is_set_aside(bench):
    good, bad = "a" * M.MAX_ID, "a" * (M.MAX_ID + 1)
    bench.mine(demo(sid=good), good)
    bench.mine(demo(sid=bad), bad)
    bench.check.apply(f"file:user::{bad}.toml")
    assert bench.ids() == [] and [e.path.stem for e in bench.reg.solution_files().entries() if e.origin == "user"] == [good]


def test_a_fix_keeps_a_commented_original_and_writes_any_text(bench):
    text = "# my notes\n" + demo("eval.score_thr = 7.0").replace('"T"', '"Night \U0001f319"')
    bench.mine(text)
    bench.check.activate("demo")
    bench.check.apply("value:eval.score_thr")
    assert (bench.user / "solutions" / "demo.toml.bak").read_text(encoding="utf-8") == text
    e = bench.reg.solution_files().get("demo")
    assert e is not None and e.solution is not None and e.solution.title == "Night \U0001f319"
    odd = M.Solution("odd", "t", config={"a.b": "x\x7f\U0001f319\"\\\n"})
    assert M.parse(M.dumps(odd).encode(), "odd").config == odd.config


def test_every_commented_version_is_kept(bench):
    for note in ("# one\n", "# two\n"):
        bench.mine(note + demo("eval.score_thr = 7.0"))
        bench.check.activate("demo")
        bench.check.apply("value:eval.score_thr")
    folder = bench.user / "solutions"
    assert [(folder / f"demo.toml.{x}").read_text(encoding="utf-8")[:5] for x in ("bak", "bak2")] == ["# one", "# two"]


def test_a_settings_file_in_another_encoding_is_reported_not_raised(tmp_path):
    f = tmp_path / "settings.toml"
    for raw in ('[values]\n"a.b" = "Größe"\n'.encode("cp1252"), b"[values]\na = " + b"1" * 5000):
        f.write_bytes(raw)
        doc, err = userfile.read(str(f))
        assert doc["values"] == {} and err


def test_validators_that_look_at_another_key_do_not_depend_on_the_order(bench):
    def below(v, get):
        return None if v < get("t.hi") else "must be below t.hi"

    def small(v, get):
        return None if v <= 100 else "at most 100"
    bench.reg._client = {k: R.Setting(k, "int", d, validate=fn) for k, d, fn in (("t.lo", 1, below), ("t.hi", 10, small))}
    for text in ("t.lo = 50\nt.hi = 200", "t.hi = 200\nt.lo = 50"):
        bench.mine(demo(text))
        bench.check.activate("demo")
        assert (bench.row("t.lo")["value"], bench.row("t.hi")["value"]) == (1, 10)


def test_a_missing_plugin_is_reported_before_its_unknown_keys(bench):
    bench.mine(demo('priv.key = 1\naeb.vehicle_clases = ["car"]', '["integ.priv"]'))
    bench.check.activate("demo")
    bench.reg.register_client([])
    assert bench.ids() == ["needs:integ.priv"]
    bench.check.apply("needs:integ.priv")
    assert sorted(bench.ids()) == ["unknown:aeb.vehicle_clases", "unknown:priv.key"]


def local_plugin(folder: Path, pid: str, requires: str = "") -> None:
    folder.mkdir(parents=True)
    (folder / "plugin.toml").write_text(f'[plugin]\nid = "{pid}"\nkind = "application"\nversion = "1.0.0"\napi = ">=1,<2"\n'
                                        f'description = "d"\n{requires}\n', encoding="utf-8")


def test_a_twin_of_a_working_plugin_never_switches_that_one_off(bench, tmp_path):
    local_plugin(tmp_path / "local" / "twin_pkg", "app.aeb")
    bench.plugins = PluginRegistry(local_dir=tmp_path / "local", entry_points=lambda: [], get_setting=bench.reg.get)
    bench.check = C.Checker(bench.reg, bench.plugins, bench.reg.solution_files())
    p = bench.check.problems()[0]
    assert p.id == "plugin:app.aeb" and p.fix.tab == "diagnostics"


def test_switching_on_also_switches_on_a_provider_of_a_capability(bench, tmp_path):
    cap = next(m.capabilities[0] for p, m in bench.plugins.valid() if p.id == "family.sparse_query")
    local_plugin(tmp_path / "local" / "cap_pkg", "x.cap", f'[requires]\ncapabilities = ["{cap}"]')
    bench.plugins = PluginRegistry(local_dir=tmp_path / "local", entry_points=lambda: [], get_setting=bench.reg.get)
    bench.check = C.Checker(bench.reg, bench.plugins, bench.reg.solution_files())
    bench.reg.set_values({"plugins.disabled": ["family.sparse_query"]})
    assert bench.plugins.states()["x.cap"][0] == "disabled"
    bench.check.switch("x.cap", True)
    assert bench.plugins.states()["x.cap"][0] == "active"


# ------------------------------------------------------------------------------------------------ writing


def test_what_is_set_now_becomes_a_solution(bench):
    bench.reg.set_values({"eval.score_thr": 0.55, "server.port": 9001, "plugins.disabled": ["app.aeb"]})
    with pytest.raises(C.FixError, match="reload the page"):
        bench.check.capture_current("mine", "Mine", "")          # the browser's settings are not known yet
    bench.reg.register_client([])
    bench.check.capture_current("mine", "Mine", "")
    e = bench.reg.solution_files().get("mine")
    assert e is not None and e.origin == "user" and e.solution is not None
    assert e.solution.config == {"eval.score_thr": 0.55, "plugins.disabled": ["app.aeb"]}      # no machine setting
    with pytest.raises(F.NotWritableError, match="already have"):
        bench.check.capture_current("mine", "Again", "")


@pytest.mark.parametrize("sid", ["", "..", "a/b", "A", "x" * 49, "con.x", "a\n"])
def test_a_bad_id_never_becomes_a_file_name(bench, sid):
    bench.reg.register_client([])
    with pytest.raises((F.NotWritableError, M.SolutionError)):
        bench.check.capture_current(sid, "T", "")
    assert not (bench.user / "solutions").exists()


def test_a_shipped_id_is_not_taken_over(bench):
    bench.shipped(GOOD)
    bench.reg.register_client([])
    with pytest.raises(F.NotWritableError, match="comes with the workbench"):
        bench.check.capture_current("demo", "T", "")
    bench.mine(demo("eval.score_thr = 0.9"))
    bench.check.activate("demo")
    assert bench.row("eval.score_thr")["value"] == 0.4 and "file:user::demo.toml" in bench.ids()
    with pytest.raises(C.FixError, match="you have no solution"):
        bench.check.remove("demo")                       # the shipped one is not removed, and stays active
    assert bench.reg.active_solution() == "demo"
    bench.check.apply("file:user::demo.toml")            # its fix leaves the healthy solution of that id alone
    assert bench.reg.active_solution() == "demo" and bench.row("eval.score_thr")["value"] == 0.4 and bench.ids() == []


def test_plugins_bring_solutions(tmp_path):
    write(tmp_path / "plug" / "solutions", "priv", demo(sid="priv"))
    files = F.SolutionFiles(tmp_path / "a", lambda: tmp_path / "b", lambda: [("integ.priv", tmp_path / "plug" / "solutions")])
    assert [(e.id, e.origin, e.plugin) for e in files.entries()] == [("priv", "plugin", "integ.priv")]


# ------------------------------------------------------------------------------------------------ snapshot


def test_the_snapshot_holds_the_effective_values_and_no_local_path(bench):
    bench.shipped(GOOD)
    a = S.build(bench.reg, bench.plugins)
    bench.reg.set_values({"model.checkpoint_roots": ["C:/secret"]})
    assert S.build(bench.reg, bench.plugins)["hash"] == a["hash"]           # a machine setting does not change it
    bench.check.activate("demo")
    b = S.build(bench.reg, bench.plugins)
    assert (a["solution"], b["solution"]) == (None, "demo") and b["values"]["eval.score_thr"] == 0.4 and a["hash"] != b["hash"]
    assert b["plugins"]["app.aeb"] == "1.0.0" and "secret" not in json.dumps(b) and "plugins.disabled" not in b["values"]
    bench.check.switch("app.aeb", False)
    assert "app.aeb" not in S.build(bench.reg, bench.plugins)["plugins"]


def test_the_hash_rule_is_the_one_of_the_capture():
    doc = {"solution": "demo", "plugins": {"app.aeb": "1.0.0"}, "values": {"x": ["\u00fc"], "eval.score_thr": 0.3}}
    assert S.digest(doc) == "f61fc556531af795c9fc214e68a341a1fdcaabcb5cf344cb9f9cbf0123717261"     # same document and value in tests/capture/test_config_snapshot.py


def test_the_launcher_writes_it_and_never_fails(tmp_path):
    from gtdebug_backend import launcher as L
    env = L.config_launch_env(str(tmp_path / "x.config.json"))
    doc = json.loads(Path(env["GTDEBUG_CONFIG"]).read_text(encoding="utf-8"))
    assert doc["schema"] == S.SCHEMA and doc["hash"] == S.digest(doc)
    assert "GTDEBUG_CONFIG" in L._INHERITED_RUN_VARS
    assert L.config_launch_env(str(tmp_path / "no" / "folder" / "x.json")) == {}


# ------------------------------------------------------------------------------------------------ routes


@pytest.fixture
def server(tmp_path, clean_ext):
    from gtdebug_backend.server import App, make_server
    reg = R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "user" / "settings.toml"))
    prev = R.set_registry(reg)
    (tmp_path / "runs").mkdir()
    app = App(str(tmp_path / "runs"), str(tmp_path / "sessions"), str(WS / "frontend"))
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def req(method: str, path: str = "", body=None, headers: dict | None = None):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=20)
        h = {"Content-Type": "application/json"} if body is not None else {}
        c.request(method, "/api/x/solution" + path, None if body is None else json.dumps(body), {**h, **(headers or {})})
        r = c.getresponse()
        out = json.loads(r.read() or b"{}")
        c.close()
        return r.status, out

    yield req
    srv.shutdown()
    srv.server_close()
    R.set_registry(prev)


def test_the_page_document_and_every_action(server, tmp_path):
    code, doc = server("GET")
    assert code == 200 and doc["active"] == "" and doc["problems"] == [] and len(doc["hash"]) == 64
    assert {s["id"] for s in doc["solutions"]} >= {"sparse_detection"} and {p["id"] for p in doc["plugins"]} >= {"kernel.solution"}
    assert all(c["plugin"] and c["key"] != "server.port" for c in doc["config"])
    code, doc = server("POST", "/activate", {"id": "sparse_detection"})
    assert code == 200 and doc["active"] == "sparse_detection"
    code, doc = server("POST", "/plugin", {"id": "app.aeb", "on": False})
    assert [p["id"] for p in doc["problems"]] == ["needs:app.aeb"] and doc["problems"][0]["fix"]["label"] == "Switch it on"
    code, doc = server("POST", "/fix", {"problem": "needs:app.aeb"})
    assert code == 200 and doc["problems"] == []
    R.registry().set_values({"eval.score_thr": 0.6})
    assert server("GET")[1]["overridden"] == ["eval.score_thr"]
    assert server("POST", "/save", {"id": "mine", "title": "Mine"})[0] == 400
    R.registry().register_client([])
    code, doc = server("POST", "/save", {"id": "mine", "title": "Mine", "activate": True})
    assert code == 200 and doc["active"] == "mine" and doc["overridden"] == []
    assert os.path.isfile(tmp_path / "user" / "solutions" / "mine.toml")
    code, doc = server("POST", "/remove", {"id": "mine"})
    assert code == 200 and doc["active"] == "" and "mine" not in {s["id"] for s in doc["solutions"]}


def test_bad_requests_and_other_origins_are_refused(server):
    assert server("POST", "/activate", {"id": "nope"})[0] == 400
    assert server("POST", "/activate", {})[0] == 400
    assert server("POST", "/plugin", {"id": "app.aeb", "on": 1})[0] == 400
    assert server("POST", "/save", {"id": "../x", "title": "t"})[0] == 400
    assert server("POST", "/remove", {"id": "sparse_detection"})[0] == 400
    assert server("POST", "/nope", {})[0] == 404 and server("GET", "/nope")[0] == 404
    assert server("GET", headers={"Origin": "http://attacker.example"})[0] == 403
    assert server("POST", "/activate", {"id": ""}, {"Origin": "http://attacker.example"})[0] == 403
    assert server("POST", "/activate", {"id": ""}, {"Content-Type": "text/plain"})[0] == 403
